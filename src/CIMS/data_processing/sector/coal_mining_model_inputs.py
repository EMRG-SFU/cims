"""
Coal Mining Pipeline — Model Inputs

Combines fixed structural parameters with pipeline data into
CIMS-formatted CSVs (one per region).

Sources
-------
Fixed structural parameters
    extracted/legacy/fixed-data/coal_mining/coal_mining_{region}.csv
    Flattened from wide (2000–2050 year columns) to long format.
    Encodes the full Coal Mining hierarchy:
      Coal Mining (Sector)
        └── Coal (Service, Fixed Ratio)
              ├── Raw Product (Service, Fixed Ratio)
              │     ├── Extraction (Service, Tech Compete)
              │     ├── Transportation (Service, Tech Compete)
              │     └── Mine Ventilation (Service, Tech Compete)
              ├── Size Reduced Product (Service, Fixed Ratio)
              │     ├── Primary Crushing (Service, Tech Compete)
              │     ├── Primary Milling (Service, Tech Compete)
              │     └── Secondary Milling (Service, Tech Compete)
              └── Metallurgical Finishing (Service, Fixed Ratio) — AB and BC only
                    ├── Washing (Service, Tech Compete)
                    ├── Cleaning (Service, Tech Compete)
                    └── Tailings Disposal (Service, Tech Compete)
    Plus HVAC and Lighting at the sector level.

    NB and NS have a simplified Extraction service (underground mining) directly
    under the Coal branch rather than under Raw Product. SK, NB, and NS do not
    have the Metallurgical Finishing sub-tree (no met coal production).

Total production  (service_request at sector level)
    pipeline/source/activity/coal_mining.py  (called directly via main())
    Variable: 'Coal Mining'  (kt, per province, 2000–2100)

Metallurgical finishing share  (service_request at Coal branch level)
    pipeline/source/activity/coal_mining.py  (called directly via main())
    Variable: 'Coal Mining.Coal.Metallurgical Finishing'  (%)
    Only produced for AB and BC (the met coal regions).

Energy price multipliers  (multiplier_price rows)
    source/energy_prices/price_projection.py output (read via energy_prices.load)
    Coal Mining is classified as Industrial in config/mapping/sector.csv.

Output columns
--------------
Branch, Type, Region, Sector, Service, Technology, Parameter,
Context, Sub_Context, Target, Source, Unit, Year, Value

Output order per region
-----------------------
1. service_request  — total production (from coal_mining)
2. competition      — from fixed data (Sector level)
3. multiplier_price — from energy-price-multipliers.csv
4. fixed data up through the Coal branch's service_request → Size Reduced Product row
5. service_request  — Coal → Metallurgical Finishing (from coal_mining, AB and BC only),
   inserted immediately after the Size Reduced Product row above
6. remaining fixed data (HVAC/Lighting requests, and all sub-service trees)
"""


import pandas as pd
import polars as pl

# ── path setup ─────────────────────────────────────────────────────────────────
from CIMS.data_processing.utils.flatten_fixed_data import read_fixed_data_folder

import CIMS.data_processing.source.activity.coal_mining as _coal_mining_mod

import CIMS.data_processing.source.energy_prices.load as _energy_price_mod

import CIMS.data_processing.source.cer.cer_resd_demand as _cer_resd_mod

from CIMS.data_processing.common import paths
from CIMS.data_processing.utils.currency import write_model_csv
from CIMS.data_processing.utils.collapse_constant_years import collapse_constant_years
from CIMS.data_processing.utils.drop_zero_activity import drop_zero_activity_regions
from CIMS.data_processing.utils.feedstock_demand import build_feedstock_rows_all_regions
from CIMS.data_processing.model import structure as _structure

# ── configuration ──────────────────────────────────────────────────────────────
FIXED_INPUT_DIR = paths.FIXED_DATA / 'coal_mining'
OUTPUT_DIR      = paths.MODEL_SECTOR / 'coal-mining'

OUTPUT_COLS = [
    'Branch', 'Type', 'Region', 'Sector', 'Service', 'Technology',
    'Parameter', 'Context', 'Sub_Context', 'Target', 'Source', 'Unit',
    'Year', 'Value',
]

REGION_SPECIFIC_ENERGIES = {
    'Electricity', 'Biodiesel',
    'Ethanol', 'Hydrogen',
}


# ── helpers ────────────────────────────────────────────────────────────────────

def _build_total_rows(coal: pl.DataFrame) -> pl.DataFrame:
    """
    service_request row for the Coal Mining sector.
    Value = total coal production kt from coal_mining.
    """
    df = coal.filter(pl.col('Variable') == 'Coal Mining')
    return df.select([
        (pl.lit('CIMS.CAN.') + pl.col('Region')).alias('Branch'),
        pl.lit('Region').alias('Type'),
        pl.col('Region'),
        pl.lit('Coal Mining').alias('Sector'),
        pl.lit('').alias('Service'),
        pl.lit('').alias('Technology'),
        pl.lit('service_request').alias('Parameter'),
        pl.lit('').alias('Context'),
        pl.lit('').alias('Sub_Context'),
        (pl.lit('CIMS.CAN.') + pl.col('Region') + pl.lit('.Coal Mining')).alias('Target'),
        pl.col('Source'),
        pl.lit('kt').alias('Unit'),
        pl.col('Year').cast(pl.String).alias('Year'),
        pl.col('Value').cast(pl.String).alias('Value'),
    ])


def _build_price_rows(multipliers: pl.DataFrame) -> pl.DataFrame:
    """multiplier_price rows for the Coal Mining sector."""
    return (
        multipliers
        .filter(pl.col('Sector') == 'Coal Mining')
        .select([
            (pl.lit('CIMS.CAN.') + pl.col('Region') + pl.lit('.Coal Mining')).alias('Branch'),
            pl.lit('Sector').alias('Type'),
            pl.col('Region').alias('Region'),
            pl.lit('Coal Mining').alias('Sector'),
            pl.lit('').alias('Service'),
            pl.lit('').alias('Technology'),
            pl.lit('multiplier_price').alias('Parameter'),
            pl.lit('').alias('Context'),
            pl.lit('').alias('Sub_Context'),
            pl.when(pl.col('Energy').is_in(list(REGION_SPECIFIC_ENERGIES)))
            .then(pl.lit('CIMS.CAN.') + pl.col('Region') + pl.lit('.') + pl.col('Energy'))
            .otherwise(pl.lit('CIMS.Generic Fuels.') + pl.col('Energy'))
            .alias('Target'),
            pl.col('Source').alias('Source'),
            pl.lit('').alias('Unit'),
            pl.col('Year').cast(pl.String).alias('Year'),
            pl.col('Multiplier').cast(pl.String).alias('Value'),
        ])
    )


def _split_at_size_reduced_product(fixed_rest: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """
    Split fixed_rest (per region) right after the Coal branch's service_request
    row that targets '...Coal.Size Reduced Product', so the Metallurgical
    Finishing service_request (from activity data, AB/BC only) can be inserted
    there instead of at the very end of the file.

    Regions with no such row (NB, NS have no Size Reduced Product branch) fall
    entirely into the 'after' half — harmless since met_rows has no data for them.
    """
    is_split_row = (
        pl.col('Branch').str.ends_with('.Coal Mining.Coal')
        & (pl.col('Parameter') == 'service_request')
        & pl.col('Target').str.ends_with('.Coal.Size Reduced Product')
    )
    indexed = fixed_rest.with_row_index('_idx')
    split_idx_per_region = (
        indexed.filter(is_split_row)
        .group_by('Region')
        .agg(pl.col('_idx').min().alias('_split_idx'))
    )
    indexed = indexed.join(split_idx_per_region, on='Region', how='left').with_columns(
        pl.col('_split_idx').fill_null(-1)
    )
    before = indexed.filter(pl.col('_idx') <= pl.col('_split_idx')).drop(['_idx', '_split_idx'])
    after = indexed.filter(pl.col('_idx') > pl.col('_split_idx')).drop(['_idx', '_split_idx'])
    return before, after


def _build_met_finishing_rows(coal: pl.DataFrame) -> pl.DataFrame:
    """
    service_request rows at the Coal branch level pointing to Metallurgical Finishing.
    Value = met share as %(only produced for AB and BC).
    Branch: CIMS.CAN.{region}.Coal Mining.Coal
    Target: CIMS.CAN.{region}.Coal Mining.Coal.Metallurgical Finishing
    """
    df = coal.filter(pl.col('Variable') == 'Coal Mining.Coal.Metallurgical Finishing')
    if df.is_empty():
        return pl.DataFrame({c: pl.Series([], dtype=pl.Utf8) for c in OUTPUT_COLS})

    # Drop regions where the met share is zero for the entire 2000–2100 series
    # (e.g. SK, NB, NS have no met coal production) — nothing to request there.
    df = drop_zero_activity_regions(df)
    if df.is_empty():
        return pl.DataFrame({c: pl.Series([], dtype=pl.Utf8) for c in OUTPUT_COLS})

    return df.select([
        (pl.lit('CIMS.CAN.') + pl.col('Region') + pl.lit('.Coal Mining.Coal')).alias('Branch'),
        pl.lit('Service').alias('Type'),
        pl.col('Region'),
        pl.lit('Coal Mining').alias('Sector'),
        pl.lit('Coal').alias('Service'),
        pl.lit('').alias('Technology'),
        pl.lit('service_request').alias('Parameter'),
        pl.lit('').alias('Context'),
        pl.lit('').alias('Sub_Context'),
        (pl.lit('CIMS.CAN.') + pl.col('Region')
         + pl.lit('.Coal Mining.Coal.Metallurgical Finishing')).alias('Target'),
        pl.col('Source'),
        pl.lit('%').alias('Unit'),
        pl.col('Year').cast(pl.String).alias('Year'),
        pl.col('Value').cast(pl.String).alias('Value'),
    ])


def _build_feedstock_rows(coal: pl.DataFrame) -> pl.DataFrame:
    """
    Feedstock service rows for the Coal Mining sector (CER vFsDmd-CIMS.csv,
    via cer_resd_demand.load_feedstock_demand()), tied to the same
    'Coal Mining' kt driver _build_total_rows() already uses.
    """
    feedstock_demand = _cer_resd_mod.load_feedstock_demand()
    feedstock_demand = feedstock_demand[feedstock_demand['Node'] == '.Coal Mining']
    if feedstock_demand.empty:
        return pl.DataFrame()

    driver = coal.filter(pl.col('Variable') == 'Coal Mining').with_columns(
        pl.col('Year').cast(pl.Int64), pl.col('Value').cast(pl.Float64)
    )
    scale_by_region = {
        region: pd.Series(sub['Value'].to_list(), index=sub['Year'].to_list())
        for region, sub in driver.to_pandas().groupby('Region')
    }

    return build_feedstock_rows_all_regions(
        sector_name='Coal Mining',
        feedstock_demand=feedstock_demand,
        scale_by_region=scale_by_region,
        scale_unit='kt',
    )


# ── hierarchy build ────────────────────────────────────────────────────────────

def _main_hierarchy() -> pl.DataFrame:
    """Coal Mining from the hierarchy records (structure-source = hierarchy)."""
    import csv as _csv
    from CIMS.data_processing.sector import coal_mining_hierarchy as h

    coal = _coal_mining_mod.main()
    multipliers = pl.from_pandas(_energy_price_mod.load_multipliers())
    total_rows = _build_total_rows(coal)
    regions = total_rows['Region'].unique().sort().to_list()
    # the region requests the sector head in t (activity in kt), and the head carries the prices
    old_rows = pl.concat([
        total_rows.with_columns((pl.col('Value').cast(pl.Float64) * 1000).cast(pl.Utf8).alias('Value'),
                                pl.lit('t coal').alias('Unit')),
        _build_price_rows(multipliers),
    ], how='diagonal_relaxed').select(OUTPUT_COLS)

    schema = {c: pl.Utf8 for c in OUTPUT_COLS}
    parts, log = [], []
    for region in regions:
        rename = _structure.rename_map(region)
        renamed = old_rows.filter(pl.col('Region') == region).with_columns(
            pl.col('Branch').replace(rename), pl.col('Target').replace(rename), pl.lit(h.SECTOR).alias('Sector'))
        rows = _structure.node_rows(h.NAME, h.SECTOR, region)
        rows.append(_structure.row(h.head(region), region, h.SECTOR, 'service_request', 1.0, type_='Sector',
                                   target=f'{h.head(region)}.product', unit='t coal',
                                   source='every tonne of marketable coal'))
        req = h.product_request_rows(region, log)
        rows += req
        rows += _structure.residual_combustion_rows(req, h.head(region), region, h.SECTOR)   # C15
        rows += h.tech_rows(region, log)
        parts += [pl.DataFrame(rows, schema=schema), renamed.cast(pl.Utf8)]
        print(f'  {region}: {sum(len(p) for p in parts[-2:]):,} rows')
    output = pl.concat(parts, how='vertical_relaxed').select(OUTPUT_COLS)

    paths.LOGS.mkdir(parents=True, exist_ok=True)
    log_path = paths.LOGS / 'coal-mining_hierarchy-build.csv'
    with open(log_path, 'w', encoding='utf-8-sig', newline='') as fh:
        w = _csv.writer(fh, lineterminator='\n')
        w.writerow(['item', 'issue'])
        w.writerows(sorted(set(log)))
    print(f'  Build notes: {len(set(log))} (→ {log_path})')

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for region in regions:
        region_df = collapse_constant_years(output.filter(pl.col('Region') == region))
        out_path = OUTPUT_DIR / f'coal-mining_{paths.region_file_code(region)}.csv'
        write_model_csv(region_df, out_path)
        print(f'  Wrote {len(region_df):,} rows → {out_path.name}')
    print(f'\n✅ Coal Mining model inputs complete (hierarchy)')
    print(f'   Total rows:  {len(output):,}')
    return output


SECTOR_NAME = 'Coal Mining'


# ── main ───────────────────────────────────────────────────────────────────────

def main() -> pl.DataFrame:
    """Assemble Coal Mining model inputs and write one CSV per region."""
    print('=' * 60)
    print('COAL MINING MODEL INPUTS')
    print('=' * 60)

    if _structure.on_hierarchy(SECTOR_NAME):
        print('structure-source = hierarchy (config/mapping/sector.csv)')
        return _main_hierarchy()

    print('\nFlattening fixed structural data...')
    fixed = read_fixed_data_folder(FIXED_INPUT_DIR)
    print(f'  Rows: {len(fixed):,}')

    print('Loading coal mining activity data...')
    coal = _coal_mining_mod.main()

    print('Building total production rows...')
    total_rows = _build_total_rows(coal)
    print(f'  Rows: {len(total_rows):,}')

    print('Building energy price multiplier rows...')
    multipliers = pl.from_pandas(_energy_price_mod.load_multipliers())
    price_rows = _build_price_rows(multipliers)
    print(f'  Rows: {len(price_rows):,}')

    print('Building metallurgical finishing service request rows...')
    met_rows = _build_met_finishing_rows(coal)
    print(f'  Rows: {len(met_rows):,}')

    print('Building feedstock rows...')
    feedstock_rows = _build_feedstock_rows(coal)
    print(f'  Rows: {len(feedstock_rows):,}')

    print('Combining...')

    # Sector-level branch: ends with '.Coal Mining' (no further sub-path)
    _sector_branch = pl.col('Branch').str.ends_with('.Coal Mining')

    # Keep only competition from fixed data at sector level;
    # service_provide rows remain null (fixed data); activity data inserted as service_request.
    fixed_sector_competition = fixed.filter(
        _sector_branch & (pl.col('Parameter').fill_null('') == 'competition')
    )

    # Everything else from fixed: Coal branch, all sub-services, HVAC, Lighting.
    # This includes the Coal branch service_request rows pointing to Raw Product,
    # Size Reduced Product, HVAC, and Lighting (all fixed constants).
    # The Met Finishing service_request is injected separately as met_rows.
    fixed_rest = fixed.filter(
        ~(_sector_branch & pl.col('Parameter').fill_null('').is_in(['competition']))
    )

    regions = total_rows['Region'].unique().sort().to_list()

    fixed_before_met, fixed_after_met = _split_at_size_reduced_product(fixed_rest)

    output = (
        pl.concat(
            [total_rows, fixed_sector_competition, price_rows, feedstock_rows,
             fixed_before_met, met_rows, fixed_after_met],
            how='diagonal_relaxed',
        )
        .select(OUTPUT_COLS)
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for region in regions:
        region_df = output.filter(pl.col('Region') == region)
        out_path = OUTPUT_DIR / f'coal-mining_{paths.region_file_code(region)}.csv'
        region_df = collapse_constant_years(region_df)
        write_model_csv(region_df, out_path)
        print(f'  Wrote {len(region_df):,} rows → {out_path.name}')

    print(f'\n✅ Coal Mining model inputs complete')
    print(f'   Total rows:  {len(output):,}')
    print(f'   Files:       {len(regions)} (one per region)')

    return output


if __name__ == '__main__':
    main()
