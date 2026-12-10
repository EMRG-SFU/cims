"""
Light Industrial Pipeline — Model Inputs

Combines fixed structural parameters with pipeline data into
CIMS-formatted CSVs (one per region).

Sources
-------
Fixed structural parameters
    extracted/legacy/fixed-data/light_industrial/light_industrial_{region}.csv
    Flattened from wide (2000–2050 year columns) to long format.
    Encodes the full Light Industrial hierarchy:
      Light Industrial (Sector)
        └── Manufacturing (Service, Fixed Ratio)
              ├── Food Tobacco and Beverage  (Service, Tech Compete)
              ├── Rubber and Plastics        (Service, Tech Compete)
              ├── Leather and Textiles       (Service, Tech Compete)
              ├── Wood Products              (Service, Tech Compete)
              ├── Furniture Printing and Machinery (Service, Tech Compete)
              ├── Transportation Equipment   (Service, Tech Compete)
              └── Electronics and Other      (Service, Tech Compete)
    Plus Water Heating, Space Heating, Lighting, Ventilation AC at sector level.

    The sector-level service_request and the Manufacturing-branch service_request
    rows (splits into each sub-service) have been removed from the fixed data
    and are sourced from the pipeline instead (see below).

    Decisions/notes:
    1. Copied in missing rubber parameters to AT/TR (used BC as proxy but all regions were the same)
    2. Copied in missing FOM row to AB (used BC as proxy but all regions were the same)

Total activity  (service_request at sector level)
    pipeline/source/activity/light_industrial.py  (called directly via main())
    Variable: 'Light Industrial'  ($M 2017 GDP, per province/territory, 2000–2100)

Manufacturing sub-service splits  (service_request rows at Manufacturing level)
    pipeline/source/activity/light_industrial.py  (called directly via main())
    Variables (%, routed into Manufacturing sub-services):
      'Light Industrial.Manufacturing.Food Tobacco and Beverage'
      'Light Industrial.Manufacturing.Rubber and Plastics'
      'Light Industrial.Manufacturing.Leather and Textiles'
      'Light Industrial.Manufacturing.Wood Products'
      'Light Industrial.Manufacturing.Furniture Printing and Machinery'
      'Light Industrial.Manufacturing.Transportation Equipment'
      'Light Industrial.Manufacturing.Electronics and Other'
    Regions where a sub-service's share is 0% (or blank) for the entire
    2000–2100 series are dropped (drop_zero_activity_regions) — e.g. a
    region with no wood products manufacturing gets no service_request for
    that sub-service. The sector-level 'Light Industrial' total is not
    filtered this way.

Energy price multipliers  (multiplier_price rows)
    source/energy_prices/price_projection.py output (read via energy_prices.load)
    Light Industrial is classified as Industrial in config/mapping/sector.csv.

Output columns
--------------
Branch, Type, Region, Sector, Service, Technology, Parameter,
Context, Sub_Context, Target, Source, Unit, Year, Value

Output order per region
-----------------------
1. service_request  — total activity (from light_industrial)
2. competition      — from fixed data (Sector level)
3. multiplier_price — from energy-price-multipliers.csv
4. fixed_mfg_header — Manufacturing branch competition + service_provide
5. service_request  — Manufacturing → each sub-service (from light_industrial)
6. rest of fixed data

Hierarchy build (Phase 3a)
--------------------------
When config/mapping/sector.csv sets Light Industrial to ``structure-source =
hierarchy``, main() writes the sector from the hierarchy records and the technology
database instead (sector/light_industrial_hierarchy.py; branches in the IA9 names,
``CIMS.CAN.<R>.light-industrial....``). The activity, price-multiplier, product-mix,
and feedstock rows are the same as above, renamed through
config/activity-share/node-crosswalk.csv. ``fixed-data`` keeps the build above.
"""


import pandas as pd
import polars as pl

# ── path setup ─────────────────────────────────────────────────────────────────
from CIMS.data_processing.utils.flatten_fixed_data import read_fixed_data_folder
from CIMS.data_processing.utils.techdb_steam import replace_steam_techs

import CIMS.data_processing.source.activity.light_industrial as _light_industrial_mod

import CIMS.data_processing.source.energy_prices.load as _energy_price_mod

import CIMS.data_processing.source.cer.cer_resd_demand as _cer_resd_mod

from CIMS.data_processing.common import paths
from CIMS.data_processing.utils.currency import write_model_csv, GDP_ACTIVITY_UNIT
from CIMS.data_processing.utils.collapse_constant_years import collapse_constant_years
from CIMS.data_processing.utils.drop_zero_activity import drop_zero_activity_regions
from CIMS.data_processing.utils.feedstock_demand import build_feedstock_rows_all_regions
from CIMS.data_processing.model import structure as _structure

# ── configuration ──────────────────────────────────────────────────────────────
FIXED_INPUT_DIR = paths.FIXED_DATA / 'light_industrial'
OUTPUT_DIR      = paths.MODEL_SECTOR / 'light-industrial'

OUTPUT_COLS = [
    'Branch', 'Type', 'Region', 'Sector', 'Service', 'Technology',
    'Parameter', 'Context', 'Sub_Context', 'Target', 'Source', 'Unit',
    'Year', 'Value',
]

# Manufacturing sub-service names — must match both the light_industrial.py
# variable suffixes and the CIMS sub-service names in the fixed data.
MANUFACTURING_NODES = [
    'Food Tobacco and Beverage',
    'Rubber and Plastics',
    'Leather and Textiles',
    'Wood Products',
    'Furniture Printing and Machinery',
    'Transportation Equipment',
    'Electronics and Other',
]

REGION_SPECIFIC_ENERGIES = {
    'Electricity', 'Biodiesel',
    'Ethanol', 'Hydrogen',
}


# ── helpers ────────────────────────────────────────────────────────────────────

def _build_total_rows(light_ind: pl.DataFrame) -> pl.DataFrame:
    """
    service_request row for the Light Industrial sector.
    Value = total Light Industrial $M 2017 GDP from light_industrial.
    """
    df = light_ind.filter(pl.col('Variable') == 'Light Industrial')
    return df.select([
        (pl.lit('CIMS.CAN.') + pl.col('Region')).alias('Branch'),
        pl.lit('Region').alias('Type'),
        pl.col('Region'),
        pl.lit('Light Industrial').alias('Sector'),
        pl.lit('').alias('Service'),
        pl.lit('').alias('Technology'),
        pl.lit('service_request').alias('Parameter'),
        pl.lit('').alias('Context'),
        pl.lit('').alias('Sub_Context'),
        (pl.lit('CIMS.CAN.') + pl.col('Region') + pl.lit('.Light Industrial')).alias('Target'),
        pl.col('Source'),
        pl.lit(GDP_ACTIVITY_UNIT).alias('Unit'),
        pl.col('Year').cast(pl.String).alias('Year'),
        pl.col('Value').cast(pl.String).alias('Value'),
    ])


def _build_price_rows(multipliers: pl.DataFrame) -> pl.DataFrame:
    """multiplier_price rows for the Light Industrial sector."""
    return (
        multipliers
        .filter(pl.col('Sector') == 'Light Industrial')
        .select([
            (pl.lit('CIMS.CAN.') + pl.col('Region') + pl.lit('.Light Industrial')).alias('Branch'),
            pl.lit('Sector').alias('Type'),
            pl.col('Region').alias('Region'),
            pl.lit('Light Industrial').alias('Sector'),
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


def _build_mfg_split_rows(light_ind: pl.DataFrame) -> pl.DataFrame:
    """
    service_request rows at the Manufacturing service level.
    One block per sub-service; value = share (%) from light_industrial.
    Branch: CIMS.CAN.{region}.Light Industrial.Manufacturing
    Target: CIMS.CAN.{region}.Light Industrial.Manufacturing.{sub-service}
    """
    parts = []
    for node in MANUFACTURING_NODES:
        df = light_ind.filter(
            pl.col('Variable') == f'Light Industrial.Manufacturing.{node}'
        )
        df = drop_zero_activity_regions(df)
        if df.is_empty():
            continue
        parts.append(df.select([
            (pl.lit('CIMS.CAN.') + pl.col('Region')
             + pl.lit('.Light Industrial.Manufacturing')).alias('Branch'),
            pl.lit('Service').alias('Type'),
            pl.col('Region'),
            pl.lit('Light Industrial').alias('Sector'),
            pl.lit('Manufacturing').alias('Service'),
            pl.lit('').alias('Technology'),
            pl.lit('service_request').alias('Parameter'),
            pl.lit('').alias('Context'),
            pl.lit('').alias('Sub_Context'),
            (pl.lit('CIMS.CAN.') + pl.col('Region')
             + pl.lit(f'.Light Industrial.Manufacturing.{node}')).alias('Target'),
            pl.col('Source'),
            pl.lit('%').alias('Unit'),
            pl.col('Year').cast(pl.String).alias('Year'),
            pl.col('Value').cast(pl.String).alias('Value'),
        ]))
    if not parts:
        return pl.DataFrame({c: pl.Series([], dtype=pl.Utf8) for c in OUTPUT_COLS})
    return pl.concat(parts)


def _build_feedstock_rows(light_ind: pl.DataFrame) -> pl.DataFrame:
    """
    Feedstock service rows for the Light Industrial sector (CER
    vFsDmd-CIMS.csv, via cer_resd_demand.load_feedstock_demand()), tied to
    the same 'Light Industrial' $M GDP driver _build_total_rows() already uses.
    """
    feedstock_demand = _cer_resd_mod.load_feedstock_demand()
    feedstock_demand = feedstock_demand[feedstock_demand['Node'] == '.Light Industrial']
    if feedstock_demand.empty:
        return pl.DataFrame()

    driver = light_ind.filter(pl.col('Variable') == 'Light Industrial').with_columns(
        pl.col('Year').cast(pl.Int64), pl.col('Value').cast(pl.Float64)
    )
    scale_by_region = {
        region: pd.Series(sub['Value'].to_list(), index=sub['Year'].to_list())
        for region, sub in driver.to_pandas().groupby('Region')
    }

    return build_feedstock_rows_all_regions(
        sector_name='Light Industrial',
        feedstock_demand=feedstock_demand,
        scale_by_region=scale_by_region,
        scale_unit=GDP_ACTIVITY_UNIT,
    )


# ── main ───────────────────────────────────────────────────────────────────────

def _write(output: pl.DataFrame, regions: list[str]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for region in regions:
        region_df = output.filter(pl.col('Region') == region)
        out_path = OUTPUT_DIR / f'light-industrial_{paths.region_file_code(region)}.csv'
        region_df = collapse_constant_years(region_df)
        write_model_csv(region_df, out_path)
        print(f'  Wrote {len(region_df):,} rows → {out_path.name}')


def _main_hierarchy() -> pl.DataFrame:
    """Light Industrial from the hierarchy records (structure-source = hierarchy)."""
    import csv as _csv
    from CIMS.data_processing.sector import light_industrial_hierarchy as h

    light_ind = _light_industrial_mod.main()
    multipliers = pl.from_pandas(_energy_price_mod.load_multipliers())
    total_rows = _build_total_rows(light_ind)
    regions = total_rows['Region'].unique().sort().to_list()

    # feedstock: requested by the products (IA27), not by a feedstock node
    old_rows = pl.concat([
        total_rows,
        _build_price_rows(multipliers),
        _build_mfg_split_rows(light_ind),
    ], how='diagonal_relaxed').select(OUTPUT_COLS)

    parts, log = [], []
    schema = {c: pl.Utf8 for c in OUTPUT_COLS}
    for region in regions:
        rename = _structure.rename_map(region)
        renamed = h._rename(old_rows.filter(pl.col('Region') == region), rename)
        # keep only the request and price rows from the old builders; the node rows come from the records
        renamed = renamed.filter(~pl.col('Parameter').is_in(['competition', 'service_provide']))
        renamed = renamed.with_columns(pl.lit(h.SECTOR).alias('Sector'))
        rows = _structure.node_rows(h.NAME, h.SECTOR, region)
        rows.append(_structure.row(h.head(region), region, h.SECTOR, 'service_request', 1.0,
                                   type_='Sector', target=f'{h.head(region)}.product',
                                   unit=GDP_ACTIVITY_UNIT, source='the product mix carries all activity'))
        req = h.product_request_rows(region, log)
        rows += req
        rows += _structure.residual_combustion_rows(req, h.head(region), region, h.SECTOR)   # IA55
        rows += h.feedstock_rows(region, log)
        rows += h.steam_rows(region)
        rows += h.tech_rows(region, log)
        # the old Methane Blend's technologies are on the regional fuel-blend node (IA26, model/fuel_blend.py)
        parts += [pl.DataFrame(rows, schema=schema), renamed.cast(pl.Utf8)]
        print(f'  {region}: {sum(len(p) for p in parts[-2:]):,} rows')
    output = pl.concat(parts, how='vertical_relaxed').select(OUTPUT_COLS)

    paths.LOGS.mkdir(parents=True, exist_ok=True)
    log_path = paths.LOGS / 'light-industrial_hierarchy-build.csv'
    with open(log_path, 'w', encoding='utf-8-sig', newline='') as fh:
        w = _csv.writer(fh, lineterminator='\n')
        w.writerow(['archetype', 'issue'])
        w.writerows(sorted(set(log)))
    print(f'  Exporter notes: {len(set(log))} (→ {log_path})')

    _write(output, regions)
    print(f'\n✅ Light Industrial model inputs complete (hierarchy)')
    print(f'   Total rows:  {len(output):,}')
    return output


SECTOR_NAME = 'Light Industrial'


def main() -> pl.DataFrame:
    """Assemble Light Industrial model inputs and write one CSV per region."""
    print('=' * 60)
    print('LIGHT INDUSTRIAL MODEL INPUTS')
    print('=' * 60)

    if _structure.on_hierarchy(SECTOR_NAME):
        print('structure-source = hierarchy (config/mapping/sector.csv)')
        return _main_hierarchy()

    print('\nFlattening fixed structural data...')
    fixed = read_fixed_data_folder(FIXED_INPUT_DIR)
    fixed = replace_steam_techs(fixed, 'Light Industrial')
    print(f'  Rows: {len(fixed):,}')

    print('Loading light industrial activity data...')
    light_ind = _light_industrial_mod.main()

    print('Building total activity rows...')
    total_rows = _build_total_rows(light_ind)
    print(f'  Rows: {len(total_rows):,}')

    print('Building energy price multiplier rows...')
    multipliers = pl.from_pandas(_energy_price_mod.load_multipliers())
    price_rows = _build_price_rows(multipliers)
    print(f'  Rows: {len(price_rows):,}')

    print('Building manufacturing split rows...')
    mfg_split_rows = _build_mfg_split_rows(light_ind)
    print(f'  Rows: {len(mfg_split_rows):,}')

    print('Building feedstock rows...')
    feedstock_rows = _build_feedstock_rows(light_ind)
    print(f'  Rows: {len(feedstock_rows):,}')

    print('Combining...')

    # Sector-level branch: ends with '.Light Industrial' (no further sub-path)
    _sector_branch = pl.col('Branch').str.ends_with('.Light Industrial')

    # Manufacturing service branch: ends with '.Light Industrial.Manufacturing' exactly
    _mfg_branch = pl.col('Branch').str.ends_with('.Light Industrial.Manufacturing')

    # Keep only competition from fixed data at sector level;
    # activity data inserted as service_request.
    fixed_sector_competition = fixed.filter(
        _sector_branch & (pl.col('Parameter').fill_null('') == 'competition')
    )

    # Keep competition and service_provide from fixed at Manufacturing level;
    # service_request splits come from the pipeline as mfg_split_rows.
    # This preserves rows like:
    # CIMS.CAN.AB.Light Industrial.Manufacturing / service_provide
    fixed_mfg_header = fixed.filter(
        _mfg_branch
        & pl.col('Parameter').fill_null('').is_in(['competition', 'service_provide'])
    )

    # Everything else: all Manufacturing sub-services, Water Heating,
    # Space Heating, Lighting, Ventilation AC, etc.
    fixed_rest = fixed.filter(
        ~(_sector_branch & pl.col('Parameter').fill_null('').is_in(['competition']))
        & ~_mfg_branch
    )

    regions = total_rows['Region'].unique().sort().to_list()

    output = (
        pl.concat(
            [total_rows, fixed_sector_competition,
             price_rows, fixed_mfg_header, mfg_split_rows, feedstock_rows, fixed_rest],
            how='diagonal_relaxed',
        )
        .select(OUTPUT_COLS)
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for region in regions:
        region_df = output.filter(pl.col('Region') == region)
        out_path = OUTPUT_DIR / f'light-industrial_{paths.region_file_code(region)}.csv'
        region_df = collapse_constant_years(region_df)
        write_model_csv(region_df, out_path)
        print(f'  Wrote {len(region_df):,} rows → {out_path.name}')

    print(f'\n✅ Light Industrial model inputs complete')
    print(f'   Total rows:  {len(output):,}')
    print(f'   Files:       {len(regions)} (one per region)')

    return output


if __name__ == '__main__':
    main()
