"""
Mining Pipeline — Model Inputs

Combines fixed structural parameters with pipeline data into
CIMS-formatted CSVs (one per region).

Sources
-------
Fixed structural parameters
    extracted/legacy/fixed-data/mining/mining_{region}.csv
    Flattened from wide (2000–2050 year columns) to long format.
    Contains the full Mining hierarchy including the structural 1.0
    service_request at the sector level. The iron/non-iron product
    splits and potash split are NOT in the fixed data; they are built
    here from the activity pipeline and injected as service_request rows.

    Decisions/notes:
    1. Changed "sized reduced iron/non-iron product" to "iron/non-iron product"
    2. Missing underground in our activity data - keeping JCIMS data. Consider adding to activity script?
    3. Assuming coke for sintering processes
    4. MB missing iron product - pulled from BC (better proxy than detailed QC)
    5. SK missing open pit mining - pulled from BC
    6. NB - using SK as a proxy because only other region with potash
    7. NL - using QC as proxy because detailed mining sector like QC
    8. NS - using BC as a proxy because smaller mining sector
    9. NT/YT - using BC as proxy
    10. NU - using BC as proxy but pulling in more detailed QC iron product nodes that are missing from BC file
    11. AB - using BC as proxy

Total mining production  (service_request at sector level)
    pipeline/source/activity/heavy_industry.py  (called directly via main())
    Variable: 'Mining'  (tonnes, per province, 2000–2100)
    Inserted above the fixed data; the fixed data retains its own
    structural 1.0 service_request at the sector level.

Sub-product splits at Metal Open Pit level
    pipeline/source/activity/heavy_industry.py  (called directly via main())
    Variable: 'Mining.Size Reduced Iron Product'     (%)
    Variable: 'Mining.Size Reduced Non Iron Product' (%)
    Target format:
        CIMS.CAN.{region}.Mining.Final Product.Metal Open Pit.Size Reduced Iron Product
        CIMS.CAN.{region}.Mining.Final Product.Metal Open Pit.Size Reduced Non Iron Product
    Regions where a sub-product's share is 0% (or blank) for the entire
    2000–2100 series are dropped (drop_zero_activity_regions) — no orphan
    service_request is written for those branches.

Potash split at Final Product level  (SK and NB only)
    pipeline/source/activity/heavy_industry.py  (called directly via main())
    Variable: 'Mining.Potash'  (%)
    Target format: CIMS.CAN.{region}.Mining.Final Product.Potash
    Same zero-region drop as above — regions with a 0%/blank Potash share
    across the whole series get no Potash service_request.

Energy price multipliers  (multiplier_price rows)
    source/energy_prices/price_projection.py output (read via energy_prices.load)

Output columns
--------------
Branch, Type, Region, Sector, Service, Technology, Parameter,
Context, Sub_Context, Target, Source, Unit, Year, Value

Output order per region
-----------------------
1. service_request  — sector-level total tonnes (from heavy_industry)
2. multiplier_price — from energy-price-multipliers.csv
3. service_request  — Metal Open Pit → Size Reduced Iron Product (from heavy_industry)
4. service_request  — Metal Open Pit → Size Reduced Non Iron Product (from heavy_industry)
5. service_request  — Final Product → Potash (from heavy_industry, SK and NB only)
6. fixed data       — full fixed hierarchy unchanged (service_provide, competition,
                      structural 1.0 service_request, and all sub-service parameters)
"""


import pandas as pd
import polars as pl

# ── path setup ─────────────────────────────────────────────────────────────────
from CIMS.data_processing.utils.flatten_fixed_data import read_fixed_data_folder

import CIMS.data_processing.source.activity.heavy_industry as _heavy_industry_mod

import CIMS.data_processing.source.energy_prices.load as _energy_price_mod

import CIMS.data_processing.source.cer.cer_resd_demand as _cer_resd_mod

from CIMS.data_processing.common import paths
from CIMS.data_processing.utils.currency import write_model_csv
from CIMS.data_processing.utils.collapse_constant_years import collapse_constant_years
from CIMS.data_processing.utils.drop_zero_activity import drop_zero_activity_regions
from CIMS.data_processing.utils.feedstock_demand import build_feedstock_rows_all_regions

# ── configuration ──────────────────────────────────────────────────────────────
FIXED_INPUT_DIR = paths.FIXED_DATA / 'mining'
OUTPUT_DIR      = paths.MODEL_SECTOR / 'mining'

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

def _build_total_rows(heavy_ind: pl.DataFrame) -> pl.DataFrame:
    """
    service_request rows at the region level for Mining.
    Value = total Mining tonnes from heavy_industry.
    Inserted above the fixed data; the fixed data retains its own
    structural 1.0 service_request at the sector level.
    """
    df = heavy_ind.filter(pl.col('Variable') == 'Mining')
    return df.select([
        (pl.lit('CIMS.CAN.') + pl.col('Region')).alias('Branch'),
        pl.lit('Region').alias('Type'),
        pl.col('Region'),
        pl.lit('Mining').alias('Sector'),
        pl.lit('').alias('Service'),
        pl.lit('').alias('Technology'),
        pl.lit('service_request').alias('Parameter'),
        pl.lit('').alias('Context'),
        pl.lit('').alias('Sub_Context'),
        (pl.lit('CIMS.CAN.') + pl.col('Region') + pl.lit('.Mining')).alias('Target'),
        pl.col('Source'),
        pl.lit('tonne').alias('Unit'),
        pl.col('Year').cast(pl.String).alias('Year'),
        pl.col('Value').cast(pl.String).alias('Value'),
    ])


def _build_price_rows(multipliers: pl.DataFrame) -> pl.DataFrame:
    """multiplier_price rows for the Mining sector."""
    return (
        multipliers
        .filter(pl.col('Sector') == 'Mining')
        .select([
            (pl.lit('CIMS.CAN.') + pl.col('Region') + pl.lit('.Mining')).alias('Branch'),
            pl.lit('Sector').alias('Type'),
            pl.col('Region').alias('Region'),
            pl.lit('Mining').alias('Sector'),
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


def _build_iron_product_rows(heavy_ind: pl.DataFrame) -> pl.DataFrame:
    """
    service_request rows at the Metal Open Pit service level.
    One row per year per region for each of:
      - Size Reduced Iron Product
      - Size Reduced Non Iron Product
    Branch: CIMS.CAN.{region}.Mining.Final Product.Metal Open Pit
    Target: CIMS.CAN.{region}.Mining.Final Product.Metal Open Pit.{sub-service}
    Value:  %
    """
    parts = []
    for var_suffix, sub_service in [
        ('Size Reduced Iron Product',     'Size Reduced Iron Product'),
        ('Size Reduced Non Iron Product', 'Size Reduced Non Iron Product'),
    ]:
        df = heavy_ind.filter(pl.col('Variable') == f'Mining.{var_suffix}')
        df = drop_zero_activity_regions(df)
        if df.is_empty():
            continue
        parts.append(df.select([
            (pl.lit('CIMS.CAN.') + pl.col('Region')
             + pl.lit('.Mining.Final Product.Metal Open Pit')).alias('Branch'),
            pl.lit('Service').alias('Type'),
            pl.col('Region'),
            pl.lit('Mining').alias('Sector'),
            pl.lit('Metal Open Pit').alias('Service'),
            pl.lit('').alias('Technology'),
            pl.lit('service_request').alias('Parameter'),
            pl.lit('').alias('Context'),
            pl.lit('').alias('Sub_Context'),
            (pl.lit('CIMS.CAN.') + pl.col('Region')
             + pl.lit(f'.Mining.Final Product.Metal Open Pit.{sub_service}')).alias('Target'),
            pl.col('Source'),
            pl.lit('%').alias('Unit'),
            pl.col('Year').cast(pl.String).alias('Year'),
            pl.col('Value').cast(pl.String).alias('Value'),
        ]))

    if not parts:
        return pl.DataFrame({c: pl.Series([], dtype=pl.Utf8) for c in OUTPUT_COLS})
    return pl.concat(parts)


def _build_potash_rows(heavy_ind: pl.DataFrame) -> pl.DataFrame:
    """
    service_request rows at the Final Product service level for Potash.
    Only generated for regions present in the activity data with a Potash variable
    (currently SK and NB).
    Branch: CIMS.CAN.{region}.Mining.Final Product
    Target: CIMS.CAN.{region}.Mining.Final Product.Potash
    Value:  %
    """
    df = heavy_ind.filter(pl.col('Variable') == 'Mining.Potash')
    df = drop_zero_activity_regions(df)
    if df.is_empty():
        return pl.DataFrame({c: pl.Series([], dtype=pl.Utf8) for c in OUTPUT_COLS})

    return df.select([
        (pl.lit('CIMS.CAN.') + pl.col('Region')
         + pl.lit('.Mining.Final Product')).alias('Branch'),
        pl.lit('Service').alias('Type'),
        pl.col('Region'),
        pl.lit('Mining').alias('Sector'),
        pl.lit('Final Product').alias('Service'),
        pl.lit('').alias('Technology'),
        pl.lit('service_request').alias('Parameter'),
        pl.lit('').alias('Context'),
        pl.lit('').alias('Sub_Context'),
        (pl.lit('CIMS.CAN.') + pl.col('Region')
         + pl.lit('.Mining.Final Product.Potash')).alias('Target'),
        pl.col('Source'),
        pl.lit('%').alias('Unit'),
        pl.col('Year').cast(pl.String).alias('Year'),
        pl.col('Value').cast(pl.String).alias('Value'),
    ])


def _build_feedstock_rows(heavy_ind: pl.DataFrame) -> pl.DataFrame:
    """
    Feedstock service rows for the Mining sector (CER vFsDmd-CIMS.csv, via
    cer_resd_demand.load_feedstock_demand()), tied to the same 'Mining'
    tonnes driver _build_total_rows() already uses.
    """
    feedstock_demand = _cer_resd_mod.load_feedstock_demand()
    feedstock_demand = feedstock_demand[feedstock_demand['Node'] == '.Mining']
    if feedstock_demand.empty:
        return pl.DataFrame()

    driver = heavy_ind.filter(pl.col('Variable') == 'Mining').with_columns(
        pl.col('Year').cast(pl.Int64), pl.col('Value').cast(pl.Float64)
    )
    scale_by_region = {
        region: pd.Series(sub['Value'].to_list(), index=sub['Year'].to_list())
        for region, sub in driver.to_pandas().groupby('Region')
    }

    return build_feedstock_rows_all_regions(
        sector_name='Mining',
        feedstock_demand=feedstock_demand,
        scale_by_region=scale_by_region,
        scale_unit='tonne',
    )



# ── hierarchy build (Phase 3a mining plan, 2026-12-09) ─────────────────────────

SECTOR_NAME = 'Mining'


def _main_hierarchy() -> pl.DataFrame:
    """Mining from the hierarchy records (structure-source = hierarchy)."""
    import csv as _csv
    from CIMS.data_processing.model import structure as _structure
    from CIMS.data_processing.sector import mining_hierarchy as h

    regions = h.regions()
    multipliers = pl.from_pandas(_energy_price_mod.load_multipliers())
    price_rows = _build_price_rows(multipliers).filter(pl.col('Region').is_in(regions))
    schema = {c: pl.Utf8 for c in OUTPUT_COLS}
    parts, log = [], []
    for region in regions:
        rename = _structure.rename_map(region)
        renamed = price_rows.filter(pl.col('Region') == region).with_columns(
            pl.col('Branch').replace(rename), pl.lit(h.SECTOR).alias('Sector'))
        rows = [_structure.row(f'CIMS.CAN.{region}', region, h.SECTOR, 'service_request', 1.0, type_='Region',
                               target=h.head(region), unit='sector',
                               source='M13: the region requests the mining head at 1; the products carry their own units')]
        rows += h.node_rows(region)
        rows.append(_structure.row(h.head(region), region, h.SECTOR, 'service_request', 1.0, type_='Sector',
                                   target=f'{h.head(region)}.product', unit='sector', source='M13'))
        rows += h.product_request_rows(region, log)
        rows += h.feedstock_rows(region, log)
        rows += h.tech_rows(region, log)
        rows = h.prune(rows, region, log)
        parts += [pl.DataFrame(rows, schema=schema), renamed.cast(pl.Utf8)]
        print(f'  {region}: {sum(len(p) for p in parts[-2:]):,} rows')
    output = pl.concat(parts, how='vertical_relaxed').select(OUTPUT_COLS)

    paths.LOGS.mkdir(parents=True, exist_ok=True)
    log_path = paths.LOGS / 'mining_hierarchy-build.csv'
    with open(log_path, 'w', encoding='utf-8-sig', newline='') as fh:
        w = _csv.writer(fh, lineterminator='\n')
        w.writerow(['item', 'issue'])
        w.writerows(sorted(set(log)))
    print(f'  Build notes: {len(set(log))} (→ {log_path})')

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for region in regions:
        region_df = collapse_constant_years(output.filter(pl.col('Region') == region))
        out_path = OUTPUT_DIR / f'mining_{paths.region_file_code(region)}.csv'
        write_model_csv(region_df, out_path)
        print(f'  Wrote {len(region_df):,} rows → {out_path.name}')
    print(f'\n✅ Mining model inputs complete (hierarchy)')
    print(f'   Total rows:  {len(output):,}')
    return output

# ── main ───────────────────────────────────────────────────────────────────────

def main() -> pl.DataFrame:
    """Assemble Mining model inputs and write one CSV per region."""
    print('=' * 60)
    print('MINING MODEL INPUTS')
    print('=' * 60)

    from CIMS.data_processing.model import structure as _structure
    if _structure.on_hierarchy(SECTOR_NAME):
        print('structure-source = hierarchy (config/mapping/sector.csv)')
        return _main_hierarchy()

    print('\nFlattening fixed structural data...')
    fixed = read_fixed_data_folder(FIXED_INPUT_DIR)
    print(f'  Rows: {len(fixed):,}')

    print('Loading heavy industry activity data...')
    heavy_ind = _heavy_industry_mod.main()

    print('Building service request rows (sector total)...')
    total_rows = _build_total_rows(heavy_ind)
    print(f'  Rows: {len(total_rows):,}')

    print('Building energy price multiplier rows...')
    multipliers = pl.from_pandas(_energy_price_mod.load_multipliers())
    price_rows = _build_price_rows(multipliers)
    print(f'  Rows: {len(price_rows):,}')

    print('Building iron/non-iron product split rows...')
    iron_rows = _build_iron_product_rows(heavy_ind)
    print(f'  Rows: {len(iron_rows):,}')

    print('Building potash split rows...')
    potash_rows = _build_potash_rows(heavy_ind)
    print(f'  Rows: {len(potash_rows):,}')

    print('Building feedstock rows...')
    feedstock_rows = _build_feedstock_rows(heavy_ind)
    print(f'  Rows: {len(feedstock_rows):,}')

    print('Combining...')

    regions = total_rows['Region'].unique().sort().to_list()

    output = (
        pl.concat(
            [
                total_rows,
                price_rows,
                iron_rows,
                potash_rows,
                feedstock_rows,
                fixed,
            ],
            how='diagonal_relaxed',
        )
        .select(OUTPUT_COLS)
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for region in regions:
        region_df = output.filter(pl.col('Region') == region)
        out_path = OUTPUT_DIR / f'mining_{paths.region_file_code(region)}.csv'
        region_df = collapse_constant_years(region_df)
        write_model_csv(region_df, out_path)
        print(f'  Wrote {len(region_df):,} rows → {out_path.name}')

    print(f'\n✅ Mining model inputs complete')
    print(f'   Total rows:  {len(output):,}')
    print(f'   Files:       {len(regions)} (one per region)')

    return output


if __name__ == '__main__':
    main()
