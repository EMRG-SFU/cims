"""
Extract light industrial calibration data and save to CIMS-formatted CSV files.

Sources
-------
Emissions  (calibration_emissions_total from crosswalk; calibration_emissions_by_type from nir_to_cims)
    nir_crosswalk_tables_cims.py  → total tCO2e per light industrial CIMS branch
                                    5-year intervals (2000–2020);
                                    abbreviation regions (AB, BC, …)
    nir_to_cims.py                → per-gas kt per light industrial CIMS branch,
                                    annual resolution (2000–latest NIR year);
                                    summed to tCO2e using AR5 GWP100 factors;
                                    full province names mapped to abbreviations

Energy demand  (calibration_quantity_requested)
    cer_resd_demand.py            → energy demand in PJ by fuel and CIMS node;
                                    abbreviation regions
    mecs_steam_calibration.py     → replaces the .Steam node rows with
                                    EIA MECS steam share × CER sector demand

Output columns
--------------
Branch, Type, Region, Sector, Service, Technology, Parameter,
Context, Sub_Context, Target, Source, Unit, Year, Value

Hierarchy build (Phase 3a)
--------------------------
When config/mapping/sector.csv sets Light Industrial to ``structure-source =
hierarchy``, the same targets are renamed onto the new nodes through
config/activity-share/node-crosswalk.csv (the sector node to ``light-industrial``,
Steam to ``service.steam``), and these are added (light_industrial_hierarchy.py):
    calibration_quantity_requested (electricity) on service.machine-drive: the
        sector's electricity x each product's MECS 2018 machine-drive share of
        electricity, weighted by the products' electricity targets (US proxy; with
        energy-source = resd there are no CER Motors rows)
    calibration_quantity_requested on each product node: the sector-head target by
        fuel and year (StatCan RESD) split among the products by each product's share
        of that fuel: its CEUD energy intensity by region (2018-22) x its GDP that year
        x its national CEUD fuel shares (config/activity-share/
        light-industrial-product-energy.csv); feedstock by the products' feedstock
        requests. The products add up to the head target.
    estimated_market_share_total (IA44; calibration_market_share_total before) at the heat sub-nodes, HVAC heating, and
        off-road transport (US proxy; D8 in the Phase 3a decision log)
"""

from pathlib import Path

import polars as pl

# ── path setup ────────────────────────────────────────────────────────────────


import CIMS.data_processing.source.eccc.nir.nir_crosswalk_tables_cims as _crosswalk_mod
import CIMS.data_processing.source.eccc.nir.nir_to_cims as _nir_mod
import CIMS.data_processing.source.cer.cer_resd_demand as _cer_mod
from CIMS.data_processing.common import paths
from CIMS.data_processing.utils.controls_conversions import load_sector_regions, filter_excluded_branches
from CIMS.data_processing.utils.calibration_helpers import (
    OUTPUT_COLS,
    build_cer_energy,
    build_crosswalk_emissions,
    build_nir_emissions,
)
from CIMS.data_processing.utils.output_builder import write_per_region_csvs
from CIMS.data_processing.utils.mecs_steam_calibration import apply_mecs_steam
from CIMS.data_processing.utils.techdb_steam import add_steam_market_share_targets
from CIMS.data_processing.model import structure as _structure

# ── configuration ─────────────────────────────────────────────────────────────
OUTPUT_DIR = paths.CALIBRATION_TARGETS / 'light-industrial'
ESTIMATED_DIR = paths.CALIBRATION_ESTIMATED / 'light-industrial'

SECTOR_NAME = 'Light Industrial'


# ── hierarchy ─────────────────────────────────────────────────────────────────

def _to_hierarchy(output: pl.DataFrame) -> pl.DataFrame:
    """Rename the targets onto the hierarchy nodes and add the product and share targets."""
    import pandas as pd
    from CIMS.data_processing.sector import light_industrial_hierarchy as h
    from CIMS.data_processing.utils.calibration_helpers import fuel_target

    parts = []
    regions = output['Region'].unique().sort().to_list()
    for region in regions:
        part = h._rename(output.filter(pl.col('Region') == region), _structure.rename_map(region),
                         cols=('Branch',))
        # the steam technologies keep their names; the steam node moves
        part = part.with_columns(
            pl.when(pl.col('Branch') == f'{h.head(region)}.service.steam').then(pl.lit('steam'))
            .otherwise(pl.col('Service')).alias('Service'))
        parts.append(part)
    renamed = pl.concat(parts, how='vertical_relaxed').with_columns(pl.lit(h.SECTOR).alias('Sector'))
    left = renamed.filter(_structure.retired_row_mask(renamed))
    if left.height:
        print(f'  Warning: {left.height:,} target rows still name old nodes: '
              f'{sorted(set(left["Branch"]))[:5]}')

    # product energy targets: each product's share of the sector's energy by fuel (CEUD
    # intensity x GDP, national CEUD fuel shares), times the sector target by fuel and year,
    # so the products add up to the sector-head target
    energy = pd.read_csv(paths.CONFIG / 'activity-share' / 'light-industrial-product-energy.csv',
                         encoding='utf-8-sig')
    act = h.activity()
    raw = []
    for region in regions:
        tot = act[(act['Variable'] == 'Light Industrial') & (act['Region'] == region)].set_index('Year')['Value']
        for prod in h.MECS_SECTOR:
            old = [c['old-branch'] for c in _structure.crosswalk()
                   if c['new-branch'] == f'{h.NAME}.product.{prod}'][0]
            share = act[(act['Variable'] == old) & (act['Region'] == region)].set_index('Year')['Value']
            e = energy[(energy['region'] == region) & (energy['product'] == prod)]
            feed = {f: q for p_, f, q, _ in h.feedstock_ratios(region) if p_ == prod}
            for year in range(2000, 2025):
                if year not in tot.index or year not in share.index or pd.isna(share[year]):
                    continue
                gdp = float(tot[year]) * float(share[year])
                for fuel, v in zip(e['fuel'], e['value']):
                    raw.append((region, year, prod, fuel_target(region, fuel), v * gdp, 'energy'))
                for fuel, q in feed.items():
                    raw.append((region, year, prod, fuel_target(region, fuel), q * gdp, 'feedstock'))
    raw = pd.DataFrame(raw, columns=['Region', 'Year', 'prod', 'Target', 'raw', 'kind'])
    head_t = renamed.filter((pl.col('Parameter') == 'calibration_quantity_requested')
                            & (pl.col('Branch').str.count_matches(r'\.') == 3)).to_pandas()
    head_t['Year'] = head_t['Year'].astype(int)
    head_t['Value'] = pd.to_numeric(head_t['Value'], errors='coerce').fillna(0.0)
    by_fuel = raw.groupby(['Region', 'Year', 'Target', 'prod'])['raw'].sum()
    by_fuel = by_fuel[by_fuel > 0]
    fuel_tot = by_fuel.groupby(level=[0, 1, 2]).transform('sum')
    fuel_share = (by_fuel / fuel_tot).rename('share').reset_index()
    prod_e = raw[raw['kind'] == 'energy'].groupby(['Region', 'Year', 'prod'])['raw'].sum()
    prod_share = (prod_e / prod_e.groupby(level=[0, 1]).transform('sum')).rename('share').reset_index()
    ht = head_t[head_t['Value'] > 0][['Region', 'Year', 'Target', 'Value']]
    m1 = ht.merge(fuel_share, on=['Region', 'Year', 'Target'], how='inner')
    m1['how'] = 'product share of this fuel (CEUD intensity x GDP; national CEUD fuel shares)'
    rest = ht.merge(fuel_share[['Region', 'Year', 'Target']].drop_duplicates(),
                    on=['Region', 'Year', 'Target'], how='left', indicator=True)
    rest = rest[rest['_merge'] == 'left_only'].drop(columns='_merge')
    m2 = rest.merge(prod_share, on=['Region', 'Year'], how='inner')
    m2['how'] = "product share of the sector's energy (no product uses this fuel in CEUD)"
    m = pd.concat([m1, m2], ignore_index=True)
    rows = [_structure.row(f'{h.head(r.Region)}.product.{r.prod}', r.Region, h.SECTOR,
                           'calibration_quantity_requested', r.Value * r.share, service=r.prod,
                           target=r.Target, unit='GJ', year=r.Year,
                           source=f'sector target (StatCan RESD) x {r.how}')
            for r in m.itertuples() if r.share > 0]
    products = pl.DataFrame(rows, schema={c: pl.Utf8 for c in OUTPUT_COLS})

    # machine drive: sector electricity x product-weighted MECS motor share
    ms = h.mecs_motor_share()
    pe = products.filter(pl.col('Target').str.ends_with('.Electricity')).with_columns(
        pl.col('Value').cast(pl.Float64), pl.col('Branch').str.split('.').list.last().alias('prod'))
    pe = pe.with_columns(pl.col('prod').replace_strict(
        {p: ms.get(m, 0.0) for p, m in h.MECS_SECTOR.items()}, return_dtype=pl.Float64).alias('ms'))
    w = pe.group_by('Region', 'Year').agg(((pl.col('Value') * pl.col('ms')).sum() / pl.col('Value').sum()).alias('share'))
    head_e = renamed.filter((pl.col('Parameter') == 'calibration_quantity_requested')
                            & (pl.col('Branch').str.count_matches(r'\.') == 3)
                            & pl.col('Target').str.ends_with('.Electricity'))
    md = head_e.join(w, on=['Region', 'Year'], how='inner').with_columns(
        (pl.col('Value').cast(pl.Float64) * pl.col('share')).cast(pl.Utf8).alias('Value'),
        (pl.col('Branch') + '.service.machine-drive').alias('Branch'),
        pl.lit('machine-drive').alias('Service'), pl.lit('Service').alias('Type'),
        pl.lit('StatCan RESD electricity x MECS 2018 machine-drive share of electricity, by product (US proxy)').alias('Source'),
    ).select(OUTPUT_COLS)
    renamed = renamed.filter(~pl.col('Branch').str.ends_with('.service.machine-drive'))
    products = pl.concat([products, md.cast(pl.Utf8)], how='vertical_relaxed')
    print(f'  Product energy targets: {products.height:,} rows')
    return pl.concat([renamed.cast(pl.Utf8), products], how='vertical_relaxed').select(OUTPUT_COLS)


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> pl.DataFrame:
    """Assemble light industrial calibration data and write one CSV per region."""
    print('=' * 60)
    print('LIGHT INDUSTRIAL CALIBRATION')
    print('=' * 60)

    print('\nRunning NIR crosswalk (nir_crosswalk_tables_cims)...')
    crosswalk_df = pl.from_pandas(_crosswalk_mod.main())

    print('\nRunning NIR to CIMS (nir_to_cims)...')
    nir_df = _nir_mod.main()

    print('\nRunning CER demand (cer_resd_demand)...')
    cer_df = _cer_mod.main()

    print('\nReplacing Steam node targets with MECS-based steam (mecs_steam_calibration)...')
    cer_df = apply_mecs_steam(cer_df, '.Light Industrial')

    print('\nBuilding CER energy demand rows...')
    cer_rows = build_cer_energy(cer_df, SECTOR_NAME)
    print(f'  Rows: {len(cer_rows):,}')

    print('Building crosswalk emission rows...')
    crosswalk_rows = build_crosswalk_emissions(crosswalk_df, SECTOR_NAME)
    print(f'  Rows: {len(crosswalk_rows):,}')

    print('Building NIR annual emission rows (tCO2e via AR5 GWP100)...')
    nir_rows = build_nir_emissions(nir_df, SECTOR_NAME)
    print(f'  Rows: {len(nir_rows):,}')

    print('Combining...')
    output = (
        pl.concat([cer_rows, crosswalk_rows, nir_rows], how='diagonal_relaxed')
        .select(OUTPUT_COLS)
    )

    print('Filtering to regions with Light Industrial (see config/mapping/sector-region.csv)...')
    allowed_regions = load_sector_regions().get(SECTOR_NAME)
    if allowed_regions:
        before_count = len(output)
        output = output.filter(pl.col('Region').is_in(list(allowed_regions)))
        dropped_count = before_count - len(output)
        if dropped_count:
            print(f'  Dropped {dropped_count:,} rows for regions without Light Industrial')

    output = filter_excluded_branches(output)
    output = add_steam_market_share_targets(output, SECTOR_NAME)

    steam_est = None
    if _structure.on_hierarchy(SECTOR_NAME):
        print('structure-source = hierarchy: renaming targets onto the new nodes...')
        output = _to_hierarchy(output)
        # IA52: the steam node's shares are derived (steam fuel mix -> stock shares, IA50),
        # not observed, so they are estimates like the other data nodes' shares (IA44)
        is_steam_ms = (pl.col('Branch').str.ends_with('.service.steam')
                       & (pl.col('Parameter') == 'calibration_market_share_total'))
        steam_est = output.filter(is_steam_ms).with_columns(
            pl.lit('estimated_market_share_total').alias('Parameter'))
        output = output.filter(~is_steam_ms)
        print(f'  Steam node shares moved to estimated: {steam_est.height:,} rows')
        # IA53: no steam fuel quantity targets. Steam is sized by the services' requests (x k),
        # and the FICs choose technologies only, so the fits cannot reach the MECS-sized total
        # (13% above the services in 2019); the shares above carry the mix. The steam fuel
        # table (processed/steam/steam-fuel-targets.csv) still feeds the shares and CHP split.
        is_steam_q = (pl.col('Branch').str.ends_with('.service.steam')
                      & (pl.col('Parameter') == 'calibration_quantity_requested'))
        n_q = output.filter(is_steam_q).height
        output = output.filter(~is_steam_q)
        print(f'  Steam node fuel quantity targets dropped: {n_q:,} rows')

    regions = write_per_region_csvs(output, OUTPUT_DIR, 'light-industrial', skip_if_all_zero=True)

    if _structure.on_hierarchy(SECTOR_NAME):
        # judged estimated shares at the assumed competitions go beside the targets, not in them
        from CIMS.data_processing.sector import light_industrial_hierarchy as h
        # IA44: the data-target nodes' shares are derived, so they are estimates too
        estimated = pl.concat([h.estimated_share_rows(regions), h.market_share_target_rows(regions),
                               steam_est.select(OUTPUT_COLS)],
                              how='vertical_relaxed')
        write_per_region_csvs(estimated, ESTIMATED_DIR, 'light-industrial')
        print(f'  Estimated shares: {estimated.height:,} rows → {ESTIMATED_DIR}')

    print(f'\n✅ Light industrial calibration complete')
    print(f'   Total rows:  {len(output):,}')
    print(f'   Files:       {len(regions)} (one per region)')

    return output


if __name__ == '__main__':
    main()
