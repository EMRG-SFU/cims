"""
Extract commercial calibration data and save to CIMS-formatted CSV files.

Sources
-------
Emissions  (calibration_emissions_total from crosswalk; calibration_emissions_by_type from nir_to_cims)
    nir_crosswalk_tables_cims.py  → total tCO2e per commercial CIMS branch
                                    5-year intervals (2000–2020);
                                    abbreviation regions (AB, BC, …)
    nir_to_cims.py                → per-gas kt per commercial CIMS branch,
                                    annual resolution (2000–latest NIR year);
                                    summed to tCO2e using AR5 GWP100 factors;
                                    full province names mapped to abbreviations

Energy demand  (calibration_quantity_requested)
    cer_resd_demand.py            → energy demand in PJ by fuel and CIMS node;
                                    abbreviation regions; BC's (Cold)/(Marine)
                                    node pairs are split 80/20 (see
                                    BC_COLD_FRACTION) since CER's own Space
                                    Heating data carries no climate-zone
                                    split and duplicates into both

Estimated Lighting and Refrigeration mixes  (estimated_market_share_total)
    config/activity-share/commercial-estimated-share.csv
                                  → judged anchors, PCHIP between them
                                    (utils/estimated_shares.py); written to
                                    model/calibration/estimated/commercial/
                                    commercial_{region}.csv for the FIC fit.
                                    commercial.py backs the Lighting and
                                    Refrigeration requests out of CEUD at the
                                    same mix, so change both together.

LEED shell shares  (calibration_market_share_total)
    commercial.py shell_share     → Std / LEED Silver / LEED Platinum share of floor
                                    space from CaGBC / USGBC certified area, national,
                                    at every Shell -> <activity> node

Hot water, cooking and HVAC technologies  (calibration_market_share_total)
    commercial.py                 → CEUD-derived market shares with projections;
                                    one DataFrame per region/province/territory;
                                    BC exports both Marine and Cold HVAC data

Output columns
--------------
Branch, Type, Region, Sector, Service, Technology, Parameter,
Context, Sub_Context, Target, Source, Unit, Year, Value
"""

from pathlib import Path

import polars as pl

# ── path setup ────────────────────────────────────────────────────────────────


import CIMS.data_processing.source.eccc.nir.nir_crosswalk_tables_cims as _crosswalk_mod
import CIMS.data_processing.source.eccc.nir.nir_to_cims as _nir_mod
import CIMS.data_processing.source.cer.cer_resd_demand as _cer_mod
from CIMS.data_processing.source.nrcan.ceud.commercial.commercial import main as _ceud_main
from CIMS.data_processing.source.nrcan.ceud.commercial.commercial import SHELL_YEARS, shell_activity_nodes
from CIMS.data_processing.common import paths
from CIMS.data_processing.utils.controls_conversions import load_sector_regions, filter_excluded_branches
from CIMS.data_processing.utils.calibration_helpers import (
    OUTPUT_COLS,
    build_cer_energy,
    build_crosswalk_emissions,
    build_nir_emissions,
    empty_df,
)
from CIMS.data_processing.utils.output_builder import write_per_region_csvs
from CIMS.data_processing.utils.estimated_shares import estimated_share_rows

# ── configuration ─────────────────────────────────────────────────────────────
OUTPUT_DIR = paths.CALIBRATION_TARGETS / 'commercial'
ESTIMATED_DIR = paths.CALIBRATION_ESTIMATED / 'commercial'
ESTIMATED_YEARS = range(2000, 2025)   # years written as estimated_market_share_total

SECTOR_NAME = 'Commercial'

# config/mapping/cer-to-cims.csv maps every commercial Space Heating CER row to BOTH a
# "(Marine)" and a "(Cold)" node variant (see e.g. .Commercial.HVAC (Cold) /
# .Commercial.HVAC (Marine), and .Commercial.Buildings.Shell.<Activity>
# (Cold) / (Marine)) since CER's own data carries no climate-zone split.
# cer_resd_demand.py drops the Marine rows for every region except BC, but
# for BC both variants survive carrying the SAME undivided total. Apply the
# same 25/75 Cold/Marine floorspace split model.py already uses
# (BC_COLD_FRACTION / BC_MARINE_FRACTION there) so the two calibration
# targets don't each claim the full historical total.
BC_COLD_FRACTION   = 0.25
BC_MARINE_FRACTION = 0.75


# ── helpers ───────────────────────────────────────────────────────────────────

def _bc_climate_fraction(region: str, node: str) -> float:
    """Cold/Marine split fraction for BC's duplicated Space-Heating nodes (see BC_COLD_FRACTION)."""
    if region != 'BC':
        return 1.0
    if node.endswith('(Cold)'):
        return BC_COLD_FRACTION
    if node.endswith('(Marine)'):
        return BC_MARINE_FRACTION
    return 1.0


def _get_series(df: pl.DataFrame, variable: str, category: str = '') -> dict:
    """Extract {year: value} from a long-format Polars DataFrame."""
    mask = pl.col('variable') == variable
    if category:
        mask = mask & (pl.col('category') == category)
    subset = df.filter(mask)
    if len(subset) == 0:
        return {}
    years  = subset.get_column('year').cast(pl.Int64).to_list()
    values = subset.get_column('value').cast(pl.Float64).to_list()
    return {int(y): float(v) for y, v in zip(years, values) if v is not None}


def _get_categories(df: pl.DataFrame, variable: str) -> list[str]:
    """Return sorted unique category values for a given variable."""
    subset = df.filter(pl.col('variable') == variable)
    return sorted(subset.get_column('category').unique().to_list())


# ── technology builders ───────────────────────────────────────────────────────

def _build_shell_shares(ceud_results: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """LEED shell shares (commercial.py shell_share, from certification data) at every
    Shell -> <activity> node, SHELL_YEARS."""
    rows: list[dict] = []
    for region_code, df in ceud_results.items():
        region = region_code.upper()
        techs = _get_categories(df, 'shell_share')
        if not techs:
            continue
        for node in shell_activity_nodes(region):
            for tech in techs:
                for year, value in _get_series(df, 'shell_share', tech).items():
                    if not SHELL_YEARS[0] <= int(year) <= SHELL_YEARS[1]:
                        continue
                    rows.append({
                        'Branch': node, 'Type': 'Service', 'Region': region, 'Sector': 'Commercial',
                        'Service': node.rsplit('.', 1)[-1], 'Technology': tech,
                        'Parameter': 'calibration_market_share_total', 'Context': '', 'Sub_Context': '',
                        'Target': '', 'Source': 'CaGBC / USGBC LEED-certified floor area',
                        'Unit': '%', 'Year': str(year), 'Value': str(value),
                    })
    if not rows:
        return empty_df()
    return pl.DataFrame(rows, schema={c: pl.Utf8 for c in OUTPUT_COLS})


def _build_hot_water_techs(ceud_results: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Extract hot water technology market shares from CEUD data."""
    rows: list[dict] = []

    for region_code, df in ceud_results.items():
        region = region_code.upper()

        for tech in _get_categories(df, 'hot_water_tech'):
            for year, value in _get_series(df, 'hot_water_tech', tech).items():
                rows.append({
                    'Branch':      f'CIMS.CAN.{region}.Commercial.Buildings.Hot Water',
                    'Type':        'Service',
                    'Region':      region,
                    'Sector':      'Commercial',
                    'Service':     'Hot Water',
                    'Technology':  tech,
                    'Parameter':   'calibration_market_share_total',
                    'Context':     '',
                    'Sub_Context': '',
                    'Target':      '',
                    'Source':      'CEUD',
                    'Unit':        '%',
                    'Year':        str(year),
                    'Value':       str(value),
                })

    if not rows:
        return empty_df()
    return pl.DataFrame(rows, schema={c: pl.Utf8 for c in OUTPUT_COLS})


def _build_cooking_techs(ceud_results: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Cooking technology service shares from CEUD Table 28's fuel mix (cooking_tech)."""
    rows: list[dict] = []
    for region_code, df in ceud_results.items():
        region = region_code.upper()
        for tech in _get_categories(df, 'cooking_tech'):
            for year, value in _get_series(df, 'cooking_tech', tech).items():
                rows.append({
                    'Branch':      f'CIMS.CAN.{region}.Commercial.Buildings.Cooking',
                    'Type':        'Service',
                    'Region':      region,
                    'Sector':      'Commercial',
                    'Service':     'Cooking',
                    'Technology':  tech,
                    'Parameter':   'calibration_market_share_total',
                    'Context':     '',
                    'Sub_Context': '',
                    'Target':      '',
                    'Source':      'CEUD',
                    'Unit':        '%',
                    'Year':        str(year),
                    'Value':       str(value),
                })
    if not rows:
        return empty_df()
    return pl.DataFrame(rows, schema={c: pl.Utf8 for c in OUTPUT_COLS})


def _build_hvac_techs(ceud_results: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Extract HVAC technology market shares from CEUD data.

    BC exports both Marine and Cold climate; all other regions export Cold only.
    """
    rows: list[dict] = []

    for region_code, df in ceud_results.items():
        region = region_code.upper()
        is_bc  = region == 'BC'

        climates = (
            [('hvac_marine', '(Marine)'), ('hvac_cold', '(Cold)')]
            if is_bc else
            [('hvac_cold', '(Cold)')]
        )

        for climate_var, climate_label in climates:
            for tech in _get_categories(df, climate_var):
                for year, value in _get_series(df, climate_var, tech).items():
                    rows.append({
                        'Branch':      f'CIMS.CAN.{region}.Commercial.HVAC {climate_label}',
                        'Type':        'Service',
                        'Region':      region,
                        'Sector':      'Commercial',
                        'Service':     'HVAC',
                        'Technology':  tech,
                        'Parameter':   'calibration_market_share_total',
                        'Context':     '',
                        'Sub_Context': '',
                        'Target':      '',
                        'Source':      'CEUD',
                        'Unit':        '%',
                        'Year':        str(year),
                        'Value':       str(value),
                    })

    if not rows:
        return empty_df()
    return pl.DataFrame(rows, schema={c: pl.Utf8 for c in OUTPUT_COLS})


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> pl.DataFrame:
    """Assemble commercial calibration data and write one CSV per region."""
    print('=' * 60)
    print('COMMERCIAL CALIBRATION')
    print('=' * 60)

    print('\nRunning NIR crosswalk (nir_crosswalk_tables_cims)...')
    crosswalk_df = pl.from_pandas(_crosswalk_mod.main())

    print('\nRunning NIR to CIMS (nir_to_cims)...')
    nir_df = _nir_mod.main()

    print('\nRunning CER demand (cer_resd_demand)...')
    cer_df = _cer_mod.main()

    print('\nRunning CEUD commercial pipeline (with projections)...')
    ceud_results = _ceud_main(apply_projections=True, export_csv=False)

    print('\nBuilding CER energy demand rows...')
    cer_rows = build_cer_energy(cer_df, SECTOR_NAME, scale=_bc_climate_fraction)
    print(f'  Rows: {len(cer_rows):,}')

    print('Building crosswalk emission rows...')
    crosswalk_rows = build_crosswalk_emissions(crosswalk_df, SECTOR_NAME)
    print(f'  Rows: {len(crosswalk_rows):,}')

    print('Building NIR annual emission rows (tCO2e via AR5 GWP100)...')
    nir_rows = build_nir_emissions(nir_df, SECTOR_NAME)
    print(f'  Rows: {len(nir_rows):,}')

    print('Building hot water technology rows...')
    hw_rows = _build_hot_water_techs(ceud_results)
    print(f'  Rows: {len(hw_rows):,}')

    print('Building cooking technology rows...')
    cooking_rows = _build_cooking_techs(ceud_results)
    print(f'  Rows: {len(cooking_rows):,}')

    print('Building HVAC technology rows...')
    hvac_rows = _build_hvac_techs(ceud_results)
    print(f'  Rows: {len(hvac_rows):,}')

    print('Building LEED shell share rows...')
    shell_rows = _build_shell_shares(ceud_results)
    print(f'  Rows: {len(shell_rows):,}')

    print('Combining...')
    output = (
        pl.concat([cer_rows, crosswalk_rows, nir_rows, hw_rows, cooking_rows, hvac_rows, shell_rows],
                  how='diagonal_relaxed')
        .select(OUTPUT_COLS)
    )

    print('Filtering to regions with Commercial (see config/mapping/sector-region.csv)...')
    allowed_regions = load_sector_regions().get(SECTOR_NAME)
    if allowed_regions:
        before_count = len(output)
        output = output.filter(pl.col('Region').is_in(list(allowed_regions)))
        dropped_count = before_count - len(output)
        if dropped_count:
            print(f'  Dropped {dropped_count:,} rows for regions without Commercial')

    output = filter_excluded_branches(output)

    regions = write_per_region_csvs(output, OUTPUT_DIR, 'commercial', skip_if_all_zero=True)

    # Judged Lighting and Refrigeration mixes: config/activity-share/commercial-estimated-share.csv
    # (commercial.py backs the Lighting and Refrigeration requests out of CEUD at the same mix).
    estimated = estimated_share_rows('commercial', SECTOR_NAME, ESTIMATED_YEARS)
    if allowed_regions:
        estimated = estimated.filter(pl.col('Region').is_in(list(allowed_regions)))
    write_per_region_csvs(estimated, ESTIMATED_DIR, 'commercial')
    print(f'  Estimated shares: {estimated.height:,} rows -> {ESTIMATED_DIR}')

    print(f'\n✅ Commercial calibration complete')
    print(f'   Total rows:  {len(output):,}')
    print(f'   Files:       {len(regions)} (one per region)')

    return output


if __name__ == '__main__':
    main()
