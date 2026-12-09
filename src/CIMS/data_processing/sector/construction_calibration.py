"""
Extract construction calibration data and save to CIMS-formatted CSV files.

Sources
-------
Emissions  (calibration_emissions_total from crosswalk; calibration_emissions_by_type from nir_to_cims)
    nir_crosswalk_tables_cims.py  → total tCO2e per construction CIMS branch
                                    5-year intervals (2000–2020);
                                    abbreviation regions (AB, BC, …)
    nir_to_cims.py                → per-gas emissions per construction CIMS branch,
                                    annual resolution (2000–latest NIR year);
                                    written per gas in tonnes of that gas (HFCs/PFCs
                                    already in t CO2e) — no GWP conversion is applied;
                                    full province names mapped to abbreviations

Energy demand  (calibration_quantity_requested)
    cer_resd_demand.py            → energy demand in GJ by fuel and CIMS node;
                                    abbreviation regions.
                                    Diesel, Biodiesel and Renewable Diesel are kept as
                                    separate targets; their split comes from the fuels
                                    sector's Diesel_Transportation blend (capped at CER
                                    shares in fuels_model_inputs.py).

Heat market shares  (calibration_market_share_total, Construction.Heat)
    Share of each heat technology in Construction.Heat service (tCO2e), from the
    same CER heat-fuel energy × emission_factors.py (AR5 GWP100). Matches the
    model's 1/EF technology intensities, so service share = emissions share.
    Smoothed with a 5-year centred window (fuel tCO2e summed over the window,
    then shares; window clipped at the ends of the data) so the FIC optimizer
    fits the trend rather than single-year noise.

Note: Construction energy targets here (CER/RESD) are not expected to match
model energy (NIR-driven). See "Known data issue" in
construction_model_inputs.py.

Output columns
--------------
Branch, Type, Region, Sector, Service, Technology, Parameter,
Context, Sub_Context, Target, Source, Unit, Year, Value
"""

from pathlib import Path

import pandas as pd
import polars as pl

# ── path setup ────────────────────────────────────────────────────────────────


import CIMS.data_processing.source.eccc.nir.nir_crosswalk_tables_cims as _crosswalk_mod
import CIMS.data_processing.source.eccc.nir.nir_to_cims as _nir_mod
import CIMS.data_processing.source.cer.cer_resd_demand as _cer_mod
import CIMS.data_processing.source.emission_factors.emission_factors as _ef_mod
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

# ── configuration ─────────────────────────────────────────────────────────────
OUTPUT_DIR = paths.CALIBRATION_TARGETS / 'construction'

SECTOR_NAME = 'Construction'

# Heat market-share targets
GWP = {'CO2': 1.0, 'CH4': 28.0, 'N2O': 265.0}       # AR5 GWP100 (match construction_model_inputs.py)
HEAT_SMOOTH_WINDOW = 5                               # centred window, years

# CIMS fuel name (cer_resd_demand Variable) → Construction.Heat technology name
_HEAT_FUEL_TO_TECH = {
    'Natural Gas':    'Natural Gas',
    'LPG':            'LPG',
    'Light Fuel Oil': 'LFO',
    'Kerosene':       'Kerosene',
    'Heavy Fuel Oil': 'HFO',
}


# ── energy demand builder ─────────────────────────────────────────────────────

def _aggregate_cer(cer_df: pd.DataFrame) -> pd.DataFrame:
    """Sum Construction CER rows that share Region, Node, fuel and Year, so the
    shared build_cer_energy() writes one calibration_quantity_requested row per
    target (each fuel maps to exactly one target within a region).  Sources of
    merged rows are joined with '; '."""
    con = cer_df[cer_df['Node'].str.startswith(f'.{SECTOR_NAME}')].copy()
    if con.empty:
        return con
    if 'Unit' not in con.columns:
        con['Unit'] = 'GJ'
    if 'Source' not in con.columns:
        con['Source'] = 'CER'
    return (
        con.groupby(['Region', 'Node', 'Variable', 'Year'], as_index=False)
        .agg(Value=('Value', 'sum'),
             Unit=('Unit', 'first'),
             Source=('Source', lambda s: '; '.join(sorted(set(map(str, s))))))
    )


def _heat_tco2e_per_gj() -> dict[tuple[str, int], float]:
    """{(fuel, year): tCO2e/GJ} for the heat fuels, from emission_factors.py."""
    ef = _ef_mod.build_records().to_pandas()
    ef = ef[ef['fuel'].isin(set(_HEAT_FUEL_TO_TECH))].copy()
    ef['tco2e'] = ef['value'] * ef['emissions_type'].map(GWP).fillna(0.0)
    return {(f, int(y)): v for (f, y), v in ef.groupby(['fuel', 'year'])['tco2e'].sum().items()}


def _build_heat_market_shares(cer_df: pd.DataFrame, factors: dict[tuple[str, int], float]) -> pl.DataFrame:
    """calibration_market_share_total for Construction.Heat technologies.

    Heat fuels are taken from the .Construction sector node (in CER construction the
    heat fuels — natural gas, LPG, fuel oils — are only used for heat; off-road uses
    diesel and biofuels). Shares are of tCO2e, 5-year centred average.
    """
    con = cer_df[(cer_df['Node'] == '.Construction')
                 & cer_df['Variable'].isin(set(_HEAT_FUEL_TO_TECH))].copy()
    if con.empty:
        return empty_df()
    con['Year'] = con['Year'].astype(int)
    con['tCO2e'] = [v * factors.get((f, y), 0.0)
                    for v, f, y in zip(con['Value'], con['Variable'], con['Year'])]
    em = (con.pivot_table(index=['Region', 'Year'], columns='Variable', values='tCO2e',
                          aggfunc='sum', fill_value=0.0)
             .reindex(columns=list(_HEAT_FUEL_TO_TECH), fill_value=0.0))

    half = HEAT_SMOOTH_WINDOW // 2
    rows = []
    for region, g in em.groupby(level='Region'):
        g = g.droplevel('Region').sort_index()
        years = list(g.index)
        for y in years:
            window = g.loc[[k for k in years if y - half <= k <= y + half]].sum()
            total = window.sum()
            if total <= 0:
                continue
            for fuel, tech in _HEAT_FUEL_TO_TECH.items():
                rows.append({
                    'Branch':      f'CIMS.CAN.{region}.Construction.Heat',
                    'Type':        'Service',
                    'Region':      region,
                    'Sector':      'Construction',
                    'Service':     'Heat',
                    'Technology':  tech,
                    'Parameter':   'calibration_market_share_total',
                    'Context':     '',
                    'Sub_Context': '',
                    'Target':      '',
                    'Source':      f'CER/RESD x emission factors ({HEAT_SMOOTH_WINDOW}-yr centred avg)',
                    'Unit':        '%',
                    'Year':        str(y),
                    'Value':       f'{window[fuel] / total:.6g}',
                })
    if not rows:
        return empty_df()
    return pl.DataFrame(rows, schema={c: pl.Utf8 for c in OUTPUT_COLS})



# ── main ──────────────────────────────────────────────────────────────────────

def main() -> pl.DataFrame:
    """Assemble construction calibration data and write one CSV per region."""
    print('=' * 60)
    print('CONSTRUCTION CALIBRATION')
    print('=' * 60)

    print('\nRunning NIR crosswalk (nir_crosswalk_tables_cims)...')
    crosswalk_df = pl.from_pandas(_crosswalk_mod.main())

    print('\nRunning NIR to CIMS (nir_to_cims)...')
    nir_df = _nir_mod.main()

    print('\nRunning CER demand (cer_resd_demand)...')
    cer_df = _cer_mod.main()

    print('\nBuilding CER energy demand rows...')
    cer_rows = build_cer_energy(_aggregate_cer(cer_df), SECTOR_NAME)
    print(f'  Rows: {len(cer_rows):,}')

    print('Building Construction.Heat market-share targets (5-yr centred avg)...')
    heat_ms_rows = _build_heat_market_shares(cer_df, _heat_tco2e_per_gj())
    print(f'  Rows: {len(heat_ms_rows):,}')

    print('Building crosswalk emission rows...')
    crosswalk_rows = build_crosswalk_emissions(crosswalk_df, SECTOR_NAME)
    print(f'  Rows: {len(crosswalk_rows):,}')

    print('Building NIR annual emission rows (per gas, tonnes)...')
    nir_rows = build_nir_emissions(nir_df, SECTOR_NAME)
    print(f'  Rows: {len(nir_rows):,}')

    print('Combining...')
    output = (
        pl.concat([cer_rows, heat_ms_rows, crosswalk_rows, nir_rows], how='diagonal_relaxed')
        .select(OUTPUT_COLS)
    )

    print('Filtering to regions with Construction (see config/mapping/sector-region.csv)...')
    allowed_regions = load_sector_regions().get(SECTOR_NAME)
    if allowed_regions:
        before_count = len(output)
        output = output.filter(pl.col('Region').is_in(list(allowed_regions)))
        dropped_count = before_count - len(output)
        if dropped_count:
            print(f'  Dropped {dropped_count:,} rows for regions without Construction')

    output = filter_excluded_branches(output)

    regions = write_per_region_csvs(output, OUTPUT_DIR, 'construction', skip_if_all_zero=True)

    print(f'\n✅ Construction calibration complete')
    print(f'   Total rows:  {len(output):,}')
    print(f'   Files:       {len(regions)} (one per region)')

    return output


if __name__ == '__main__':
    main()
