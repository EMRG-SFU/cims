"""
Extract forestry calibration data and save to CIMS-formatted CSV files.

Sources
-------
Emissions  (calibration_emissions_total from crosswalk; calibration_emissions_by_type from nir_to_cims)
    nir_crosswalk_tables_cims.py  → total tCO2e per forestry CIMS branch
                                    5-year intervals (2000–2020);
                                    abbreviation regions (AB, BC, …)
    nir_to_cims.py                → per-gas emissions per forestry CIMS branch,
                                    annual resolution (2000–latest NIR year);
                                    written per gas in tonnes of that gas (HFCs/PFCs
                                    already in t CO2e) — no GWP conversion is applied;
                                    full province names mapped to abbreviations

Energy demand  (calibration_quantity_requested)
    cer_resd_demand.py            → energy demand in GJ by fuel and CIMS node;
                                    abbreviation regions

Heat market shares  (calibration_market_share_total on Forestry.Heat)
    cer_resd_demand.py × emission_factors.py → each heat technology's share of
                                    Forestry heat tCO2e (matches the 1/EF
                                    intensities, so these are service shares);
                                    5-year centred window; targets for FIC fitting

Note: Forestry energy targets here (CER/RESD) are not expected to match
model energy (NIR-driven). See "Known data issue" in
forestry_model_inputs.py.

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
OUTPUT_DIR = paths.CALIBRATION_TARGETS / 'forestry'

SECTOR_NAME = 'Forestry'

# CER heat fuel → Forestry.Heat technology name (must match the fixed data).
# LPG and Natural Gas have no Forestry technology in CIMS, so they get no targets.
_HEAT_FUEL_TECH = {
    'Light Fuel Oil': 'LFO',
    'Heavy Fuel Oil': 'HFO',
    'Kerosene':       'Kerosene',
}
GWP = {'CO2': 1.0, 'CH4': 28.0, 'N2O': 265.0}
SMOOTH_WINDOW = 5   # centred window (years) for heat market-share targets



# ── heat market-share targets ─────────────────────────────────────────────────

def _load_ef_per_gj() -> dict[tuple[str, int], float]:
    """{(fuel, year): tCO2e per GJ} = Σ gas EF × GWP (same basis as model inputs)."""
    ef = _ef_mod.build_records().to_pandas()
    ef['tco2e'] = ef['value'] * ef['emissions_type'].map(GWP).fillna(0.0)
    per_gj = ef.groupby(['fuel', 'year'])['tco2e'].sum()
    return {(f, int(y)): float(v) for (f, y), v in per_gj.items() if v > 0}


def _build_heat_market_shares(cer_df: pd.DataFrame, ef_per_gj: dict[tuple[str, int], float]) -> pl.DataFrame:
    """calibration_market_share_total rows for CIMS.CAN.{region}.Forestry.Heat.

    Share of each heat technology = its fuel's tCO2e ÷ total heat tCO2e, with
    tCO2e summed over a SMOOTH_WINDOW-year window centred on each year
    (shorter at the ends of the data). Regions with no heat fuel get no rows.
    Targets are written whether or not the fixed data defines the Heat node, so
    the model validator flags any region whose fixed data is missing it.
    """
    h = cer_df[cer_df['Node'].astype(str).str.startswith('.Forestry')
               & cer_df['Variable'].isin(_HEAT_FUEL_TECH)].copy()
    if h.empty:
        return empty_df()
    h['Year'] = h['Year'].astype(int)
    h['Value'] = pd.to_numeric(h['Value'], errors='coerce').fillna(0.0)
    years_by_fuel: dict[str, list[int]] = {}
    for (f, y) in ef_per_gj:
        years_by_fuel.setdefault(f, []).append(y)

    def ef(fuel: str, year: int) -> float:
        if (fuel, year) in ef_per_gj:
            return ef_per_gj[(fuel, year)]
        ys = years_by_fuel.get(fuel)
        return ef_per_gj[(fuel, min(ys, key=lambda y: abs(y - year)))] if ys else 0.0

    h['tCO2e'] = [v * ef(f, y) for v, f, y in zip(h['Value'], h['Variable'], h['Year'])]
    piv = h.pivot_table(index=['Region', 'Year'], columns='Variable', values='tCO2e',
                        aggfunc='sum', fill_value=0.0)
    half = SMOOTH_WINDOW // 2
    rows = []
    for region, sub in piv.groupby(level='Region'):
        sub = sub.droplevel('Region').sort_index()
        sub = sub.reindex(range(sub.index.min(), sub.index.max() + 1), fill_value=0.0)
        smooth = sub.rolling(SMOOTH_WINDOW, center=True, min_periods=1).sum()
        tot = smooth.sum(axis=1)
        for year, total in tot.items():
            if total <= 0:
                continue
            for fuel, tech in _HEAT_FUEL_TECH.items():
                share = float(smooth.at[year, fuel]) / total if fuel in smooth.columns else 0.0
                branch = f'CIMS.CAN.{region}.Forestry.Heat'
                rows.append({
                    'Branch': branch, 'Type': 'Service', 'Region': str(region),
                    'Sector': SECTOR_NAME, 'Service': 'Heat', 'Technology': tech,
                    'Parameter': 'calibration_market_share_total',
                    'Context': '', 'Sub_Context': '', 'Target': '',
                    'Source': f'CER x emission factors ({SMOOTH_WINDOW}-yr centred)',
                    'Unit': '%', 'Year': str(int(year)), 'Value': f'{share:.6g}',
                })
    return pl.DataFrame(rows, schema={c: pl.Utf8 for c in OUTPUT_COLS}) if rows else empty_df()


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> pl.DataFrame:
    """Assemble forestry calibration data and write one CSV per region."""
    print('=' * 60)
    print('FORESTRY CALIBRATION')
    print('=' * 60)

    print('\nRunning NIR crosswalk (nir_crosswalk_tables_cims)...')
    crosswalk_df = pl.from_pandas(_crosswalk_mod.main())

    print('\nRunning NIR to CIMS (nir_to_cims)...')
    nir_df = _nir_mod.main()

    print('\nRunning CER demand (cer_resd_demand)...')
    cer_df = _cer_mod.main()

    print('\nBuilding CER energy demand rows...')
    cer_rows = build_cer_energy(cer_df, SECTOR_NAME)
    print(f'  Rows: {len(cer_rows):,}')

    print('Building Heat market-share targets...')
    heat_ms_rows = _build_heat_market_shares(cer_df, _load_ef_per_gj())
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

    print('Filtering to regions with Forestry (see config/mapping/sector-region.csv)...')
    allowed_regions = load_sector_regions().get(SECTOR_NAME)
    if allowed_regions:
        before_count = len(output)
        output = output.filter(pl.col('Region').is_in(list(allowed_regions)))
        dropped_count = before_count - len(output)
        if dropped_count:
            print(f'  Dropped {dropped_count:,} rows for regions without Forestry')

    output = filter_excluded_branches(output)

    regions = write_per_region_csvs(output, OUTPUT_DIR, 'forestry', skip_if_all_zero=True)

    print(f'\n✅ Forestry calibration complete')
    print(f'   Total rows:  {len(output):,}')
    print(f'   Files:       {len(regions)} (one per region)')

    return output


if __name__ == '__main__':
    main()
