"""
Extract Agriculture calibration data and save to CIMS-formatted CSV files.

Sources
-------
Emissions  (calibration_emissions_total from crosswalk; calibration_emissions_by_type from nir_to_cims)
    nir_crosswalk_tables_cims.py  → total tCO2e per agriculture CIMS branch
                                    5-year intervals (2000–2020);
                                    abbreviation regions (AB, BC, …)
    nir_to_cims.py                → per-gas kt per agriculture CIMS branch,
                                    annual resolution (2000–latest NIR year);
                                    summed to tCO2e using AR5 GWP100 factors;
                                    full province names mapped to abbreviations

Energy demand  (calibration_quantity_requested)
    cer_resd_demand.py            → energy demand in PJ by fuel and CIMS node;
                                    abbreviation regions

Tillage market shares  (calibration_market_share_total, Soils node)
    census_tillage.py             → Conventional / Minimal / Zero Tillage shares
                                    from the Census of Agriculture (StatCan Table
                                    32-10-0162-01), interpolated to annual values
                                    from DATA_START to the last Census year.
                                    Provinces only (no Census data for territories).
                                    Targets for fitting the tillage FICs.

Heat market shares  (calibration_market_share_total, Heat node)
    cer_resd_demand.py            → NG, LPG and oil (LFO + kerosene + HFO) from CER's
                                    '.Agriculture' total (its '.Agriculture.Heat'
                                    sub-node has no LPG or oil in some regions),
                                    converted to heat delivered with the Std tech
                                    efficiencies.  All NG goes to 'Std fueled by NG';
                                    the efficient and electric techs get 0, because
                                    heat demand in model inputs assumes Std
                                    efficiencies (so model fuel = CER fuel).
                                    Annual, DATA_START to the last CER year, for
                                    region-years with heating fuel.  Electric heat
                                    is not targeted from CER: all farm electricity
                                    sits in Electric Equipment for now.

Change log (Dec 2026 recalibration; details in "Agriculture Calibration Changes")
    - calibration_emissions_by_type converted from tonnes of gas to tCO2e (AR5:
      CH4 x 28, N2O x 265); gases with no factor (HFCs, PFCs) dropped with a warning.
    - Census tillage market shares added as targets for fitting tillage FICs.
    - CER heat fuel market shares (NG / LPG / oil) added as targets for fitting heat FICs.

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
from CIMS.data_processing.common import paths
from CIMS.data_processing.source.stats_can.census_tillage import (
    CENSUS_SOURCE, census_tillage_shares, last_census_year)
from CIMS.data_processing.utils.controls_conversions import (
    DATA_START, load_sector_regions, filter_excluded_branches)
from CIMS.data_processing.utils.calibration_helpers import (
    OUTPUT_COLS,
    build_cer_energy,
    build_crosswalk_emissions,
    build_nir_emissions,
    empty_df,
)
from CIMS.data_processing.utils.output_builder import write_per_region_csvs

# ── configuration ─────────────────────────────────────────────────────────────
OUTPUT_DIR = paths.CALIBRATION_TARGETS / 'agriculture'


SECTOR_NAME = 'Agriculture'

# AR5 GWP100 factors to convert per-gas NIR emissions (tonnes of gas) to tCO2e,
# matching the units of model emissions and calibration_emissions_total.
# Gases without a single factor (HFCs, PFCs) are dropped; they are zero for agriculture.
GWP_AR5: dict[str, float] = {'CO2': 1.0, 'CH4': 28.0, 'N2O': 265.0, 'SF6': 23_500.0, 'NF3': 16_100.0}


# ── emission builders ─────────────────────────────────────────────────────────

def _build_nir_emissions_co2e(nir_df: pl.DataFrame) -> pl.DataFrame:
    """Shared per-gas NIR rows for Agriculture, converted from tonnes of gas to tCO2e (AR5)."""
    rows = build_nir_emissions(nir_df, SECTOR_NAME)
    value = pl.col('Value').cast(pl.Float64, strict=False).fill_null(0.0)
    has_gwp = pl.col('Context').is_in(list(GWP_AR5))
    dropped = (rows.filter(~has_gwp & (value != 0))
                   .get_column('Context').unique().sort().to_list())
    if dropped:
        print(f'  WARNING: non-zero emissions dropped for gases without a GWP factor: {dropped}')
    return rows.filter(has_gwp).with_columns(
        Unit=pl.lit('tCO2e'),
        Value=(value * pl.col('Context').replace_strict(GWP_AR5, return_dtype=pl.Float64))
              .cast(pl.Utf8),
    )


# ── market share builder ──────────────────────────────────────────────────────

def _build_tillage_market_shares() -> pl.DataFrame:
    """Census tillage shares as calibration_market_share_total on the Soils node.

    One row per province, tillage tech and year (DATA_START to the last Census
    year).  2000 uses the 2001 Census.  Territories get no rows (no Census data).
    """
    end = last_census_year()
    shares = census_tillage_shares(DATA_START, end, territories_as_canada=False)
    shares = shares.filter(pl.col('Region') != 'CAN')
    rows = []
    for row in shares.to_dicts():
        region = row['Region']
        rows.append({
            'Branch':      f'CIMS.CAN.{region}.{SECTOR_NAME}.Process.Soils',
            'Type':        'Service',
            'Region':      region,
            'Sector':      SECTOR_NAME,
            'Service':     'Soils',
            'Technology':  row['Technology'],
            'Parameter':   'calibration_market_share_total',
            'Context':     '',
            'Sub_Context': '',
            'Target':      '',
            'Source':      CENSUS_SOURCE,
            'Unit':        '%',
            'Year':        str(row['Year']),
            'Value':       str(row['share']),
        })
    return pl.DataFrame(rows, schema={c: pl.Utf8 for c in OUTPUT_COLS})


# Heat techs and the CER fuels each serves; heat delivered per GJ fuel
# (1 / the Std techs' service_request in fixed data, as in model inputs).
_HEAT_FUELS = {
    'Std fueled by NG':  (['Natural Gas'], 1 / 1.25),
    'Std fueled by LPG': (['LPG'], 1 / 1.25),
    'Std fueled by oil': (['Light Fuel Oil', 'Kerosene', 'Heavy Fuel Oil'], 1 / 1.30),
}
# Heat techs held at 0 historically (see docstring)
_HEAT_ZERO_TECHS = ['Eff fueled by NG', 'Std fueled by electricity', 'Eff fueled by electricity']


def _build_heat_market_shares(cer_df: pd.DataFrame) -> pl.DataFrame:
    """CER heating-fuel shares (by heat delivered) as calibration_market_share_total
    on the Heat node, for every region-year with heating fuel."""
    ag = pl.from_pandas(cer_df[cer_df['Node'] == '.Agriculture'][['Region', 'Year', 'Variable', 'Value']])
    if ag.is_empty():
        return empty_df()
    heat = pl.concat([
        ag.filter(pl.col('Variable').is_in(fuels))
          .group_by('Region', 'Year')
          .agg((pl.col('Value').cast(pl.Float64).sum() * eff).alias('heat'))
          .with_columns(Technology=pl.lit(tech))
        for tech, (fuels, eff) in _HEAT_FUELS.items()
    ])
    total = heat.group_by('Region', 'Year').agg(pl.col('heat').sum().alias('total'))
    shares = (heat.join(total, on=['Region', 'Year'])
                  .filter(pl.col('total') > 0)
                  .with_columns(share=pl.col('heat') / pl.col('total')))
    zeros = (total.filter(pl.col('total') > 0).select('Region', 'Year')
                  .join(pl.DataFrame({'Technology': _HEAT_ZERO_TECHS}), how='cross')
                  .with_columns(share=pl.lit(0.0)))
    shares = pl.concat([shares.select('Region', 'Year', 'Technology', 'share'),
                        zeros.select('Region', 'Year', 'Technology', 'share')])

    rows = []
    for row in shares.sort('Region', 'Year', 'Technology').to_dicts():
        region = row['Region']
        rows.append({
            'Branch':      f'CIMS.CAN.{region}.{SECTOR_NAME}.Heat',
            'Type':        'Service',
            'Region':      region,
            'Sector':      SECTOR_NAME,
            'Service':     'Heat',
            'Technology':  row['Technology'],
            'Parameter':   'calibration_market_share_total',
            'Context':     '',
            'Sub_Context': '',
            'Target':      '',
            'Source':      'CER/RESD',
            'Unit':        '%',
            'Year':        str(int(row['Year'])),
            'Value':       str(row['share']),
        })
    return pl.DataFrame(rows, schema={c: pl.Utf8 for c in OUTPUT_COLS})


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> pl.DataFrame:
    """Assemble agriculture calibration data and write one CSV per region."""
    print('=' * 60)
    print('AGRICULTURE CALIBRATION')
    print('=' * 60)

    print('\nRunning NIR crosswalk (nir_crosswalk_tables_cims)...')
    crosswalk_df = pl.from_pandas(_crosswalk_mod.main())

    print('\nRunning NIR to CIMS (nir_to_cims)...')
    nir_df = _nir_mod.main()

    print('\nRunning CER demand (cer_resd_demand)...')
    cer_df = _cer_mod.main()

    print('\nBuilding crosswalk emission rows...')
    crosswalk_rows = build_crosswalk_emissions(crosswalk_df, SECTOR_NAME)
    print(f'  Rows: {len(crosswalk_rows):,}')

    print('Building NIR annual emission rows (tCO2e via AR5 GWP100)...')
    nir_rows = _build_nir_emissions_co2e(nir_df)
    print(f'  Rows: {len(nir_rows):,}')

    print('Building CER energy demand rows...')
    cer_rows = build_cer_energy(cer_df, SECTOR_NAME)
    print(f'  Rows: {len(cer_rows):,}')

    print('Building Census tillage market share rows...')
    tillage_rows = _build_tillage_market_shares()
    print(f'  Rows: {len(tillage_rows):,}')

    print('Building CER heat fuel market share rows...')
    heat_ms_rows = _build_heat_market_shares(cer_df)
    print(f'  Rows: {len(heat_ms_rows):,}')

    print('Combining...')
    output = (
        pl.concat([crosswalk_rows, nir_rows, cer_rows, tillage_rows, heat_ms_rows],
                  how='diagonal_relaxed')
        .select(OUTPUT_COLS)
    )

    print('Filtering to regions with Agriculture (see config/mapping/sector-region.csv)...')
    allowed_regions = load_sector_regions().get(SECTOR_NAME)
    if allowed_regions:
        before_count = len(output)
        output = output.filter(pl.col('Region').is_in(list(allowed_regions)))
        dropped_count = before_count - len(output)
        if dropped_count:
            print(f'  Dropped {dropped_count:,} rows for regions without Agriculture')

    output = filter_excluded_branches(output)

    regions = write_per_region_csvs(output, OUTPUT_DIR, 'agriculture', skip_if_all_zero=True)

    print(f'\n✅ Agriculture calibration complete')
    print(f'   Total rows:  {len(output):,}')
    print(f'   Files:       {len(regions)} (one per region)')

    return output


if __name__ == '__main__':
    main()
