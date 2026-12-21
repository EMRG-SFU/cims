"""
Shared helpers for the sector ``*_calibration.py`` scripts.

Every sector calibration script builds rows in the same output shape, derives
the same branch metadata and fuel target branches, and filters the same three
sources (CER energy demand, NIR crosswalk totals, NIR per-gas emissions) down
to its own sector. Those pieces live here so the sector scripts only hold
their sector-specific logic.
"""

from collections.abc import Callable

import pandas as pd
import polars as pl

OUTPUT_COLS = [
    'Branch', 'Type', 'Region', 'Sector', 'Service', 'Technology',
    'Parameter', 'Context', 'Sub_Context', 'Target', 'Source', 'Unit',
    'Year', 'Value',
]

# Fuels that have region-specific CIMS branches
REGIONAL_FUELS = {
    'Electricity', 'Biodiesel',
    'Ethanol', 'Hydrogen',
}


def branch_meta(branch: str) -> dict:
    """Infer Type, Region, Sector, Service from a CIMS branch string.

    Branch structure: CIMS.CAN.{Region}[.{Sector}[.{Service}[...]]]
    """
    parts = branch.split('.')
    if len(parts) < 3:
        return {'Type': '', 'Region': '', 'Sector': '', 'Service': ''}
    region = parts[2]
    if len(parts) == 3:
        return {'Type': 'Region', 'Region': region, 'Sector': '', 'Service': ''}
    sector = parts[3]
    if len(parts) == 4:
        return {'Type': 'Sector', 'Region': region, 'Sector': sector, 'Service': ''}
    service = parts[4]
    return {'Type': 'Service', 'Region': region, 'Sector': sector, 'Service': service}


def fuel_target(region: str, fuel: str) -> str:
    """Build CIMS branch for a fuel (mirrors model.py price_mult logic)."""
    if fuel in REGIONAL_FUELS:
        return f'CIMS.CAN.{region}.{fuel}'
    return f'CIMS.Generic Fuels.{fuel}'


def empty_df() -> pl.DataFrame:
    return pl.DataFrame(schema={c: pl.Utf8 for c in OUTPUT_COLS})


# NIR full province name → CIMS abbreviation (excludes Canada)
REGION_MAP: dict[str, str] = {
    'British Columbia':          'BC',
    'Alberta':                   'AB',
    'Saskatchewan':              'SK',
    'Manitoba':                  'MB',
    'Ontario':                   'ON',
    'Quebec':                    'QC',
    'New Brunswick':             'NB',
    'Nova Scotia':               'NS',
    'Prince Edward Island':      'PE',
    'Newfoundland and Labrador': 'NL',
    'Yukon':                     'YT',
    'Northwest Territories':     'NT',
    'Nunavut':                   'NU',
}


# ── energy demand builder ─────────────────────────────────────────────────────

def build_cer_energy(
    cer_df: pd.DataFrame,
    sector: str,
    scale: Callable[[str, str], float] | None = None,
) -> pl.DataFrame:
    """Filter cer_resd_demand output to the CIMS nodes of `sector`.

    `scale`, if given, is called as ``scale(region, node)`` and each row's
    value is multiplied by the result (e.g. to split a total that the CER
    mapping assigns to more than one node).
    """
    sector_df = cer_df[cer_df['Node'].str.startswith(f'.{sector}')].copy()
    if sector_df.empty:
        return empty_df()

    rows = []
    for _, row in sector_df.iterrows():
        region = str(row['Region'])
        node   = str(row['Node'])
        fuel   = str(row['Variable'])
        branch = f'CIMS.CAN.{region}{node}'
        meta   = branch_meta(branch)
        value  = row['Value']
        if scale is not None:
            value = float(value) * scale(region, node)
        rows.append({
            'Branch':      branch,
            'Type':        meta['Type'],
            'Region':      region,
            'Sector':      meta['Sector'],
            'Service':     meta['Service'],
            'Technology':  '',
            'Parameter':   'calibration_quantity_requested',
            'Context':     '',
            'Sub_Context': '',
            'Target':      fuel_target(region, fuel),
            'Source':      str(row.get('Source', 'CER')),
            'Unit':        str(row.get('Unit', 'GJ')),
            'Year':        str(int(row['Year'])),
            'Value':       str(value),
        })
    return pl.DataFrame(rows, schema={c: pl.Utf8 for c in OUTPUT_COLS})


# ── emission builders ─────────────────────────────────────────────────────────

def build_crosswalk_emissions(crosswalk_df: pl.DataFrame, sector: str) -> pl.DataFrame:
    """Filter nir_crosswalk_tables_cims output to the CIMS branches of `sector`."""
    sector_df = crosswalk_df.filter(pl.col('CIMS_Branch').str.contains(rf'\.{sector}'))
    if sector_df.is_empty():
        return empty_df()

    rows = []
    for row in sector_df.to_dicts():
        branch = row['CIMS_Branch']
        meta   = branch_meta(branch)
        rows.append({
            'Branch':      branch,
            'Type':        meta['Type'],
            'Region':      meta['Region'],
            'Sector':      meta['Sector'],
            'Service':     meta['Service'],
            'Technology':  '',
            'Parameter':   'calibration_emissions_total',
            'Context':     '',
            'Sub_Context': '',
            'Target':      '',
            'Source':      str(row.get('Source', 'NIR')),
            'Unit':        str(row.get('Unit', 'tCO2e')),
            'Year':        str(row['Year']),
            'Value':       str(row['Value']),
        })
    return pl.DataFrame(rows, schema={c: pl.Utf8 for c in OUTPUT_COLS})


# AR5 GWP100 factors, the same as the model's emissions_gwp (CH4 28, N2O 265,
# SF6 23,500), to put the per-gas NIR rows in tCO2e like the model's emissions
# and calibration_emissions_total. nir_to_cims labels every gas "tonnes", but
# the NIR gives HFCs and PFCs already in kt CO2e, so their factor is 1.
GWP_AR5: dict[str, float] = {
    'CO2': 1.0, 'CH4': 28.0, 'N2O': 265.0, 'SF6': 23_500.0, 'NF3': 16_100.0,
    'HFCs': 1.0, 'PFCs': 1.0,
}


def build_nir_emissions(nir_df: pl.DataFrame, sector: str) -> pl.DataFrame:
    """Extract per-gas NIR emissions for the CIMS branches of `sector`, in tCO2e (AR5 GWP100).

    Gases without a factor in GWP_AR5 are dropped, with a warning if any are non-zero.
    """
    known_regions = set(REGION_MAP.keys())
    sector_df = nir_df.filter(
        pl.col('CIMS Branch').str.contains(rf'\.{sector}')
        & pl.col('Region').is_in(known_regions)
    )
    if sector_df.is_empty():
        return empty_df()

    unknown = (sector_df.filter(~pl.col('Variable').is_in(list(GWP_AR5))
                                & (pl.col('Value').cast(pl.Float64, strict=False).fill_null(0.0) != 0))
                        .get_column('Variable').unique().sort().to_list())
    if unknown:
        print(f'  WARNING: {sector}: non-zero NIR emissions dropped for gases without a GWP factor: {unknown}')

    rows = []
    for row in sector_df.to_dicts():
        gas = str(row['Variable'])
        if gas not in GWP_AR5:
            continue
        full_region = row['Region']
        abbr        = REGION_MAP[full_region]
        branch      = row['CIMS Branch'].replace(
            f'CIMS.CAN.{full_region}.', f'CIMS.CAN.{abbr}.'
        )
        meta = branch_meta(branch)
        value = row['Value']
        value = 0.0 if value is None else float(value) * GWP_AR5[gas]
        rows.append({
            'Branch':      branch,
            'Type':        meta['Type'],
            'Region':      abbr,
            'Sector':      meta['Sector'],
            'Service':     meta['Service'],
            'Technology':  '',
            'Parameter':   'calibration_emissions_by_type',
            'Context':     gas,
            'Sub_Context': '',
            'Target':      '',
            'Source':      'NIR (tCO2e, AR5 GWP100)',
            'Unit':        'tCO2e',
            'Year':        str(row['Year']),
            'Value':       str(value),
        })
    return pl.DataFrame(rows, schema={c: pl.Utf8 for c in OUTPUT_COLS})
