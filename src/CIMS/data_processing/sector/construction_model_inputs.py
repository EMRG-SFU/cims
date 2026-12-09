"""
Extract Construction model input data and save to CIMS-formatted CSV.

Sources
-------
Fixed structural parameters
    extracted/legacy/fixed-data/construction/*.csv
    Flattened from wide (2000–2050 year columns) to long format via
    utils/flatten_fixed_data.
    Includes: service_provide, competition, technology, market_share_total,
    lifetime, and the Construction → {Transport, Heat} service_request rows
    (values overwritten at runtime; see Transport / Heat split below).

Activity demand  (service_provide levels)
    pipeline/source/activity/emissions_drivers.py  (called directly via main())
    Variables used:
      'Construction'   → total tCO2e (region-level service_request)

Technology intensities  (service_request on construction technologies)
    source/emission_factors/emission_factors.py — 1/EF (GJ per tCO2e, AR5 GWP100) for
    each fuel a technology requests, by year, overwriting the fixed-data value so
    that model emissions match the NIR tCO2e driver. Blend targets use their fossil
    fuel (Diesel_Transportation → Diesel). Targets with no EF (Electricity) keep the
    fixed-data value.

Transport / Heat split  (service_request from Construction to its services)
    Each service's share of construction tCO2e, from CER construction energy
    (raw_data/cer/cer_demand_data_update/vDmd-CIMS.csv: Off-Road → Transport;
    Process Heat, Other Substitutables → Heat) × emission_factors.py. Annual for every
    CER year; after the last CER year, the average of the last 4 CER years. Overwrites
    the fixed-data values and updates automatically when CER adds years.

Energy price multipliers  (price_mult rows)
    source/energy_prices/price_projection.py output (read via energy_prices.load)
    All Construction energies from the multiplier output flow through directly.

Known data issue: NIR vs RESD/CER construction energy
-----------------------------------------------------
Model energy for Construction is driven by NIR emissions and does not
match CER/RESD calibration energy. The gap changes sign over time:
NIR is higher before ~2010 and lower after ~2015 (AB: NIR/RESD ~1.3 in
2000, ~0.6 in 2020-2023; Canada: ~2.2 in 2000, ~1.0 by 2020). This
reflects differences between the sources, not a model or emission-factor
error.

- NIR (ECCC economic-sector table, "Construction") estimates off-road fuel
  by who BURNS it: ECCC's off-road model assigns construction equipment
  fuel to construction. National off-road fuel is constrained to RESD's
  total.
- RESD (StatCan; CER vDmd and NRCan CEUD are built from it) records fuel
  by who BUYS it, based on sellers' customer classifications.
- Pre-2010 (NIR higher): same mechanism as Forestry. Construction
  equipment fuel bought by rental firms, municipalities, oil and gas site
  contractors, farmers etc. is reported in RESD under other sectors.
  The effect is smaller than for Forestry because specialty trade
  contractors are themselves classified as construction.
- Post-2015 (RESD higher): cause not confirmed. Candidates: (1) diesel for
  construction firms' on-road vehicles bought on construction accounts,
  which NIR assigns to on-road transport; (2) a classification change in
  RESD/CER around 2015 (construction heat fuels, mainly natural gas and
  LPG, rise sharply from then); (3) NIR's off-road model understating
  recent construction equipment activity.

Consequence: Construction emissions match NIR by construction (1/EF
intensities); energy will not match CER/RESD at the sector level, with
the model above CER early in the period and ~25-40% below in recent
years. Reconciliation would require reallocating RESD off-road diesel
across construction, forestry and agriculture using NIR sector shares.

Output columns
--------------
Branch, Type, Region, Sector, Service, Technology, Parameter,
Context, Sub_Context, Target, Source, Unit, Year, Value
"""


import pandas as pd
import polars as pl

# ── path setup ────────────────────────────────────────────────────────────────
from CIMS.data_processing.utils.flatten_fixed_data import read_fixed_data_folder

import CIMS.data_processing.source.activity.emissions_drivers as _emissions_mod

import CIMS.data_processing.source.energy_prices.load as _energy_price_mod

import CIMS.data_processing.source.cer.cer_resd_demand as _cer_resd_mod

from CIMS.data_processing.common import paths
from CIMS.data_processing.utils.output_builder import write_per_region_csvs
import CIMS.data_processing.source.emission_factors.emission_factors as _ef_mod

from CIMS.data_processing.utils.controls_conversions import DATA_START, PROJECTION_END, LAST_DATA_YEAR
from CIMS.data_processing.utils.feedstock_demand import build_feedstock_rows_all_regions

# ── configuration ─────────────────────────────────────────────────────────────
FIXED_INPUT_DIR = paths.FIXED_DATA / 'construction'
OUTPUT_DIR      = paths.MODEL_SECTOR / 'construction'

OUTPUT_COLS = [
    'Branch', 'Type', 'Region', 'Sector', 'Service', 'Technology',
    'Parameter', 'Context', 'Sub_Context', 'Target', 'Source', 'Unit',
    'Year', 'Value',
]

# ── technology intensities from model emission factors ───────────────────────
# Construction service is tCO2e (NIR driver). Each fuel technology's service_request
# is set to 1/EF (GJ per tCO2e) so one tCO2e of driver produces one tCO2e of
# emissions. EFs come from emission_factors.build_records() — the same factors
# written to fuels_cims.csv — combined with AR5 GWP100.
GWP = {'CO2': 1.0, 'CH4': 28.0, 'N2O': 265.0}

# Fuels whose CO2 is biogenic (labelled emissions_biomass, not counted)
_BIOGENIC_FUELS = {'Ethanol', 'Biodiesel', 'Black Liquor', 'Solid Biomass',
                   'Renewable Natural Gas', 'SAF', 'Renewable Diesel', 'Renewable Gasoline'}

# ── Transport / Heat split from CER construction energy ──────────────────────
CER_DMD_FILE = paths.EXTRACTED / 'gov-can/cer/demand-data-update/vDmd-CIMS.csv'

_ENDUSE_TO_SERVICE = {
    'off-road':             'Transport',
    'process heat':         'Heat',
    'other substitutables': 'Heat',
}

# CER fuel name → emission_factors.py fuel name
_CER_FUEL_TO_EF = {
    'Diesel': 'Diesel', 'Biodiesel': 'Biodiesel', 'HDRD': 'Renewable Diesel',
    'Gasoline': 'Gasoline', 'Natural Gas': 'Natural Gas', 'LPG': 'LPG',
    'Light Fuel Oil': 'Light Fuel Oil', 'Kerosene': 'Kerosene', 'Heavy Fuel Oil': 'Heavy Fuel Oil',
}

# CER Area → CIMS region code
_AREA_TO_REGION = {
    'British Columbia': 'BC', 'Alberta': 'AB', 'Saskatchewan': 'SK', 'Manitoba': 'MB',
    'Ontario': 'ON', 'Quebec': 'QC', 'New Brunswick': 'NB', 'Nova Scotia': 'NS',
    'Prince Edward Island': 'PE', 'Newfoundland': 'NL', 'Newfoundland and Labrador': 'NL',
    'Yukon Territory': 'YT', 'Yukon': 'YT', 'Northwest Territory': 'NT',
    'Northwest Territories': 'NT', 'Nunavut': 'NU',
}

SPLIT_PROJECTION_AVG_N = 4   # last N CER years averaged for post-CER years

# Blend targets → fossil fuel whose EF sets the intensity
_BLEND_TO_FUEL = {
    'Diesel_Transportation':   'Diesel',
    'Diesel_Industrial':       'Diesel',
    'Gasoline_Transportation': 'Gasoline',
}


# ── helpers ───────────────────────────────────────────────────────────────────

def _load_ef_intensities(ef_records: pd.DataFrame | None = None) -> dict[tuple[str, int], float]:
    """{(fuel, year): GJ per tCO2e} = 1 / (Σ gas EF × GWP), fossil fuels only."""
    ef = _ef_mod.build_records().to_pandas() if ef_records is None else ef_records
    ef = ef[~ef['fuel'].isin(_BIOGENIC_FUELS)].copy()
    ef['tco2e'] = ef['value'] * ef['emissions_type'].map(GWP).fillna(0.0)
    per_gj = ef.groupby(['fuel', 'year'])['tco2e'].sum()
    return {(f, int(y)): 1.0 / v for (f, y), v in per_gj.items() if v > 0}


def _target_fuel(target: str) -> str | None:
    """EF fuel name for a technology's service_request target, or None (no EF, e.g. Electricity)."""
    if not target:
        return None
    if '.Generic Fuels.' in target:
        return target.split('.Generic Fuels.', 1)[1]
    if '.Fuel Blends.' in target:
        return _BLEND_TO_FUEL.get(target.split('.Fuel Blends.', 1)[1])
    return None


def _apply_ef_intensities(fixed: pl.DataFrame, intensities: dict[tuple[str, int], float]) -> pl.DataFrame:
    """Overwrite construction technology service_request values with 1/EF for each year.

    Applies to technology rows whose target is a fuel with an emission factor.
    Rows with no EF (e.g. Electric → Electricity) keep their fixed-data value.
    """
    is_tech_fuel_request = (
        (pl.col('Parameter') == 'service_request')
        & pl.col('Branch').str.contains(r'\.Construction\.')
        & (pl.col('Technology').fill_null('') != '')
    )
    rows = fixed.with_row_index('_row')
    targets = rows.filter(is_tech_fuel_request)

    new_vals: dict[int, str] = {}
    for r in targets.iter_rows(named=True):
        fuel = _target_fuel(r['Target'] or '')
        if fuel is None or not str(r['Year'] or '').strip():
            continue
        val = intensities.get((fuel, int(float(r['Year']))))
        if val is not None:
            new_vals[r['_row']] = f'{val:.6g}'

    if not new_vals:
        return fixed
    idx = pl.Series('_row', list(new_vals.keys()), dtype=pl.UInt32)
    upd = pl.DataFrame({'_row': idx, '_new': list(new_vals.values())})
    out = (
        rows.join(upd, on='_row', how='left')
        .with_columns(
            pl.coalesce(pl.col('_new'), pl.col('Value')).alias('Value'),
            pl.when(pl.col('_new').is_not_null())
              .then(pl.lit('emission_factors.py (1/EF, AR5 GWP)'))
              .otherwise(pl.col('Source')).alias('Source'),
        )
        .sort('_row')
        .drop(['_row', '_new'])
    )
    print(f'  Set {len(new_vals):,} technology intensity values from model emission factors')
    return out


def _load_service_split(ef_records: pd.DataFrame) -> dict[tuple[str, str, int], float]:
    """{(region, service, year): share} from CER construction energy × model EFs.

    Service tCO2e = Σ fuel GJ × fuel tCO2e/GJ (AR5 GWP; biogenic CO2 excluded).
    Heat share = Heat tCO2e / (Transport + Heat tCO2e). Annual for every CER year;
    after the last CER year, the average of the last SPLIT_PROJECTION_AVG_N CER years;
    before the first CER year, the first year.
    """
    # CER construction energy (TJ → GJ) by region, service, EF fuel, year
    cer = pd.read_csv(CER_DMD_FILE, sep=';', usecols=['Area', 'Sector', 'Enduse', 'Fuel', 'Year', 'Data'])
    cer = cer[(cer['Sector'].str.strip() == 'Construction') & (cer['Data'] != 0)].copy()
    cer['Service'] = cer['Enduse'].str.strip().str.lower().map(_ENDUSE_TO_SERVICE)
    cer['Region']  = cer['Area'].str.strip().map(_AREA_TO_REGION)
    cer['EF_Fuel'] = cer['Fuel'].str.strip().map(_CER_FUEL_TO_EF)
    unmapped = cer[cer[['Service', 'Region', 'EF_Fuel']].isna().any(axis=1)]
    if not unmapped.empty:
        print('  Warning: CER construction rows not mapped (excluded from split):')
        print(unmapped.groupby(['Area', 'Enduse', 'Fuel'])['Data'].sum().to_string())
    cer = cer.dropna(subset=['Service', 'Region', 'EF_Fuel'])
    cer['GJ'] = cer['Data'] * 1000.0

    # tCO2e per GJ by fuel and year (biogenic CO2 excluded)
    ef = ef_records[ef_records['fuel'].isin(set(_CER_FUEL_TO_EF.values()))].copy()
    gwp = ef['emissions_type'].map(GWP).fillna(0.0)
    gwp[(ef['fuel'].isin(_BIOGENIC_FUELS)) & (ef['emissions_type'] == 'CO2')] = 0.0
    ef['tco2e_per_gj'] = ef['value'] * gwp
    factors = (ef.groupby(['fuel', 'year'], as_index=False)['tco2e_per_gj'].sum()
                 .rename(columns={'fuel': 'EF_Fuel', 'year': 'Year'}))

    merged = cer.merge(factors, on=['EF_Fuel', 'Year'], how='left')
    merged['tCO2e'] = merged['GJ'] * merged['tco2e_per_gj'].fillna(0.0)
    wide = (merged.pivot_table(index=['Region', 'Year'], columns='Service', values='tCO2e',
                               aggfunc='sum', fill_value=0.0)
                  .reindex(columns=['Transport', 'Heat'], fill_value=0.0).reset_index())
    total = wide['Transport'] + wide['Heat']
    wide = wide[total > 0].copy()
    wide['Heat_share'] = wide['Heat'] / (wide['Transport'] + wide['Heat'])

    shares: dict[tuple[str, str, int], float] = {}
    for region, g in wide.groupby('Region'):
        g = g.sort_values('Year')
        heat = dict(zip(g['Year'].astype(int), g['Heat_share']))
        first, last = min(heat), max(heat)
        proj = g.tail(SPLIT_PROJECTION_AVG_N)['Heat_share'].mean()
        for y in range(DATA_START, PROJECTION_END + 1):
            if y in heat:
                h = heat[y]
            elif y > last:
                h = proj
            elif y < first:
                h = heat[first]
            else:   # gap inside the CER years — nearest earlier year
                h = heat[max(k for k in heat if k < y)]
            shares[(region, 'Heat', y)] = float(h)
            shares[(region, 'Transport', y)] = 1.0 - float(h)
    return shares


def _apply_service_split(fixed: pl.DataFrame, shares: dict[tuple[str, str, int], float]) -> pl.DataFrame:
    """Overwrite the Construction → Transport / Heat service_request rows with CER shares."""
    is_split_row = (
        (pl.col('Parameter') == 'service_request')
        & pl.col('Branch').str.ends_with('.Construction')
        & pl.col('Target').fill_null('').str.contains(r'\.Construction\.(Transport|Heat)$')
    )
    rows = fixed.with_row_index('_row')
    new_vals: dict[int, str] = {}
    for r in rows.filter(is_split_row).iter_rows(named=True):
        if not str(r['Year'] or '').strip():
            continue
        service = r['Target'].rsplit('.', 1)[1]
        val = shares.get((r['Region'], service, int(float(r['Year']))))
        if val is not None:
            new_vals[r['_row']] = f'{val:.6g}'

    if not new_vals:
        return fixed
    upd = pl.DataFrame({'_row': pl.Series(list(new_vals.keys()), dtype=pl.UInt32),
                        '_new': list(new_vals.values())})
    out = (
        rows.join(upd, on='_row', how='left')
        .with_columns(
            pl.coalesce(pl.col('_new'), pl.col('Value')).alias('Value'),
            pl.when(pl.col('_new').is_not_null())
              .then(pl.lit('CER vDmd x emission_factors.py'))
              .otherwise(pl.col('Source')).alias('Source'),
        )
        .sort('_row')
        .drop(['_row', '_new'])
    )
    print(f'  Set {len(new_vals):,} Transport/Heat split values from CER')
    return out


def _build_emission_rows(emissions: pl.DataFrame) -> pl.DataFrame:
    """
    Build the region-level service_request row from emissions_drivers.

    Construction has a single top-level tCO2e demand. The sector→Transport
    passthrough (service_request value=1) is a fixed structural parameter
    already present in the fixed data, so it is not produced here.

    Returns a DataFrame with one row per (Region, Year) representing the
    region-level service_request pointing to the Construction sector node.
    """
    return (
        emissions
        .filter(pl.col('Variable') == 'Construction')
        .select([
            ('CIMS.CAN.' + pl.col('Region')).alias('Branch'),
            pl.lit('Region').alias('Type'),
            pl.col('Region'),
            pl.lit('Construction').alias('Sector'),
            pl.lit('').alias('Service'),
            pl.lit('').alias('Technology'),
            pl.lit('service_request').alias('Parameter'),
            pl.lit('').alias('Context'),
            pl.lit('').alias('Sub_Context'),
            ('CIMS.CAN.' + pl.col('Region') + pl.lit('.Construction')).alias('Target'),
            pl.col('Source'),
            pl.lit('tCO2e').alias('Unit'),
            pl.col('Year').cast(pl.String).alias('Year'),
            pl.col('Value').cast(pl.String).alias('Value'),
        ])
    )


def _build_price_mult_rows(multipliers: pl.DataFrame) -> pl.DataFrame:
    """
    Build price_mult rows from the energy price multipliers output.

    All Construction energies flow through directly; the energy name is used
    as the Target so no manual fuel mapping is required.
    """
    return (
        multipliers
        .filter(pl.col('Sector') == 'Construction')
        .select([
            ('CIMS.CAN.' + pl.col('Region') + '.Construction').alias('Branch'),
            pl.lit('Sector').alias('Type'),
            pl.col('Region').alias('Region'),
            pl.lit('Construction').alias('Sector'),
            pl.lit('').alias('Service'),
            pl.lit('').alias('Technology'),
            pl.lit('multiplier_price').alias('Parameter'),
            pl.lit('').alias('Context'),
            pl.lit('').alias('Sub_Context'),
            pl.when(pl.col('Energy').is_in([
                'Electricity', 'Biodiesel',
                'Ethanol', 'Hydrogen',
            ]))
            .then(pl.lit('CIMS.CAN.') + pl.col('Region') + pl.lit('.') + pl.col('Energy'))
            .otherwise(pl.lit('CIMS.Generic Fuels.') + pl.col('Energy'))
            .alias('Target'),
            pl.col('Source').alias('Source'),
            pl.lit('').alias('Unit'),
            pl.col('Year').cast(pl.String).alias('Year'),
            pl.col('Multiplier').cast(pl.String).alias('Value'),
        ])
    )


def _build_feedstock_rows(emissions: pl.DataFrame) -> pl.DataFrame:
    """
    Feedstock service rows for the Construction sector (CER vFsDmd-CIMS.csv,
    via cer_resd_demand.load_feedstock_demand()), tied to the same
    'Construction' tCO2e driver _build_emission_rows() already uses.
    """
    feedstock_demand = _cer_resd_mod.load_feedstock_demand()
    feedstock_demand = feedstock_demand[feedstock_demand['Node'] == '.Construction']
    if feedstock_demand.empty:
        return pl.DataFrame()

    driver = emissions.filter(pl.col('Variable') == 'Construction').with_columns(
        pl.col('Year').cast(pl.Int64), pl.col('Value').cast(pl.Float64)
    )
    scale_by_region = {
        region: pd.Series(sub['Value'].to_list(), index=sub['Year'].to_list())
        for region, sub in driver.to_pandas().groupby('Region')
    }

    return build_feedstock_rows_all_regions(
        sector_name='Construction',
        feedstock_demand=feedstock_demand,
        scale_by_region=scale_by_region,
        scale_unit='tCO2e',
    )


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> pl.DataFrame:
    """Assemble construction model inputs and write one CSV per region."""
    print('=' * 60)
    print('CONSTRUCTION MODEL INPUTS')
    print('=' * 60)

    print('\nFlattening fixed structural data...')
    # The fixed data encodes the full Construction→Transport→{Diesel,Electric}
    # structure, including the constant service_request of 1 from the
    # Construction sector node to its Transport sub-service.
    fixed = read_fixed_data_folder(FIXED_INPUT_DIR)
    print(f'  Rows: {len(fixed):,}')

    print('Building emission rows...')
    emissions = (
        _emissions_mod.main()
        .filter(pl.col('Variable').str.starts_with('Construction'))
    )
    total_emissions = _build_emission_rows(emissions)
    print(f'  Rows: {len(total_emissions):,}')

    print('Building energy price multiplier rows...')
    multipliers = pl.from_pandas(_energy_price_mod.load_multipliers())
    price_rows = _build_price_mult_rows(multipliers)
    print(f'  Rows: {len(price_rows):,}')

    print('Building feedstock rows...')
    feedstock_rows = _build_feedstock_rows(emissions)
    print(f'  Rows: {len(feedstock_rows):,}')

    print('Combining...')
    fixed_str = fixed.cast(pl.String)

    ef_records = _ef_mod.build_records().to_pandas()

    print('Setting technology intensities from model emission factors (1/EF)...')
    fixed_str = _apply_ef_intensities(fixed_str, _load_ef_intensities(ef_records))

    print('Setting Transport/Heat split from CER construction energy...')
    fixed_str = _apply_service_split(fixed_str, _load_service_split(ef_records))
    _con_branch       = pl.col('Branch').str.ends_with('.Construction')
    _transport_branch = pl.col('Branch').str.ends_with('.Construction.Transport')
    _header_params    = pl.col('Parameter').is_in(['service_provide', 'competition'])

    fixed_con_header       = fixed_str.filter(_con_branch & _header_params)
    fixed_con_tail         = fixed_str.filter(_con_branch & ~_header_params)
    fixed_transport_header = fixed_str.filter(_transport_branch & _header_params)
    fixed_transport_tail   = fixed_str.filter(_transport_branch & ~_header_params)
    fixed_rest             = fixed_str.filter(~_con_branch & ~_transport_branch)

    output = (
        pl.concat(
            [total_emissions, fixed_con_header, price_rows, feedstock_rows,
             fixed_con_tail, fixed_transport_header, fixed_transport_tail, fixed_rest],
            how='diagonal_relaxed',
        )
        .select(OUTPUT_COLS)
    )

    regions = write_per_region_csvs(output, OUTPUT_DIR, 'construction', collapse_years=True, finalise_currency=True)

    print(f'\n✅ Construction model inputs complete')
    print(f'   Total rows:  {len(output):,}')
    print(f'   Files:       {len(regions)} (one per region)')

    return output


if __name__ == '__main__':
    main()
