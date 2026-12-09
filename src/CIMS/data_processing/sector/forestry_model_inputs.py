"""
Extract Forestry model input data and save to CIMS-formatted CSV.

Sources
-------
Fixed structural parameters
    extracted/legacy/fixed-data/forestry/*.csv
    Flattened from wide (2000–2050 year columns) to long format via
    utils/flatten_fixed_data.
    Includes: service_provide, competition, technology, market_share_total,
    lifetime, and the Forestry → {Transport, Heat} service_request rows.
    The split values, technology intensities and Heat 2000 market shares
    in the fixed data are placeholders; they are overwritten at runtime
    (see below).

Technology intensities  (service_request on Forestry technologies)
    source/emission_factors/emission_factors.py — 1/EF (GJ per tCO2e, AR5
    GWP100) of the fuel each technology requests, by year, so that model
    emissions match the NIR tCO2e driver. Blend targets use their fossil
    fuel (Diesel_Transportation → Diesel). Targets with no EF (Electricity)
    keep the fixed-data value.

Transport/Heat split  (service_request Forestry → Transport / Heat)
    source/cer/cer_resd_demand.py × emission factors. Each year's Heat share
    = tCO2e of heat fuels ÷ tCO2e of all Forestry combustion fuels, with
    biofuels counted at their fossil equivalent's EF (they are supplied
    through the diesel/gasoline blends). Annual over CER years; before the
    first CER year the first value is used, after the last CER year the
    average of the latest 4 years.

Heat base-year market shares  (market_share_total, year 2000)
    Same CER × EF basis: each heat technology's share of 2000 heat tCO2e.

Activity demand  (service_provide levels)
    pipeline/source/activity/emissions_drivers.py  (called directly via main())
    Variables used:
      'Forestry'   → total tCO2e (region-level service_request)

    Forestry has no fractional sub-service splits in emissions_drivers;
    the Transport/Heat split is derived from CER (see above).

Energy price multipliers  (price_mult rows)
    source/energy_prices/price_projection.py output (read via energy_prices.load)
    All Forestry energies from the multiplier output flow through directly.

Known data issue: NIR vs RESD/CER forestry energy
-------------------------------------------------
Model energy for Forestry is driven by NIR emissions and is substantially
higher than the CER/RESD calibration energy (AB: ~4x in 2000, ~1.5x in
2020; Canada: ~1.5-2x). This is a difference in how the two sources
allocate off-road diesel between sectors, not a model or emission-factor
error.

- NIR (ECCC economic-sector table, "Forest Resources") estimates fuel by
  who BURNS it: ECCC's off-road model (NONROAD-based: equipment
  populations, hours, load factors) assigns forestry equipment fuel to
  forestry. National off-road fuel is constrained to RESD's total.
- RESD (StatCan; CER vDmd and NRCan CEUD are built from it) records fuel
  by who BUYS it, based on sellers' customer classifications. Logging is
  largely done by contractors who buy diesel through card-locks, retail,
  farm accounts or under other business classifications, so much of that
  fuel is reported under other sectors (mainly agriculture), not forestry.
- Evidence: NIR "Forest Resources" is ~99% CO2 from fuel combustion
  (excludes LULUCF/harvest emissions); RESD agriculture is consistently
  higher than NIR on-farm fuel use (~3.5 Mt CO2e/yr nationally), offsetting
  much of forestry's (and pre-2010 construction's) surplus in NIR. The
  offset is not one-for-one.
- CER forestry energy equals RESD diesel where published, but omits
  forestry gasoline and estimates suppressed years (e.g. AB 2010-2015)
  differently; CER is ~10% below RESD in total. This does not explain the
  NIR gap.

Consequence: Forestry emissions match NIR by construction (1/EF
intensities); Forestry energy will not match CER/RESD at the sector level.
Reconciliation would require reallocating RESD off-road diesel across
forestry, construction and agriculture using NIR sector shares.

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
FIXED_INPUT_DIR = paths.FIXED_DATA / 'forestry'
OUTPUT_DIR      = paths.MODEL_SECTOR / 'forestry'

OUTPUT_COLS = [
    'Branch', 'Type', 'Region', 'Sector', 'Service', 'Technology',
    'Parameter', 'Context', 'Sub_Context', 'Target', 'Source', 'Unit',
    'Year', 'Value',
]

# ── emission factors / CER fuel classification ───────────────────────────────
# Forestry service is tCO2e (NIR driver). Each fuel technology's service_request
# is 1/EF (GJ per tCO2e), so one tCO2e of driver produces one tCO2e of emissions.
GWP = {'CO2': 1.0, 'CH4': 28.0, 'N2O': 265.0}

# Fuels whose CO2 is biogenic (labelled emissions_biomass, not counted)
_BIOGENIC_FUELS = {'Ethanol', 'Biodiesel', 'Black Liquor', 'Solid Biomass',
                   'Renewable Natural Gas', 'SAF', 'Renewable Diesel', 'Renewable Gasoline'}

# Blend targets → fossil fuel whose EF sets the intensity
_BLEND_TO_FUEL = {
    'Diesel_Transportation':   'Diesel',
    'Diesel_Industrial':       'Diesel',
    'Gasoline_Transportation': 'Gasoline',
}

# CER Forestry fuel → (service, fuel whose EF converts its GJ to driver tCO2e).
# Biofuels use their fossil equivalent: they reach the model through the blend
# the Diesel technology requests, whose intensity is 1/EF of fossil diesel.
_CER_FUEL_SERVICE = {
    'Diesel':             ('Transport', 'Diesel'),
    'Biodiesel':          ('Transport', 'Diesel'),
    'Renewable Diesel':   ('Transport', 'Diesel'),
    'Gasoline':           ('Transport', 'Gasoline'),
    'Ethanol':            ('Transport', 'Gasoline'),
    'Light Fuel Oil':     ('Heat', 'Light Fuel Oil'),
    'Heavy Fuel Oil':     ('Heat', 'Heavy Fuel Oil'),
    'Kerosene':           ('Heat', 'Kerosene'),
}
# Left out of the split: feedstock / non-energy, or fuels with no Forestry
# technology in CIMS (LPG, Natural Gas).
_CER_FUEL_IGNORE = {'Lubricants', 'Coke', 'Petroleum Coke', 'Electricity',
                    'LPG', 'Natural Gas'}

SPLIT_TAIL_YEARS = 4   # years averaged for the post-CER split


# ── helpers ───────────────────────────────────────────────────────────────────

# ── emission-factor intensities ──────────────────────────────────────────────

def _load_ef_per_gj() -> dict[tuple[str, int], float]:
    """{(fuel, year): tCO2e per GJ} = Σ gas EF × GWP, all fuels (fossil and bio)."""
    ef = _ef_mod.build_records().to_pandas()
    ef['tco2e'] = ef['value'] * ef['emissions_type'].map(GWP).fillna(0.0)
    per_gj = ef.groupby(['fuel', 'year'])['tco2e'].sum()
    return {(f, int(y)): float(v) for (f, y), v in per_gj.items() if v > 0}


def _intensities(ef_per_gj: dict[tuple[str, int], float]) -> dict[tuple[str, int], float]:
    """{(fuel, year): GJ per tCO2e} = 1/EF, fossil fuels only."""
    return {k: 1.0 / v for k, v in ef_per_gj.items() if k[0] not in _BIOGENIC_FUELS}


def _ef_lookup(table: dict[tuple[str, int], float], fuel: str, year: int) -> float | None:
    """EF for (fuel, year), falling back to the nearest year available for that fuel."""
    if (fuel, year) in table:
        return table[(fuel, year)]
    years = [y for (f, y) in table if f == fuel]
    if not years:
        return None
    return table[(fuel, min(years, key=lambda y: abs(y - year)))]


def _target_fuel(target: str) -> str | None:
    """EF fuel name for a technology's service_request target, or None (no EF, e.g. Electricity)."""
    if not target:
        return None
    if '.Generic Fuels.' in target:
        return target.split('.Generic Fuels.', 1)[1]
    if '.Fuel Blends.' in target:
        return _BLEND_TO_FUEL.get(target.split('.Fuel Blends.', 1)[1])
    return None


def _expand_blank_years(fixed: pl.DataFrame, mask: pl.Expr) -> pl.DataFrame:
    """Expand rows matching `mask` whose Year is blank (one value for all years)
    into annual rows DATA_START..PROJECTION_END, so they can be set year by year.
    collapse_constant_years() re-collapses any that end up constant.
    """
    blank = mask & (pl.col('Year').fill_null('').str.strip_chars() == '')
    to_expand = fixed.filter(blank)
    if to_expand.is_empty():
        return fixed
    years = pl.DataFrame({'Year': [str(y) for y in range(DATA_START, PROJECTION_END + 1)]})
    expanded = to_expand.drop('Year').join(years, how='cross').select(fixed.columns)
    return pl.concat([fixed.filter(~blank), expanded], how='vertical_relaxed')


def _set_values(rows: pl.DataFrame, new_vals: dict[int, str], source: str) -> pl.DataFrame:
    """Overwrite Value (and Source) for the given _row indices."""
    if not new_vals:
        return rows
    upd = pl.DataFrame({
        '_row': pl.Series(list(new_vals.keys()), dtype=pl.UInt32),
        '_new': list(new_vals.values()),
    })
    return (
        rows.join(upd, on='_row', how='left')
        .with_columns(
            pl.coalesce(pl.col('_new'), pl.col('Value')).alias('Value'),
            pl.when(pl.col('_new').is_not_null()).then(pl.lit(source))
              .otherwise(pl.col('Source')).alias('Source'),
        )
        .sort('_row')
        .drop('_new')
    )


def _apply_ef_intensities(fixed: pl.DataFrame, intensities: dict[tuple[str, int], float]) -> pl.DataFrame:
    """Set every Forestry technology fuel service_request to 1/EF of its target fuel, by year."""
    mask = (
        (pl.col('Parameter') == 'service_request')
        & pl.col('Branch').str.contains(r'\.Forestry\.')
        & (pl.col('Technology').fill_null('') != '')
    )
    fixed = _expand_blank_years(fixed, mask)
    rows = fixed.with_row_index('_row')
    techs = rows.filter(mask)
    new_vals: dict[int, str] = {}
    for r in techs.iter_rows(named=True):
        fuel = _target_fuel(r['Target'] or '')
        if fuel is None or not str(r['Year'] or '').strip():
            continue
        val = _ef_lookup(intensities, fuel, int(float(r['Year'])))
        if val is not None:
            new_vals[r['_row']] = f'{val:.6g}'
    print(f'  Set {len(new_vals):,} technology intensity values (1/EF)')
    return _set_values(rows, new_vals, 'emission_factors.py (1/EF, AR5 GWP)').drop('_row')


# ── CER-based Transport/Heat split and Heat base-year shares ─────────────────

def _cer_forestry_tco2e(ef_per_gj: dict[tuple[str, int], float]) -> pd.DataFrame:
    """CER Forestry energy → driver tCO2e by Region, Year, Service, Fuel (fossil-equivalent EFs)."""
    cer = _cer_resd_mod.main()
    cer = cer[cer['Node'].astype(str).str.startswith('.Forestry')].copy()
    cer['Value'] = pd.to_numeric(cer['Value'], errors='coerce').fillna(0.0)
    cer = cer[cer['Value'] != 0]

    unknown = sorted(set(cer['Variable']) - set(_CER_FUEL_SERVICE) - _CER_FUEL_IGNORE)
    if unknown:
        print(f'  ⚠ CER Forestry fuels not classified (left out of split): {unknown}')

    cer = cer[cer['Variable'].isin(_CER_FUEL_SERVICE)]
    cer['Service'] = cer['Variable'].map(lambda f: _CER_FUEL_SERVICE[f][0])
    cer['Year'] = cer['Year'].astype(int)
    cer['EF'] = [
        _ef_lookup(ef_per_gj, _CER_FUEL_SERVICE[f][1], y) or 0.0
        for f, y in zip(cer['Variable'], cer['Year'])
    ]
    cer['tCO2e'] = cer['Value'] * cer['EF']   # GJ × tCO2e/GJ
    return (
        cer.groupby(['Region', 'Year', 'Service', 'Variable'], as_index=False)['tCO2e'].sum()
    )


def _service_split(cer_t: pd.DataFrame) -> dict[str, dict[int, float]]:
    """{region: {year: Heat share}} for CER years, plus a 'tail' value under key -1."""
    out: dict[str, dict[int, float]] = {}
    by = cer_t.groupby(['Region', 'Year', 'Service'])['tCO2e'].sum().unstack(fill_value=0.0)
    for c in ('Transport', 'Heat'):
        if c not in by.columns:
            by[c] = 0.0
    by['total'] = by['Transport'] + by['Heat']
    by = by[by['total'] > 0]
    for region, sub in by.groupby(level='Region'):
        shares = (sub['Heat'] / sub['total']).droplevel('Region').sort_index()
        d = {int(y): float(v) for y, v in shares.items()}
        d[-1] = float(shares.iloc[-SPLIT_TAIL_YEARS:].mean())
        out[str(region)] = d
    return out


def _heat_share_for_year(d: dict[int, float], year: int) -> float:
    years = sorted(y for y in d if y >= 0)
    if year in d:
        return d[year]
    if year < years[0]:
        return d[years[0]]
    if year > years[-1]:
        return d[-1]
    # gap inside the CER range: nearest earlier year
    return d[max(y for y in years if y < year)]


def _apply_service_split(fixed: pl.DataFrame, split: dict[str, dict[int, float]]) -> pl.DataFrame:
    """Overwrite Forestry → Transport/Heat service_request values with the CER-based split."""
    mask = (
        (pl.col('Parameter') == 'service_request')
        & pl.col('Branch').str.ends_with('.Forestry')
        & pl.col('Target').fill_null('').str.contains(r'\.Forestry\.(Transport|Heat)$')
    )
    fixed = _expand_blank_years(fixed, mask)
    rows = fixed.with_row_index('_row')
    req = rows.filter(mask)
    new_vals: dict[int, str] = {}
    missing: set[str] = set()
    for r in req.iter_rows(named=True):
        region = r['Region']
        if region not in split:
            missing.add(region)
            continue
        if not str(r['Year'] or '').strip():
            continue
        heat = _heat_share_for_year(split[region], int(float(r['Year'])))
        val = heat if r['Target'].endswith('.Heat') else 1.0 - heat
        new_vals[r['_row']] = f'{val:.6g}'
    if missing:
        print(f'  ⚠ No CER Forestry data for {sorted(missing)}; fixed-data split kept')
    for region, d in sorted(split.items()):
        print(f'  {region}: Heat share first CER year {d[min(y for y in d if y >= 0)]:.3f}, '
              f'post-CER {d[-1]:.3f}')
    return _set_values(rows, new_vals, 'CER x emission factors').drop('_row')


def _apply_heat_base_shares(fixed: pl.DataFrame, cer_t: pd.DataFrame, base_year: int) -> pl.DataFrame:
    """Set Heat technologies' base-year market_share_total from CER heat tCO2e shares.

    Technologies are matched to CER fuels through their service_request target.
    If a region has no heat fuel in the base year, its mix over all CER years
    is used instead.
    CER heat fuels with no matching technology are reported and left out (the
    remaining shares are renormalised to 1).
    """
    rows = fixed.with_row_index('_row')
    heat = rows.filter(pl.col('Branch').str.ends_with('.Forestry.Heat'))
    tech_fuel = {
        (r['Region'], r['Technology']): _target_fuel(r['Target'] or '')
        for r in heat.filter(pl.col('Parameter') == 'service_request').iter_rows(named=True)
    }
    heat_t = cer_t[cer_t['Service'] == 'Heat']
    base = heat_t[heat_t['Year'] == base_year].groupby(['Region', 'Variable'])['tCO2e'].sum()
    # Regions with no heat fuel in the base year: use the mix over all CER years
    all_years = heat_t.groupby(['Region', 'Variable'])['tCO2e'].sum()
    base_regions = set(base[base > 0].index.get_level_values('Region'))
    fallback = all_years[~all_years.index.get_level_values('Region').isin(base_regions)]
    if not fallback.empty:
        print(f'  No {base_year} heat fuel in CER for '
              f'{sorted(set(fallback.index.get_level_values("Region")))}; using all-year mix')
        base = pd.concat([base[base.index.get_level_values('Region').isin(base_regions)], fallback])

    new_vals: dict[int, str] = {}
    ms_rows = heat.filter(
        (pl.col('Parameter') == 'market_share_total')
        & (pl.col('Year').cast(pl.Float64, strict=False) == base_year)
    )
    for region in ms_rows['Region'].unique().to_list():
        if region not in base.index.get_level_values('Region'):
            continue
        cer_r = base.loc[region]
        fuels_with_tech = {f for (rg, _), f in tech_fuel.items() if rg == region}
        orphan = sorted(set(cer_r.index) - fuels_with_tech)
        if orphan:
            print(f'  ⚠ {region}: CER heat fuels with no Heat technology: {orphan}')
        total = float(cer_r[cer_r.index.isin(fuels_with_tech)].sum())
        if total <= 0:
            continue
        for r in ms_rows.filter(pl.col('Region') == region).iter_rows(named=True):
            fuel = tech_fuel.get((region, r['Technology']))
            share = float(cer_r.get(fuel, 0.0)) / total if fuel else 0.0
            new_vals[r['_row']] = f'{share:.6g}'
    print(f'  Set {len(new_vals):,} Heat base-year market shares from CER')
    return _set_values(rows, new_vals, f'CER {base_year} x emission factors').drop('_row')


def _build_emission_rows(emissions: pl.DataFrame, valid_regions: list[str]) -> pl.DataFrame:
    """
    Build the region-level service_request row from emissions_drivers.

    Forestry has a single top-level tCO2e demand. The sector→Transport/Heat
    split comes from the fixed data rows, overwritten from CER in main().

    Restricted to valid_regions (regions with Forestry fixed structural
    data) so a service_request is never emitted pointing at a
    CIMS.CAN.{Region}.Forestry node that doesn't otherwise exist.

    Returns a DataFrame with one row per (Region, Year) representing the
    region-level service_request pointing to the Forestry sector node.
    """
    return (
        emissions
        .filter(
            (pl.col('Variable') == 'Forestry') &
            pl.col('Region').is_in(valid_regions)
        )
        .select([
            ('CIMS.CAN.' + pl.col('Region')).alias('Branch'),
            pl.lit('Region').alias('Type'),
            pl.col('Region'),
            pl.lit('Forestry').alias('Sector'),
            pl.lit('').alias('Service'),
            pl.lit('').alias('Technology'),
            pl.lit('service_request').alias('Parameter'),
            pl.lit('').alias('Context'),
            pl.lit('').alias('Sub_Context'),
            ('CIMS.CAN.' + pl.col('Region') + pl.lit('.Forestry')).alias('Target'),
            pl.col('Source'),
            pl.lit('tCO2e').alias('Unit'),
            pl.col('Year').cast(pl.String).alias('Year'),
            pl.col('Value').cast(pl.String).alias('Value'),
        ])
    )


def _build_price_mult_rows(multipliers: pl.DataFrame, valid_regions: list[str]) -> pl.DataFrame:
    """
    Build price_mult rows from the energy price multipliers output.

    All Forestry energies flow through directly; the energy name is used
    as the Target so no manual fuel mapping is required.

    price_projection.py writes a Forestry multiplier for every
    CIMS region (with a BC fallback for YT/NT/NU), regardless of whether
    that region has a Forestry sector at all. Restricting to valid_regions
    (regions with Forestry fixed structural data) avoids emitting a
    multiplier_price row for an orphan branch like CIMS.CAN.NU.Forestry.
    """
    return (
        multipliers
        .filter(
            (pl.col('Sector') == 'Forestry') &
            pl.col('Region').is_in(valid_regions)
        )
        .select([
            ('CIMS.CAN.' + pl.col('Region') + '.Forestry').alias('Branch'),
            pl.lit('Sector').alias('Type'),
            pl.col('Region').alias('Region'),
            pl.lit('Forestry').alias('Sector'),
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


def _build_feedstock_rows(emissions: pl.DataFrame, valid_regions: list[str]) -> pl.DataFrame:
    """
    Feedstock service rows for the Forestry sector (CER vFsDmd-CIMS.csv, via
    cer_resd_demand.load_feedstock_demand()), tied to the same 'Forestry'
    tCO2e driver _build_emission_rows() already uses. Restricted to
    valid_regions for the same reason _build_emission_rows() is.
    """
    feedstock_demand = _cer_resd_mod.load_feedstock_demand()
    feedstock_demand = feedstock_demand[feedstock_demand['Node'] == '.Forestry']
    if feedstock_demand.empty:
        return pl.DataFrame()

    driver = (
        emissions
        .filter((pl.col('Variable') == 'Forestry') & pl.col('Region').is_in(valid_regions))
        .with_columns(pl.col('Year').cast(pl.Int64), pl.col('Value').cast(pl.Float64))
    )
    scale_by_region = {
        region: pd.Series(sub['Value'].to_list(), index=sub['Year'].to_list())
        for region, sub in driver.to_pandas().groupby('Region')
    }

    return build_feedstock_rows_all_regions(
        sector_name='Forestry',
        feedstock_demand=feedstock_demand,
        scale_by_region=scale_by_region,
        scale_unit='tCO2e',
    )


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> pl.DataFrame:
    """Assemble forestry model inputs and write one CSV per region."""
    print('=' * 60)
    print('FORESTRY MODEL INPUTS')
    print('=' * 60)

    print('\nFlattening fixed structural data...')
    # The fixed data encodes the full Forestry→Transport→{Diesel,Electric}
    # structure, including the constant service_request of 1 from the
    # Forestry sector node to its Transport sub-service.
    fixed = read_fixed_data_folder(FIXED_INPUT_DIR)
    print(f'  Rows: {len(fixed):,}')

    valid_regions = fixed['Region'].drop_nulls().unique().to_list()
    print(f'  Regions with Forestry fixed data: {sorted(valid_regions)}')

    print('Building emission rows...')
    emissions = (
        _emissions_mod.main()
        .filter(pl.col('Variable').str.starts_with('Forestry'))
    )
    total_emissions = _build_emission_rows(emissions, valid_regions)
    print(f'  Rows: {len(total_emissions):,}')

    print('Building energy price multiplier rows...')
    multipliers = pl.from_pandas(_energy_price_mod.load_multipliers())
    price_rows = _build_price_mult_rows(multipliers, valid_regions)
    print(f'  Rows: {len(price_rows):,}')

    print('Building feedstock rows...')
    feedstock_rows = _build_feedstock_rows(emissions, valid_regions)
    print(f'  Rows: {len(feedstock_rows):,}')

    print('Combining...')
    fixed_str = fixed.cast(pl.String)

    print('Setting technology intensities from model emission factors (1/EF)...')
    ef_per_gj = _load_ef_per_gj()
    fixed_str = _apply_ef_intensities(fixed_str, _intensities(ef_per_gj))

    print('Setting Transport/Heat split and Heat base-year shares from CER...')
    cer_t = _cer_forestry_tco2e(ef_per_gj)
    fixed_str = _apply_service_split(fixed_str, _service_split(cer_t))
    fixed_str = _apply_heat_base_shares(fixed_str, cer_t, DATA_START)

    _for_branch       = pl.col('Branch').str.ends_with('.Forestry')
    _transport_branch = pl.col('Branch').str.ends_with('.Forestry.Transport')
    _heat_branch      = pl.col('Branch').str.ends_with('.Forestry.Heat')
    _header_params    = pl.col('Parameter').is_in(['service_provide', 'competition'])

    fixed_for_header       = fixed_str.filter(_for_branch & _header_params)
    fixed_for_tail         = fixed_str.filter(_for_branch & ~_header_params)
    fixed_transport_header = fixed_str.filter(_transport_branch & _header_params)
    fixed_transport_tail   = fixed_str.filter(_transport_branch & ~_header_params)
    fixed_heat_header      = fixed_str.filter(_heat_branch & _header_params)
    fixed_heat_tail        = fixed_str.filter(_heat_branch & ~_header_params)
    fixed_rest             = fixed_str.filter(~_for_branch & ~_transport_branch & ~_heat_branch)

    output = (
        pl.concat(
            [total_emissions, fixed_for_header, price_rows, feedstock_rows,
             fixed_for_tail, fixed_transport_header, fixed_transport_tail,
             fixed_heat_header, fixed_heat_tail, fixed_rest],
            how='diagonal_relaxed',
        )
        .select(OUTPUT_COLS)
    )

    regions = write_per_region_csvs(output, OUTPUT_DIR, 'forestry', collapse_years=True, finalise_currency=True)

    print(f'\n✅ Forestry model inputs complete')
    print(f'   Total rows:  {len(output):,}')
    print(f'   Files:       {len(regions)} (one per region)')

    return output


if __name__ == '__main__':
    main()
