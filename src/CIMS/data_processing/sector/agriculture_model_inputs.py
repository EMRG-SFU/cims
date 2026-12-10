"""
Extract Agriculture model input data and save to CIMS-formatted CSV.

Sources
-------
Fixed structural parameters
    extracted/legacy/fixed-data/agriculture/*.csv
    Flattened from wide (2000–2050 year columns) to long format via
    utils/flatten_fixed_data.

Activity demand  (service_provide levels)
    processed/activity/emissions-drivers.csv
    Produced by pipeline/source/activity/emissions_drivers.py.
    Variables used:
      'Agriculture'                                          → total tCO2e
      'Agriculture.Heat'                                     → fraction of total
      'Agriculture.Process.Soils'                            → fraction of total
      'Agriculture.Process.Enteric Fermentation and Manure Management'
                                                             → fraction of total
    Regions where the Heat, Soils, or Enteric share is 0% (or blank) for the
    entire 2000–2100 series are dropped (drop_zero_activity_regions) for that
    sub-share — e.g. a region with no livestock gets no Enteric
    service_request.

Energy-based service demand  (Process -> Heat, Electric Equipment; tractor vkm)
    CER RESD agriculture fuel demand (cer_resd_demand.py), years DATA_START to
    LAST_DATA_YEAR['cer'], held flat at the mean of the last HOLD_YEARS years after.
      Heat               GJ heat delivered per tCO2e = sum(stationary fuel GJ x efficiency)
                         / Agriculture tCO2e.  Stationary fuels kept at CER volumes.
      Electric Equipment GJ electricity per tCO2e = CER electricity / Agriculture tCO2e.
      Tractors           vkm target = (NIR On Farm Fuel Use - CER stationary emissions)
                         / CER tCO2 per vkm.  The livestock and tillage techs' Tractors
                         service_request coefficients are scaled each year by one factor
                         so that, at base-year market shares, tractor vkm = target.
    Applies to every region; the run stops if a region's fixed data is missing the
    techs or nodes listed in REQUIRED_TECHS, or still has the old heat intensities.
    Net effect: On Farm Fuel Use matches NIR; diesel and gasoline are the residual
    (expected to sit below CER: contractor fuel reported under agriculture in RESD).

Tillage emission factors  (Soils tillage techs, N2O)
    extracted/gov-can/statcan/tillage/3210016201-eng.csv (StatCan Table 32-10-0162-01).
    Each year the tillage N2O factors are scaled so that, at that year's Census
    tillage mix, they average to the same level as at the 2001 mix.  The Soils
    activity is NIR Soils tCO2e, which already includes real tillage changes, so
    this stops the shift to zero tillage being counted twice.  Interpolated
    between Census years, held after 2021; territories use Canada.

Energy price multipliers  (price_mult rows)
    processed/energy-prices/energy-price-multipliers.csv
    Produced by source/energy_prices/price_projection.py.
    Energies applied: Diesel, Natural Gas, Electricity, Hydrogen.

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
from CIMS.data_processing.utils.controls_conversions import DATA_START, PROJECTION_END, LAST_DATA_YEAR
from CIMS.data_processing.utils.output_builder import write_per_region_csvs
from CIMS.data_processing.utils.drop_zero_activity import drop_zero_activity_regions
from CIMS.data_processing.utils.feedstock_demand import build_feedstock_rows_all_regions
from CIMS.data_processing.source.stats_can.census_tillage import (
    TILLAGE_TECHS, census_tillage_shares, last_census_year)

# ── configuration ─────────────────────────────────────────────────────────────
FIXED_INPUT_DIR = paths.FIXED_DATA / 'agriculture'
OUTPUT_DIR      = paths.MODEL_SECTOR / 'agriculture'

# Approximate CO2 emission factors (t CO2 / GJ).  Replace with the factors on
# the CIMS fuel nodes so On Farm Fuel Use matches NIR exactly.
EMISSION_FACTORS = {
    'Diesel': 0.0707, 'Gasoline': 0.0677, 'Natural Gas': 0.0497, 'LPG': 0.0610,
    'Light Fuel Oil': 0.0707, 'Kerosene': 0.0680, 'Heavy Fuel Oil': 0.0740,
}
# Heat delivered per GJ fuel = 1 / service_request of the heat techs in fixed data.
# Kerosene and HFO are served by the 'Std fueled by oil' tech.
HEAT_EFFICIENCY = {
    'Natural Gas': 1 / 1.25, 'LPG': 1 / 1.25,
    'Light Fuel Oil': 1 / 1.30, 'Kerosene': 1 / 1.30, 'Heavy Fuel Oil': 1 / 1.30,
}
# Tractor fuel groups (energy incl. bio components) and GJ per vkm (Diesel Std, Gasoline Std).
MOBILE_FUELS = {
    'Diesel':   ['Diesel', 'Biodiesel', 'Renewable Diesel'],
    'Gasoline': ['Gasoline', 'Ethanol'],
}
MOBILE_GJ_PER_VKM = {'Diesel': 0.006195536, 'Gasoline': 0.0074346}
# Every region's fixed data must contain these (Branch suffix, Technology) pairs
# for the energy-based drivers to work.  _validate_fixed_data() stops the run
# and lists what is missing if any region is incomplete.
REQUIRED_TECHS = [
    ('.Agriculture.Heat', 'Std fueled by NG'),
    ('.Agriculture.Heat', 'Std fueled by LPG'),
    ('.Agriculture.Heat', 'Std fueled by oil'),
    ('.Agriculture.Tractors', 'Diesel Std'),
    ('.Agriculture.Tractors', 'Gasoline Std'),
    ('.Agriculture.Electric Equipment', 'Electric Equipment'),
]
# Heat intensities above this are the old unit error (5.32 GJ fuel per GJ heat).
MAX_HEAT_INTENSITY = 2.0
# Fallback tCO2 per vkm (base-year diesel/gasoline mix) for a region with no CER
# diesel or gasoline.
DEFAULT_TCO2_PER_VKM = 0.75 * 0.006195536 * 0.0707 + 0.25 * 0.0074346 * 0.0677

HOLD_YEARS = 5   # years averaged to hold coefficients flat after the last CER year

CENSUS_BASE_YEAR = 2001   # fixed-data tillage shares and emission factors are set at this mix

_TRACTORS_SUFFIX = '.Agriculture.Tractors'
_ENTERIC_SUFFIX  = '.Agriculture.Process.Enteric Fermentation and Manure Management'
_SOILS_SUFFIX    = '.Agriculture.Process.Soils'

OUTPUT_COLS = [
    'Branch', 'Type', 'Region', 'Sector', 'Service', 'Technology',
    'Parameter', 'Context', 'Sub_Context', 'Target', 'Source', 'Unit',
    'Year', 'Value',
]



# ── helpers ───────────────────────────────────────────────────────────────────

def _build_emission_rows(emissions: pl.DataFrame):
    """
    Build service_provide emission rows from the emissions_drivers output.

    The four agriculture variables in emissions_drivers are:
      'Agriculture'         tCO2e  – total agriculture emissions (absolute)
      'Agriculture.Heat'    %(fraction 0–1)
      'Agriculture.Process.Soils'         %
      'Agriculture.Process.Enteric ...'   %

    Returns (total, shares, wide, service_rows_fn) where:
      total  = Agriculture tCO2e row
      shares = Process -> Soils and Process -> Enteric rows
      wide   = per Region/Year table of totals and shares (used for energy rows)
    """
    _SOILS   = 'Agriculture.Process.Soils'
    _ENTERIC = 'Agriculture.Process.Enteric Fermentation and Manure Management'

    # Preserve Source per (Region, Year) before pivoting drops it
    source_map = (
        emissions
        .filter(pl.col('Variable') == 'Agriculture')
        .select(['Region', 'Year', 'Source'])
    )

    wide = (
        emissions
        .filter(pl.col('Variable').is_in(['Agriculture', 'Agriculture.Heat', _SOILS, _ENTERIC]))
        .select(['Region', 'Year', 'Variable', 'Value'])
        .pivot(index=['Region', 'Year'], on='Variable', values='Value')
        .with_columns([
            (pl.col('Agriculture') * pl.col(_SOILS).fill_null(0)).alias('soils_tco2e'),
            (pl.col('Agriculture') * pl.col(_ENTERIC).fill_null(0)).alias('enteric_tco2e'),
            (pl.col(_SOILS).fill_null(0) + pl.col(_ENTERIC).fill_null(0)).alias('process_pct'),
        ])
        .with_columns(
            (pl.col('soils_tco2e') + pl.col('enteric_tco2e')).alias('process_tco2e'),
        )
        .join(source_map, on=['Region', 'Year'], how='left')
    )

    def _service_rows(
        branch_suffix: str,
        target_suffix: str,
        value_col: str,
        df: pl.DataFrame | None = None,
        unit: str = 'tCO2e',
    ) -> pl.DataFrame:
        df = drop_zero_activity_regions(wide if df is None else df, value_col=value_col)
        return df.select([
            ('CIMS.CAN.' + pl.col('Region') + '.' + pl.lit(branch_suffix)).alias('Branch'),
            pl.lit('Service').alias('Type'),
            pl.col('Region'),
            pl.lit('Agriculture').alias('Sector'),
            pl.lit('Process').alias('Service'),
            pl.lit('').alias('Technology'),
            pl.lit('service_request').alias('Parameter'),
            pl.lit('').alias('Context'),
            pl.lit('').alias('Sub_Context'),
            ('CIMS.CAN.' + pl.col('Region') + '.' + pl.lit(target_suffix)).alias('Target'),
            pl.col('Source'),
            pl.lit(unit).alias('Unit'),
            pl.col('Year').cast(pl.String).alias('Year'),
            pl.col(value_col).cast(pl.String).alias('Value'),
        ])

    total = wide.select([
        ('CIMS.CAN.' + pl.col('Region')).alias('Branch'),
        pl.lit('Region').alias('Type'),
        pl.col('Region'),
        pl.lit('Agriculture').alias('Sector'),
        pl.lit('').alias('Service'),
        pl.lit('').alias('Technology'),
        pl.lit('service_request').alias('Parameter'),
        pl.lit('').alias('Context'),
        pl.lit('').alias('Sub_Context'),
        ('CIMS.CAN.' + pl.col('Region') + pl.lit('.Agriculture')).alias('Target'),
        pl.col('Source'),
        pl.lit('tCO2e').alias('Unit'),
        pl.col('Year').cast(pl.String).alias('Year'),
        pl.col('Agriculture').cast(pl.String).alias('Value'),
    ])

    # Heat is driven from CER, not from the On Farm Fuel Use share (that share is
    # tCO2e and covers tractors too); see _build_energy_coefficients().
    shares = pl.concat([
        _service_rows('Agriculture.Process',
                      'Agriculture.Process.Enteric Fermentation and Manure Management',
                      _ENTERIC),
        _service_rows('Agriculture.Process',
                      'Agriculture.Process.Soils',
                      _SOILS),
    ])

    return total, shares, wide, _service_rows


def _build_price_mult_rows(multipliers: pl.DataFrame) -> pl.DataFrame:
    """
    Build price_mult rows from the energy price multipliers output.

    All Agriculture energies flow through directly; the energy name is used
    as the Target so no manual fuel mapping is required.
    """
    return (
        multipliers
        .filter(pl.col('Sector') == 'Agriculture')
        .select([
            ('CIMS.CAN.' + pl.col('Region') + '.Agriculture').alias('Branch'),
            pl.lit('Sector').alias('Type'),
            pl.col('Region').alias('Region'),
            pl.lit('Agriculture').alias('Sector'),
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
    Feedstock service rows for the Agriculture sector (CER vFsDmd-CIMS.csv,
    via cer_resd_demand.load_feedstock_demand()), tied to the same
    'Agriculture' tCO2e total _build_emission_rows() already uses (not the
    Heat/Soils/Enteric sub-shares -- those aren't needed here).
    """
    feedstock_demand = _cer_resd_mod.load_feedstock_demand()
    feedstock_demand = feedstock_demand[feedstock_demand['Node'] == '.Agriculture']
    if feedstock_demand.empty:
        return pl.DataFrame()

    driver = emissions.filter(pl.col('Variable') == 'Agriculture').with_columns(
        pl.col('Year').cast(pl.Int64), pl.col('Value').cast(pl.Float64)
    )
    scale_by_region = {
        region: pd.Series(sub['Value'].to_list(), index=sub['Year'].to_list())
        for region, sub in driver.to_pandas().groupby('Region')
    }

    return build_feedstock_rows_all_regions(
        sector_name='Agriculture',
        feedstock_demand=feedstock_demand,
        scale_by_region=scale_by_region,
        scale_unit='tCO2e',
    )



# ── energy-based demand ──────────────────────────────────────────────────────

def _cer_agriculture_wide() -> pl.DataFrame:
    """CER agriculture fuel demand (GJ), one column per fuel, historical years only.

    Uses the '.Agriculture' node only (same as _build_feedstock_rows), drops
    exact duplicate rows, and prints what it found for each region.
    """
    cer = pl.from_pandas(_cer_resd_mod.main())
    long = (
        cer
        .filter(pl.col('Node').cast(pl.String) == '.Agriculture')
        .with_columns(pl.col('Year').cast(pl.Int64), pl.col('Value').cast(pl.Float64))
        .filter((pl.col('Year') >= DATA_START) & (pl.col('Year') <= LAST_DATA_YEAR['cer']))
        .unique()
    )

    # Diagnostics: fuel names and base-year totals the energy drivers will use
    print(f"  CER fuels found: {sorted(long['Variable'].unique().to_list())}")
    key = ['Natural Gas', 'Electricity', 'Diesel', 'Gasoline']
    base = (long.filter((pl.col('Year') == DATA_START) & pl.col('Variable').is_in(key))
                .group_by(['Region', 'Variable']).agg((pl.col('Value').sum() / 1e6).round(2).alias('PJ'))
                .pivot(index='Region', on='Variable', values='PJ').sort('Region'))
    print(f'  CER {DATA_START} by region (PJ):')
    print(base)

    return (
        long
        .group_by(['Region', 'Year', 'Variable']).agg(pl.col('Value').sum())
        .pivot(index=['Region', 'Year'], on='Variable', values='Value')
        .with_columns(pl.exclude('Region', 'Year').fill_null(0.0))
    )


def _sum_cols(df: pl.DataFrame, weights: dict[str, float]) -> pl.Expr:
    terms = [pl.col(c) * w for c, w in weights.items() if c in df.columns]
    return pl.sum_horizontal(terms) if terms else pl.lit(0.0)


def _base_tractor_vkm_per_tco2e(fixed: pl.DataFrame) -> pl.DataFrame:
    """Base-year share-weighted Tractors vkm per tCO2e for Enteric and Soils, per region."""
    shares = (
        fixed.filter(pl.col('Parameter') == 'market_share_total')
        .group_by(['Region', 'Branch', 'Technology'])
        .agg(pl.col('Value').cast(pl.Float64, strict=False).drop_nulls().first().alias('share'))
    )
    coeffs = (
        fixed.filter((pl.col('Parameter') == 'service_request')
                     & pl.col('Target').str.ends_with(_TRACTORS_SUFFIX)
                     & ((pl.col('Year') == str(DATA_START))
                        | pl.col('Year').is_null() | (pl.col('Year') == '')))
        .select('Region', 'Branch', 'Technology',
                pl.col('Value').cast(pl.Float64, strict=False).alias('vkm'))
    )
    w = (
        coeffs.join(shares, on=['Region', 'Branch', 'Technology'], how='left')
        .with_columns((pl.col('vkm') * pl.col('share').fill_null(0.0)).alias('w'))
        .with_columns(
            pl.when(pl.col('Branch').str.ends_with(_ENTERIC_SUFFIX)).then(pl.lit('w_enteric'))
              .when(pl.col('Branch').str.ends_with(_SOILS_SUFFIX)).then(pl.lit('w_soils'))
              .otherwise(None).alias('svc'))
        .drop_nulls('svc')
        .group_by(['Region', 'svc']).agg(pl.col('w').sum())
        .pivot(index='Region', on='svc', values='w')
    )
    for c in ('w_enteric', 'w_soils'):
        if c not in w.columns:
            w = w.with_columns(pl.lit(0.0).alias(c))
    return w.fill_null(0.0)


def _build_energy_coefficients(wide: pl.DataFrame, fixed: pl.DataFrame) -> pl.DataFrame:
    """
    Per Region/Year: heat_per_tco2e (GJ heat), elec_per_tco2e (GJ), tractor_scale.
    Historical years from CER + NIR; later years held at the mean of the last
    HOLD_YEARS historical values.
    """
    _SOILS   = 'Agriculture.Process.Soils'
    _ENTERIC = 'Agriculture.Process.Enteric Fermentation and Manure Management'
    cer = _cer_agriculture_wide()

    stat_ef = {f: EMISSION_FACTORS[f] for f in HEAT_EFFICIENCY}
    gj = {grp: _sum_cols(cer, {f: 1.0 for f in fuels}) for grp, fuels in MOBILE_FUELS.items()}
    cer = cer.with_columns(
        _sum_cols(cer, HEAT_EFFICIENCY).alias('heat_gj'),
        _sum_cols(cer, stat_ef).alias('stat_tco2'),
        _sum_cols(cer, {'Electricity': 1.0}).alias('elec_gj'),
        _sum_cols(cer, {'Diesel': EMISSION_FACTORS['Diesel'],
                        'Gasoline': EMISSION_FACTORS['Gasoline']}).alias('mob_tco2_cer'),
        (gj['Diesel'] / MOBILE_GJ_PER_VKM['Diesel']
         + gj['Gasoline'] / MOBILE_GJ_PER_VKM['Gasoline']).alias('vkm_cer'),
    ).select('Region', 'Year', 'heat_gj', 'stat_tco2', 'elec_gj', 'mob_tco2_cer', 'vkm_cer')

    hist = (
        wide.with_columns(pl.col('Year').cast(pl.Int64))
        .join(cer, on=['Region', 'Year'], how='inner')
        .join(_base_tractor_vkm_per_tco2e(fixed), on='Region', how='left')
        .with_columns(
            (pl.col('Agriculture') * pl.col('Agriculture.Heat').fill_null(0.0)).alias('onfarm_tco2e'),
            pl.when(pl.col('vkm_cer') > 0)
              .then(pl.col('mob_tco2_cer') / pl.col('vkm_cer'))
              .otherwise(pl.lit(DEFAULT_TCO2_PER_VKM)).alias('tco2_per_vkm'),
        )
        .with_columns(
            (pl.col('onfarm_tco2e') - pl.col('stat_tco2')).clip(lower_bound=0.0).alias('mob_tco2_nir'),
        )
        .with_columns(
            (pl.col('mob_tco2_nir') / pl.col('tco2_per_vkm')).alias('vkm_target'),
            (pl.col('Agriculture') * pl.col(_ENTERIC).fill_null(0.0) * pl.col('w_enteric')
             + pl.col('Agriculture') * pl.col(_SOILS).fill_null(0.0) * pl.col('w_soils')).alias('vkm_base'),
        )
        .with_columns(
            # no agriculture activity -> no energy demand
            pl.when(pl.col('Agriculture') > 0).then(pl.col('heat_gj') / pl.col('Agriculture'))
              .otherwise(0.0).alias('heat_per_tco2e'),
            pl.when(pl.col('Agriculture') > 0).then(pl.col('elec_gj') / pl.col('Agriculture'))
              .otherwise(0.0).alias('elec_per_tco2e'),
            # no tractor demand from livestock/tillage -> nothing to scale
            pl.when(pl.col('vkm_base') > 0).then(pl.col('vkm_target') / pl.col('vkm_base'))
              .otherwise(1.0).alias('tractor_scale'),
        )
        .with_columns([pl.when(pl.col(c).is_finite()).then(pl.col(c)).otherwise(None).alias(c)
                       for c in ('heat_per_tco2e', 'elec_per_tco2e', 'tractor_scale')])
        .select('Region', 'Year', 'heat_per_tco2e', 'elec_per_tco2e', 'tractor_scale')
    )

    bad = hist.filter(pl.col('tractor_scale').is_null() | pl.col('heat_per_tco2e').is_null())
    if not bad.is_empty():
        raise ValueError(
            'Energy drivers could not be computed for these Region/Years '
            '(check CER fuel names and the Tractors service_request rows in fixed data):\n'
            f'{bad}'
        )
    print(f'  {DATA_START} coefficients by region:')
    print(hist.filter(pl.col('Year') == DATA_START)
              .select('Region', pl.col('heat_per_tco2e').round(4), pl.col('elec_per_tco2e').round(4),
                      pl.col('tractor_scale').round(3)).sort('Region'))

    hold = (
        hist.sort('Year')
        .group_by('Region').tail(HOLD_YEARS)
        .group_by('Region').agg(
            pl.col('heat_per_tco2e').mean().alias('heat_hold'),
            pl.col('elec_per_tco2e').mean().alias('elec_hold'),
            pl.col('tractor_scale').mean().alias('scale_hold'),
        )
    )
    no_cer = sorted(set(wide['Region'].unique().to_list()) - set(hist['Region'].unique().to_list()))
    if no_cer:
        print(f'  No CER agriculture data for {no_cer}: heat and electricity demand set to 0, '
              f'tractor coefficients unscaled')
    return (
        wide.select('Region', pl.col('Year').cast(pl.Int64))
        .join(hist, on=['Region', 'Year'], how='left')
        .join(hold, on='Region', how='left')
        .with_columns(
            pl.col('heat_per_tco2e').fill_null(pl.col('heat_hold')).fill_null(0.0),
            pl.col('elec_per_tco2e').fill_null(pl.col('elec_hold')).fill_null(0.0),
            pl.col('tractor_scale').fill_null(pl.col('scale_hold')).fill_null(1.0),
        )
        .select('Region', 'Year', 'heat_per_tco2e', 'elec_per_tco2e', 'tractor_scale',
                pl.lit('CER/NIR').alias('Source'))
        .sort(['Region', 'Year'])
    )


def _validate_fixed_data(fixed: pl.DataFrame, wide: pl.DataFrame) -> None:
    """Stop the run if any region's fixed data is missing what the energy drivers need."""
    problems = []
    fixed_regions = set(fixed['Region'].drop_nulls().unique().to_list()) - {''}
    active = set(wide.filter(pl.col('Agriculture') > 0)['Region'].unique().to_list())
    for region in sorted(active - fixed_regions):
        problems.append(f'{region}: has agriculture emissions but no fixed data file')
    techs = fixed.filter(pl.col('Parameter') == 'technology').select('Region', 'Branch', 'Technology').unique()
    for region in sorted(fixed_regions):
        have = {(b, t) for b, t in techs.filter(pl.col('Region') == region)
                .select('Branch', 'Technology').iter_rows()}
        for suffix, tech in REQUIRED_TECHS:
            if (f'CIMS.CAN.{region}{suffix}', tech) not in have:
                problems.append(f'{region}: missing tech "{tech}" in {suffix.lstrip(".")}')
        heat = (fixed.filter((pl.col('Region') == region)
                             & (pl.col('Branch') == f'CIMS.CAN.{region}.Agriculture.Heat')
                             & (pl.col('Parameter') == 'service_request'))
                     .with_columns(pl.col('Value').cast(pl.Float64, strict=False)))
        old = heat.filter(pl.col('Value') > MAX_HEAT_INTENSITY)['Technology'].unique().to_list()
        if old:
            problems.append(f'{region}: old heat intensities (> {MAX_HEAT_INTENSITY} GJ/GJ) for {sorted(old)}')
    if problems:
        raise ValueError('Agriculture fixed data is not ready for the energy-based drivers:\n  '
                         + '\n  '.join(problems))
    print(f'  Fixed data check passed for {len(fixed_regions)} regions')


def _scale_tractor_requests(fixed_str: pl.DataFrame, coeffs: pl.DataFrame) -> pl.DataFrame:
    """Multiply the livestock/tillage Tractors service_request values by tractor_scale.

    Constant fixed-data rows come through the flattener with a blank Year, so
    those rows are first expanded to one row per year in coeffs, then scaled.
    """
    is_tractor_req = ((pl.col('Parameter') == 'service_request')
                      & pl.col('Target').str.ends_with(_TRACTORS_SUFFIX))
    blank_year = pl.col('Year').is_null() | (pl.col('Year') == '')
    scale = coeffs.select('Region', pl.col('Year').cast(pl.String), 'tractor_scale')

    tractor = fixed_str.filter(is_tractor_req)
    rest = fixed_str.filter(~is_tractor_req)
    if tractor.is_empty():
        return fixed_str

    expanded = pl.concat([
        tractor.filter(~blank_year),
        tractor.filter(blank_year).drop('Year')
               .join(scale.select('Region', 'Year'), on='Region', how='inner')
               .select(tractor.columns),
    ])
    scaled = (
        expanded.join(scale, on=['Region', 'Year'], how='left')
        .with_columns(
            pl.when(pl.col('tractor_scale').is_not_null())
              .then((pl.col('Value').cast(pl.Float64, strict=False) * pl.col('tractor_scale')).cast(pl.String))
              .otherwise(pl.col('Value')).alias('Value'),
            pl.when(pl.col('tractor_scale').is_not_null())
              .then(pl.col('Source') + pl.lit(' x CER/NIR tractor scale'))
              .otherwise(pl.col('Source')).alias('Source'),
        )
        .drop('tractor_scale')
    )
    n_scaled = scaled.filter(pl.col('Source').str.ends_with('tractor scale')).height
    print(f'  Tractor service_request rows scaled: {n_scaled:,}')
    return pl.concat([rest, scaled.select(fixed_str.columns)])


def _scale_tillage_emissions(fixed_str: pl.DataFrame) -> pl.DataFrame:
    """Scale the tillage techs' N2O factors each year to that year's Census mix.

    The Soils activity is NIR Soils tCO2e, which already reflects real tillage
    changes.  Fixed-data N2O factors average to the NIR N2O share at the
    CENSUS_BASE_YEAR mix; without rescaling, later shifts to zero tillage would
    be counted twice.  For each region and year:
        scale = sum(base-year share x N2O) / sum(year share x N2O)
    so the share-weighted N2O stays at the base-year level at the Census mix.
    Relative factors between techs are unchanged.  CO2 is the same for every
    tillage tech, so it is not scaled.  Years after the last Census are held.
    """
    techs = TILLAGE_TECHS
    is_till_n2o = (pl.col('Branch').str.ends_with(_SOILS_SUFFIX)
                   & pl.col('Technology').is_in(techs)
                   & (pl.col('Parameter') == 'emissions')
                   & (pl.col('Context') == 'N2O'))
    blank_year = pl.col('Year').is_null() | (pl.col('Year') == '')
    till = fixed_str.filter(is_till_n2o)
    rest = fixed_str.filter(~is_till_n2o)
    if till.is_empty():
        print('  No tillage N2O rows found; tillage emissions not scaled')
        return fixed_str

    census = census_tillage_shares(DATA_START, PROJECTION_END)
    print(f'  Census tillage shares read (last Census year {last_census_year()})')
    years = pl.DataFrame({'Year': [str(y) for y in range(DATA_START, PROJECTION_END + 1)]})
    expanded = pl.concat([
        till.filter(~blank_year),
        till.filter(blank_year).drop('Year').join(years, how='cross').select(till.columns),
    ]).with_columns(n2o=pl.col('Value').cast(pl.Float64, strict=False))

    # per-region relative N2O factor of each tech (base-year value)
    ef = (expanded.filter(pl.col('Year') == str(DATA_START))
                  .group_by('Region', 'Technology').agg(pl.col('n2o').first()))
    missing = set(ef['Region'].unique()) - set(census['Region'].unique())
    if missing:
        raise ValueError(f'No Census tillage shares for regions: {sorted(missing)}')
    w = census.join(ef, on=['Region', 'Technology'], how='inner')
    avg = w.group_by('Region', 'Year').agg(avg=(pl.col('share') * pl.col('n2o')).sum())
    base = avg.filter(pl.col('Year') == CENSUS_BASE_YEAR).select('Region', base='avg')
    scale = (avg.join(base, on='Region')
                .with_columns(till_scale=pl.col('base') / pl.col('avg'),
                              Year=pl.col('Year').cast(pl.String))
                .select('Region', 'Year', 'till_scale'))

    scaled = (
        expanded.join(scale, on=['Region', 'Year'], how='left')
        .with_columns(
            pl.when(pl.col('till_scale').is_not_null())
              .then((pl.col('n2o') * pl.col('till_scale')).cast(pl.String))
              .otherwise(pl.col('Value')).alias('Value'),
            pl.when(pl.col('till_scale').is_not_null())
              .then(pl.col('Source') + pl.lit(' x Census tillage scale'))
              .otherwise(pl.col('Source')).alias('Source'),
        )
    )
    show = (scale.filter(pl.col('Year').is_in(['2001', '2006', '2011', '2016', '2021']))
                 .sort('Year').pivot(on='Year', index='Region', values='till_scale', sort_columns=True)
                 .sort('Region'))
    print('  Tillage N2O scale by region (1.0 at the 2001 Census mix):')
    print(show)
    print(f'  Tillage N2O rows scaled: {scaled.filter(pl.col("till_scale").is_not_null()).height:,}')
    return pl.concat([rest, scaled.select(fixed_str.columns)])


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> pl.DataFrame:
    """Assemble agriculture model inputs and write one CSV per region."""
    print('=' * 60)
    print('AGRICULTURE MODEL INPUTS')
    print('=' * 60)

    print('\nFlattening fixed structural data...')
    fixed = read_fixed_data_folder(FIXED_INPUT_DIR)
    print(f'  Rows: {len(fixed):,}')

    print('Building emission rows...')
    emissions = (
        _emissions_mod.main()
        .filter(pl.col('Variable').str.starts_with('Agriculture'))
    )
    total_emissions, share_emissions, wide, service_rows = _build_emission_rows(emissions)
    print(f'  Rows: {len(total_emissions) + len(share_emissions):,}')

    print('Checking fixed data...')
    _validate_fixed_data(fixed.cast(pl.String), wide)

    print('Building energy-based demand rows (CER + NIR)...')
    coeffs = _build_energy_coefficients(wide, fixed.cast(pl.String))
    energy_rows = pl.concat([
        service_rows('Agriculture.Process', 'Agriculture.Heat',
                     'heat_per_tco2e', df=coeffs, unit='GJ'),
        service_rows('Agriculture.Process', 'Agriculture.Electric Equipment',
                     'elec_per_tco2e', df=coeffs, unit='GJ'),
    ])
    share_emissions = pl.concat([share_emissions, energy_rows], how='diagonal_relaxed')
    print(f'  Rows: {len(energy_rows):,}')

    print('Building energy price multiplier rows...')
    multipliers = pl.from_pandas(_energy_price_mod.load_multipliers())
    price_rows = _build_price_mult_rows(multipliers)
    print(f'  Rows: {len(price_rows):,}')

    print('Building feedstock rows...')
    feedstock_rows = _build_feedstock_rows(emissions)
    print(f'  Rows: {len(feedstock_rows):,}')

    print('Combining...')
    fixed_str = _scale_tractor_requests(fixed.cast(pl.String), coeffs)
    fixed_str = _scale_tillage_emissions(fixed_str)
    _ag_branch   = pl.col('Branch').str.ends_with('.Agriculture')
    _proc_branch = pl.col('Branch').str.ends_with('.Agriculture.Process')
    _header_params = pl.col('Parameter').is_in(['service_provide', 'competition'])

    fixed_ag_header   = fixed_str.filter(_ag_branch & _header_params)
    fixed_ag_tail     = fixed_str.filter(_ag_branch & ~_header_params)
    fixed_proc_header = fixed_str.filter(_proc_branch & _header_params)
    fixed_rest        = fixed_str.filter(~_ag_branch & ~_proc_branch)

    output = (
        pl.concat(
            [total_emissions, fixed_ag_header, price_rows, feedstock_rows,
             fixed_ag_tail, fixed_proc_header, share_emissions, fixed_rest],
            how='diagonal_relaxed',
        )
        .select(OUTPUT_COLS)
    )

    regions = write_per_region_csvs(output, OUTPUT_DIR, 'agriculture', collapse_years=True, finalise_currency=True)

    print(f'\n✅ Agriculture model inputs complete')
    print(f'   Total rows:  {len(output):,}')
    print(f'   Files:       {len(regions)} (one per region)')

    return output


if __name__ == '__main__':
    main()
