"""
Residential Pipeline — Model Inputs

Combines fixed structural parameters with CEUD pipeline data into
CIMS-formatted CSVs (one per region).

Sources
-------
Fixed structural parameters
    extracted/legacy/fixed-data/residential/residential_{region}.csv
    Flattened from wide (2000–2050 year columns) to long format.
    One file per region — no template substitution required.

Housing stock  (service_request rows)
    Inserted before all fixed data as a Region-level service_request
    from CIMS.CAN.{region} to CIMS.CAN.{region}.Residential.

Energy price multipliers  (multiplier_price rows)
    Inserted after the Residential sector header (service_provide / competition).

Appliances per household  (service_request rows, all years)
    Inserted after the Dwellings service_request → Building Type row.

Building type market shares  (market_share_total, year 2000)
    Inserted after each Building Type technology row.

Floorspace per building  (service_request rows, all years)
    Inserted after the building type market_share_total rows.

Vintage bin shares  (market_share_total, year 2000)
    Inserted after each Vintage technology row for High Density
    and LowMed Density separately.

Heating market shares  (market_share_total, year 2000)
    Inserted after the lifetime rows of each Heating (Cold) technology
    in every vintage × bldg-code context.  For BC only, the same is done
    for Heating (Marine).

Space-heating intensity  (service_request rows, all years)
    Replaces the fixed-data Reference / Retrofit service_request rows from
    each Vintage "<bin> Bldg Code" node to its Heating node(s) with the CEUD
    intensity from residential_heating_intensity.py (GJ of heat per m2),
    averaged over HEATING_INTENSITY_YEARS.  Retrofit techs keep their
    fixed-data ratios to Reference.  BC's Cold/Marine split is set by
    BC_MARINE_HEAT_SHARE (None keeps the fixed-data split, ~63% Marine).

Weather nodes  (WEATHER_NODES; service_provide / competition / service_request)
    A Fixed Ratio "Weather (Cold|Marine)" node is inserted before each
    Heating node, and the Bldg Code technologies request it instead of the
    Heating node.  Its service_request to Heating is the CEUD Heating
    Degree-Day Index (historical years; mean of the last
    HDD_PROJECTION_YEARS thereafter), and the Bldg Code intensity is the
    weather-normalised mean (CEUD intensity / HDD index).  A node without
    technologies isn't vintage-weighted, so the year-to-year weather signal
    reaches all floor space rather than only new stock.
    With WEATHER_INTENSITY_TREND the factor also carries each density x
    vintage bin's CEUD weather-normalised intensity relative to its mean, so
    historical heat follows CEUD's yearly intensity (which rose ~5-10% to
    2011-13 and fell after) instead of a constant.  This is a calibration
    adjustment, not weather: projections use its mean over the last
    HDD_PROJECTION_YEARS, i.e. the recent CEUD intensity level.

Shell lifetimes  (lifetime, replaced in place)
    The pre-2001 Vintage technologies (<1960, 1961-1980, 1981-2000) only
    retire, linearly from 2000 at 1/lifetime per year.  With
    VINTAGE_LIFETIMES_FROM_CEUD their lifetime is fitted per region x density
    to CEUD floor space by vintage (Tables 19/20, as aggregated by
    residential_heating_intensity), so old, high-intensity floor space
    disappears at CEUD's rate (JCIMS's 90 / 180 / 250 years removed it 2-3x
    too fast in ON and QC, replacing it with low-intensity new stock).
    The same lifetime is written to every technology at that bin's
    "<bin> Bldg Code" node (Reference, Retrofits): if a Bldg Code node's
    stock retired before its Vintage floor space, the node would need new
    stock that none of its technologies can supply (Reference unavailable
    from 2001, retrofits market_share_new_max 0) and that floor space would
    get no heat. _check_shell_lifetimes enforces this for every bin.

Cooling shares  (service_request rows, all years)
    Inserted after the inheritance row of each density's Cooling service.

Water Heating density split  (service_request rows, all years)
    Inserted after the Water Heating competition row.

Water Heating technology shares  (market_share_total, year 2000)
    Inserted after the lifetime rows of each WH technology.

Output columns
--------------
Branch, Type, Region, Sector, Service, Technology, Parameter,
Context, Sub_Context, Target, Source, Unit, Year, Value
"""

import math
from typing import Optional

import polars as pl

# ── path setup ─────────────────────────────────────────────────────────────────
from CIMS.data_processing.utils.flatten_fixed_data import read_fixed_data_file

import CIMS.data_processing.source.nrcan.ceud.residential.residential as _residential_mod

import CIMS.data_processing.source.energy_prices.load as _energy_price_mod

import CIMS.data_processing.source.nrcan.ceud.residential.residential_heating_intensity as _heating_mod
import CIMS.data_processing.sector.residential_vintage_mix as _vintage_mix_mod

from CIMS.data_processing.common import paths
from CIMS.data_processing.utils.controls_conversions import DATA_START, PROJECTION_END
from CIMS.data_processing.utils.currency import write_model_csv
from CIMS.data_processing.utils.collapse_constant_years import collapse_constant_years

# ── configuration ──────────────────────────────────────────────────────────────
FIXED_INPUT_DIR = paths.FIXED_DATA / 'residential'
OUTPUT_DIR      = paths.MODEL_SECTOR / 'residential'
ESTIMATED_MS_DIR = paths.CALIBRATION_TARGETS / 'calibration-estimated/residential'

REGIONS = [
    'AB', 'BC', 'MB', 'NB', 'NL', 'NS', 'NT', 'NU',
    'ON', 'PE', 'QC', 'SK', 'YT',
]

OUTPUT_COLS = [
    'Branch', 'Type', 'Region', 'Sector', 'Service', 'Technology',
    'Parameter', 'Context', 'Sub_Context', 'Target', 'Source', 'Unit',
    'Year', 'Value',
]

# Energies whose price target is region-specific (CIMS.CAN.{region}.{energy})
REGION_SPECIFIC_ENERGIES: set[str] = {
    'Electricity', 'Biodiesel',
    'Ethanol', 'Hydrogen',
}

# Space-heating intensity (Vintage Bldg Code -> Heating service_request).
# CIMS vintage-weights technology service_request, so the pre-2001 vintages
# (base stock only, never any new stock) always use their base-year value and
# later bins average over their stock vintages -- year-by-year values can't
# reach the model. A single historical mean is used instead.
HEATING_INTENSITY_YEARS: tuple[int, int] = (DATA_START, _heating_mod.LAST_HIST_YEAR)
HEATING_SERVICES: tuple[str, ...] = ('Heating (Cold)', 'Heating (Marine)')
# BC share of each Bldg Code technology's heating request that goes to
# Heating (Marine); the rest goes to Heating (Cold). 0.75 reflects ~79% of
# BC's population in the coastal (Marine) zone, weighted by the Cold zone's
# higher HDD and floor space per person. None keeps the fixed-data (JCIMS)
# split, ~63% Marine.
BC_MARINE_HEAT_SHARE: Optional[float] = 0.75
DENSITY_TO_INTENSITY_VARIABLE: dict[str, str] = {
    'High Density':   'heating_intensity_high',
    'LowMed Density': 'heating_intensity_lowmed',
}

# Weather nodes: Fixed Ratio "Weather (<climate>)" node between each Bldg Code
# node and its Heating node, carrying the CEUD HDD index (see module docstring).
# Its node-level service_request isn't vintage-weighted.
WEATHER_NODES: bool = True
# Projection-year weather factor = mean HDD index over the last N CEUD years.
HDD_PROJECTION_YEARS: int = 10
# Weather factor x CEUD weather-normalised intensity / its mean, per density x
# vintage bin (see module docstring). False = HDD index only.
WEATHER_INTENSITY_TREND: bool = True

# Base-vintage lifetimes fitted to CEUD floor space (see module docstring).
# Fit: floor(t)/floor(2000) = 1 - (t-2000)/L over HEATING_INTENSITY_YEARS,
# least squares through 1 at 2000. Clipped to VINTAGE_LIFETIME_BOUNDS (a bin
# whose floor space grows gets the upper bound, i.e. ~no retirement).
VINTAGE_LIFETIMES_FROM_CEUD: bool = True
BASE_VINTAGE_BINS: tuple[str, ...] = ('<1960', '1961-1980', '1981-2000')
VINTAGE_LIFETIME_BOUNDS: tuple[float, float] = (40.0, 1000.0)

# Pipeline building-type category → CIMS Building Type technology name
PIPELINE_TO_CIMS_BUILDING: dict[str, str] = {
    'Apartments':      'Apartment',
    'Single Detached': 'Detached',
    'Single Attached': 'Attached',
    'Mobile Homes':    'Mobile',
}

# CIMS Building Type technology → density sub-service name
CIMS_BUILDING_TO_DENSITY: dict[str, str] = {
    'Apartment': 'High Density',
    'Detached':  'LowMed Density',
    'Attached':  'LowMed Density',
    'Mobile':    'LowMed Density',
}


# ── helpers ────────────────────────────────────────────────────────────────────

def _empty_frame() -> pl.DataFrame:
    return pl.DataFrame(
        {c: pl.Series([], dtype=pl.Utf8) for c in OUTPUT_COLS + ['_order']}
    )


def _ceud_series(residential: pl.DataFrame, region: str, variable: str) -> pl.DataFrame:
    """All-years rows for a scalar (category-less) CEUD variable, sorted by year."""
    return (
        residential
        .filter(
            (pl.col('province') == region) &
            (pl.col('variable') == variable)
        )
        .sort('year')
    )


def _find_max_order(df: pl.DataFrame, service: str, parameter: str,
                    require_tech: bool = False) -> float | None:
    mask = (pl.col('Service') == service) & (pl.col('Parameter') == parameter)
    if require_tech:
        mask = mask & pl.col('Technology').is_not_null() & (pl.col('Technology') != '')
    subset = df.filter(mask)
    if len(subset) == 0:
        return None
    return float(subset['_order'].max())


def _build_housing_rows(residential: pl.DataFrame, region: str,
                         start_order: float) -> pl.DataFrame:
    """Region-level service_request rows from housing_thousand pipeline data."""
    data = (
        residential
        .filter(
            (pl.col('province') == region) &
            (pl.col('variable') == 'housing_thousand')
        )
        .sort('year')
    )
    n = len(data)
    if n == 0:
        return _empty_frame()
    return data.select([
        pl.lit(f'CIMS.CAN.{region}').alias('Branch'),
        pl.lit('Region').alias('Type'),
        pl.lit(region).alias('Region'),
        pl.lit('Residential').alias('Sector'),
        pl.lit('').alias('Service'),
        pl.lit('').alias('Technology'),
        pl.lit('service_request').alias('Parameter'),
        pl.lit('').alias('Context'),
        pl.lit('').alias('Sub_Context'),
        pl.lit(f'CIMS.CAN.{region}.Residential').alias('Target'),
        pl.col('source').alias('Source'),
        pl.col('unit').alias('Unit'),
        pl.col('year').cast(pl.String).alias('Year'),
        pl.col('value').cast(pl.String).alias('Value'),
        pl.Series('_order', [start_order + i for i in range(n)],
                  dtype=pl.Float64).alias('_order'),
    ])


def _build_price_mult_rows(multipliers: pl.DataFrame, region: str,
                            start_order: float) -> pl.DataFrame:
    """multiplier_price rows for the Residential sector."""
    data = (
        multipliers
        .filter(
            (pl.col('Sector') == 'Residential') &
            (pl.col('Region') == region)
        )
        .sort('Energy', 'Year')
    )
    n = len(data)
    if n == 0:
        return _empty_frame()
    return data.select([
        pl.lit(f'CIMS.CAN.{region}.Residential').alias('Branch'),
        pl.lit('Sector').alias('Type'),
        pl.lit(region).alias('Region'),
        pl.lit('Residential').alias('Sector'),
        pl.lit('').alias('Service'),
        pl.lit('').alias('Technology'),
        pl.lit('multiplier_price').alias('Parameter'),
        pl.lit('').alias('Context'),
        pl.lit('').alias('Sub_Context'),
        pl.when(pl.col('Energy').is_in(list(REGION_SPECIFIC_ENERGIES)))
        .then(pl.lit(f'CIMS.CAN.{region}.') + pl.col('Energy'))
        .otherwise(pl.lit('CIMS.Generic Fuels.') + pl.col('Energy'))
        .alias('Target'),
        pl.col('Source').alias('Source'),
        pl.lit('').alias('Unit'),
        pl.col('Year').cast(pl.String).alias('Year'),
        pl.col('Multiplier').cast(pl.String).alias('Value'),
        pl.Series('_order', [start_order + i * 1e-4 for i in range(n)],
                  dtype=pl.Float64).alias('_order'),
    ])


# ── Lighting: estimated technology mix ───────────────────────────────────────
# CEUD doesn't survey residential lighting by bulb type. The Dwellings.Lighting
# mix (Incandescent / CFL / LED) is an estimate, used twice so the two agree:
#   1. As the fit target: written as estimated_market_share_total
#      (ESTIMATED_MS_DIR) for FICs to be fitted to.
#   2. To turn CEUD lighting energy into lighting service
#      (_replace_lighting_total): GJ per unit = sum(share x technology GJ/unit).
# Once the FICs reproduce the mix, modelled lighting energy equals CEUD's.
# Shape (2000 = the fixed-data base mix, 75.6% Incandescent / 24.4% CFL):
#   LED: the commercial curve (commercial.py estimated_lighting_shares: logistic
#        to 80%, half-way in 2020, width 2.6 yr), but from 2010, when the
#        residential LED technology becomes available. ~39% of the stock in
#        2020, ~54% in 2022.
#   Incandescent: declines LIGHTING_INC_DECLINE a year from 2000, plus
#        LIGHTING_INC_DECLINE_PHASEOUT a year from LIGHTING_PHASEOUT_START
#        (Canada's 2014-2015 phase-out of standard incandescent lamps).
#   CFL: the rest -- rises, peaks in the mid-2010s, then gives way to LED.
# Evidence: StatCan Households and the Environment Survey, households with at
# least one LED: 7% (2009), 30% (2015), 53% (2021) -- ownership, not stock
# share. US DOE: LED 30% of the installed lighting base in 2018, ~48% in 2020
# (residential ~80% of US installations).
LIGHTING_TECHS = ('Incandescent', 'CFL', 'LED')
LIGHTING_BASE_INC = 0.756
LIGHTING_ESTIMATE_YEARS: tuple[int, int] = (DATA_START, _residential_mod.LAST_HIST_YEAR)
LED_START, LED_MID, LED_WIDTH, LED_MAX = 2010, 2020.0, 2.6, 0.80
LIGHTING_INC_DECLINE, LIGHTING_INC_DECLINE_PHASEOUT = 0.03, 0.15
LIGHTING_PHASEOUT_START = 2014
LIGHTING_ESTIMATE_SOURCE = ('Estimate: residential lighting mix, LED curve as commercial '
                            '(residential_model_inputs.py)')


def estimated_lighting_shares(year: int) -> dict[str, float]:
    """Estimated Dwellings.Lighting mix in `year` (held outside LIGHTING_ESTIMATE_YEARS)."""
    lo, hi = LIGHTING_ESTIMATE_YEARS
    y = min(max(year, lo), hi)
    g = lambda t: 1.0 / (1.0 + math.exp(-(t - LED_MID) / LED_WIDTH))
    led = 0.0 if y <= LED_START else LED_MAX * (g(y) - g(LED_START)) / (1.0 - g(LED_START))
    inc = (LIGHTING_BASE_INC * math.exp(-LIGHTING_INC_DECLINE * (y - lo))
           * math.exp(-LIGHTING_INC_DECLINE_PHASEOUT * max(0, y - LIGHTING_PHASEOUT_START + 1)))
    return {'Incandescent': inc, 'CFL': 1.0 - inc - led, 'LED': led}


def _lighting_estimate_rows(region: str) -> list[dict]:
    lo, hi = LIGHTING_ESTIMATE_YEARS
    shares = {y: estimated_lighting_shares(y) for y in range(lo, hi + 1)}
    return _estimate_rows(f'CIMS.CAN.{region}.Residential.Dwellings.Lighting',
                          region, shares, LIGHTING_ESTIMATE_SOURCE)


# ── Minor Appliances: estimated technology mix ────────────────────────────────
# CEUD doesn't survey minor appliances by technology, and its energy per device
# (Table 13 "Other Appliances" / Table 31 stock) is about flat 2000-2022: the
# growth is in devices per household, not in per-device energy. The JCIMS
# replacement technologies use MORE energy per unit than Existing (New 7.57,
# New 1W standby 6.61 vs 5.04 GJ/unit), and Existing was unavailable from
# 2001, so left alone the model turns the whole stock over to them by ~2020 and
# overshoots CEUD by ~40 PJ. Instead (as commercial Refrigeration does):
#   - Existing stays purchasable (unavailable MINOR_EXISTING_UNAVAILABLE) and
#     keeps most of the stock through the history;
#   - New and New 1W standby phase in slowly, late in the history;
#   - New PV panels (a negative electricity request) gets no share.
# The mix is used twice, so the two always agree:
#   1. As the fit target: written as estimated_market_share_total
#      (ESTIMATED_MS_DIR) for FICs to be fitted to.
#   2. To turn CEUD Minor Appliances energy into Dwellings -> Minor Appliances
#      units: GJ per unit = sum(share x technology GJ/unit) for that year.
# Once the FICs reproduce the mix, modelled energy equals CEUD's every year.
# Shape: the non-Existing share is MINOR_NEW_MAX x ((y - 2000) / span)^2, so it
# starts slowly; New 1W standby (available 2010) takes MINOR_1W_SHARE of it,
# ramping in linearly over MINOR_1W_RAMP_YEARS from its availability year.
MINOR_APPLIANCES = 'Minor Appliances'
MINOR_TECHS = ('Existing', 'New', 'New 1W standby', 'New PV panels')
MINOR_ESTIMATE_YEARS: tuple[int, int] = (DATA_START, _residential_mod.LAST_HIST_YEAR)
MINOR_EXISTING_UNAVAILABLE = 2101
MINOR_NEW_MAX = 0.15            # non-Existing share in the last estimate year
MINOR_1W_AVAILABLE = 2010
MINOR_1W_SHARE = 0.6            # New 1W standby's share of the non-Existing stock
MINOR_1W_RAMP_YEARS = 5
MINOR_ESTIMATE_SOURCE = 'Estimate: Existing-dominant minor appliance mix (residential_model_inputs.py)'


def estimated_minor_appliance_shares(year: int) -> dict[str, float]:
    """Estimated Minor Appliances technology mix in `year` (held outside MINOR_ESTIMATE_YEARS)."""
    lo, hi = MINOR_ESTIMATE_YEARS
    y = min(max(year, lo), hi)
    other = MINOR_NEW_MAX * ((y - lo) / (hi - lo)) ** 2
    ramp = min(1.0, max(0.0, (y - MINOR_1W_AVAILABLE + 1) / MINOR_1W_RAMP_YEARS))
    one_w = other * MINOR_1W_SHARE * ramp
    return {'Existing': 1.0 - other, 'New': other - one_w, 'New 1W standby': one_w,
            'New PV panels': 0.0}


def _minor_tech_gj(fixed: pl.DataFrame) -> dict[str, float]:
    """Each Minor Appliances technology's fixed-data electricity GJ per unit."""
    rows = fixed.filter(
        (pl.col('Service') == MINOR_APPLIANCES) &
        (pl.col('Parameter') == 'service_request') &
        pl.col('Technology').is_in(list(MINOR_TECHS))
    )
    gj: dict[str, float] = {}
    for tech in rows['Technology'].unique().to_list():
        r = rows.filter(pl.col('Technology') == tech)
        exact = r.filter(pl.col('Year') == '2000')
        gj[tech] = float((exact if len(exact) > 0 else r)['Value'][0])
    missing = [t for t in MINOR_TECHS if t not in gj]
    if missing:
        raise KeyError(f'Minor Appliances: no fixed-data service_request for {missing}')
    return gj


def _minor_gj_per_unit(gj: dict[str, float], year: int) -> float:
    """GJ per Minor Appliances unit at the estimated mix in `year`."""
    return sum(s * gj[t] for t, s in estimated_minor_appliance_shares(year).items())


def _minor_existing_available(fixed: pl.DataFrame) -> pl.DataFrame:
    """Keep Minor Appliances Existing purchasable (see estimated_minor_appliance_shares)."""
    mask = ((pl.col('Service') == MINOR_APPLIANCES) & (pl.col('Technology') == 'Existing')
            & (pl.col('Parameter') == 'unavailable'))
    return fixed.with_columns(
        pl.when(mask).then(pl.lit(str(MINOR_EXISTING_UNAVAILABLE))).otherwise(pl.col('Value'))
        .alias('Value'))


def _minor_estimate_rows(region: str) -> list[dict]:
    lo, hi = MINOR_ESTIMATE_YEARS
    shares = {y: estimated_minor_appliance_shares(y) for y in range(lo, hi + 1)}
    return _estimate_rows(f'CIMS.CAN.{region}.Residential.Dwellings.{MINOR_APPLIANCES}',
                          region, shares, MINOR_ESTIMATE_SOURCE)


def _build_appliance_rows(residential: pl.DataFrame, fixed: pl.DataFrame, region: str,
                           insert_order: float,
                           per_dwelling: Optional[dict[str, dict[int, float]]] = None
                           ) -> pl.DataFrame:
    """
    service_request rows (all years) from Dwellings to each appliance sub-service.

    Minor Appliances is special-cased: CEUD's raw appliance-count index
    (Table 31 "Other Appliances", ~13-20 "units"/household) isn't a literal
    quantity compatible with the fixed_data Existing-technology GJ/unit
    factor (a flat, nationally-fixed JCIMS assumption) -- multiplying the two
    overstates minor-appliance energy by roughly 20x. Instead, the quantity
    sent is CEUD's actual Minor Appliances energy use (GJ/household, from
    Table 13) divided by that year's GJ/unit at the estimated technology mix
    (estimated_minor_appliance_shares), which reproduces CEUD's historical
    total once the FICs reproduce that mix.
    """
    data = (
        residential
        .filter(
            (pl.col('province') == region) &
            (pl.col('variable') == 'appliances_per_household') &
            (pl.col('category') != 'Minor Appliances')
        )
        .sort('category', 'year')
    )

    minor_gj = _ceud_series(residential, region, 'minor_appliance_gj')
    minor_rows = pl.DataFrame()
    if len(minor_gj) > 0:
        tech_gj = _minor_tech_gj(fixed)
        minor_rows = minor_gj.with_columns(
            (pl.col('value') / pl.col('year').map_elements(
                lambda y: _minor_gj_per_unit(tech_gj, int(y)), return_dtype=pl.Float64))
            .alias('value'),
            pl.lit('unit/building').alias('unit'),
            pl.lit('Minor Appliances').alias('category'),
        )

    # TURNOVER_APPLIANCE_NODES: historical units per dwelling from
    # _appliance_units_per_dwelling; projections keep CEUD's per-household path,
    # scaled to meet it in the last historical year.
    if per_dwelling:
        def _value(cat, year, v):
            pd_ = per_dwelling.get(cat)
            if not pd_:
                return v
            if year in pd_:
                return pd_[year]
            last = max(pd_)
            base = data.filter((pl.col('category') == cat) & (pl.col('year') == last))
            if year > last and len(base) > 0 and base['value'][0]:
                return v * pd_[last] / float(base['value'][0])
            return v
        data = data.with_columns(
            pl.struct(['category', 'year', 'value'])
            .map_elements(lambda r: _value(r['category'], int(r['year']), r['value']),
                          return_dtype=pl.Float64).alias('value'))

    combined = (
        pl.concat([data, minor_rows], how='diagonal_relaxed')
        if len(minor_rows) > 0 else data
    )
    if len(combined) == 0:
        return _empty_frame()

    branch = f'CIMS.CAN.{region}.Residential.Dwellings'
    rows: list[dict] = []
    for r in combined.sort(['category', 'year']).iter_rows(named=True):
        rows.append({
            'Branch': branch,
            'Type': 'Service',
            'Region': region,
            'Sector': 'Residential',
            'Service': 'Dwellings',
            'Technology': '',
            'Parameter': 'service_request',
            'Context': '',
            'Sub_Context': '',
            'Target': f'{branch}.{r["category"]}',
            'Source': r['source'],
            'Unit': r['unit'],
            'Year': str(r['year']),
            'Value': str(r['value']),
            '_order': insert_order,
        })
    return pl.DataFrame(rows)


def _build_building_type_rows(residential: pl.DataFrame, fixed: pl.DataFrame,
                               region: str) -> pl.DataFrame:
    """
    Per Building Type technology: market_share_total (all years) at tech_order+0.3
    and service_request floorspace rows (all years) at tech_order+0.6.
    """
    bt_branch = f'CIMS.CAN.{region}.Residential.Dwellings.Building Type'

    # Pipeline building shares — all years, keyed by CIMS tech name
    bs_data = residential.filter(
        (pl.col('province') == region) &
        (pl.col('variable') == 'building_shares')
    ).sort('category', 'year')
    bs_by_tech: dict[str, list] = {}
    for r in bs_data.iter_rows(named=True):
        cims_tech = PIPELINE_TO_CIMS_BUILDING.get(r['category'], r['category'])
        bs_by_tech.setdefault(cims_tech, []).append(
            (r['year'], r['value'], r['source'])
        )
    bs_unit = bs_data['unit'][0] if len(bs_data) > 0 else '%'

    # Pipeline floorspace lookup: {cims_tech: [(year, value, source, unit)]}
    fs_data = residential.filter(
        (pl.col('province') == region) &
        (pl.col('variable') == 'floorspace_per_building')
    ).sort('category', 'year')
    fs_by_tech: dict[str, list] = {}
    for r in fs_data.iter_rows(named=True):
        cims_tech = PIPELINE_TO_CIMS_BUILDING.get(r['category'], r['category'])
        fs_by_tech.setdefault(cims_tech, []).append(
            (r['year'], r['value'], r['source'], r['unit'])
        )

    # Find Building Type technology rows in fixed data
    bt_tech_rows = fixed.filter(
        (pl.col('Service') == 'Building Type') &
        (pl.col('Parameter') == 'technology') &
        pl.col('Technology').is_not_null() &
        (pl.col('Technology') != '')
    )

    rows: list[dict] = []
    for r in bt_tech_rows.iter_rows(named=True):
        tech = r['Technology']
        tech_order = float(r['_order'])
        density = CIMS_BUILDING_TO_DENSITY.get(tech, 'LowMed Density')
        density_target = f'{bt_branch}.{density}'

        # market_share_total — all years at tech_order + 0.3
        for i, (year, value, source) in enumerate(bs_by_tech.get(tech, [])):
            rows.append({
                'Branch': bt_branch, 'Type': 'Service', 'Region': region,
                'Sector': 'Residential', 'Service': 'Building Type',
                'Technology': tech,
                'Parameter': 'market_share_total',
                'Context': '', 'Sub_Context': '', 'Target': '',
                'Source': source,
                'Unit': bs_unit, 'Year': str(year),
                'Value': str(value),
                '_order': tech_order + 0.3 + i * 1e-4,
            })

        # service_request (all years) at tech_order + 0.6
        for year, value, source, unit in fs_by_tech.get(tech, []):
            rows.append({
                'Branch': bt_branch, 'Type': 'Service', 'Region': region,
                'Sector': 'Residential', 'Service': 'Building Type',
                'Technology': tech,
                'Parameter': 'service_request',
                'Context': '', 'Sub_Context': '',
                'Target': density_target,
                'Source': source, 'Unit': unit,
                'Year': str(year), 'Value': str(value),
                '_order': tech_order + 0.6,
            })

    return pl.DataFrame(rows) if rows else _empty_frame()


def _build_vintage_bin_rows(residential: pl.DataFrame, fixed: pl.DataFrame,
                             region: str) -> pl.DataFrame:
    """market_share_total (year 2000) after each Vintage technology row."""
    rows: list[dict] = []

    for variable, density in [
        ('vintage_bins_high',   'High Density'),
        ('vintage_bins_lowmed', 'LowMed Density'),
    ]:
        data = residential.filter(
            (pl.col('province') == region) &
            (pl.col('variable') == variable) &
            (pl.col('year') == 2000)
        )
        pipe_vals: dict[str, float] = {}
        pipe_sources: dict[str, str] = {}
        for r in data.iter_rows(named=True):
            pipe_vals[r['category']] = r['value']
            pipe_sources[r['category']] = r['source']
        pipe_unit = data['unit'][0] if len(data) > 0 else '%'

        vint_tech_rows = fixed.filter(
            (pl.col('Service') == 'Vintage') &
            (pl.col('Parameter') == 'technology') &
            pl.col('Branch').str.contains(f'{density}.Vintage') &
            pl.col('Technology').is_not_null() &
            (pl.col('Technology') != '')
        )

        for r in vint_tech_rows.iter_rows(named=True):
            tech = r['Technology']
            if tech not in pipe_vals:
                continue  # >2035 bin has no pipeline data
            rows.append({
                'Branch': r['Branch'], 'Type': 'Service', 'Region': region,
                'Sector': 'Residential', 'Service': 'Vintage',
                'Technology': tech,
                'Parameter': 'market_share_total',
                'Context': '', 'Sub_Context': '', 'Target': '',
                'Source': pipe_sources.get(tech, 'CEUD'),
                'Unit': pipe_unit, 'Year': '2000',
                'Value': str(pipe_vals[tech]),
                '_order': float(r['_order']) + 0.5,
            })

    return pl.DataFrame(rows) if rows else _empty_frame()


_BIN_SHARES: Optional[dict] = None   # residential_vintage_mix.share_lookup, set in main()


def _bin_share_2000(region: str, density: str, climate: str, branch: str, tech: str,
                    default: float) -> float:
    """2000 share of tech at the "<bin> Bldg Code" heating node in branch."""
    if _BIN_SHARES is None or 'Vintage.' not in branch:
        return default
    vint = branch.split('Vintage.', 1)[1].split(' Bldg Code', 1)[0]
    return _BIN_SHARES.get((region, density, climate.lower(), vint, tech, DATA_START), default)


def _build_heating_mst_rows(residential: pl.DataFrame, fixed: pl.DataFrame,
                              region: str, variable: str,
                              service_name: str, density: str) -> pl.DataFrame:
    """
    market_share_total (year 2000) after each heating technology's lifetime rows.

    One MST row is inserted per (Branch, Technology) pair — positioned at the
    max _order of that pair's lifetime rows + 0.5, placing it after the last
    annual lifetime row and before the output block. Each vintage bin gets
    its own 2000 mix (residential_vintage_mix, the same shares
    residential_calibration uses as targets); other bins get the CEUD mix.
    """
    climate = service_name[service_name.find('(') + 1:service_name.find(')')]
    data = residential.filter(
        (pl.col('province') == region) &
        (pl.col('variable') == variable) &
        (pl.col('year') == 2000)
    )
    pipe_vals: dict[str, float] = {}
    pipe_sources: dict[str, str] = {}
    for r in data.iter_rows(named=True):
        pipe_vals[r['category']] = r['value']
        pipe_sources[r['category']] = r['source']
    pipe_unit = data['unit'][0] if len(data) > 0 else '%'

    lifetime_rows = fixed.filter(
        (pl.col('Service') == service_name) &
        (pl.col('Parameter') == 'lifetime') &
        pl.col('Branch').str.contains(density) &
        pl.col('Technology').is_not_null() &
        (pl.col('Technology') != '')
    )

    # Max _order per (Branch, Technology) — one MST insertion per context
    branch_tech_max: dict[tuple, float] = {}
    for r in lifetime_rows.iter_rows(named=True):
        key = (r['Branch'], r['Technology'])
        o = float(r['_order'])
        if key not in branch_tech_max or o > branch_tech_max[key]:
            branch_tech_max[key] = o

    rows: list[dict] = []
    for (branch, tech), max_order in branch_tech_max.items():
        rows.append({
            'Branch': branch, 'Type': 'Service', 'Region': region,
            'Sector': 'Residential', 'Service': service_name,
            'Technology': tech,
            'Parameter': 'market_share_total',
            'Context': '', 'Sub_Context': '', 'Target': '',
            'Source': pipe_sources.get(tech, 'CEUD'),
            'Unit': pipe_unit, 'Year': '2000',
            'Value': str(_bin_share_2000(region, density, climate, branch, tech,
                                         pipe_vals.get(tech, 0.0))),
            '_order': max_order + 0.5,
        })

    return pl.DataFrame(rows) if rows else _empty_frame()


def _build_cooling_rows(residential: pl.DataFrame, fixed: pl.DataFrame,
                         region: str, density: str) -> pl.DataFrame:
    """service_request rows (all years) after the Cooling inheritance row."""
    data = residential.filter(
        (pl.col('province') == region) &
        (pl.col('variable') == 'cooling_share_data')
    ).sort('category', 'year')

    if len(data) == 0:
        return _empty_frame()

    cool_branch = (
        f'CIMS.CAN.{region}.Residential.Dwellings'
        f'.Building Type.{density}.Cooling'
    )
    inherit_rows = fixed.filter(
        (pl.col('Service') == 'Cooling') &
        (pl.col('Parameter') == 'inheritance') &
        (pl.col('Branch') == cool_branch)
    )
    if len(inherit_rows) == 0:
        return _empty_frame()
    insert_order = float(inherit_rows['_order'].max()) + 0.5

    rows: list[dict] = []
    for i, r in enumerate(data.iter_rows(named=True)):
        rows.append({
            'Branch': cool_branch, 'Type': 'Service', 'Region': region,
            'Sector': 'Residential', 'Service': 'Cooling',
            'Technology': '',
            'Parameter': 'service_request',
            'Context': '', 'Sub_Context': '',
            'Target': f'{cool_branch}.{r["category"]}',
            'Source': r['source'], 'Unit': r['unit'],
            'Year': str(r['year']), 'Value': str(r['value']),
            '_order': insert_order + i * 1e-4,
        })

    return pl.DataFrame(rows) if rows else _empty_frame()


def _build_wh_split_rows(residential: pl.DataFrame, region: str,
                          insert_order: float) -> pl.DataFrame:
    """
    service_request rows (all years) splitting Water Heating demand between
    LowMed Density and High Density sub-services.
    """
    wh_branch = f'CIMS.CAN.{region}.Residential.Water Heating'
    rows: list[dict] = []

    for variable, target_suffix in [
        ('wh_lowmed', 'LowMed Density'),
        ('wh_high',   'High Density'),
    ]:
        data = residential.filter(
            (pl.col('province') == region) &
            (pl.col('variable') == variable)
        ).sort('year')
        for r in data.iter_rows(named=True):
            rows.append({
                'Branch': wh_branch, 'Type': 'Service', 'Region': region,
                'Sector': 'Residential', 'Service': 'Water Heating',
                'Technology': '',
                'Parameter': 'service_request',
                'Context': '', 'Sub_Context': '',
                'Target': f'{wh_branch}.{target_suffix}',
                'Source': r['source'], 'Unit': r['unit'],
                'Year': str(r['year']), 'Value': str(r['value']),
                '_order': insert_order,
            })

    return pl.DataFrame(rows) if rows else _empty_frame()


def _build_wh_tech_mst_rows(residential: pl.DataFrame, fixed: pl.DataFrame,
                              region: str, variable: str,
                              wh_service: str, year: int = 2000) -> pl.DataFrame:
    """
    market_share_total (at `year`, 2000 by default) after each WH
    technology's lifetime rows.

    Filters Branch to 'Water Heating' to avoid matching Building Type density
    services that share the same Service name.

    Shares are renormalized to sum to 1 within each branch: CEUD's raw shares
    can include minor fuels (e.g. kerosene, LPG, solid biomass) that have no
    corresponding fixed_data technology to land on, which would otherwise
    leave the defined technologies' total short of 1 (e.g. NS/PE LowMed
    Density summing to ~0.9948 instead of 1).
    """
    data = residential.filter(
        (pl.col('province') == region) &
        (pl.col('variable') == variable) &
        (pl.col('year') == year)
    )
    pipe_vals: dict[str, float] = {}
    pipe_sources: dict[str, str] = {}
    for r in data.iter_rows(named=True):
        pipe_vals[r['category']] = r['value']
        pipe_sources[r['category']] = r['source']
    pipe_unit = data['unit'][0] if len(data) > 0 else '%'

    lifetime_rows = fixed.filter(
        (pl.col('Service') == wh_service) &
        (pl.col('Parameter') == 'lifetime') &
        pl.col('Branch').str.contains('Water Heating') &
        pl.col('Technology').is_not_null() &
        (pl.col('Technology') != '')
    )

    branch_tech_max: dict[tuple, float] = {}
    for r in lifetime_rows.iter_rows(named=True):
        key = (r['Branch'], r['Technology'])
        o = float(r['_order'])
        if key not in branch_tech_max or o > branch_tech_max[key]:
            branch_tech_max[key] = o

    branch_totals: dict[str, float] = {}
    for branch, tech in branch_tech_max:
        branch_totals[branch] = branch_totals.get(branch, 0.0) + pipe_vals.get(tech, 0.0)

    rows: list[dict] = []
    for (branch, tech), max_order in branch_tech_max.items():
        total = branch_totals.get(branch, 0.0)
        raw_value = pipe_vals.get(tech, 0.0)
        value = raw_value / total if total > 0 else raw_value
        rows.append({
            'Branch': branch, 'Type': 'Service', 'Region': region,
            'Sector': 'Residential', 'Service': wh_service,
            'Technology': tech,
            'Parameter': 'market_share_total',
            'Context': '', 'Sub_Context': '', 'Target': '',
            'Source': pipe_sources.get(tech, 'CEUD'),
            'Unit': pipe_unit, 'Year': str(year),
            'Value': str(value),
            '_order': max_order + 0.5,
        })

    return pl.DataFrame(rows) if rows else _empty_frame()


def _annual_rows_with_continuation(branch: str, service: str, technology: str,
                                    target: str, region: str, source: str, unit: str,
                                    order: float, values_by_year: dict[int, float]) -> pl.DataFrame:
    """
    Build one service_request row per year from `values_by_year`'s earliest
    year through PROJECTION_END, holding flat at the last available (CEUD-
    covered) year's value for every year beyond it -- `collapse_constant_years`
    later folds that flat tail back into a single default row, matching the
    convention used throughout this module for CEUD-derived series.
    """
    last_hist_year = max(values_by_year.keys())
    rows: list[dict] = []
    for i, year in enumerate(range(min(values_by_year.keys()), PROJECTION_END + 1)):
        value = values_by_year.get(year, values_by_year[last_hist_year])
        rows.append({
            'Branch': branch, 'Type': 'Service', 'Region': region,
            'Sector': 'Residential', 'Service': service,
            'Technology': technology or '',
            'Parameter': 'service_request',
            'Context': '', 'Sub_Context': '',
            'Target': target,
            'Source': source, 'Unit': unit,
            'Year': str(year), 'Value': str(value),
            '_order': order + i * 1e-4,
        })
    return pl.DataFrame(rows)


def _density_floorspace_series(residential: pl.DataFrame, region: str) -> dict[str, dict[int, float]]:
    """
    Density -> year -> total floor space (m2), built the same way the CIMS
    engine itself accumulates it onto Building Type.{Density}: each building
    type's floorspace_per_building x building_shares x total households,
    summed over the building types that map to that density.
    """
    fs = {
        (r['category'], int(r['year'])): float(r['value'])
        for r in residential.filter(
            (pl.col('province') == region) & (pl.col('variable') == 'floorspace_per_building')
        ).iter_rows(named=True)
    }
    bs = {
        (r['category'], int(r['year'])): float(r['value'])
        for r in residential.filter(
            (pl.col('province') == region) & (pl.col('variable') == 'building_shares')
        ).iter_rows(named=True)
    }
    households = {
        int(r['year']): float(r['value'])
        for r in residential.filter(
            (pl.col('province') == region) & (pl.col('variable') == 'housing_thousand')
        ).iter_rows(named=True)
    }

    totals: dict[str, dict[int, float]] = {'High Density': {}, 'LowMed Density': {}}
    for pipeline_cat, cims_tech in PIPELINE_TO_CIMS_BUILDING.items():
        density = CIMS_BUILDING_TO_DENSITY[cims_tech]
        for year, hh in households.items():
            fsv = fs.get((pipeline_cat, year))
            bsv = bs.get((pipeline_cat, year))
            if fsv is None or bsv is None:
                continue
            totals[density][year] = totals[density].get(year, 0.0) + fsv * bsv * hh
    return totals


def _replace_cooling_intensity(residential: pl.DataFrame, fixed: pl.DataFrame,
                                region: str, cmix: Optional[dict] = None
                                ) -> tuple[pl.DataFrame, pl.DataFrame]:
    """
    Recalibrate the flat fixed_data Cooling intensity constant (Building
    Type.{Density}.Cooling service_request, identical for both densities) so
    that Cooling's TOTAL demand -- summed across both densities' floor space,
    split Room/Central, and shrunk by each system type's own technology mix
    -- matches CEUD's real annual "Total Space Cooling Energy Use" (Table 4).
    Same reconciliation approach as Water Heating (see `_replace_wh_intensity`):
    the original per-m2 constant was set without this downstream shrinkage in
    mind, so matching CEUD's per-m2 intensity directly at this node
    systematically misses the target (sometimes high, sometimes low --
    the original constants aren't consistently calibrated against it).
    """
    bt_branch = f'CIMS.CAN.{region}.Residential.Dwellings.Building Type'
    old_by_density: dict[str, pl.DataFrame] = {}
    drop_mask = pl.lit(False)
    for density in ['High Density', 'LowMed Density']:
        branch = f'{bt_branch}.{density}'
        target = f'{branch}.Cooling'
        mask = (
            (pl.col('Branch') == branch) &
            (pl.col('Parameter') == 'service_request') &
            (pl.col('Target') == target) &
            (pl.col('Unit') == 'GJ')
        )
        old = fixed.filter(mask)
        if len(old) > 0:
            old_by_density[density] = old
            drop_mask = drop_mask | mask
    if not old_by_density:
        return fixed, _empty_frame()

    # GJ/unit of the Room / Central mix in each year (_cooling_mix); the 2000
    # mix only if no mix is given.
    if cmix:
        def room_factor(y):
            return _cooling_gj_per_unit(cmix['Room'], y)

        def central_factor(y):
            return _cooling_gj_per_unit(cmix['Central'], y)
    else:
        rf = _weighted_tech_factor_2000(fixed, 'Room', branch_contains='Cooling')
        cf = _weighted_tech_factor_2000(fixed, 'Central', branch_contains='Cooling')
        if rf is None or cf is None:
            return fixed, _empty_frame()

        def room_factor(y):
            return rf

        def central_factor(y):
            return cf

    cooling_total_pj = _ceud_series(residential, region, 'cooling_total_pj')
    cooling_shares = _ceud_series(residential, region, 'cooling_share_data')
    room_share = cooling_shares.filter(pl.col('category') == 'Room')
    central_share = cooling_shares.filter(pl.col('category') == 'Central')
    floorspace = _density_floorspace_series(residential, region)

    def _lookup(df: pl.DataFrame, year: int) -> float:
        row = df.filter(pl.col('year') == year)
        return float(row['value'][0]) if len(row) > 0 else 0.0

    years = [y for y in cooling_total_pj['year'].to_list() if y <= _residential_mod.LAST_HIST_YEAR]
    const_by_year: dict[int, float] = {}
    for year in years:
        downstream_factor = (
            _lookup(room_share, year) * room_factor(year)
            + _lookup(central_share, year) * central_factor(year)
        )
        total_floorspace = floorspace['High Density'].get(year, 0.0) + floorspace['LowMed Density'].get(year, 0.0)
        if downstream_factor <= 0 or total_floorspace <= 0:
            continue
        target_gj = _lookup(cooling_total_pj, year) * 1e6
        const_by_year[year] = target_gj / (total_floorspace * downstream_factor)

    if not const_by_year:
        return fixed, _empty_frame()

    frames: list[pl.DataFrame] = []
    for density, old in old_by_density.items():
        branch = f'{bt_branch}.{density}'
        target = f'{branch}.Cooling'
        frames.append(_annual_rows_with_continuation(
            branch, density, '', target, region,
            old['Source'][0], old['Unit'][0], float(old['_order'].min()), const_by_year,
        ))

    fixed = fixed.filter(~drop_mask)
    return fixed, pl.concat(frames, how='diagonal_relaxed')


def _estimated_lighting_factor_by_year(fixed: pl.DataFrame, region: str) -> Optional[dict[int, float]]:
    """
    Year -> weighted-average GJ/unit conversion factor for Lighting: the
    estimated Incandescent/CFL/LED mix (estimated_lighting_shares, also
    written as the FIC fit target) weighted against each technology's
    fixed_data GJ/unit at the Lighting node. Returns None if the fixed data
    has no Lighting technologies, so the caller can fall back to
    `_weighted_tech_factor_2000`.
    """
    # GJ/unit is a flat constant per technology in fixed_data, so after
    # flatten_fixed_data's constant-year collapsing it lands on a single row
    # with Year == None rather than an explicit '2000' -- prefer an exact
    # '2000' row if one exists (mirrors _weighted_tech_factor_2000's lookup),
    # but fall back to whatever row is there instead of matching nothing.
    sr_rows = fixed.filter(
        (pl.col('Service') == 'Lighting') &
        (pl.col('Parameter') == 'service_request') &
        pl.col('Technology').is_not_null() & (pl.col('Technology') != '')
    )
    gj_per_unit: dict[str, float] = {}
    for tech in sr_rows['Technology'].unique().to_list():
        tech_rows = sr_rows.filter(pl.col('Technology') == tech)
        exact = tech_rows.filter(pl.col('Year') == '2000')
        row = exact if len(exact) > 0 else tech_rows
        gj_per_unit[tech] = float(row['Value'][0])
    if not gj_per_unit:
        return None

    missing = [t for t in LIGHTING_TECHS if t not in gj_per_unit]
    if missing:
        raise KeyError(f'{region}: no fixed-data Lighting service_request for {missing}')
    lo, hi = LIGHTING_ESTIMATE_YEARS
    return {y: sum(s * gj_per_unit[t] for t, s in estimated_lighting_shares(y).items())
            for y in range(lo, hi + 1)}


def _replace_lighting_total(residential: pl.DataFrame, fixed: pl.DataFrame,
                             region: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    """
    Recalibrate the flat fixed_data Lighting constant (Building
    Type.{Density}.Lighting service_request, identical for both densities and
    nationally uniform) so that Lighting's TOTAL demand -- summed across both
    densities' floor space and shrunk by the Incandescent/CFL/LED technology
    mix -- matches CEUD's real annual "Total Lighting Energy Use" (Table 3).

    CEUD doesn't survey lighting by bulb technology, so the technology-mix
    side of the conversion uses `_estimated_lighting_factor_by_year` (an
    external per-year Incandescent/CFL/LED estimate) where available,
    falling back to `_weighted_tech_factor_2000`'s single 2000-mix snapshot
    for any region missing that file. Either way, the resulting constant is
    still recalibrated per-year, since floor space and household counts grow
    over the historical period even independent of the technology mix.
    """
    bt_branch = f'CIMS.CAN.{region}.Residential.Dwellings.Building Type'
    lighting_target = f'CIMS.CAN.{region}.Residential.Dwellings.Lighting'
    old_by_density: dict[str, pl.DataFrame] = {}
    drop_mask = pl.lit(False)
    for density in ['High Density', 'LowMed Density']:
        branch = f'{bt_branch}.{density}'
        mask = (
            (pl.col('Branch') == branch) &
            (pl.col('Parameter') == 'service_request') &
            (pl.col('Target') == lighting_target)
        )
        old = fixed.filter(mask)
        if len(old) > 0:
            old_by_density[density] = old
            drop_mask = drop_mask | mask
    if not old_by_density:
        return fixed, _empty_frame()

    lighting_factor_by_year = _estimated_lighting_factor_by_year(fixed, region)
    fallback_factor = _weighted_tech_factor_2000(fixed, 'Lighting')
    if not lighting_factor_by_year and fallback_factor is None:
        return fixed, _empty_frame()

    def _factor_for(year: int) -> Optional[float]:
        if lighting_factor_by_year:
            if year in lighting_factor_by_year:
                return lighting_factor_by_year[year]
            nearest = min(lighting_factor_by_year, key=lambda yy: abs(yy - year))
            return lighting_factor_by_year[nearest]
        return fallback_factor

    lighting_total_pj = _ceud_series(residential, region, 'lighting_total_pj')
    floorspace = _density_floorspace_series(residential, region)

    def _lookup(df: pl.DataFrame, year: int) -> float:
        row = df.filter(pl.col('year') == year)
        return float(row['value'][0]) if len(row) > 0 else 0.0

    years = [y for y in lighting_total_pj['year'].to_list() if y <= _residential_mod.LAST_HIST_YEAR]
    const_by_year: dict[int, float] = {}
    for year in years:
        total_floorspace = floorspace['High Density'].get(year, 0.0) + floorspace['LowMed Density'].get(year, 0.0)
        factor = _factor_for(year)
        if total_floorspace <= 0 or not factor:
            continue
        target_gj = _lookup(lighting_total_pj, year) * 1e6
        const_by_year[year] = target_gj / (total_floorspace * factor)

    if not const_by_year:
        return fixed, _empty_frame()

    frames: list[pl.DataFrame] = []
    for density, old in old_by_density.items():
        branch = f'{bt_branch}.{density}'
        frames.append(_annual_rows_with_continuation(
            branch, density, '', lighting_target, region,
            old['Source'][0], old['Unit'][0], float(old['_order'].min()), const_by_year,
        ))

    fixed = fixed.filter(~drop_mask)
    return fixed, pl.concat(frames, how='diagonal_relaxed')


def _reanchored_factor(factor_by_anchor: dict[int, float], year: int) -> Optional[float]:
    """
    Re-anchored downstream factor for `year`: its own value if it was
    computed, otherwise the nearest year that has one (e.g. a year CEUD
    reports as suppressed/missing for that particular technology mix).

    `factor_by_anchor` is keyed by every year being reconciled, so this re-
    derives the technology-mix-weighted downstream factor annually instead
    of freezing it at year 2000 (or any single anchor) forever -- a factor
    frozen at one year goes increasingly stale as the (separately, correctly)
    calibrated tech competition shifts the real technology mix over time --
    e.g. a fuel's efficiency-tier split can flip almost entirely within
    15-20 years -- which otherwise makes computed demand drift further from
    CEUD's real total every year even when the base year matched exactly.
    """
    if year in factor_by_anchor:
        return factor_by_anchor[year]
    if not factor_by_anchor:
        return None
    return factor_by_anchor[min(factor_by_anchor, key=lambda a: abs(a - year))]


def _weighted_tech_factor_2000(fixed: pl.DataFrame, service: str,
                                branch_contains: Optional[str] = None,
                                target_contains: Optional[str] = None,
                                shares: Optional[dict[str, float]] = None,
                                anchor_year: int = 2000) -> Optional[float]:
    """
    Weighted-average GJ/unit conversion factor for a Tech-Compete service's
    `anchor_year` technology mix: sum(market_share_total(tech) *
    service_request(tech)). A technology can send separate service_request
    rows to several different targets (e.g. a dishwasher sends both to
    Electricity and to Water Heating) -- pass `target_contains` to restrict
    to the row(s) relevant to one of them.

    `shares` lets a caller supply technology -> market_share_total directly
    instead of reading it from `fixed` -- needed for the Water Heating
    density nodes, whose fuel-technology market shares aren't in the raw
    fixed_data CSV at all; they're pipeline-inserted from CEUD
    (`_build_wh_tech_mst_rows`) rather than hand-curated.
    """
    mask = (pl.col('Service') == service)
    if branch_contains is not None:
        mask = mask & pl.col('Branch').str.contains(branch_contains, literal=True)
    base = fixed.filter(
        mask & pl.col('Technology').is_not_null() & (pl.col('Technology') != '')
    )
    if shares is None:
        shares = {
            r['Technology']: float(r['Value'])
            for r in base.filter(pl.col('Parameter') == 'market_share_total').iter_rows(named=True)
        }
    if not shares:
        return None

    sr = base.filter(pl.col('Parameter') == 'service_request')
    if target_contains is not None:
        sr = sr.filter(pl.col('Target').str.contains(target_contains, literal=True))

    weighted = 0.0
    for tech, share in shares.items():
        tech_rows = sr.filter(pl.col('Technology') == tech)
        if len(tech_rows) == 0:
            continue
        exact = tech_rows.filter(pl.col('Year') == str(anchor_year))
        row = exact if len(exact) > 0 else tech_rows
        weighted += share * float(row['Value'][0])
    return weighted if weighted > 0 else None


def _fixed_value_by_year(fixed: pl.DataFrame, branch: str, target: str,
                          years: list[int]) -> dict[int, float]:
    """
    Year -> value for a fixed_data service_request row (Branch, Target), for
    each year in `years`. Handles both a flat/constant row (a single blank-
    Year default applied to every year) and a genuine multi-year trend
    (Dishwashing's Machine/Non-machine split moves from 60/40 in 2000 to
    77/23 by 2050) the same way, falling back to the nearest explicit year
    if a requested year has neither an exact match nor a default.
    """
    rows = fixed.filter(
        (pl.col('Branch') == branch) &
        (pl.col('Parameter') == 'service_request') &
        (pl.col('Target') == target)
    )
    by_year = {
        int(r['Year']): float(r['Value'])
        for r in rows.iter_rows(named=True) if r['Year'] is not None
    }
    default = next(
        (float(r['Value']) for r in rows.iter_rows(named=True) if r['Year'] is None), None
    )

    out: dict[int, float] = {}
    for y in years:
        if y in by_year:
            out[y] = by_year[y]
        elif default is not None:
            out[y] = default
        elif by_year:
            out[y] = by_year[min(by_year, key=lambda yy: abs(yy - y))]
    return out


# ── Hot-water appliance technology mix, by year ───────────────────────────────
# The 2000 technologies at Clothes Washing, Dishwashing.Machine and Non-
# appliance Hot Water ("Existing", "Std use") are unavailable from 2001 and
# retire over their lifetimes, and their replacements send far less hot water
# to Water Heating (a washer: 19.9 GJ -> 5.3 / 3.4). _replace_wh_intensity
# therefore needs each year's technology mix, not the 2000 one. The mix is
# rebuilt here with CIMS's own stock accounting (base stock retires linearly
# over its lifetime; new stock survives on CIMS's logistic retirement curve),
# with new purchases split by NRCan's ENERGY STAR share of Canadian shipments.
# The same mix is written as estimated_market_share_total (ESTIMATED_MS_DIR)
# so FICs can be fitted to it -- the conversion and the model then agree.
#
# Not modelled: retrofits of the retiring technologies. CIMS retrofits some
# Existing washers / Std-use stock early, which makes Water Heating up to
# ~2 PJ lower than this estimate in 2001, shrinking to ~0 by 2010 (measured
# against the 2026-11-24 Reference run). Dishwashers aren't retrofitted.
INTERCEPT_RETIREMENT = -11.513   # defaults_Parameters.csv intercept_retirement

# ENERGY STAR share of Canadian shipments. 2000-2009: NRCan, Energy Consumption
# of Major Household Appliances Shipped in Canada (CAMA 2011), Table A.1.
# 2017: NRCan, ... Trends for 2000-2017 (AHAM). Linear between, flat outside.
ENERGY_STAR_SHIPMENT_SHARE: dict[str, dict[int, float]] = {
    'Clothes Washing': {2000: 0.022, 2001: 0.092, 2002: 0.221, 2003: 0.306, 2004: 0.362,
                        2005: 0.459, 2006: 0.508, 2007: 0.584, 2008: 0.644, 2009: 0.694,
                        2017: 0.63},
    'Dishwashing':     {2000: 0.016, 2001: 0.097, 2002: 0.298, 2003: 0.565, 2004: 0.809,
                        2005: 0.908, 2006: 0.797, 2007: 0.762, 2008: 0.893, 2009: 0.895,
                        2017: 0.94},
}
# Node (relative to Residential) -> (ENERGY STAR series, ENERGY STAR tech,
# non-ENERGY STAR tech). Other available technologies (Steam washers, Top
# dishwashers) get no new purchases.
ESTIMATE_SOURCE_APPLIANCES = ('Estimate: stock turnover + NRCan ENERGY STAR shipment shares '
                              '(residential_model_inputs.py)')
ESTIMATE_SOURCE_NAHW = 'Estimate: stock turnover (residential_model_inputs.py)'
HOT_WATER_APPLIANCE_MIX = {
    'Dwellings.Clothes Washing':     ('Clothes Washing', 'High Efficiency', 'Std'),
    'Dwellings.Dishwashing.Machine': ('Dishwashing', 'High (58% Eff)', 'Std (46% Eff)'),
}


def _energy_star_share(series: str, year: int) -> float:
    pts = ENERGY_STAR_SHIPMENT_SHARE[series]
    ys = sorted(pts)
    if year <= ys[0]:
        return pts[ys[0]]
    if year >= ys[-1]:
        return pts[ys[-1]]
    lo = max(y for y in ys if y <= year)
    hi = min(y for y in ys if y >= year)
    if lo == hi:
        return pts[lo]
    return pts[lo] + (pts[hi] - pts[lo]) * (year - lo) / (hi - lo)


def _tech_params(fixed: pl.DataFrame, branch: str) -> dict[str, dict[str, float]]:
    """tech -> {lifetime, base (2000 market_share_total), unavailable, wh (GJ
    service_request to Water Heating)} from fixed_data rows at `branch`."""
    rows = fixed.filter(
        (pl.col('Branch') == branch) &
        pl.col('Technology').is_not_null() & (pl.col('Technology') != '')
    )

    def _get(tech: str, param: str, target: Optional[str] = None) -> Optional[float]:
        r = rows.filter((pl.col('Technology') == tech) & (pl.col('Parameter') == param))
        if target is not None:
            r = r.filter(pl.col('Target').str.contains(target, literal=True))
        exact = r.filter(pl.col('Year') == '2000')
        r = exact if len(exact) > 0 else r
        return float(r['Value'][0]) if len(r) > 0 else None

    out = {}
    for tech in rows['Technology'].unique().to_list():
        out[tech] = {
            'lifetime': _get(tech, 'lifetime'),
            'base': _get(tech, 'market_share_total') or 0.0,
            'unavailable': _get(tech, 'unavailable') or 9999.0,
            'wh': _get(tech, 'service_request', 'Water Heating') or 0.0,
        }
    return out


def _turnover_shares(demand: dict[int, float], params: dict[str, dict[str, float]],
                     new_mix) -> dict[int, dict[str, float]]:
    """Year -> tech -> market_share_total, from CIMS's stock accounting.

    demand: year -> service units (consecutive years from the base year).
    new_mix: year -> {tech: share of that year's new purchases}.
    """
    years = sorted(demand)
    y0 = years[0]
    base = {t: demand[y0] * p['base'] for t, p in params.items()}
    purchases: dict[int, dict[str, float]] = {}
    out = {y0: {t: p['base'] for t, p in params.items()}}
    for t in years[1:]:
        stock = {k: b * max(0.0, 1.0 - (t - y0) / params[k]['lifetime']) for k, b in base.items()}
        for p, bought in purchases.items():
            for k, q in bought.items():
                age = t - p
                stock[k] += q / (1.0 + math.exp(INTERCEPT_RETIREMENT * (1.0 - age / params[k]['lifetime'])))
        new = max(demand[t] - sum(stock.values()), 0.0)
        purchases[t] = {k: new * s for k, s in new_mix(t).items()}
        for k, q in purchases[t].items():
            stock[k] += q
        total = sum(stock.values())
        out[t] = {k: (v / total if total > 0 else 0.0) for k, v in stock.items()}
    return out


def _appliance_new_mix(node: str, params: dict[str, dict[str, float]]):
    """new-purchase split for a HOT_WATER_APPLIANCE_MIX node."""
    series, es_tech, std_tech = HOT_WATER_APPLIANCE_MIX[node]
    missing = {es_tech, std_tech} - set(params)
    if missing:
        raise ValueError(f'{node}: fixed data has no technology {sorted(missing)}')

    def mix(year: int) -> dict[str, float]:
        es = _energy_star_share(series, year)
        return {es_tech: es, std_tech: 1.0 - es}
    return mix


def _estimate_rows(branch: str, region: str, shares: dict[int, dict[str, float]],
                   source: str) -> list[dict]:
    service = branch.rsplit('.', 1)[-1]
    return [
        {'Branch': branch, 'Type': 'Service', 'Region': region, 'Sector': 'Residential',
         'Service': service, 'Technology': tech,
         'Parameter': 'estimated_market_share_total', 'Context': '', 'Sub_Context': '',
         'Target': '', 'Source': source, 'Unit': '%', 'Year': year, 'Value': share}
        for year, by_tech in sorted(shares.items()) for tech, share in sorted(by_tech.items())
    ]


# ── Cooling: technology mix from CEUD efficiencies ───────────────────────────
# Each Cooling.Room / Cooling.Central technology's GJ/unit is K / its rated
# efficiency (K = 3.41: SEER 12 -> 0.284, SEER 14 -> 0.244), and the Existing
# technologies equal CEUD's 2000 stock efficiency (Central SEER 9.59, Room EER
# 8.25). CEUD Table 27 gives, nationally, the efficiency of new units sold each
# year and of the stock. The mix is rebuilt with CIMS's own stock accounting
# (_turnover_shares; demand = CEUD's Room / Central unit stock), with each
# year's purchases split between the two available technologies that bracket
# CEUD's new-unit efficiency (in GJ/unit). Existing stays purchasable until new
# units reach the next technology's rating (2000-2005 new units were SEER 10.3
# / EER 9.35; the next technologies are SEER 12 / EER 10).
# The mix is used twice, so the two agree:
#   1. As the fit target: written as estimated_market_share_total.
#   2. To turn CEUD cooling energy into cooling service (_replace_cooling_intensity):
#      GJ per unit = sum(share x technology GJ/unit) for that year.
# The resulting stock is ~0.9 SEER less efficient than CEUD's by 2022: SEER 14
# / EER 12 aren't available until 2015, and CEUD's stock turns over faster
# than CIMS's lifetimes (18 yr Central, 13 yr Room).
COOLING_KINDS = ('Room', 'Central')
COOLING_DENSITIES = ('High Density', 'LowMed Density')
COOLING_ESTIMATE_SOURCE = ('Estimate: stock turnover + CEUD Table 27 new-unit efficiencies '
                           '(residential_model_inputs.py)')


def _cooling_branch(region: str, density: str, kind: str) -> str:
    return f'CIMS.CAN.{region}.Residential.Dwellings.Building Type.{density}.Cooling.{kind}'


def _cooling_mix(fixed: pl.DataFrame, residential: pl.DataFrame, region: str) -> dict[str, dict]:
    """{kind: {'shares': {year: {tech: share}}, 'gj': {tech: GJ/unit}, 'existing': tech,
    'existing_until': first year Existing can't be bought}} for Room and Central."""
    lo, hi = DATA_START, _residential_mod.LAST_HIST_YEAR
    out = {}
    for kind in COOLING_KINDS:
        branch = _cooling_branch(region, 'LowMed Density', kind)
        params = _tech_params(fixed, branch)
        rows = fixed.filter((pl.col('Branch') == branch) & pl.col('Technology').is_in(list(params)))

        def _val(tech, param):
            r = rows.filter((pl.col('Technology') == tech) & (pl.col('Parameter') == param))
            exact = r.filter(pl.col('Year') == '2000')
            r = exact if len(exact) > 0 else r
            return float(r['Value'][0]) if len(r) > 0 else None

        gj = {t: _val(t, 'service_request') for t in params}
        avail = {t: _val(t, 'available') or lo for t in params}
        existing = max(params, key=lambda t: params[t]['base'])

        def _series(var):
            d = residential.filter((pl.col('province') == region) & (pl.col('variable') == var)
                                   & (pl.col('category') == kind))
            ser = {int(y): float(v) for y, v in zip(d['year'].to_list(), d['value'].to_list())
                   if v is not None}
            ser = {y: v for y, v in ser.items() if v == v and v > 0}
            return {y: ser.get(y, ser[min(ser, key=lambda k: abs(k - y))]) for y in range(lo, hi + 1)}

        new_eff, stock_eff, stock = (_series(v) for v in
                                     ('cooling_new_eff', 'cooling_stock_eff', 'cooling_stock'))
        k = gj[existing] * stock_eff[lo]
        rating = {t: k / g for t, g in gj.items()}
        others = sorted((t for t in params if t != existing), key=lambda t: rating[t])
        existing_until = next((y for y in range(lo, hi + 1) if new_eff[y] >= rating[others[0]]), hi + 1)

        def mix(year: int, _ex=existing, _until=existing_until, _new=new_eff,
                _rating=rating, _avail=avail, _techs=tuple(params)) -> dict[str, float]:
            av = sorted((t for t in _techs
                         if (t == _ex and year < _until) or (t != _ex and _avail[t] <= year)),
                        key=lambda t: _rating[t])
            m = {t: 0.0 for t in _techs}
            e = _new[year]
            if e <= _rating[av[0]]:
                m[av[0]] = 1.0
            elif e >= _rating[av[-1]]:
                m[av[-1]] = 1.0
            else:
                for a, b in zip(av, av[1:]):
                    if _rating[a] <= e <= _rating[b]:
                        w = (1 / _rating[a] - 1 / e) / (1 / _rating[a] - 1 / _rating[b])
                        m[a], m[b] = 1 - w, w
                        break
            return m

        shares = _turnover_shares(stock, params, mix)
        out[kind] = {'shares': shares, 'gj': gj, 'existing': existing,
                     'existing_until': existing_until}
    return out


def _cooling_gj_per_unit(mix: dict, year: int) -> float:
    shares = mix['shares']
    y = min(max(year, min(shares)), max(shares))
    return sum(s * mix['gj'][t] for t, s in shares[y].items())


def _cooling_existing_available(fixed: pl.DataFrame, region: str, cmix: dict) -> pl.DataFrame:
    """Existing Room / Central stay purchasable until cmix's existing_until."""
    for kind, m in cmix.items():
        mask = (pl.col('Branch').is_in([_cooling_branch(region, d, kind) for d in COOLING_DENSITIES])
                & (pl.col('Technology') == m['existing']) & (pl.col('Parameter') == 'unavailable'))
        fixed = fixed.with_columns(
            pl.when(mask).then(pl.lit(str(m['existing_until']))).otherwise(pl.col('Value'))
            .alias('Value'))
    return fixed


def _cooling_estimate_rows(region: str, cmix: dict) -> list[dict]:
    rows = []
    for kind, m in cmix.items():
        for density in COOLING_DENSITIES:
            rows += _estimate_rows(_cooling_branch(region, density, kind), region,
                                   m['shares'], COOLING_ESTIMATE_SOURCE)
    return rows


# ── Refrigerators, Freezers, Ranges: mix from CEUD stock and energy ──────────
# CEUD gives each appliance's stock (Table 31) and energy (Table 13), so its
# stock-average GJ/unit is known every year (refrigerators 3.16 in 2000 ->
# 1.46 in 2022). The mix is rebuilt with CIMS's stock accounting (base stock
# retires linearly over its lifetime, purchases on CIMS's logistic curve): each
# year's new units are split between the two available technologies whose
# GJ/unit brackets what the new units must average for the stock to use CEUD's
# energy (clamped to the most / least efficient technology when out of reach).
# Ranges are two stocks: natural gas (CEUD's gas range stock; new units NG Std)
# and electric (the rest of the stock, with CEUD's range energy less the gas
# ranges' energy). The mix is used twice, so the two agree:
#   1. As the fit target: written as estimated_market_share_total.
#   2. Dwellings -> <appliance> units = CEUD energy / the mix's GJ per unit,
#      per dwelling (Dwellings is CEUD's housing stock, Table 15). This also
#      replaces CEUD's appliances per occupied household (Table 31), which x
#      housing stock overstated units by ~4-5%.
# Energy matches CEUD; unit counts don't always: with CIMS's lifetimes (17-21
# yr) the stock can't get as efficient as fast as CEUD's (freezer GJ/unit halves
# 2000-2015), and the JCIMS range technologies use more than CEUD's ranges at
# any mix, so freezer and range units run 8-16% below CEUD's stock.
# The 2000 Ranges gas / electric split is set from CEUD's gas range stock.
TURNOVER_APPLIANCE_NODES = ('Refrigerators', 'Freezers', 'Ranges')
TURNOVER_APPLIANCE_SOURCE = ('Estimate: stock turnover to CEUD appliance stock and energy '
                             '(residential_model_inputs.py)')
GAS_FUELS = ('Methane Blend', 'Natural Gas')
# Not given new purchases in the estimate: Induction (available 2020) would only
# be picked to bring range energy down to CEUD's, not because it sells.
TURNOVER_EXCLUDED_TECHS = ('Electric Induction',)


def _appliance_techs(fixed: pl.DataFrame, branch: str) -> dict[str, dict]:
    """tech -> {lifetime, base, unavailable, available, gj, gas} at an appliance node."""
    params = _tech_params(fixed, branch)
    rows = fixed.filter((pl.col('Branch') == branch) & pl.col('Technology').is_in(list(params)))
    out = {}
    for t, p in params.items():
        def _row(param):
            r = rows.filter((pl.col('Technology') == t) & (pl.col('Parameter') == param))
            exact = r.filter(pl.col('Year') == '2000')
            return exact if len(exact) > 0 else r
        sr = _row('service_request')
        av = _row('available')
        out[t] = {**p, 'gj': float(sr['Value'][0]),
                  'gas': any(g in str(sr['Target'][0]) for g in GAS_FUELS),
                  'available': float(av['Value'][0]) if len(av) > 0 else DATA_START}
    return out


def _inverse_turnover(demand: dict[int, float], energy: Optional[dict[int, float]],
                      techs: dict[str, dict]) -> dict[int, dict[str, float]]:
    """Year -> tech -> units in stock, CIMS stock accounting, new units split so the
    stock's energy matches `energy` (GJ) where reachable. energy None: new units
    all go to the least energy-intensive available technology."""
    years = sorted(demand)
    y0 = years[0]
    base_total = sum(p['base'] for p in techs.values()) or 1.0
    base = {t: demand[y0] * p['base'] / base_total for t, p in techs.items()}
    purchases: dict[int, dict[str, float]] = {}
    out = {y0: dict(base)}
    for t in years[1:]:
        stock = {k: b * max(0.0, 1.0 - (t - y0) / techs[k]['lifetime']) for k, b in base.items()}
        for p, bought in purchases.items():
            for k, q in bought.items():
                stock[k] += q / (1.0 + math.exp(INTERCEPT_RETIREMENT * (1.0 - (t - p) / techs[k]['lifetime'])))
        new = max(demand[t] - sum(stock.values()), 0.0)
        av = sorted((k for k, p in techs.items()
                     if p['available'] <= t < p['unavailable'] and k not in TURNOVER_EXCLUDED_TECHS),
                    key=lambda k: techs[k]['gj'])
        mix = {k: 0.0 for k in techs}
        if new > 0 and av:
            if energy is None:
                mix[av[0]] = 1.0
            else:
                need = (energy[t] - sum(stock[k] * techs[k]['gj'] for k in stock)) / new
                if need <= techs[av[0]]['gj']:
                    mix[av[0]] = 1.0
                elif need >= techs[av[-1]]['gj']:
                    mix[av[-1]] = 1.0
                else:
                    for a, b in zip(av, av[1:]):
                        if techs[a]['gj'] <= need <= techs[b]['gj']:
                            w = (need - techs[a]['gj']) / (techs[b]['gj'] - techs[a]['gj'])
                            mix[a], mix[b] = 1 - w, w
                            break
        purchases[t] = {k: new * m for k, m in mix.items()}
        for k, q in purchases[t].items():
            stock[k] += q
        out[t] = stock
    return out


def _appliance_mixes(fixed: pl.DataFrame, residential: pl.DataFrame, region: str) -> dict[str, dict]:
    """{node: {'shares': {year: {tech: share}}, 'gj': {year: GJ/unit}, 'energy': {year: GJ},
    'techs': ...}} for TURNOVER_APPLIANCE_NODES."""
    lo, hi = DATA_START, _residential_mod.LAST_HIST_YEAR

    def _series(var, node):
        d = residential.filter((pl.col('province') == region) & (pl.col('variable') == var)
                               & (pl.col('category') == node))
        ser = {int(y): float(v) for y, v in zip(d['year'].to_list(), d['value'].to_list())
               if v is not None and v == v and v > 0 and int(y) <= hi}
        if not ser:
            return None
        return {y: ser.get(y, ser[min(ser, key=lambda k: abs(k - y))]) for y in range(lo, hi + 1)}

    out = {}
    for node in TURNOVER_APPLIANCE_NODES:
        branch = f'CIMS.CAN.{region}.Residential.Dwellings.{node}'
        techs = _appliance_techs(fixed, branch)
        energy_pj = _series('appliance_energy_pj', node)
        stock = _series('appliance_stock', node)
        if not techs or energy_pj is None or stock is None:
            continue
        energy = {y: v * 1e6 for y, v in energy_pj.items()}
        gas = {t: p for t, p in techs.items() if p['gas']}
        elec = {t: p for t, p in techs.items() if not p['gas']}
        if gas:
            ng = _series('appliance_stock_ng', node) or {y: 0.0 for y in stock}
            ng = {y: min(ng[y], stock[y]) for y in stock}
            gas_units = _inverse_turnover(ng, None, gas)
            gas_energy = {y: sum(u * gas[k]['gj'] for k, u in gas_units[y].items()) for y in stock}
            elec_units = _inverse_turnover({y: stock[y] - ng[y] for y in stock},
                                           {y: energy[y] - gas_energy[y] for y in stock}, elec)
            units = {y: {**elec_units[y], **gas_units[y]} for y in stock}
        else:
            units = _inverse_turnover(stock, energy, techs)
        shares, gj = {}, {}
        for y, u in units.items():
            total = sum(u.values())
            shares[y] = {k: (v / total if total > 0 else 0.0) for k, v in u.items()}
            gj[y] = sum(shares[y][k] * techs[k]['gj'] for k in techs)
        out[node] = {'shares': shares, 'gj': gj, 'energy': energy, 'techs': techs,
                     'branch': branch}
    return out


def _appliance_base_shares(fixed: pl.DataFrame, amix: dict) -> pl.DataFrame:
    """Set the 2000 market_share_total of nodes with a gas / electric split (Ranges)
    to the mix's 2000 shares."""
    for node, m in amix.items():
        if not any(p['gas'] for p in m['techs'].values()):
            continue
        y0 = min(m['shares'])
        for tech, share in m['shares'][y0].items():
            mask = ((pl.col('Branch') == m['branch']) & (pl.col('Technology') == tech)
                    & (pl.col('Parameter') == 'market_share_total'))
            fixed = fixed.with_columns(
                pl.when(mask).then(pl.lit(str(share))).otherwise(pl.col('Value')).alias('Value'))
    return fixed


def _appliance_estimate_rows(region: str, amix: dict) -> list[dict]:
    rows = []
    for node, m in amix.items():
        rows += _estimate_rows(m['branch'], region, m['shares'], TURNOVER_APPLIANCE_SOURCE)
    return rows


def _appliance_units_per_dwelling(residential: pl.DataFrame, region: str,
                                  amix: dict) -> dict[str, dict[int, float]]:
    """{node: {year: units per dwelling}} = CEUD energy / mix GJ per unit / housing stock."""
    housing = _ceud_series(residential, region, 'housing_thousand')
    dwellings = {int(y): float(v) for y, v in zip(housing['year'].to_list(), housing['value'].to_list())}
    out = {}
    for node, m in amix.items():
        out[node] = {y: m['energy'][y] / m['gj'][y] / dwellings[y]
                     for y in m['gj'] if dwellings.get(y) and m['gj'][y] > 0}
    return out


def _replace_wh_intensity(residential: pl.DataFrame, fixed: pl.DataFrame,
                           region: str) -> tuple[pl.DataFrame, pl.DataFrame, list[dict]]:
    """
    Recalibrate the flat fixed_data 'unit' quantity sent from Dwellings to
    Non-appliance Hot Water so that Water Heating's TOTAL demand matches
    CEUD's real annual "Total Water Heating Energy Use" (Table 10).

    Water Heating actually has three independent contributors -- Non-
    appliance Hot Water, Dishwashing, and Clothes Washing -- which all get
    summed at the Water Heating node before it splits by density and each
    density's fuel-technology mix shrinks the total again. Matching CEUD's
    number at Non-appliance Hot Water alone (ignoring the other two, and
    ignoring the downstream density/fuel-tech shrinkage) systematically
    misses the target. Dishwashing and Clothes Washing's own GJ-per-cycle
    assumptions are fixed engineering inputs (not something CEUD reports),
    so per user direction they're left untouched -- Non-appliance Hot Water
    alone is solved for so that:

        (NAHW_contribution + Dishwashing_contribution + Clothes_Washing_contribution)
            x downstream_density_and_fueltech_factor
            == CEUD's actual annual Total Water Heating Energy Use (Table 10)

    Every hot-water-per-unit factor is taken at that year's technology mix,
    not the 2000 one: each density's fuel-technology mix is re-anchored every
    year from the CEUD targets (`_reanchored_factor`), and the Clothes
    Washing, Dishwashing.Machine and NAHW mixes come from stock turnover
    (see HOT_WATER_APPLIANCE_MIX). Those three mixes are also returned as
    estimated_market_share_total rows so FICs can be fitted to them.
    Freezing them at 2000 (Existing = 100%) made Water Heating fall ~25%
    below CEUD by 2022 as the Existing stock retired.

    Returns (fixed without the replaced rows, new NAHW service_request rows,
    estimated_market_share_total rows).
    """
    dwellings_branch = f'CIMS.CAN.{region}.Residential.Dwellings'
    nahw_target = f'{dwellings_branch}.Non-appliance Hot Water'
    nahw_mask = (
        (pl.col('Branch') == dwellings_branch) &
        (pl.col('Parameter') == 'service_request') &
        (pl.col('Target') == nahw_target)
    )
    old = fixed.filter(nahw_mask)
    if len(old) == 0:
        return fixed, _empty_frame(), []

    dw_nonmachine_factor = _weighted_tech_factor_2000(
        fixed, 'Non-machine', branch_contains='Dishwashing', target_contains='Water Heating') or 0.0
    cw_branch = f'{dwellings_branch}.Clothes Washing'
    dwm_branch = f'{dwellings_branch}.Dishwashing.Machine'
    cw_params = _tech_params(fixed, cw_branch)
    dwm_params = _tech_params(fixed, dwm_branch)
    nahw_params = _tech_params(fixed, nahw_target)

    wh_total_pj = _ceud_series(residential, region, 'wh_total_pj')
    wh_lowmed = _ceud_series(residential, region, 'wh_lowmed')
    wh_high = _ceud_series(residential, region, 'wh_high')
    # 'housing_thousand' is a misleading name -- extract_housing_stock() already
    # multiplies the raw CEUD thousands figure by 1000, so its stored value is
    # the absolute household count already.
    households = _ceud_series(residential, region, 'housing_thousand')
    dw_count = residential.filter(
        (pl.col('province') == region) &
        (pl.col('variable') == 'appliances_per_household') &
        (pl.col('category') == 'Dishwashing')
    )
    cw_count = residential.filter(
        (pl.col('province') == region) &
        (pl.col('variable') == 'appliances_per_household') &
        (pl.col('category') == 'Clothes Washing')
    )

    years = sorted(
        set(wh_total_pj['year'].to_list()) & set(wh_lowmed['year'].to_list()) &
        set(wh_high['year'].to_list()) & set(households['year'].to_list()) &
        set(dw_count['year'].to_list()) & set(cw_count['year'].to_list())
    )
    years = [y for y in years if y <= _residential_mod.LAST_HIST_YEAR]
    if not years:
        return fixed, _empty_frame(), []
    if years != list(range(years[0], years[-1] + 1)):
        raise ValueError(f'{region}: water-heating years are not consecutive: {years}')

    # Each density's fuel-technology mix (e.g. NG boiler efficiency tiers) is
    # re-anchored every year (`_reanchored_factor`) from the CEUD targets the
    # FICs are fitted to.
    f_lowmed_by_anchor: dict[int, float] = {}
    f_high_by_anchor: dict[int, float] = {}
    for anchor in years:
        lm_mst_rows = _build_wh_tech_mst_rows(
            residential, fixed, region, 'wh_tech_lowmed', 'LowMed Density', year=anchor)
        high_mst_rows = _build_wh_tech_mst_rows(
            residential, fixed, region, 'wh_tech_high', 'High Density', year=anchor)
        lm_shares = ({r['Technology']: float(r['Value']) for r in lm_mst_rows.iter_rows(named=True)}
                     if len(lm_mst_rows) > 0 else None)
        high_shares = ({r['Technology']: float(r['Value']) for r in high_mst_rows.iter_rows(named=True)}
                       if len(high_mst_rows) > 0 else None)

        fl = _weighted_tech_factor_2000(
            fixed, 'LowMed Density', branch_contains='Water Heating', shares=lm_shares, anchor_year=anchor)
        fh = _weighted_tech_factor_2000(
            fixed, 'High Density', branch_contains='Water Heating', shares=high_shares, anchor_year=anchor)
        if fl is not None:
            f_lowmed_by_anchor[anchor] = fl
        if fh is not None:
            f_high_by_anchor[anchor] = fh

    if not f_lowmed_by_anchor or not f_high_by_anchor:
        return fixed, _empty_frame(), []

    dishwashing_branch = f'{dwellings_branch}.Dishwashing'
    machine_split = _fixed_value_by_year(
        fixed, dishwashing_branch, f'{dishwashing_branch}.Machine', years)
    nonmachine_split = _fixed_value_by_year(
        fixed, dishwashing_branch, f'{dishwashing_branch}.Non-machine', years)

    def _lookup(df: pl.DataFrame, year: int) -> float:
        row = df.filter(pl.col('year') == year)
        return float(row['value'][0]) if len(row) > 0 else 0.0

    # Year-by-year technology mix of the hot-water appliances (see
    # HOT_WATER_APPLIANCE_MIX): service units = appliances/household x households.
    cw_units = {y: _lookup(cw_count, y) * _lookup(households, y) for y in years}
    dwm_units = {y: _lookup(dw_count, y) * _lookup(households, y) * machine_split.get(y, 0.0)
                 for y in years}
    cw_mix = _turnover_shares(cw_units, cw_params,
                              _appliance_new_mix('Dwellings.Clothes Washing', cw_params))
    dwm_mix = _turnover_shares(dwm_units, dwm_params,
                               _appliance_new_mix('Dwellings.Dishwashing.Machine', dwm_params))

    def _wh_per_unit(mix: dict[str, float], params: dict[str, dict[str, float]]) -> float:
        return sum(share * params[t]['wh'] for t, share in mix.items())

    # Non-appliance Hot Water: the 2000 technologies that are unavailable from
    # 2001 retire linearly; all new stock is the one technology left, so its
    # demand D solves  D * wh_new + sum_k A_k * (wh_k - wh_new) = required,
    # with A_k the retiring technology's remaining base stock.
    y0 = years[0]
    retiring = {t: p for t, p in nahw_params.items() if p['unavailable'] <= y0 + 1}
    remaining = [t for t, p in nahw_params.items() if p['unavailable'] > y0 + 1]
    if len(remaining) != 1:
        raise ValueError(f'{nahw_target}: expected one technology available after {y0}, '
                         f'got {remaining}')
    new_tech = remaining[0]
    wh_new = nahw_params[new_tech]['wh']
    wh_base = sum(p['base'] * p['wh'] for p in nahw_params.values())

    unit_by_year: dict[int, float] = {}
    nahw_mix: dict[int, dict[str, float]] = {}
    nahw_d0: Optional[float] = None
    for year in years:
        hh = _lookup(households, year)
        f_lowmed = _reanchored_factor(f_lowmed_by_anchor, year)
        f_high = _reanchored_factor(f_high_by_anchor, year)
        if f_lowmed is None or f_high is None:
            continue
        downstream_factor = _lookup(wh_lowmed, year) * f_lowmed + _lookup(wh_high, year) * f_high
        if hh <= 0 or downstream_factor <= 0:
            continue

        target_gj = _lookup(wh_total_pj, year) * 1e6
        dw_gj_per_unit = (
            machine_split.get(year, 0.0) * _wh_per_unit(dwm_mix[year], dwm_params) +
            nonmachine_split.get(year, 0.0) * dw_nonmachine_factor
        )
        dw_contribution = _lookup(dw_count, year) * hh * dw_gj_per_unit
        cw_contribution = _lookup(cw_count, year) * hh * _wh_per_unit(cw_mix[year], cw_params)
        required = target_gj / downstream_factor - dw_contribution - cw_contribution

        if year == y0:
            demand = required / wh_base
            nahw_d0 = demand
            mix = {t: p['base'] for t, p in nahw_params.items()}
        else:
            if nahw_d0 is None:
                continue
            left = {t: p['base'] * nahw_d0 * max(0.0, 1.0 - (year - y0) / p['lifetime'])
                    for t, p in retiring.items()}
            demand = (required - sum(a * (nahw_params[t]['wh'] - wh_new)
                                     for t, a in left.items())) / wh_new
            if demand <= 0:
                continue
            mix = {t: min(a / demand, 1.0) for t, a in left.items()}
            mix[new_tech] = 1.0 - sum(mix.values())
        unit_by_year[year] = demand / hh
        nahw_mix[year] = mix

    if not unit_by_year:
        return fixed, _empty_frame(), []

    estimated = (
        _estimate_rows(cw_branch, region, cw_mix, ESTIMATE_SOURCE_APPLIANCES) +
        _estimate_rows(dwm_branch, region, dwm_mix, ESTIMATE_SOURCE_APPLIANCES) +
        _estimate_rows(nahw_target, region, nahw_mix, ESTIMATE_SOURCE_NAHW)
    )

    new_rows = _annual_rows_with_continuation(
        dwellings_branch, 'Dwellings', '', nahw_target, region,
        old['Source'][0], old['Unit'][0], float(old['_order'].min()), unit_by_year,
    )
    fixed = fixed.filter(~nahw_mask)
    return fixed, new_rows, estimated


def _hdd_index(heating, region: str):
    """CEUD HDD index for one region as a year-indexed Series (empty if absent)."""
    data = heating[(heating['Region'] == region) & (heating['Variable'] == 'hdd_index')]
    return data.set_index('Year')['Value'].astype(float).sort_index()


def _weather_factors(hdd, trend=None) -> dict[int, float]:
    """{year: weather factor} for DATA_START..PROJECTION_END: the HDD index,
    times `trend` (intensity relative to its mean) where given. Projection
    years use the mean of the last HDD_PROJECTION_YEARS."""
    f = hdd if trend is None else (hdd * trend.reindex(hdd.index)).fillna(hdd)
    proj = float(f.iloc[-HDD_PROJECTION_YEARS:].mean())
    return {y: float(f.get(y, proj)) for y in range(DATA_START, PROJECTION_END + 1)}


def _heating_intensity_trend(heating, region: str, hdd) -> dict[tuple[str, str], 'pd.Series']:
    """{(density, vintage bin): year-indexed weather-normalised CEUD intensity
    / its HEATING_INTENSITY_YEARS mean}. Same data and mean as
    _heating_intensity_means, so mean x trend x HDD = the CEUD intensity."""
    lo, hi = HEATING_INTENSITY_YEARS
    data = heating[
        (heating['Region'] == region) &
        heating['Variable'].isin(DENSITY_TO_INTENSITY_VARIABLE.values()) &
        heating['Year'].between(lo, hi)
    ]
    data = data.assign(Value=data['Value'] / data['Year'].map(hdd))
    var_to_density = {v: d for d, v in DENSITY_TO_INTENSITY_VARIABLE.items()}
    out = {}
    for (var, cat), g in data.groupby(['Variable', 'Category']):
        v = g.set_index('Year')['Value'].astype(float).sort_index()
        out[(var_to_density[var], cat)] = v / v.mean()
    return out


def _heating_intensity_means(heating, region: str,
                             hdd=None) -> dict[tuple[str, str], float]:
    """
    {(density, vintage bin): mean GJ/m2 over HEATING_INTENSITY_YEARS} for one
    region. With `hdd`, each year is divided by its HDD index first
    (weather-normalised intensity).
    """
    lo, hi = HEATING_INTENSITY_YEARS
    data = heating[
        (heating['Region'] == region) &
        heating['Variable'].isin(DENSITY_TO_INTENSITY_VARIABLE.values()) &
        heating['Year'].between(lo, hi)
    ]
    if hdd is not None:
        data = data.assign(Value=data['Value'] / data['Year'].map(hdd))
    var_to_density = {v: d for d, v in DENSITY_TO_INTENSITY_VARIABLE.items()}
    return {
        (var_to_density[var], cat): float(g['Value'].mean())
        for (var, cat), g in data.groupby(['Variable', 'Category'])
    }


def _weather_node_name(heating_branch: str) -> str:
    """'...Bldg Code.Heating (Cold)' -> '...Bldg Code.Weather (Cold)'."""
    return heating_branch.replace('.Heating (', '.Weather (')


def _build_weather_node_rows(fixed: pl.DataFrame, heating_branch: str, region: str,
                             factors: dict[int, float]) -> list[dict]:
    """Fixed Ratio Weather node rows, positioned just before the Heating node."""
    heat_rows = fixed.filter(pl.col('Branch') == heating_branch)
    order = float(heat_rows['_order'].min()) - 0.5
    sp = heat_rows.filter(pl.col('Parameter') == 'service_provide')
    unit = sp['Unit'][0] if len(sp) else 'GJ of heat'
    branch = _weather_node_name(heating_branch)
    service = branch.split('.')[-1]
    base = {'Branch': branch, 'Type': 'Service', 'Region': region,
            'Sector': 'Residential', 'Service': service, 'Technology': '',
            'Context': '', 'Sub_Context': ''}
    rows = [
        {**base, 'Parameter': 'service_provide', 'Target': '', 'Source': '',
         'Unit': unit, 'Year': '', 'Value': '', '_order': order},
        {**base, 'Parameter': 'competition', 'Target': '', 'Source': '',
         'Unit': '', 'Year': '', 'Value': 'Fixed Ratio', '_order': order + 1e-3},
    ]
    # One Source for every year: collapse_constant_years groups on Source, and
    # splitting history from projection would let a repeated historical value
    # become a second blank-Year default.
    for i, (year, f) in enumerate(factors.items()):
        rows.append({**base, 'Parameter': 'service_request', 'Target': heating_branch,
                     'Source': ('CEUD HDD index x intensity trend' if WEATHER_INTENSITY_TREND
                                else 'CEUD HDD index'),
                     'Unit': 'GJ', 'Year': str(year), 'Value': str(f),
                     '_order': order + 2e-3 + i * 1e-6})
    return rows


def _apply_bc_climate_split(mean_v: dict, marine_share: float) -> dict:
    """Re-split each technology's Cold + Marine heating request so Marine
    gets marine_share. Each technology's total is unchanged, so Retrofit
    Average / Deep keep their fraction of Reference."""
    tech_total: dict[str, float] = {}
    for (tech, _), v in mean_v.items():
        tech_total[tech] = tech_total.get(tech, 0.0) + v
    out = {}
    for (tech, tgt), v in mean_v.items():
        if tgt.endswith('.Heating (Marine)'):
            out[(tech, tgt)] = tech_total[tech] * marine_share
        elif tgt.endswith('.Heating (Cold)'):
            out[(tech, tgt)] = tech_total[tech] * (1 - marine_share)
        else:
            out[(tech, tgt)] = v
    return out


def _build_heating_intensity_rows(heating, fixed: pl.DataFrame,
                                   region: str) -> tuple[pl.DataFrame, list[int]]:
    """
    Reference / Retrofit service_request rows (all years) from each Vintage
    "<bin> Bldg Code" node to its Heating node(s), from CEUD intensity.

    Each fixed-data (technology, target) row keeps its ratio to the node's
    total Reference request -- Retrofit Average / Deep stay at their JCIMS
    fraction of Reference -- and is rescaled to the CEUD mean intensity.
    BC's Heating (Cold) / (Marine) targets are first re-split to
    BC_MARINE_HEAT_SHARE (see _apply_bc_climate_split).

    With WEATHER_NODES (and an HDD index for the region) the intensity is
    weather-normalised, the rows target a Weather node instead of the
    Heating node, and the Weather node's own rows are added.

    Returns the new rows (placed at the replaced rows' positions) and the
    _order values of the fixed rows they replace. Bldg Code nodes with no
    CEUD intensity keep their fixed-data rows.
    """
    hdd = _hdd_index(heating, region) if WEATHER_NODES else None
    if hdd is not None and hdd.empty:
        print(f'  No CEUD HDD index for {region}; no Weather nodes')
        hdd = None
    trend = (_heating_intensity_trend(heating, region, hdd)
             if hdd is not None and WEATHER_INTENSITY_TREND else {})
    means = _heating_intensity_means(heating, region, hdd)
    lo, hi = HEATING_INTENSITY_YEARS
    source = f'CEUD mean {lo}-{hi}' + (' / HDD index' if hdd is not None else '')
    sr = fixed.filter(
        (pl.col('Parameter') == 'service_request') &
        pl.col('Service').str.ends_with(' Bldg Code') &
        pl.any_horizontal([pl.col('Target').str.ends_with(f'.{s}') for s in HEATING_SERVICES])
    )

    rows: list[dict] = []
    replaced: list[int] = []
    weather_done: set[str] = set()
    for (branch,), g in sr.group_by('Branch', maintain_order=True):
        parts = branch.split('.')
        density, vintage_bin = parts[-3], parts[-1].removesuffix(' Bldg Code')
        if (density, vintage_bin) not in means:
            print(f'  No CEUD heating intensity for {density} {vintage_bin}; keeping fixed data')
            continue
        intensity = means[(density, vintage_bin)]

        g = g.with_columns(pl.col('Value').cast(pl.Float64, strict=False).alias('_v'))
        mean_v = {
            (t, tgt): float(sub['_v'].mean())
            for (t, tgt), sub in g.group_by(['Technology', 'Target'], maintain_order=True)
        }
        if region == 'BC' and BC_MARINE_HEAT_SHARE is not None:
            mean_v = _apply_bc_climate_split(mean_v, BC_MARINE_HEAT_SHARE)
        ref_total = sum(v for (t, _), v in mean_v.items() if t == 'Reference')
        if not ref_total:
            print(f'  No Reference heating request at {branch}; keeping fixed data')
            continue

        for (tech, target), v in mean_v.items():
            first = g.filter((pl.col('Technology') == tech) & (pl.col('Target') == target))
            order = float(first['_order'].min())
            value = str(intensity * v / ref_total)
            if hdd is not None:
                if target not in weather_done:
                    factors = _weather_factors(hdd, trend.get((density, vintage_bin)))
                    rows.extend(_build_weather_node_rows(fixed, target, region, factors))
                    weather_done.add(target)
                target = _weather_node_name(target)
            for i, year in enumerate(range(DATA_START, PROJECTION_END + 1)):
                rows.append({
                    'Branch': branch, 'Type': 'Service', 'Region': region,
                    'Sector': 'Residential', 'Service': first['Service'][0],
                    'Technology': tech,
                    'Parameter': 'service_request',
                    'Context': '', 'Sub_Context': '',
                    'Target': target,
                    'Source': source,
                    'Unit': first['Unit'][0],
                    'Year': str(year), 'Value': value,
                    '_order': order + i * 1e-6,
                })
        replaced.extend(g['_order'].to_list())

    return (pl.DataFrame(rows) if rows else _empty_frame()), replaced


_VINTAGE_LIFETIMES: Optional[dict] = None


def _ceud_vintage_lifetimes() -> dict[tuple[str, str, str], float]:
    """{(model region, density, base bin): lifetime} from CEUD floor space by
    vintage. TR's values go to YT, NT and NU."""
    global _VINTAGE_LIFETIMES
    if _VINTAGE_LIFETIMES is not None:
        return _VINTAGE_LIFETIMES
    lo, hi = HEATING_INTENSITY_YEARS
    lmin, lmax = VINTAGE_LIFETIME_BOUNDS
    to_bin = {v: b for b, vs in _heating_mod.VINTAGE_BINS.items() for v in vs}
    var_to_density = {v: d for d, v in DENSITY_TO_INTENSITY_VARIABLE.items()}
    to_density = {t: var_to_density[v] for v, ts in _heating_mod.DENSITY_TYPES.items() for t in ts}
    out = {}
    for ceud_region in _heating_mod.REGION_FILES:
        hv = _heating_mod.compute_region(_heating_mod.load_region(ceud_region))['by_vintage']
        hv = hv.assign(bin=hv['vintage'].map(to_bin), density=hv['building_type'].map(to_density))
        hv = hv[hv['bin'].isin(BASE_VINTAGE_BINS) & hv['density'].notna() & hv['year'].between(lo, hi)]
        regions = _heating_mod.TERRITORIES if ceud_region == 'TR' else (ceud_region,)
        for (density, b), g in hv.groupby(['density', 'bin']):
            f = g.groupby('year')['floor'].sum().sort_index()
            if f.get(lo, 0.0) <= 0:
                continue
            x = f.index.to_numpy(dtype=float) - lo
            y = f.to_numpy(dtype=float) / f.loc[lo] - 1.0
            slope = float((x * y).sum() / (x * x).sum())
            life = lmax if slope >= 0 else min(max(-1.0 / slope, lmin), lmax)
            for r in regions:
                out[(r, density, b)] = round(life, 1)
    _VINTAGE_LIFETIMES = out
    return out


def _replace_vintage_lifetimes(fixed: pl.DataFrame, region: str) -> pl.DataFrame:
    """Base-vintage lifetimes set to the CEUD-fitted values, on the Vintage
    technology and on every technology at its "<bin> Bldg Code" node."""
    if not VINTAGE_LIFETIMES_FROM_CEUD:
        return fixed
    life = _ceud_vintage_lifetimes()
    mapping: dict[tuple[str, str], str] = {}   # (branch, technology or '*') -> lifetime
    for (r, density, b), v in life.items():
        if r != region:
            continue
        vint = f'CIMS.CAN.{region}.Residential.Dwellings.Building Type.{density}.Vintage'
        mapping[(vint, b)] = str(v)
        mapping[(f'{vint}.{b} Bldg Code', '*')] = str(v)
    if not mapping:
        print(f'  No CEUD vintage lifetimes for {region}')
        return fixed
    keys = pl.concat_str([pl.col('Branch'), pl.col('Technology')], separator='|')
    node_keys = pl.concat_str([pl.col('Branch'), pl.lit('*')], separator='|')
    flat = {f'{b}|{t}': v for (b, t), v in mapping.items()}
    is_life = (pl.col('Parameter') == 'lifetime') & pl.col('Technology').is_not_null() & (pl.col('Technology') != '')
    hit_tech = is_life & keys.is_in(list(flat))
    hit_node = is_life & node_keys.is_in(list(flat))
    value = (pl.when(hit_tech).then(keys.replace_strict(flat, default=None))
             .when(hit_node).then(node_keys.replace_strict(flat, default=None))
             .otherwise(pl.col('Value')))
    source = (pl.when(hit_tech | hit_node)
              .then(pl.lit(f'CEUD floor space {HEATING_INTENSITY_YEARS[0]}-{HEATING_INTENSITY_YEARS[1]}'))
              .otherwise(pl.col('Source')))
    return fixed.with_columns(value.alias('Value'), source.alias('Source'))


def _check_shell_lifetimes(df: pl.DataFrame, region: str) -> None:
    """Every technology at a "<bin> Bldg Code" node must have its Vintage
    technology's lifetime (see module docstring). Raises ValueError if not."""
    life = df.filter((pl.col('Parameter') == 'lifetime') & pl.col('Technology').is_not_null()
                     & (pl.col('Technology') != ''))
    vint = {(r['Branch'], r['Technology']): r['Value'] for r in life.iter_rows(named=True)
            if r['Branch'].endswith('.Vintage')}
    bad = []
    for r in life.iter_rows(named=True):
        if not r['Branch'].endswith(' Bldg Code'):
            continue
        branch, node = r['Branch'].rsplit('.', 1)
        v = vint.get((branch, node.removesuffix(' Bldg Code')))
        if v is not None and float(v) != float(r['Value']):
            bad.append(f"{r['Branch']} [{r['Technology']}] {r['Value']} vs Vintage {v}")
    if bad:
        raise ValueError(f'{region}: Bldg Code lifetimes differ from their Vintage technology:\n  '
                         + '\n  '.join(bad[:20]))


def _assemble_region(fixed: pl.DataFrame, residential: pl.DataFrame,
                      multipliers: pl.DataFrame, heating, region: str
                      ) -> tuple[pl.DataFrame, list[dict]]:
    """
    Build the complete model-inputs DataFrame for one region by interleaving
    fixed structural data with pipeline-derived rows at the correct positions.
    Also returns the region's estimated_market_share_total rows (fit targets
    for FICs, written to ESTIMATED_MS_DIR by main()).
    """
    # 0. Recalculate end-use demand quantities from CEUD's real annual data,
    #    in place of the flat/smoothed constants baked into fixed_data.
    amix = _appliance_mixes(fixed, residential, region)
    fixed = _appliance_base_shares(fixed, amix)
    cmix = _cooling_mix(fixed, residential, region)
    fixed, cooling_intensity_rows = _replace_cooling_intensity(residential, fixed, region, cmix)
    fixed = _cooling_existing_available(fixed, region, cmix)
    fixed, wh_intensity_rows, estimated_rows = _replace_wh_intensity(residential, fixed, region)
    fixed = _minor_existing_available(fixed)
    estimated_rows = (list(estimated_rows) + _minor_estimate_rows(region)
                      + _lighting_estimate_rows(region) + _cooling_estimate_rows(region, cmix)
                      + _appliance_estimate_rows(region, amix))
    fixed, lighting_total_rows = _replace_lighting_total(residential, fixed, region)
    fixed = _replace_vintage_lifetimes(fixed, region)

    # 1. Housing before all fixed data
    housing = _build_housing_rows(
        residential, region,
        start_order=float(fixed['_order'].min()) - 1000.0,
    )

    # 2. Price multipliers after Residential sector header
    res_header_max = float(
        fixed.filter(
            (pl.col('Branch') == f'CIMS.CAN.{region}.Residential') &
            pl.col('Parameter').is_in(['service_provide', 'competition'])
        )['_order'].max()
    )
    prices = _build_price_mult_rows(multipliers, region, res_header_max + 0.5)

    # 3. Appliances after Dwellings service_request → Building Type
    bt_sr_rows = fixed.filter(
        (pl.col('Service') == 'Dwellings') &
        (pl.col('Parameter') == 'service_request') &
        pl.col('Target').str.ends_with('.Building Type')
    )
    bt_sr_order = (
        float(bt_sr_rows['_order'].max()) if len(bt_sr_rows) > 0
        else res_header_max + 2
    )
    appliances = _build_appliance_rows(residential, fixed, region, bt_sr_order + 0.5,
                                       _appliance_units_per_dwelling(residential, region, amix))

    # 4. Building type market_share_total + service_request per technology
    bt_rows = _build_building_type_rows(residential, fixed, region)

    # 5. Vintage bin market_share_total (year 2000)
    vb_rows = _build_vintage_bin_rows(residential, fixed, region)

    # 6. Heating market_share_total (year 2000): Cold for all; Marine for BC only
    heat_cold_high = _build_heating_mst_rows(
        residential, fixed, region,
        'heating_high_cold', 'Heating (Cold)', 'High Density',
    )
    heat_cold_lm = _build_heating_mst_rows(
        residential, fixed, region,
        'heating_lowmed_cold', 'Heating (Cold)', 'LowMed Density',
    )
    heat_mar_high = _empty_frame()
    heat_mar_lm   = _empty_frame()
    if region == 'BC':
        heat_mar_high = _build_heating_mst_rows(
            residential, fixed, region,
            'heating_high_marine', 'Heating (Marine)', 'High Density',
        )
        heat_mar_lm = _build_heating_mst_rows(
            residential, fixed, region,
            'heating_lowmed_marine', 'Heating (Marine)', 'LowMed Density',
        )

    # 7. Cooling service_request after each density's inheritance row
    cool_high = _build_cooling_rows(residential, fixed, region, 'High Density')
    cool_lm   = _build_cooling_rows(residential, fixed, region, 'LowMed Density')

    # 8. Water Heating density split after Water Heating competition
    wh_comp_order = _find_max_order(fixed, 'Water Heating', 'competition')
    if wh_comp_order is None:
        wh_comp_order = res_header_max + 10
    wh_split = _build_wh_split_rows(residential, region, wh_comp_order + 0.5)

    # 9. WH technology market_share_total (year 2000)
    wh_mst_lm   = _build_wh_tech_mst_rows(
        residential, fixed, region, 'wh_tech_lowmed', 'LowMed Density'
    )
    wh_mst_high = _build_wh_tech_mst_rows(
        residential, fixed, region, 'wh_tech_high', 'High Density'
    )

    # 10. Space-heating intensity: Vintage Bldg Code -> Heating service_request
    heat_sr, replaced = _build_heating_intensity_rows(heating, fixed, region)
    fixed = fixed.filter(~pl.col('_order').is_in(replaced))

    all_frames = [
        fixed.cast({'_order': pl.Float64}),
        housing, prices, appliances, bt_rows, vb_rows,
        heat_cold_high, heat_cold_lm, heat_mar_high, heat_mar_lm,
        cool_high, cool_lm, wh_split, wh_mst_lm, wh_mst_high, heat_sr,
        cooling_intensity_rows, wh_intensity_rows, lighting_total_rows,
    ]

    combined = pl.concat(
        [f for f in all_frames if len(f) > 0],
        how='diagonal_relaxed',
    ).sort('_order')

    return combined.select(OUTPUT_COLS), estimated_rows


# ── main ───────────────────────────────────────────────────────────────────────

def main() -> dict[str, pl.DataFrame]:
    """Assemble residential model inputs and write one CSV per region."""
    print('=' * 60)
    print('RESIDENTIAL MODEL INPUTS')
    print('=' * 60)

    print('\nLoading pipeline data...')
    _residential_results = _residential_mod.main(export_csv=False)
    global _BIN_SHARES
    print('Heating mix by vintage bin (residential_vintage_mix)...')
    _BIN_SHARES = _vintage_mix_mod.share_lookup(
        _vintage_mix_mod.vintage_heating_shares(_residential_results))
    residential = (
        pl.concat(list(_residential_results.values()), how='diagonal_relaxed')
        .with_columns(
            pl.when(pl.col('year') <= _residential_mod.LAST_HIST_YEAR)
            .then(pl.lit('CEUD'))
            .otherwise(pl.lit('Assumptions'))
            .alias('source')
        )
    )
    multipliers = pl.from_pandas(_energy_price_mod.load_multipliers())
    heating = _heating_mod.main(export_csv=False)
    print(
        f'  Residential data: {len(residential):,} rows, '
        f'regions: {sorted(residential["province"].unique().to_list())}'
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results: dict[str, pl.DataFrame] = {}

    for region in sorted(REGIONS):
        fixed_path = FIXED_INPUT_DIR / f'residential_{region.lower()}.csv'
        if not fixed_path.exists():
            print(f'  Skipping {region} — fixed data not found: {fixed_path.name}')
            continue
        if region not in residential['province'].unique().to_list():
            print(f'  Skipping {region} — no pipeline data for this region')
            continue

        try:
            print(f'\n{region}:')
            print('  Flattening fixed data...')
            fixed = read_fixed_data_file(fixed_path, year_max=PROJECTION_END).with_row_index('_order')

            print('  Assembling...')
            output, estimated_rows = _assemble_region(fixed, residential, multipliers, heating, region)
            output = collapse_constant_years(output)
            _check_shell_lifetimes(output, region)
            if estimated_rows:
                ESTIMATED_MS_DIR.mkdir(parents=True, exist_ok=True)
                est_path = ESTIMATED_MS_DIR / f'estimated_market_share_total_{region.lower()}.csv'
                pl.DataFrame(estimated_rows).write_csv(est_path)
                print(f'  Wrote {len(estimated_rows):,} estimated-mix rows -> {est_path.name}')

            out_path = OUTPUT_DIR / f'residential_{paths.region_file_code(region)}.csv'
            write_model_csv(output, str(out_path))
            print(f'  Wrote {len(output):,} rows → {out_path.name}')
            results[region] = output

        except Exception as exc:
            print(f'  ERROR: {exc}')
            import traceback
            traceback.print_exc()

    print('\n' + '=' * 60)
    print('SUMMARY')
    print('=' * 60)
    print(f'Regions complete: {len(results)}/{len(REGIONS)}')
    print(f'Output directory: {OUTPUT_DIR}')
    print('=' * 60)

    return results


if __name__ == '__main__':
    main()
