"""
Commercial Pipeline — Model Inputs

Combines fixed structural parameters with CEUD pipeline data into
CIMS-formatted CSVs (one per region).

Sources
-------
Fixed structural parameters
    extracted/legacy/fixed-data/commercial/commercial_{region}.csv
    Flattened from wide (2000–2050 year columns) to long format.
    AT is used as template for NL/PE/NS/NB; BC is used for YT/NT/NU.

Total floorspace  (service_request rows)
    processed/gov-can/nrcan/ceud/commercial.csv  →  variable = 'total_floorspace'
    Placed as Region-level service_request before the Commercial sector block.

Energy price multipliers  (multiplier_price rows)
    processed/energy-prices/energy-price-multipliers.csv
    Inserted after the Commercial sector header (service_provide / competition).

Building shell shares  (market_share_total, year 2000 only)
    processed/gov-can/nrcan/ceud/commercial.csv  →  variable = 'building_shell_shares'
    Inserted after the Shell service header rows (service_provide, competition,
    intercept_retirement), before the Shell activity sub-service sections.
    BC splits each activity 25 % cold / 75 % marine.

HVAC Cold / Marine and Hot Water market_share_total  (year 2000 only)
    processed/gov-can/nrcan/ceud/commercial.csv  →  variables hvac_cold / hvac_marine / hot_water_tech
    Spliced between the 'lifetime' and 'output' parameter blocks for each
    technology within those service sections.

Shell -> HVAC service_request  (see _build_hvac_intensity_rows)
    processed/gov-can/nrcan/ceud/commercial.csv  ->  variable = 'hvac_intensity'
    Replaces the fixed-data Buildings.Shell.<Activity> -> HVAC (Cold)/(Marine)
    service_request rows (one per shell technology) with the CEUD space-heating
    intensity, averaged over HVAC_INTENSITY_YEARS (from the break year in a
    HEATING_LEVEL_BREAKS region).  Each shell tier keeps its fixed-data ratio
    to Std, and BC's Cold/Marine nodes keep their climate split, so only the
    overall level is recalibrated.  HVAC's own technology service_request rows
    to fuels / Motive Power are untouched fixed data; its rows to Cooling are
    dropped (Cooling is requested by the Weather nodes, below).

Weather nodes  (WEATHER_NODES; service_provide / competition / service_request)
    processed/gov-can/nrcan/ceud/commercial.csv  ->  variables 'hdd_index',
    'space_cooling_energy'
    A Fixed Ratio "Weather (Cold|Marine)" node is added under each
    Buildings.Shell.<Activity> node, and that activity's technologies request
    it instead of HVAC -- so the only service_request into HVAC comes from the
    Shell subtree and HVAC stays a pure technology-competition node (same
    arrangement as residential's '<bin> Bldg Code.Weather (<climate>)').  Its
    service_request to HVAC is the CEUD Heating Degree-Day Index (historical
    years; mean of the last HDD_PROJECTION_YEARS thereafter), times a
    pre-break level before the break year in a HEATING_LEVEL_BREAKS region,
    and the Shell intensity above is the weather-normalised mean.  Each Weather
    node also requests Cooling, one value per year that reproduces CEUD Table 2
    Space Cooling (_cooling_requests), so cooling follows its own data rather
    than heating.  A node without technologies isn't vintage-weighted, so these
    year-to-year values reach all floor space rather than only new stock.

Output columns
--------------
Branch, Type, Region, Sector, Service, Technology, Parameter,
Context, Sub_Context, Target, Source, Unit, Year, Value
"""


import pandas as pd
import polars as pl

# ── path setup ─────────────────────────────────────────────────────────────────
from CIMS.data_processing.utils.flatten_fixed_data import read_fixed_data_file

import CIMS.data_processing.source.nrcan.ceud.commercial.commercial as _commercial_mod

import CIMS.data_processing.source.energy_prices.load as _energy_price_mod

import CIMS.data_processing.source.cer.cer_resd_demand as _cer_resd_mod

from CIMS.data_processing.common import paths
from CIMS.data_processing.utils import estimated_shares
from CIMS.data_processing.utils.controls_conversions import DATA_START, PROJECTION_END
from CIMS.data_processing.utils.currency import write_model_csv
from CIMS.data_processing.utils.collapse_constant_years import collapse_constant_years
from CIMS.data_processing.utils.feedstock_demand import build_feedstock_rows

# ── configuration ──────────────────────────────────────────────────────────────
FIXED_INPUT_DIR = paths.FIXED_DATA / 'commercial'
OUTPUT_DIR      = paths.MODEL_SECTOR / 'commercial'

OUTPUT_COLS = [
    'Branch', 'Type', 'Region', 'Sector', 'Service', 'Technology',
    'Parameter', 'Context', 'Sub_Context', 'Target', 'Source', 'Unit',
    'Year', 'Value',
]

# Each pipeline region maps directly to its own fixed-data file.
FIXED_TEMPLATE: dict[str, str] = {
    'AB': 'AB', 'BC': 'BC', 'MB': 'MB', 'NB': 'NB', 'NL': 'NL',
    'NS': 'NS', 'NT': 'NT', 'NU': 'NU', 'ON': 'ON', 'PE': 'PE',
    'QC': 'QC', 'SK': 'SK', 'YT': 'YT',
}

# Share of BC's commercial floor space in each climate zone, applied to every
# activity's CEUD floorspace share (_build_shell_share_rows). CEUD carries no
# climate-zone split of its own, so this is a modelling assumption, not a
# measured quantity -- it is the only statement of it in the pipeline, and
# commercial_calibration.py mirrors it so the two stay consistent. 75/25 lines
# up with the split implied by residential's own BC fixed data, where each
# Bldg Code node's Marine and Cold heating requests sit at a uniform 0.63249
# Marine share -- 75/25 floor space once that figure's embedded climate
# correction (MARINE_TO_COLD_RATIO, 0.5725) is backed out.
BC_COLD_FRACTION   = 0.25
BC_MARINE_FRACTION = 0.75
BC_TERRITORY_CODES = {'YT', 'NT', 'NU'}

# How many of the most recent historical years' feedstock-per-floorspace
# ratio to average when projecting feedstock demand beyond LAST_HIST_YEAR.
FEEDSTOCK_RATIO_YEARS = 5

# Pipeline building_shell_shares category → CIMS Shell sub-service name
CAT_TO_COLD_SVC: dict[str, str] = {
    'Wholesale':                         'Wholesale (Cold)',
    'Retail':                            'Retail (Cold)',
    'Transportation and Warehousing':    'Transportation and Warehousing (Cold)',
    'Information and Cultural':          'Information and Cultural (Cold)',
    'Offices':                           'Offices (Cold)',
    'Educational':                       'Educational (Cold)',
    'Healthcare and Social Assistance':  'Healthcare and Social Assistance (Cold)',
    'Arts Entertainment and Recreation': 'Arts Entertainment and Recreation (Cold)',
    'Accommodation and Food Services':   'Accommodation and Food services (Cold)',
    'Other Services':                    'Other Services (Cold)',
}
CAT_TO_MARINE_SVC: dict[str, str] = {
    k: v.replace('(Cold)', '(Marine)') for k, v in CAT_TO_COLD_SVC.items()
}

# Energies whose price target is region-specific (CIMS.CAN.{region}.{energy})
REGION_SPECIFIC_ENERGIES: set[str] = {
    'Electricity', 'Biodiesel',
    'Ethanol', 'Hydrogen',
}

# Parameter ordering within HVAC / Hot Water technology blocks
_PARAMS_BEFORE_MST = {'technology', 'available', 'unavailable', 'lifetime'}
_PARAMS_AFTER_MST  = {'output', 'fcc', 'capital_recovery', 'fom',
                      'service_request', 'market_share_new_max'}

# Shell.<Activity> -> HVAC service_request intensity. CIMS vintage-weights a
# technology's service_request, so the year-to-year signal in a per-shell-tech
# rate can't reach the model intact -- old floorspace keeps its base-year
# value and new stock is diluted toward the existing mix. A single historical
# mean is used instead, and the annual weather signal is carried by the
# Weather node below, which has no technologies to vintage-weight.
# Default window 2016 onward: recent years only, so the flat mean reflects
# today's building stock. A region in HEATING_LEVEL_BREAKS starts its window
# at its own break year instead (see _intensity_window).
HVAC_INTENSITY_YEARS: tuple[int, int] = (2016, _commercial_mod.LAST_HIST_YEAR)
HVAC_SERVICES: tuple[str, ...] = ('HVAC (Cold)', 'HVAC (Marine)')

# Step changes in CEUD / CER commercial Space Heating per m2 per HDD: both
# series (they share a source) jump ~20-30 % to a new, flat level in these
# regions in these years, almost all of it natural gas, while floor space
# (CEUD and CER's own vFloorSpace) grows ~1 %/yr. It looks like a reporting
# change, not weather or building stock. For each region here the Shell ->
# Weather intensity is the mean from the break year on, so projections use the
# post-break level. Historical years don't depend on it: the Weather -> HVAC
# factor reproduces each year's CEUD intensity (_activity_weather_factors), so
# the pre-break level (HDD index x mean pre-break / post-break intensity) is
# only a fallback for a historical year with no CEUD value.
HEATING_LEVEL_BREAKS: dict[str, int] = {'ON': 2016, 'SK': 2016, 'AB': 2017, 'MB': 2017}

# Weather -> Cooling: each region's Cooling demand is requested by its Weather
# nodes (node level, so not vintage-weighted), one value per year that
# reproduces CEUD Table 2 Space Cooling in historical years; projection years
# use the mean of the last COOLING_PROJECTION_YEARS historical values. The
# fixed-data HVAC technology -> Cooling rows (JCIMS 1.0) are dropped.
COOLING_PROJECTION_YEARS: int = 10
COOLING_SERVICE = 'Cooling'
# Shell technology carrying 100 % of year-2000 market share (LEED Silver /
# Platinum only become available later), so it anchors the rescaling the same
# way 'Reference' does on the residential side.
HVAC_ANCHOR_TECH = 'Std'

# Weather nodes: a Fixed Ratio "Weather (<climate>)" node under each Shell
# activity node, between that activity's technologies and the HVAC node,
# carrying the CEUD heating degree-day index. Its node-level service_request
# isn't vintage-weighted.
WEATHER_NODES: bool = True
# Projection-year weather factor = mean HDD index over the last N CEUD years.
HDD_PROJECTION_YEARS: int = 10


# ── helpers ────────────────────────────────────────────────────────────────────

def _empty_frame() -> pl.DataFrame:
    return pl.DataFrame({c: pl.Series([], dtype=pl.Utf8) for c in OUTPUT_COLS + ['_order']})


def _build_floorspace_rows(commercial: pl.DataFrame, region: str,
                            start_order: float) -> pl.DataFrame:
    """Region-level service_request rows from the total_floorspace pipeline data."""
    data = (
        commercial
        .filter((pl.col('region') == region) & (pl.col('variable') == 'total_floorspace'))
        .sort('year')
    )
    n = len(data)
    return data.select([
        pl.lit(f'CIMS.CAN.{region}').alias('Branch'),
        pl.lit('Region').alias('Type'),
        pl.lit(region).alias('Region'),
        pl.lit('Commercial').alias('Sector'),
        pl.lit('').alias('Service'),
        pl.lit('').alias('Technology'),
        pl.lit('service_request').alias('Parameter'),
        pl.lit('').alias('Context'),
        pl.lit('').alias('Sub_Context'),
        pl.lit(f'CIMS.CAN.{region}.Commercial').alias('Target'),
        pl.col('source').alias('Source'),
        pl.col('unit').alias('Unit'),
        pl.col('year').cast(pl.String).alias('Year'),
        pl.col('value').cast(pl.String).alias('Value'),
        pl.Series('_order', [start_order + i for i in range(n)],
                  dtype=pl.Float64).alias('_order'),
    ])


def _build_price_mult_rows(multipliers: pl.DataFrame, region: str,
                            start_order: float) -> pl.DataFrame:
    """
    multiplier_price rows for the Commercial sector.

    All rows receive _order values clustered tightly at start_order with a
    step of 1e-4 so they sort as a single block between the two adjacent
    fixed-data rows (competition and the first service_request).
    """
    data = (
        multipliers
        .filter((pl.col('Sector') == 'Commercial') & (pl.col('Region') == region))
        .sort('Energy', 'Year')
    )
    n = len(data)
    return data.select([
        pl.lit(f'CIMS.CAN.{region}.Commercial').alias('Branch'),
        pl.lit('Sector').alias('Type'),
        pl.lit(region).alias('Region'),
        pl.lit('Commercial').alias('Sector'),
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



# Buildings -> end-use targets whose service_request rows are computed from
# CEUD (see commercial.py:compute_enduse_service_requests) rather than
# hardcoded. Maps the pipeline variable name to the target's branch under
# CIMS.CAN.<region>.Commercial. Motive Power (CEUD Auxiliary Motors) is a
# sector-level node; Buildings requests it in place of the fixed-data HVAC
# technology -> Motive Power rows, which _assemble_region drops.
ENDUSE_VARIABLE_TARGETS: dict[str, str] = {
    'lighting_service_request':      'Buildings.Lighting',
    'refrigeration_service_request': 'Buildings.Refrigeration',
    'cooking_service_request':       'Buildings.Cooking',
    'hot_water_service_request':     'Buildings.Hot Water',
    'plug_load_service_request':     'Buildings.Plug Load',
    'motive_power_service_request':  'Motive Power',
    'street_lighting_service_request': 'Street Lighting',
}
MOTIVE_POWER_SERVICE = 'Motive Power'
STREET_LIGHTING_SERVICE = 'Street Lighting'


def _street_lighting_node_rows(region: str, start_order: float) -> pl.DataFrame:
    """
    The Commercial -> Street Lighting node, which is not in the fixed data:
    one technology requesting 1 GJ of electricity per GJ of service (CEUD
    reports street lighting as energy, not as lamps). Buildings requests it
    per m2 (ENDUSE_VARIABLE_TARGETS) from CEUD Street Lighting energy.
    """
    node = f'CIMS.CAN.{region}.Commercial.{STREET_LIGHTING_SERVICE}'
    tech = 'Street Lights'
    rows = [
        ('', 'service_provide', '', 'GJ', '', ''),
        ('', 'competition', '', '', '', 'Tech Compete'),
        (tech, 'technology', '', '', '', ''),
        (tech, 'available', '', 'Year', '', '1900'),
        (tech, 'unavailable', '', 'Year', '', '2101'),
        (tech, 'lifetime', '', 'Years', '', '20'),
        (tech, 'market_share_total', '', '%', '2000', '1.0'),
        (tech, 'output', '', 'node unit', '', '1.0'),
        (tech, 'fcc', '', '$', '', '0.0'),
        (tech, 'fom', '', '$', '', '0.0'),
        (tech, 'service_request', f'CIMS.CAN.{region}.Electricity', 'GJ', '', '1.0'),
    ]
    return pl.DataFrame([{
        'Branch': node, 'Type': 'Service', 'Region': region, 'Sector': 'Commercial',
        'Service': STREET_LIGHTING_SERVICE, 'Technology': t, 'Parameter': p,
        'Context': '', 'Sub_Context': '', 'Target': target,
        'Source': 'CEUD Street Lighting' if p == 'service_request' else '',
        'Unit': unit, 'Year': year, 'Value': value,
        '_order': start_order + i * 0.01,
    } for i, (t, p, target, unit, year, value) in enumerate(rows)])


def _build_enduse_service_request_rows(commercial: pl.DataFrame, region: str,
                                        start_order: float) -> pl.DataFrame:
    """
    Buildings -> {Lighting, Refrigeration, Cooking, Hot Water, Plug Load,
    Motive Power, Street Lighting} service_request rows (all years), computed from CEUD end-use
    energy in commercial.py's compute_enduse_service_requests(). Replaces the
    hand-fixed constants _assemble_region() strips out of `fixed` for the
    five Buildings sub-services (and the HVAC -> Motive Power rows).

    _order values are packed into a narrow band just above start_order (the
    surviving Buildings -> Shell row) so they land in the same spot the
    stripped fixed-data rows used to occupy, in the same Lighting /
    Refrigeration / Cooking / Hot Water / Plug Load order.
    """
    branch = f'CIMS.CAN.{region}.Commercial.Buildings'
    sector = f'CIMS.CAN.{region}.Commercial'
    frames = []

    for var_idx, (variable, path) in enumerate(ENDUSE_VARIABLE_TARGETS.items()):
        data = (
            commercial
            .filter((pl.col('region') == region) & (pl.col('variable') == variable))
            .sort('year')
        )
        n = len(data)
        if n == 0:
            continue
        frames.append(data.select([
            pl.lit(branch).alias('Branch'),
            pl.lit('Service').alias('Type'),
            pl.lit(region).alias('Region'),
            pl.lit('Commercial').alias('Sector'),
            pl.lit('Buildings').alias('Service'),
            pl.lit('').alias('Technology'),
            pl.lit('service_request').alias('Parameter'),
            pl.lit('').alias('Context'),
            pl.lit('').alias('Sub_Context'),
            pl.lit(f'{sector}.{path}').alias('Target'),
            pl.col('source').alias('Source'),
            pl.col('unit').alias('Unit'),
            pl.col('year').cast(pl.String).alias('Year'),
            pl.col('value').cast(pl.String).alias('Value'),
            pl.Series('_order', [start_order + var_idx * 0.01 + j * 1e-4 for j in range(n)],
                      dtype=pl.Float64).alias('_order'),
        ]))

    return pl.concat(frames, how='diagonal_relaxed') if frames else _empty_frame()


def _build_shell_share_rows(commercial: pl.DataFrame, region: str,
                             insert_order: float) -> pl.DataFrame:
    """
    service_request rows (all years) for each Shell activity sub-service.

    The building_shell_shares from the pipeline give the fraction of total
    Shell demand that flows to each activity sub-service each year.  These
    are emitted as service_request rows from the Shell service, with Target
    pointing to the corresponding Shell sub-service branch.
    BC splits each activity 25 % cold / 75 % marine.
    """
    data = (
        commercial
        .filter(
            (pl.col('region') == region) &
            (pl.col('variable') == 'building_shell_shares')
        )
        .sort('category', 'year')
    )
    branch = f'CIMS.CAN.{region}.Commercial.Buildings.Shell'
    is_bc  = (region == 'BC')
    rows: list[dict] = []

    for r in data.iter_rows(named=True):
        cat, val, yr = r['category'], r['value'], str(r['year'])
        cold_svc   = CAT_TO_COLD_SVC.get(cat)
        marine_svc = CAT_TO_MARINE_SVC.get(cat) if is_bc else None

        if cold_svc:
            rows.append({
                'Branch': branch, 'Type': 'Service', 'Region': region,
                'Sector': 'Commercial', 'Service': 'Shell', 'Technology': '',
                'Parameter': 'service_request', 'Context': '', 'Sub_Context': '',
                'Target': f'{branch}.{cold_svc}',
                'Source': r['source'], 'Unit': '%',
                'Year': yr,
                'Value': str(val * BC_COLD_FRACTION if is_bc else val),
                '_order': insert_order,
            })
        if marine_svc:
            rows.append({
                'Branch': branch, 'Type': 'Service', 'Region': region,
                'Sector': 'Commercial', 'Service': 'Shell', 'Technology': '',
                'Parameter': 'service_request', 'Context': '', 'Sub_Context': '',
                'Target': f'{branch}.{marine_svc}',
                'Source': r['source'], 'Unit': '%',
                'Year': yr, 'Value': str(val * BC_MARINE_FRACTION),
                '_order': insert_order,
            })

    return pl.DataFrame(rows) if rows else _empty_frame()


def _build_tech_mst_rows(
    commercial: pl.DataFrame,
    fixed: pl.DataFrame,
    region: str,
    variable: str,
    service_name: str,
    branch_suffix: str,
) -> pl.DataFrame:
    """
    Build year-2000 market_share_total rows for HVAC Cold / Marine, Hot Water or Cooking.

    Each technology's row is assigned an _order value of (that technology's last
    'lifetime' _order + 0.5) so it lands between the lifetime and output blocks
    for that specific technology in the sorted output.
    """
    data = commercial.filter(
        (pl.col('region') == region) &
        (pl.col('variable') == variable) &
        (pl.col('year') == 2000)
    )
    branch = f'CIMS.CAN.{region}.{branch_suffix}'
    rows: list[dict] = []

    # Pre-compute per-technology lifetime max _order from the fixed data
    service_fixed = fixed.filter(
        (pl.col('Service') == service_name) &
        pl.col('Technology').is_not_null() &
        (pl.col('Technology') != '') &
        (pl.col('Parameter') == 'lifetime')
    )
    tech_lifetime_max: dict[str, float] = {}
    for r in service_fixed.select(['Technology', '_order']).iter_rows(named=True):
        t = r['Technology']
        o = float(r['_order'])
        if t not in tech_lifetime_max or o > tech_lifetime_max[t]:
            tech_lifetime_max[t] = o

    # Build lookups from pipeline: category → year-2000 value and source
    pipeline_vals: dict[str, float] = {}
    pipeline_sources: dict[str, str] = {}
    for r in data.iter_rows(named=True):
        pipeline_vals[r['category']] = r['value']
        pipeline_sources[r['category']] = r['source']
    pipeline_unit = data['unit'][0] if len(data) > 0 else '%'

    # Emit a market_share_total row for every technology in the fixed data,
    # using 0 for any technology absent from the pipeline.
    for tech, lifetime_max in tech_lifetime_max.items():
        val = pipeline_vals.get(tech, 0.0)
        # A technology can be PRESENT in the pipeline with an undefined (NaN)
        # share -- e.g. a fuel with zero measured demand across the whole
        # disaggregation group for that year -- and .get()'s default only
        # covers a technology missing entirely. Treat NaN the same as
        # missing rather than writing a literal "nan" into the model
        # CSV, which silently drops out of any downstream sum.
        if val is None or val != val:
            val = 0.0
        rows.append({
            'Branch': branch, 'Type': 'Service', 'Region': region,
            'Sector': 'Commercial', 'Service': service_name,
            'Technology': tech,
            'Parameter': 'market_share_total', 'Context': '', 'Sub_Context': '',
            'Target': '', 'Source': pipeline_sources.get(tech, 'CEUD'), 'Unit': pipeline_unit,
            'Year': '2000', 'Value': str(val),
            '_order': lifetime_max + 0.5,
        })

    return pl.DataFrame(rows) if rows else _empty_frame()


def _find_max_order(df: pl.DataFrame, service: str, parameter: str,
                    require_tech: bool = False) -> float | None:
    """Return the max _order value for rows matching service + parameter."""
    mask = (pl.col('Service') == service) & (pl.col('Parameter') == parameter)
    if require_tech:
        mask = mask & pl.col('Technology').is_not_null() & (pl.col('Technology') != '')
    subset = df.filter(mask)
    if len(subset) == 0:
        return None
    return float(subset['_order'].max())


def _find_tech_param_max_order(df: pl.DataFrame, service: str, technology: str,
                               parameter: str) -> float | None:
    """Return the max _order value for rows matching service + technology + parameter."""
    subset = df.filter(
        (pl.col('Service') == service) & (pl.col('Technology') == technology) &
        (pl.col('Parameter') == parameter)
    )
    if len(subset) == 0:
        return None
    return float(subset['_order'].max())


def _hdd_index(commercial: pl.DataFrame, region: str) -> pd.Series:
    """CEUD HDD index for one region as a year-indexed Series (empty if absent)."""
    data = (
        commercial
        .filter((pl.col('region') == region) & (pl.col('variable') == 'hdd_index'))
        .sort('year')
    )
    return pd.Series(data['value'].to_list(),
                     index=[int(y) for y in data['year'].to_list()], dtype=float)


def _intensity_window(region: str) -> tuple[int, int]:
    """Years the flat Shell -> Weather intensity is averaged over for `region`."""
    lo, hi = HVAC_INTENSITY_YEARS
    return HEATING_LEVEL_BREAKS.get(region, lo), hi


def _weather_factors(hdd: pd.Series, pre_break: tuple[int, float] | None = None
                     ) -> dict[int, float]:
    """
    {year: weather factor} for DATA_START..PROJECTION_END from the HDD index,
    with years before `pre_break` = (break year, level) multiplied by level.
    """
    proj = float(hdd.iloc[-HDD_PROJECTION_YEARS:].mean())
    factors = {y: float(hdd.get(y, proj)) for y in range(DATA_START, PROJECTION_END + 1)}
    if pre_break is not None:
        break_year, level = pre_break
        factors = {y: f * level if y < break_year else f for y, f in factors.items()}
    return factors


def _weather_normalised_intensity(commercial: pl.DataFrame, region: str,
                                  hdd: pd.Series | None = None) -> pl.DataFrame:
    """compute_hvac_intensity() rows for `region`, each divided by its year's HDD index."""
    data = commercial.filter(
        (pl.col('region') == region) & (pl.col('variable') == 'hvac_intensity')
    )
    if hdd is not None:
        data = data.with_columns(
            pl.col('value') / pl.col('year').cast(pl.Int64).replace_strict(
                {int(y): float(v) for y, v in hdd.items()}, default=None,
                return_dtype=pl.Float64,
            )
        ).drop_nulls('value')
    return data


def _hvac_intensity_means(commercial: pl.DataFrame, region: str,
                          hdd: pd.Series | None = None) -> dict[str, float]:
    """
    {activity: mean GJ of heat per m2 over _intensity_window(region)} for one
    region, from commercial.py's compute_hvac_intensity(). With `hdd`, each
    year is divided by its HDD index first (weather-normalised intensity).
    """
    lo, hi = _intensity_window(region)
    data = _weather_normalised_intensity(commercial, region, hdd).filter(
        pl.col('year').is_between(lo, hi)
    )
    return {
        r['category']: float(r['value'])
        for r in data.group_by('category').agg(pl.col('value').mean()).iter_rows(named=True)
    }


def _activity_floorspace(commercial: pl.DataFrame, region: str) -> pd.DataFrame:
    """Floor space by activity (m2), years x activity: total_floorspace x building_shell_shares."""
    sub = commercial.filter(pl.col('region') == region)
    total = sub.filter(pl.col('variable') == 'total_floorspace')
    total = pd.Series(total['value'].to_list(),
                      index=[int(y) for y in total['year'].to_list()], dtype=float)
    shares = sub.filter(pl.col('variable') == 'building_shell_shares').to_pandas()
    shares = shares.pivot_table(index='year', columns='category', values='value')
    shares.index = shares.index.astype(int)
    return shares.mul(total, axis=0).dropna(how='all')


def _pre_break_level(commercial: pl.DataFrame, region: str,
                     hdd: pd.Series | None) -> tuple[int, float] | None:
    """
    (break year, level) for a HEATING_LEVEL_BREAKS region: the floor-space
    weighted weather-normalised CEUD heating intensity averaged over the years
    before the break, divided by its average from the break year to the end of
    _intensity_window. None if the region has no break or the data is missing.
    """
    break_year = HEATING_LEVEL_BREAKS.get(region)
    if break_year is None or hdd is None:
        return None
    norm = _weather_normalised_intensity(commercial, region, hdd).to_pandas()
    norm = norm.pivot_table(index='year', columns='category', values='value')
    norm.index = norm.index.astype(int)
    fs = _activity_floorspace(commercial, region).reindex_like(norm)
    region_level = (norm * fs).sum(axis=1, min_count=1) / fs.where(norm.notna()).sum(axis=1)
    region_level = region_level.dropna()
    lo, hi = _intensity_window(region)
    pre = region_level[region_level.index < break_year]
    post = region_level[(region_level.index >= lo) & (region_level.index <= hi)]
    if pre.empty or post.empty or not post.mean():
        return None
    return break_year, float(pre.mean() / post.mean())


def _activity_weather_factors(commercial: pl.DataFrame, region: str,
                              means: dict[str, float],
                              base: dict[int, float]) -> dict[str, dict[int, float]]:
    """
    {activity: {year: Weather -> HVAC factor}}. In each historical year (to
    LAST_HIST_YEAR) the factor is that year's CEUD heating intensity over the
    activity's flat Shell -> Weather level (`means`), so heat = floor space x
    CEUD intensity exactly, whatever the weather and whatever the year's level
    (pre-break or drifting within a period). Other years -- projections, or a
    historical year with no CEUD value -- keep `base` (HDD index x pre-break
    level, projections at the post-break level).
    """
    last_hist = _commercial_mod.LAST_HIST_YEAR
    data = commercial.filter(
        (pl.col('region') == region) & (pl.col('variable') == 'hvac_intensity') &
        (pl.col('year').cast(pl.Int64) <= last_hist)
    )
    out: dict[str, dict[int, float]] = {}
    for activity, level in means.items():
        factors = dict(base)
        if level:
            for r in data.filter(pl.col('category') == activity).iter_rows(named=True):
                v = r['value']
                if v is not None and v == v:  # skip null / NaN
                    factors[int(r['year'])] = float(v) / level
        out[activity] = factors
    return out


def _cooling_requests(commercial: pl.DataFrame, region: str,
                      means: dict[str, float]) -> dict[int, float]:
    """
    {year: Weather -> Cooling service_request} for DATA_START..PROJECTION_END,
    or {} if the region has no Cooling node or no CEUD Space Cooling.

    The Weather nodes' total output is floor space x the flat Shell intensity
    (`means`), summed over activities -- built from the post-break level only,
    so the pre-break heating adjustment and the HDD index never reach Cooling.
    Each historical year's request is set so Cooling's fuel matches CEUD Table
    2 Space Cooling:

        request = space_cooling_energy / (weather output x cooling GJ per unit)

    The Shell tiers are counted at their Std rate; LEED Silver / Platinum
    request less, so as LEED floor space grows the model's Weather output (and
    cooling) runs a few % below this.
    """
    gj_per_unit = _commercial_mod._cooling_gj_per_unit(region)
    if not gj_per_unit:
        return {}
    sub = commercial.filter((pl.col('region') == region) &
                            (pl.col('variable') == 'space_cooling_energy'))
    cooling = pd.Series(sub['value'].to_list(),
                        index=[int(y) for y in sub['year'].to_list()], dtype=float)
    fs = _activity_floorspace(commercial, region)
    weather_output = sum(fs[a] * v for a, v in means.items() if a in fs.columns)
    if isinstance(weather_output, int):  # no activity matched
        return {}

    last_hist = _commercial_mod.LAST_HIST_YEAR
    hist = {}
    for y in cooling.index:
        w = weather_output.get(y)
        if y <= last_hist and w and pd.notna(w) and pd.notna(cooling[y]):
            hist[y] = float(cooling[y]) / (float(w) * gj_per_unit)
    if not hist:
        return {}
    proj = float(pd.Series(hist).sort_index().iloc[-COOLING_PROJECTION_YEARS:].mean())
    return {y: hist.get(y, proj) for y in range(DATA_START, PROJECTION_END + 1)}


def _climate_of(hvac_target: str) -> str:
    """'...Commercial.HVAC (Marine)' -> 'Marine'."""
    return hvac_target.rsplit('(', 1)[-1].rstrip(')')


def _weather_node_name(shell_branch: str, climate: str) -> str:
    """
    '...Buildings.Shell.Offices (Cold)' + 'Cold'
        -> '...Buildings.Shell.Offices (Cold).Weather (Cold)'

    The Weather node is a child of the shell activity node whose technologies
    request it, mirroring residential, where each Bldg Code node carries its
    own '<bin> Bldg Code.Weather (<climate>)'. That keeps the only
    service_request into HVAC inside the Shell subtree -- HVAC itself stays a
    pure technology-competition node.
    """
    return f'{shell_branch}.Weather ({climate})'


def _build_weather_node_rows(fixed: pl.DataFrame, shell_branch: str,
                             hvac_branch: str, region: str,
                             factors: dict[int, float],
                             weather_source: str = 'CEUD HDD index',
                             cooling: dict[int, float] | None = None) -> list[dict]:
    """
    Fixed Ratio Weather node rows for one shell activity, positioned straight
    after that activity's own block and requesting the sector-level HVAC node
    (`factors`) and, with `cooling`, the sector-level Cooling node.

    One node per shell activity (and per climate), not one shared sector-wide:
    the request into HVAC has to come from the Shell subtree, so each activity
    needs its own.
    """
    shell_rows = fixed.filter(pl.col('Branch') == shell_branch)
    order = float(shell_rows['_order'].max()) + 0.4
    hvac_rows = fixed.filter(pl.col('Branch') == hvac_branch)
    sp = hvac_rows.filter(pl.col('Parameter') == 'service_provide')
    unit = sp['Unit'][0] if len(sp) else 'GJ'
    climate = _climate_of(hvac_branch)
    branch = _weather_node_name(shell_branch, climate)
    service = f'Weather ({climate})'
    base = {'Branch': branch, 'Type': 'Service', 'Region': region,
            'Sector': 'Commercial', 'Service': service, 'Technology': '',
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
        rows.append({**base, 'Parameter': 'service_request', 'Target': hvac_branch,
                     'Source': weather_source,
                     'Unit': 'GJ', 'Year': str(year), 'Value': str(f),
                     '_order': order + 2e-3 + i * 1e-6})
    if cooling:
        cooling_branch = f'CIMS.CAN.{region}.Commercial.{COOLING_SERVICE}'
        for i, (year, c) in enumerate(cooling.items()):
            rows.append({**base, 'Parameter': 'service_request', 'Target': cooling_branch,
                         'Source': 'CEUD Space Cooling',
                         'Unit': 'GJ', 'Year': str(year), 'Value': str(c),
                         '_order': order + 3e-3 + i * 1e-6})
    return rows


def _build_hvac_intensity_rows(commercial: pl.DataFrame, fixed: pl.DataFrame,
                               region: str) -> tuple[pl.DataFrame, list[int], bool]:
    """
    Buildings.Shell.<Activity> -> HVAC service_request rows (all years, per
    shell technology) from the CEUD space-heating intensity, replacing the
    fixed-data constants.

    Each fixed-data (shell technology, climate) rate keeps its ratio to the
    activity's floorspace-weighted Std rate -- LEED Silver / Platinum stay at
    their JCIMS fraction of Std, and BC's (Cold) / (Marine) activity nodes
    keep the climate correction already embedded in fixed_data -- and the
    whole activity is rescaled so that its floorspace-weighted mean rate
    reproduces the CEUD intensity. BC's two climate nodes are weighted by
    BC_COLD_FRACTION / BC_MARINE_FRACTION, the same floorspace split
    _build_shell_share_rows applies, so Cold + Marine partition the activity's
    heat rather than each reproducing all of it.

    With WEATHER_NODES (and an HDD index for the region) the intensity is
    weather-normalised, the rows target a Weather node instead of the HVAC
    node, and the Weather node's own rows are added -- so the flat mean here
    carries the structural level while the Weather node makes HVAC demand
    track real year-to-year weather.

    The Weather factors are per activity: in historical years each is that
    year's CEUD intensity over the flat level, so heat matches CEUD Space
    Heating every year (_activity_weather_factors); projections use the HDD
    index at the post-break level (see _pre_break_level). With Weather nodes, each
    one also requests Cooling (_cooling_requests), so Cooling follows CEUD
    Space Cooling and none of the heating adjustments.

    Returns the new rows (placed at the replaced rows' positions), the _order
    values of the fixed rows they replace, and whether the Weather nodes carry
    the Cooling request (the caller then drops the fixed HVAC -> Cooling
    rows). Activities with no CEUD intensity keep their fixed-data rows.
    """
    hdd = _hdd_index(commercial, region) if WEATHER_NODES else None
    if hdd is not None and hdd.empty:
        print(f'  No CEUD HDD index for {region}; no Weather nodes')
        hdd = None
    means = _hvac_intensity_means(commercial, region, hdd)
    lo, hi = _intensity_window(region)
    source = f'CEUD mean {lo}-{hi}' + (' / HDD index' if hdd is not None else '')

    factors, weather_source, cooling = None, 'CEUD HDD index', {}
    if hdd is not None:
        pre_break = _pre_break_level(commercial, region, hdd)
        factors = _activity_weather_factors(
            commercial, region, means, _weather_factors(hdd, pre_break))
        weather_source = (f'CEUD heating intensity to {_commercial_mod.LAST_HIST_YEAR}; '
                          f'then HDD index')
        if pre_break is not None:
            print(f'  {region}: projection level from {pre_break[0]} '
                  f'(pre-break level was {pre_break[1]:.3f})')
        cooling = _cooling_requests(commercial, region, means)
        if not cooling:
            print(f'  No CEUD Space Cooling for {region}; keeping fixed HVAC -> Cooling')

    climate_fraction = (
        {'Cold': BC_COLD_FRACTION, 'Marine': BC_MARINE_FRACTION} if region == 'BC'
        else {'Cold': 1.0, 'Marine': 1.0}
    )
    svc_to_activity = {v: k for k, v in CAT_TO_COLD_SVC.items()}
    svc_to_activity.update({v: k for k, v in CAT_TO_MARINE_SVC.items()})

    sr = fixed.filter(
        (pl.col('Parameter') == 'service_request') &
        pl.col('Branch').str.contains('.Commercial.Buildings.Shell.', literal=True) &
        pl.any_horizontal([pl.col('Target').str.ends_with(f'.{s}') for s in HVAC_SERVICES])
    ).with_columns(
        pl.col('Service').replace_strict(svc_to_activity, default=None).alias('_activity'),
        pl.col('Value').cast(pl.Float64, strict=False).alias('_v'),
    ).drop_nulls('_activity')

    rows: list[dict] = []
    replaced: list[int] = []
    weather_done: set[str] = set()
    for (activity,), g in sr.group_by('_activity', maintain_order=True):
        if activity not in means:
            print(f'  No CEUD HVAC intensity for {activity}; keeping fixed data')
            continue
        intensity = means[activity]

        mean_v = {
            (branch, tech, target): float(sub['_v'].mean())
            for (branch, tech, target), sub
            in g.group_by(['Branch', 'Technology', 'Target'], maintain_order=True)
        }
        anchor_total = sum(
            climate_fraction.get(_climate_of(target), 0.0) * v
            for (_, tech, target), v in mean_v.items() if tech == HVAC_ANCHOR_TECH
        )
        if not anchor_total:
            print(f'  No {HVAC_ANCHOR_TECH} HVAC request for {activity}; keeping fixed data')
            continue

        for (branch, tech, target), v in mean_v.items():
            first = g.filter(
                (pl.col('Branch') == branch) & (pl.col('Technology') == tech) &
                (pl.col('Target') == target)
            )
            order = float(first['_order'].min())
            value = str(intensity * v / anchor_total)
            if factors is not None:
                weather_branch = _weather_node_name(branch, _climate_of(target))
                if weather_branch not in weather_done:
                    rows.extend(_build_weather_node_rows(
                        fixed, branch, target, region, factors[activity],
                        weather_source, cooling))
                    weather_done.add(weather_branch)
                target = weather_branch
            for i, year in enumerate(range(DATA_START, PROJECTION_END + 1)):
                rows.append({
                    'Branch': branch, 'Type': 'Service', 'Region': region,
                    'Sector': 'Commercial', 'Service': first['Service'][0],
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

    cooling_on_weather = bool(cooling) and bool(weather_done)
    return (pl.DataFrame(rows) if rows else _empty_frame()), replaced, cooling_on_weather


def _hvac_rows_to(fixed: pl.DataFrame, service: str = COOLING_SERVICE) -> list[int]:
    """_order of the fixed-data HVAC (Cold|Marine) technology -> `service` service_request rows."""
    return fixed.filter(
        (pl.col('Parameter') == 'service_request') &
        pl.col('Service').is_in(list(HVAC_SERVICES)) &
        pl.col('Target').str.ends_with(f'.Commercial.{service}')
    )['_order'].to_list()


def _estimated_base_shares(fixed: pl.DataFrame, region: str) -> pl.DataFrame:
    """The 2000 market_share_total at the nodes with judged estimated shares (Lighting,
    Refrigeration) = the config's 2000 mix (config/activity-share/commercial-estimated-share.csv),
    so the base-year stock, the request backed out of CEUD (commercial.py) and the FIC fit
    targets all start from the same mix. The model can't move the 2000 stock, so a base
    share that differed from the 2000 target would miss CEUD in the early years."""
    for reg, node in estimated_shares.nodes('commercial'):
        if reg != region:
            continue
        branch = f'CIMS.CAN.{region}.{node}'
        mix = estimated_shares.shares('commercial', region, node, 2000)
        for tech, share in mix.items():
            mask = ((pl.col('Branch') == branch) & (pl.col('Technology') == tech)
                    & (pl.col('Parameter') == 'market_share_total') & (pl.col('Year') == '2000'))
            fixed = fixed.with_columns(
                pl.when(mask).then(pl.lit(str(share))).otherwise(pl.col('Value')).alias('Value'),
                pl.when(mask).then(pl.lit('config/activity-share/commercial-estimated-share.csv'))
                .otherwise(pl.col('Source')).alias('Source'))
    return fixed


def _assemble_region(
    fixed: pl.DataFrame,
    commercial: pl.DataFrame,
    multipliers: pl.DataFrame,
    feedstock: pd.DataFrame,
    feedstock_last_hist_year: int,
    region: str,
    template_region: str,
) -> pl.DataFrame:
    """
    Build the complete model-inputs DataFrame for one region by interleaving
    fixed structural data with pipeline-derived rows at the correct positions.
    """
    # ── insertion-point discovery ──────────────────────────────────────────────
    # 1. After Commercial sector header (service_provide / competition)
    comm_header_max = float(
        fixed.filter(
            (pl.col('Branch') == f'CIMS.CAN.{region}.Commercial') &
            pl.col('Parameter').is_in(['service_provide', 'competition'])
        )['_order'].max()
    )

    # 2. After Shell service header (intercept_retirement — no Technology on these rows)
    shell_interc_max = _find_max_order(fixed, 'Shell', 'intercept_retirement',
                                       require_tech=False)
    if shell_interc_max is None:
        shell_interc_max = comm_header_max  # fallback

    # 3–5. Per-technology lifetime maxima are resolved inside _build_tech_mst_rows
    is_bc_full = (region == 'BC')

    # Strip the fixed-data Buildings -> {Lighting, Refrigeration, Cooking,
    # Hot Water, Plug Load} service_request rows: these five are now computed
    # from CEUD (see ENDUSE_VARIABLE_TARGETS / _build_enduse_service_request_rows)
    # instead of being hand-fixed constants. Buildings -> Shell is untouched.
    enduse_suffixes = list(ENDUSE_VARIABLE_TARGETS.values())
    is_stripped_enduse_row = (
        (pl.col('Service') == 'Buildings') &
        (pl.col('Parameter') == 'service_request') &
        pl.any_horizontal([pl.col('Target').str.ends_with(f'.{s}') for s in enduse_suffixes])
    )
    fixed = fixed.filter(~is_stripped_enduse_row)

    # Lighting / Refrigeration 2000 shares from the judged estimated mix (config).
    fixed = _estimated_base_shares(fixed, region)

    # Anchor for the new end-use rows: right after the surviving Buildings ->
    # Shell row (where the stripped rows used to sit).
    buildings_shell_max = _find_max_order(fixed, 'Buildings', 'service_request',
                                          require_tech=False)
    if buildings_shell_max is None:
        buildings_shell_max = comm_header_max  # fallback

    # ── build pipeline rows with fractional _order values ─────────────────────
    # Floorspace: before everything (negative orders)
    floorspace_rows = _build_floorspace_rows(
        commercial, region, start_order=float(fixed['_order'].min()) - 1000.0
    )

    # Buildings end-use service_request rows: just after Buildings -> Shell
    enduse_rows = _build_enduse_service_request_rows(
        commercial, region, start_order=buildings_shell_max + 0.5
    )

    # Shell.<Activity> -> HVAC service_request rows: the CEUD-derived
    # historical mean intensity in place of the fixed-data constants, routed
    # through a Weather node (see _build_hvac_intensity_rows).
    hvac_rows, hvac_replaced, cooling_on_weather = _build_hvac_intensity_rows(
        commercial, fixed, region)
    if hvac_replaced:
        fixed = fixed.filter(~pl.col('_order').is_in(hvac_replaced))

    # Cooling is now requested by the Weather nodes: drop the fixed-data
    # HVAC technology -> Cooling rows (JCIMS 1.0) so it isn't counted twice.
    if cooling_on_weather:
        fixed = fixed.filter(~pl.col('_order').is_in(_hvac_rows_to(fixed)))

    # Street Lighting isn't in the fixed data: add its node when Buildings
    # requests it (after the fixed rows, before feedstock).
    street_rows = (
        _street_lighting_node_rows(region, start_order=float(fixed['_order'].max()) + 500.0)
        if len(enduse_rows) and enduse_rows['Target'].str.ends_with(
            f'.Commercial.{STREET_LIGHTING_SERVICE}').any()
        else _empty_frame()
    )

    # Motive Power is now requested by Buildings from CEUD Auxiliary Motors:
    # drop the fixed-data HVAC technology -> Motive Power rows (JCIMS 1.0 per
    # unit of heat) so it isn't counted twice.
    if len(enduse_rows) and enduse_rows['Target'].str.ends_with(
            f'.Commercial.{MOTIVE_POWER_SERVICE}').any():
        fixed = fixed.filter(
            ~pl.col('_order').is_in(_hvac_rows_to(fixed, MOTIVE_POWER_SERVICE)))

    # Price multipliers: just after Commercial header
    price_rows = _build_price_mult_rows(
        multipliers, region, start_order=comm_header_max + 0.5
    )

    # Shell shares: just after Shell intercept_retirement
    shell_share_rows = _build_shell_share_rows(
        commercial, region, insert_order=shell_interc_max + 0.5
    )

    # Cooking market_share_total (year 2000): this region's CEUD fuel mix
    # (cooking_tech) in place of the fixed-data national 76.6% / 23.4% split.
    cooking_mst = _build_tech_mst_rows(
        commercial, fixed, region, 'cooking_tech', 'Cooking',
        'Commercial.Buildings.Cooking',
    )
    if len(cooking_mst):
        fixed = fixed.filter(~((pl.col('Service') == 'Cooking') &
                               (pl.col('Parameter') == 'market_share_total')))

    # Hot Water market_share_total — per-technology insertion between lifetime and output
    hw_mst = _build_tech_mst_rows(
        commercial, fixed, region, 'hot_water_tech', 'Hot Water',
        'Commercial.Buildings.Hot Water',
    )

    # HVAC Cold market_share_total
    hvac_cold_mst = _build_tech_mst_rows(
        commercial, fixed, region, 'hvac_cold', 'HVAC (Cold)',
        'Commercial.HVAC (Cold)',
    )

    # HVAC Marine market_share_total (BC full province only)
    hvac_marine_mst = (
        _build_tech_mst_rows(
            commercial, fixed, region, 'hvac_marine', 'HVAC (Marine)',
            'Commercial.HVAC (Marine)',
        )
        if is_bc_full else _empty_frame()
    )

    # Feedstock: after everything else in this region's fixed data (mirrors
    # floorspace's "before everything" -1000.0 anchor, but at the other end).
    floorspace_series = (
        commercial
        .filter((pl.col('region') == region) & (pl.col('variable') == 'total_floorspace'))
        .sort('year')
    )
    scale_series = pd.Series(
        floorspace_series['value'].to_list(),
        index=floorspace_series['year'].to_list(),
    )
    feedstock_region = feedstock.loc[
        feedstock['Region'] == region, ['Variable', 'Year', 'Value']
    ]
    feedstock_rows = build_feedstock_rows(
        sector_branch=f'CIMS.CAN.{region}.Commercial',
        sector_name='Commercial',
        region=region,
        feedstock=feedstock_region,
        scale_series=scale_series,
        scale_unit='m2',
        last_hist_year=feedstock_last_hist_year,
        ratio_window=FEEDSTOCK_RATIO_YEARS,
        start_order=float(fixed['_order'].max()) + 1000.0,
    )

    # ── combine and sort ───────────────────────────────────────────────────────
    all_frames = [
        fixed.cast({'_order': pl.Float64}),
        floorspace_rows,
        enduse_rows,
        hvac_rows,
        price_rows,
        shell_share_rows,
        hw_mst,
        cooking_mst,
        street_rows,
        hvac_cold_mst,
        hvac_marine_mst,
        feedstock_rows,
    ]

    combined = pl.concat(
        [f for f in all_frames if len(f) > 0],
        how='diagonal_relaxed',
    ).sort('_order')

    return combined.select(OUTPUT_COLS)


# ── main ───────────────────────────────────────────────────────────────────────

def main() -> dict[str, pl.DataFrame]:
    """Assemble commercial model inputs and write one CSV per region."""
    print('=' * 60)
    print('COMMERCIAL MODEL INPUTS')
    print('=' * 60)

    print('\nLoading pipeline data...')
    _commercial_results = _commercial_mod.main()
    commercial = (
        pl.concat(list(_commercial_results.values()), how='diagonal_relaxed')
        .with_columns(
            pl.when(pl.col('year') <= _commercial_mod.LAST_HIST_YEAR)
            .then(pl.lit('CEUD'))
            .otherwise(pl.lit('Assumptions'))
            .alias('source')
        )
    )
    multipliers = pl.from_pandas(_energy_price_mod.load_multipliers())
    print(f'  Commercial data: {len(commercial):,} rows, '
          f'regions: {sorted(commercial["region"].unique().to_list())}')

    feedstock_demand = _cer_resd_mod.load_feedstock_demand()
    feedstock_demand = feedstock_demand[feedstock_demand['Node'] == '.Commercial']
    # CER's own last historical year (vFsDmd-CIMS.csv currently runs through
    # 2024) rather than _commercial_mod.LAST_HIST_YEAR (CEUD's cutoff, 2023):
    # feedstock demand is CER-sourced, and its last actual year should still
    # be reported as real CER/RESD data, not folded into the post-historical
    # trailing-average projection a year early.
    feedstock_last_hist_year = (
        int(feedstock_demand['Year'].max())
        if len(feedstock_demand) else _commercial_mod.LAST_HIST_YEAR
    )
    print(f'  Feedstock data: {len(feedstock_demand):,} rows, '
          f'fuels: {sorted(feedstock_demand["Variable"].unique())}, '
          f'last historical year: {feedstock_last_hist_year}')

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results: dict[str, pl.DataFrame] = {}

    for region, template in sorted(FIXED_TEMPLATE.items()):
        fixed_path = FIXED_INPUT_DIR / f'commercial_{template.lower()}.csv'
        if not fixed_path.exists():
            print(f'  ⚠  Skipping {region} — fixed data template not found: {fixed_path.name}')
            continue
        if region not in commercial['region'].unique().to_list():
            print(f'  ⚠  Skipping {region} — no pipeline data for this region')
            continue

        try:
            print(f'\n{region} (template: {template}):')
            print('  Flattening fixed data...')
            fixed = read_fixed_data_file(fixed_path).with_row_index('_order')

            print('  Assembling...')
            output = _assemble_region(
                fixed, commercial, multipliers, feedstock_demand,
                feedstock_last_hist_year, region, template,
            )

            out_path = OUTPUT_DIR / f'commercial_{paths.region_file_code(region)}.csv'
            output = collapse_constant_years(output)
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
    print(f'Regions complete: {len(results)}/{len(FIXED_TEMPLATE)}')
    print(f'Output directory: {OUTPUT_DIR}')
    print('=' * 60)

    return results


if __name__ == '__main__':
    main()
