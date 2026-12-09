"""
Transportation Freight Pipeline — Model Inputs

Combines fixed structural parameters with CEUD pipeline data into
CIMS-formatted CSVs (one per region).

Sources
-------
Fixed structural parameters
    extracted/legacy/fixed-data/transportation_freight/transportation_freight_{region}.csv
    Flattened from wide (2000–2050 year columns) to long format.

Total k*tkm  (service_request rows, Region level)
    pipeline → variable = 'total_ktkm'
    Placed before the Transportation Freight sector block.

Energy price multipliers  (multiplier_price rows)
    processed/energy-prices/energy-price-multipliers.csv
    Inserted after the sector header (service_provide / competition).

Off-Road service_request  (%)
    pipeline → variable = 'Freight.Off-Road'
    Inserted after the sector's fixed service_request to the Freight sub-node.

Freight mode service_requests  (Land / Marine / Air shares)
    pipeline → variables 'Freight.Land', 'Freight.Marine', 'Freight.Air'
    Inserted after the Freight service competition row.

Land sub-service service_requests  (Light Medium / Heavy shares)
    pipeline → variables 'Freight.Land.Light Medium', 'Freight.Land.Heavy'
    Inserted after the Land service competition row.

Heavy service Trucks/Rail market_share_total  (year 2000)
    pipeline → variable 'Freight.Land.Heavy', parameter='market_share_total'
    Inserted after the Heavy service's Trucks and Rail service_request rows.

Light Medium tech market_share_total  (year 2000)
    pipeline → variable 'Light Medium', fuel categories
    Spliced after the 'lifetime' row for each LM technology.

Light Medium tech output  (all years)
    pipeline → variable 'Light Medium', category='' (fleet-average per-vehicle)
    Duplicated for every LM technology; placed at lifetime + 0.6.

Trucks tech output  (all years)
    pipeline → variable 'Heavy Trucks', category='' (fleet-average per-vehicle)
    Duplicated for every Trucks technology; placed after its fixed market_share_total.

Rail / Marine / Air / Off Road outputs
    Already present in fixed data — not modified.

Off Road technologies  (fixed data edited in code)
    CEUD Table 1 and the CER target book off-road energy as motor gasoline, but the
    JCIMS techs burn diesel. The Diesel Std / Medium / High techs are renamed Gasoline
    and request Fuel Blends.Gasoline_Transportation, with every request scaled so the
    base tech equals OFFROAD_MJ_PER_TKM (the intensity that turned CEUD energy into
    activity), keeping the JCIMS ratios between techs.

Marine base fleet
    Marine activity is CEUD Table 19 energy by fuel / base tech intensity (source
    pipeline). The base-year Fuel Oil Existing / Marine Diesel shares are the CEUD
    tonne-km split by fuel (marine_tech_shares); the same split for every CEUD year is a
    calibration target (calibration_market_share_total, transportation_freight_calibration.py),
    all heavy fuel oil on Fuel Oil Existing, the tech the activity was computed with.

Air: load-factor node
    Freight.Air becomes a Fixed Ratio k*tkm node requesting a new '.Aircraft' Tech
    Compete child (all the air techs) at the index I(y)/I(2000) of the CAN freight-air
    intensity (held after the last CEUD year), as in passenger air. Tech requests are
    scaled so Existing equals the CEUD 2000 intensity (JCIMS ratios kept). The index is
    net of an estimated Efficient share (a judgement in
    config/activity-share/transportation-freight-estimated-share.csv, also the FIC fit
    target), so air energy equals CEUD when the fleet follows that share.

Output columns
--------------
Branch, Type, Region, Sector, Service, Technology, Parameter,
Context, Sub_Context, Target, Source, Unit, Year, Value
"""


import pandas as pd
import polars as pl

# ── path setup ─────────────────────────────────────────────────────────────────
from CIMS.data_processing.utils.flatten_fixed_data import read_fixed_data_file

import CIMS.data_processing.source.nrcan.ceud.transportation_freight.transportation_freight as _tf_mod

import CIMS.data_processing.source.energy_prices.load as _energy_price_mod

import CIMS.data_processing.source.cer.cer_resd_demand as _cer_resd_mod

from CIMS.data_processing.common import paths
from CIMS.data_processing.utils import estimated_shares
from CIMS.data_processing.utils.currency import write_model_csv
from CIMS.data_processing.utils.collapse_constant_years import collapse_constant_years
from CIMS.data_processing.utils.feedstock_demand import build_feedstock_rows

# ── configuration ──────────────────────────────────────────────────────────────
FIXED_INPUT_DIR = paths.FIXED_DATA / 'transportation_freight'
OUTPUT_DIR      = paths.MODEL_SECTOR / 'transportation-freight'

OUTPUT_COLS = [
    'Branch', 'Type', 'Region', 'Sector', 'Service', 'Technology',
    'Parameter', 'Context', 'Sub_Context', 'Target', 'Source', 'Unit',
    'Year', 'Value',
]

FIXED_TEMPLATE: dict[str, str] = {
    'AB': 'AB', 'BC': 'BC', 'MB': 'MB', 'NB': 'NB', 'NL': 'NL',
    'NS': 'NS', 'NT': 'NT', 'NU': 'NU', 'ON': 'ON', 'PE': 'PE',
    'QC': 'QC', 'SK': 'SK', 'YT': 'YT',
}

REGION_SPECIFIC_ENERGIES: set[str] = {
    'Electricity', 'Biodiesel',
    'Ethanol', 'Hydrogen',
}

# Pipeline fuel category → LM technology representing the 2000 installed base.
# Technologies absent from this map receive market_share_total = 0.
LM_CAT_TO_TECH: dict[str, str] = {
    'Diesel':   'Diesel_Low Efficiency',
    'Gasoline': 'Gasoline_Low Efficiency',
    'Propane':  'Propane',
}

DATA_START = 2000

# No hydrogen freight vehicles before this year (none in the historical record; the
# JCIMS fixed data makes them available from 2020). Same rule as passenger Fuel Cell.
HYDROGEN_TECH = 'Hydrogen'
HYDROGEN_AVAILABLE = 2025


# Off Road: JCIMS diesel techs -> gasoline (see module docstring).
OFFROAD_RENAME: dict[str, str] = {
    'Diesel Std':               'Gasoline Std',
    'Diesel Medium Efficiency': 'Gasoline Medium Efficiency',
    'Diesel High Efficiency':   'Gasoline High Efficiency',
}
OFFROAD_BASE_TECH = 'Diesel Std'

# Marine: CEUD fuel -> tech carrying its estimated share (all others 0).
MARINE_FUEL_TO_TECH: dict[str, str] = {
    'Heavy Fuel Oil':  'Fuel Oil Existing',
    'Diesel Fuel Oil': 'Marine Diesel',
}

# Air: load-factor node (see module docstring). Estimated fleet share of Efficient: a
# judgement in config/activity-share/transportation-freight-estimated-share.csv (same low
# estimate as passenger air), also the FIC fit target (written by
# transportation_freight_calibration.py). Change the shares -> rebuild both.
AIR_BASE_TECH = 'Existing'
AIR_EFFICIENT_TECH = 'Efficient'
AIRCRAFT_SUFFIX = '.Aircraft'
AIRCRAFT_SERVICE = 'Air Aircraft'
AIRCRAFT_UNIT = 'k*tkm (2000 load factor)'


def air_efficient_share(region: str, year: int) -> float:
    """Estimated fleet share of the Efficient air tech at Freight.Air.Aircraft (config)."""
    node = f'Transportation Freight.Freight.Air{AIRCRAFT_SUFFIX}'
    return estimated_shares.shares('transportation-freight', region, node, year).get(AIR_EFFICIENT_TECH, 0.0)


# ── helpers ────────────────────────────────────────────────────────────────────

def _empty_frame() -> pl.DataFrame:
    return pl.DataFrame({c: pl.Series([], dtype=pl.Utf8) for c in OUTPUT_COLS + ['_order']})


def _find_max_order(df: pl.DataFrame, service: str, parameter: str) -> float | None:
    """Return the max _order value for rows matching service + parameter."""
    mask = (
        (pl.col('Service').fill_null('') == service) &
        (pl.col('Parameter').fill_null('') == parameter)
    )
    subset = df.filter(mask)
    return float(subset['_order'].max()) if len(subset) > 0 else None


def _tech_lifetime_orders(fixed: pl.DataFrame, service_name: str) -> dict[str, float]:
    """Return dict mapping technology name → max _order of its lifetime row in service."""
    mask = (
        (pl.col('Service').fill_null('') == service_name) &
        pl.col('Technology').is_not_null() &
        (pl.col('Technology').fill_null('') != '') &
        (pl.col('Parameter').fill_null('') == 'lifetime')
    )
    result: dict[str, float] = {}
    for r in fixed.filter(mask).select(['Technology', '_order']).iter_rows(named=True):
        t, o = r['Technology'], float(r['_order'])
        if t not in result or o > result[t]:
            result[t] = o
    return result


def _techs_with_existing_output(fixed: pl.DataFrame, service_name: str) -> set[str]:
    """Return technology names that already have an output row in the fixed data."""
    mask = (
        (pl.col('Service').fill_null('') == service_name) &
        pl.col('Technology').is_not_null() &
        (pl.col('Technology').fill_null('') != '') &
        (pl.col('Parameter').fill_null('') == 'output')
    )
    return set(fixed.filter(mask)['Technology'].unique().to_list())


def _tech_mst_orders(fixed: pl.DataFrame, service_name: str) -> dict[str, float]:
    """Return dict mapping technology name → max _order of its market_share_total row."""
    mask = (
        (pl.col('Service').fill_null('') == service_name) &
        pl.col('Technology').is_not_null() &
        (pl.col('Technology').fill_null('') != '') &
        (pl.col('Parameter').fill_null('') == 'market_share_total')
    )
    result: dict[str, float] = {}
    for r in fixed.filter(mask).select(['Technology', '_order']).iter_rows(named=True):
        t, o = r['Technology'], float(r['_order'])
        if t not in result or o > result[t]:
            result[t] = o
    return result


def _tech_param_orders(
    fixed: pl.DataFrame, service_name: str, parameter: str
) -> dict[str, float]:
    """Return dict mapping technology name → max _order for a given service+parameter."""
    mask = (
        (pl.col('Service').fill_null('') == service_name) &
        pl.col('Technology').is_not_null() &
        (pl.col('Technology').fill_null('') != '') &
        (pl.col('Parameter').fill_null('') == parameter)
    )
    result: dict[str, float] = {}
    for r in fixed.filter(mask).select(['Technology', '_order']).iter_rows(named=True):
        t, o = r['Technology'], float(r['_order'])
        if t not in result or o > result[t]:
            result[t] = o
    return result


# ── row builders ───────────────────────────────────────────────────────────────

def _build_total_ktkm_rows(
    tf: pl.DataFrame, region: str, start_order: float
) -> pl.DataFrame:
    """Region-level service_request rows from the total_ktkm pipeline variable."""
    data = (
        tf.filter(
            (pl.col('province') == region) &
            (pl.col('variable') == 'total_ktkm') &
            (pl.col('parameter') == 'service_request')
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
        pl.lit('Transportation Freight').alias('Sector'),
        pl.lit('').alias('Service'),
        pl.lit('').alias('Technology'),
        pl.lit('service_request').alias('Parameter'),
        pl.lit('').alias('Context'),
        pl.lit('').alias('Sub_Context'),
        pl.lit(f'CIMS.CAN.{region}.Transportation Freight').alias('Target'),
        pl.col('source').alias('Source'),
        pl.col('unit').alias('Unit'),
        pl.col('year').cast(pl.String).alias('Year'),
        pl.col('value').cast(pl.String).alias('Value'),
        pl.Series('_order', [start_order + i for i in range(n)],
                  dtype=pl.Float64).alias('_order'),
    ])


def _build_price_mult_rows(
    multipliers: pl.DataFrame, region: str, start_order: float
) -> pl.DataFrame:
    """multiplier_price rows for the Transportation Freight sector."""
    data = (
        multipliers
        .filter(
            (pl.col('Sector') == 'Transportation Freight') &
            (pl.col('Region') == region)
        )
        .sort('Energy', 'Year')
    )
    n = len(data)
    if n == 0:
        return _empty_frame()
    return data.select([
        pl.lit(f'CIMS.CAN.{region}.Transportation Freight').alias('Branch'),
        pl.lit('Sector').alias('Type'),
        pl.lit(region).alias('Region'),
        pl.lit('Transportation Freight').alias('Sector'),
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


def _build_sr_rows(
    tf: pl.DataFrame,
    region: str,
    variables: list[str],
    branch: str,
    branch_type: str,
    service: str,
    var_to_target: dict[str, str],
    start_order: float,
) -> pl.DataFrame:
    """
    Build service_request rows at a given branch for a list of pipeline variables.

    Rows are ordered by variable (in the order given) then year, all packed
    consecutively starting at start_order with 1e-4 spacing.
    """
    data = (
        tf.filter(
            (pl.col('province') == region) &
            pl.col('variable').is_in(variables) &
            (pl.col('parameter') == 'service_request') &
            (pl.col('category').fill_null('') == '')
        )
        .sort(['variable', 'year'])
    )
    if len(data) == 0:
        return _empty_frame()

    rows: list[dict] = []
    counter = 0
    for var in variables:
        target = var_to_target.get(var)
        if target is None:
            continue
        for r in data.filter(pl.col('variable') == var).iter_rows(named=True):
            rows.append({
                'Branch':      branch,
                'Type':        branch_type,
                'Region':      region,
                'Sector':      'Transportation Freight',
                'Service':     service,
                'Technology':  '',
                'Parameter':   'service_request',
                'Context':     '',
                'Sub_Context': '',
                'Target':      target,
                'Source':      r['source'],
                'Unit':        r['unit'],
                'Year':        str(r['year']),
                'Value':       str(r['value']),
                '_order':      start_order + counter * 1e-4,
            })
            counter += 1
    return pl.DataFrame(rows) if rows else _empty_frame()


def _build_heavy_mst_rows(
    tf: pl.DataFrame,
    fixed: pl.DataFrame,
    region: str,
    branch: str,
) -> pl.DataFrame:
    """
    market_share_total (year 2000) for Trucks and Rail at the Heavy service level.

    The Heavy service has Trucks and Rail as competing "technologies" (routing
    demand to each sub-service). These don't have lifetime rows, so insertion
    is keyed off each technology's 'technology' parameter row (which has no year
    and is always a single row), placing market_share_total before the
    service_request rows.
    """
    tech_tech_orders = _tech_param_orders(fixed, 'Heavy', 'technology')
    if not tech_tech_orders:
        return _empty_frame()

    data = tf.filter(
        (pl.col('province') == region) &
        (pl.col('variable') == 'Freight.Land.Heavy') &
        (pl.col('parameter') == 'market_share_total') &
        (pl.col('year') == 2000)
    )
    pipeline_by_cat: dict[str, tuple[float, str, str]] = {}
    default_unit = '%'
    for r in data.iter_rows(named=True):
        pipeline_by_cat[r['category']] = (float(r['value']), r['source'], r['unit'])
        default_unit = r['unit'] or default_unit

    rows: list[dict] = []
    for tech, tech_order in tech_tech_orders.items():
        entry = pipeline_by_cat.get(tech, (0.0, 'CEUD', default_unit))
        val, src, unit = entry
        rows.append({
            'Branch':      branch,
            'Type':        'Service',
            'Region':      region,
            'Sector':      'Transportation Freight',
            'Service':     'Heavy',
            'Technology':  tech,
            'Parameter':   'market_share_total',
            'Context':     '',
            'Sub_Context': '',
            'Target':      '',
            'Source':      src,
            'Unit':        unit,
            'Year':        '2000',
            'Value':       str(val),
            '_order':      tech_order + 0.5,
        })
    return pl.DataFrame(rows) if rows else _empty_frame()


def _build_lm_mst_rows(
    tf: pl.DataFrame,
    fixed: pl.DataFrame,
    region: str,
    branch: str,
) -> pl.DataFrame:
    """
    market_share_total (year 2000) for every Light Medium technology.

    Fuel categories from the pipeline are mapped to LM_CAT_TO_TECH for the
    base-year installed fleet; all other technologies receive value 0.
    """
    tech_lifetime_max = _tech_lifetime_orders(fixed, 'Light Medium')
    if not tech_lifetime_max:
        return _empty_frame()

    tech_to_cat: dict[str, str] = {v: k for k, v in LM_CAT_TO_TECH.items()}

    data = tf.filter(
        (pl.col('province') == region) &
        (pl.col('variable') == 'Light Medium') &
        (pl.col('parameter') == 'market_share_total') &
        (pl.col('year') == 2000)
    )
    pipeline_by_cat: dict[str, tuple[float, str, str]] = {}
    default_unit = '%'
    for r in data.iter_rows(named=True):
        pipeline_by_cat[r['category']] = (float(r['value']), r['source'], r['unit'])
        default_unit = r['unit'] or default_unit

    rows: list[dict] = []
    for tech, lifetime_max in tech_lifetime_max.items():
        # Prefer an exact match against what the pipeline actually emitted —
        # e.g. 'Diesel Existing' when the vintage split succeeded — and only
        # fall back to the raw-fuel-category mapping (LM_CAT_TO_TECH inverse)
        # for provinces where the pipeline emits an unsplit fuel category.
        cat = tech if tech in pipeline_by_cat else tech_to_cat.get(tech, tech)
        entry = pipeline_by_cat.get(cat, (0.0, 'CEUD', default_unit))
        val, src, unit = entry
        rows.append({
            'Branch':      branch,
            'Type':        'Service',
            'Region':      region,
            'Sector':      'Transportation Freight',
            'Service':     'Light Medium',
            'Technology':  tech,
            'Parameter':   'market_share_total',
            'Context':     '',
            'Sub_Context': '',
            'Target':      '',
            'Source':      src,
            'Unit':        unit,
            'Year':        '2000',
            'Value':       str(val),
            '_order':      lifetime_max + 0.5,
        })
    return pl.DataFrame(rows) if rows else _empty_frame()


def _build_lm_output_rows(
    tf: pl.DataFrame,
    fixed: pl.DataFrame,
    region: str,
    branch: str,
) -> pl.DataFrame:
    """
    output rows (all years) for all Light Medium technologies.

    The fleet-average per-vehicle productivity (variable='Light Medium',
    category='') is duplicated for every LM technology.  Technologies that
    already carry an output row in the fixed data are skipped.
    """
    tech_lifetime_max = _tech_lifetime_orders(fixed, 'Light Medium')
    existing_output   = _techs_with_existing_output(fixed, 'Light Medium')
    techs_to_fill = {t: o for t, o in tech_lifetime_max.items()
                     if t not in existing_output}
    if not techs_to_fill:
        return _empty_frame()

    svc_data = (
        tf.filter(
            (pl.col('province') == region) &
            (pl.col('variable') == 'Light Medium') &
            (pl.col('parameter') == 'output') &
            (pl.col('category').fill_null('') == '')
        )
        .sort('year')
    )
    if len(svc_data) == 0:
        return _empty_frame()

    unit     = svc_data['unit'][0] or 'k*tkm'
    src      = svc_data['source'][0] or 'CEUD'
    svc_list = list(svc_data.iter_rows(named=True))

    rows: list[dict] = []
    for tech, lifetime_max in techs_to_fill.items():
        for i, r in enumerate(svc_list):
            rows.append({
                'Branch':      branch,
                'Type':        'Service',
                'Region':      region,
                'Sector':      'Transportation Freight',
                'Service':     'Light Medium',
                'Technology':  tech,
                'Parameter':   'output',
                'Context':     '',
                'Sub_Context': '',
                'Target':      '',
                'Source':      src,
                'Unit':        unit,
                'Year':        str(r['year']),
                'Value':       str(r['value']),
                '_order':      lifetime_max + 0.6 + i * 1e-4,
            })
    return pl.DataFrame(rows) if rows else _empty_frame()


def _build_trucks_output_rows(
    tf: pl.DataFrame,
    fixed: pl.DataFrame,
    region: str,
    branch: str,
) -> pl.DataFrame:
    """
    output rows (all years) for all Trucks technologies.

    The fleet-average per-vehicle productivity (variable='Heavy Trucks',
    category='') is duplicated for every Trucks technology.  Rows are ordered
    just after each technology's existing market_share_total row in the fixed data.
    Technologies that already carry an output row are skipped.
    """
    tech_mst_max    = _tech_mst_orders(fixed, 'Trucks')
    existing_output = _techs_with_existing_output(fixed, 'Trucks')
    techs_to_fill   = {t: o for t, o in tech_mst_max.items()
                       if t not in existing_output}
    if not techs_to_fill:
        return _empty_frame()

    svc_data = (
        tf.filter(
            (pl.col('province') == region) &
            (pl.col('variable') == 'Heavy Trucks') &
            (pl.col('parameter') == 'output') &
            (pl.col('category').fill_null('') == '')
        )
        .sort('year')
    )
    if len(svc_data) == 0:
        return _empty_frame()

    unit     = svc_data['unit'][0] or 'k*tkm'
    src      = svc_data['source'][0] or 'CEUD'
    svc_list = list(svc_data.iter_rows(named=True))

    rows: list[dict] = []
    for tech, mst_order in techs_to_fill.items():
        for i, r in enumerate(svc_list):
            rows.append({
                'Branch':      branch,
                'Type':        'Service',
                'Region':      region,
                'Sector':      'Transportation Freight',
                'Service':     'Trucks',
                'Technology':  tech,
                'Parameter':   'output',
                'Context':     '',
                'Sub_Context': '',
                'Target':      '',
                'Source':      src,
                'Unit':        unit,
                'Year':        str(r['year']),
                'Value':       str(r['value']),
                '_order':      mst_order + 0.5 + i * 1e-4,
            })
    return pl.DataFrame(rows) if rows else _empty_frame()


def _build_feedstock_rows(
    tf: pl.DataFrame,
    feedstock_demand: pd.DataFrame,
    feedstock_last_hist_year: int,
    region: str,
    start_order: float,
) -> pl.DataFrame:
    """
    Feedstock service rows for the Transportation Freight sector (CER
    vFsDmd-CIMS.csv, via cer_resd_demand.load_feedstock_demand()), tied to
    the same 'total_ktkm' driver _build_total_ktkm_rows() already uses.
    """
    feedstock_region = feedstock_demand.loc[
        feedstock_demand['Region'] == region, ['Variable', 'Year', 'Value']
    ]
    if feedstock_region.empty:
        return pl.DataFrame()

    data = (
        tf.filter(
            (pl.col('province') == region) &
            (pl.col('variable') == 'total_ktkm') &
            (pl.col('parameter') == 'service_request')
        )
        .with_columns(pl.col('year').cast(pl.Int64), pl.col('value').cast(pl.Float64))
        .sort('year')
    )
    if len(data) == 0:
        return pl.DataFrame()
    scale_unit = data['unit'][0] or 'k*tkm'
    scale_series = pd.Series(data['value'].to_list(), index=data['year'].to_list())

    return build_feedstock_rows(
        sector_branch=f'CIMS.CAN.{region}.Transportation Freight',
        sector_name='Transportation Freight',
        region=region,
        feedstock=feedstock_region,
        scale_series=scale_series,
        scale_unit=scale_unit,
        last_hist_year=feedstock_last_hist_year,
        start_order=start_order,
    )


# ── fixed-data edits: off-road fuel, marine base fleet, air load-factor node ───

def _base_request(fixed: pl.DataFrame, branch: str, tech: str) -> float:
    """A tech's base-year service_request (the undated row, else the DATA_START row)."""
    r = fixed.filter((pl.col('Branch') == branch) & (pl.col('Technology') == tech)
                     & (pl.col('Parameter') == 'service_request'))
    undated = r.filter(pl.col('Year').fill_null('') == '')
    r = undated if len(undated) else r.filter(pl.col('Year') == str(DATA_START))
    if len(r) != 1:
        raise ValueError(f'{branch}: expected one base {tech} service_request, got {len(r)}.')
    return float(r['Value'][0])


def _hydrogen_from(fixed: pl.DataFrame) -> pl.DataFrame:
    """Hydrogen techs not available before HYDROGEN_AVAILABLE (later JCIMS years kept)."""
    row = ((pl.col('Technology') == HYDROGEN_TECH) & (pl.col('Parameter') == 'available')
           & (pl.col('Value').cast(pl.Float64, strict=False) < HYDROGEN_AVAILABLE))
    return fixed.with_columns(
        pl.when(row).then(pl.lit(str(HYDROGEN_AVAILABLE))).otherwise(pl.col('Value')).alias('Value'),
        pl.when(row).then(pl.lit(f'JCIMS (available {HYDROGEN_AVAILABLE}: no historical hydrogen freight)'))
        .otherwise(pl.col('Source')).alias('Source'),
    )


def _offroad_to_gasoline(fixed: pl.DataFrame, region: str) -> pl.DataFrame:
    """Off Road diesel techs -> gasoline techs at OFFROAD_MJ_PER_TKM (module docstring)."""
    branch = f'CIMS.CAN.{region}.Transportation Freight.Off Road'
    factor = _tf_mod.OFFROAD_MJ_PER_TKM / _base_request(fixed, branch, OFFROAD_BASE_TECH)
    at = (pl.col('Branch') == branch) & pl.col('Technology').is_in(list(OFFROAD_RENAME))
    req = at & (pl.col('Parameter') == 'service_request')
    return fixed.with_columns(
        pl.when(req).then((pl.col('Value').cast(pl.Float64) * factor).cast(pl.Utf8))
        .otherwise(pl.col('Value')).alias('Value'),
        pl.when(req).then(pl.lit(f'CIMS.CAN.{region}.Fuel Blends.Gasoline_Transportation'))
        .otherwise(pl.col('Target')).alias('Target'),
        pl.when(req).then(pl.lit('JCIMS diesel ratios, gasoline at CEUD off-road intensity'))
        .otherwise(pl.col('Source')).alias('Source'),
        pl.when(at).then(pl.col('Technology').replace(OFFROAD_RENAME))
        .otherwise(pl.col('Technology')).alias('Technology'),
    )


def marine_tech_shares(tf: pl.DataFrame, region: str) -> dict[int, dict[str, float]]:
    """CEUD marine tonne-km shares {year: {tech: share}}; empty when the region has no marine."""
    has_marine = tf.filter((pl.col('province') == region) & (pl.col('variable') == 'Freight.Marine')
                           & (pl.col('value') > 0))
    if has_marine.is_empty():
        return {}
    rows = tf.filter((pl.col('province') == region) & (pl.col('variable') == 'Marine')
                     & (pl.col('parameter') == 'market_share_total')
                     & (pl.col('year') <= _tf_mod.LAST_HIST_YEAR))
    out: dict[int, dict[str, float]] = {}
    for cat, year, value in rows.select('category', 'year', 'value').iter_rows():
        if cat in MARINE_FUEL_TO_TECH:
            out.setdefault(int(year), {})[MARINE_FUEL_TO_TECH[cat]] = float(value)
    return out


def _apply_marine_base_shares(fixed: pl.DataFrame, tf: pl.DataFrame, region: str) -> pl.DataFrame:
    """Base-year marine market_share_total = CEUD tonne-km split (Fuel Oil Existing / Marine Diesel)."""
    base = marine_tech_shares(tf, region).get(DATA_START)
    if not base:
        return fixed
    branch = f'CIMS.CAN.{region}.Transportation Freight.Freight.Marine'
    mst = ((pl.col('Branch') == branch) & (pl.col('Parameter') == 'market_share_total')
           & (pl.col('Year') == str(DATA_START)))
    tech = pl.col('Technology')
    value = pl.lit('0.0')
    for t, v in base.items():
        value = pl.when(tech == t).then(pl.lit(str(v))).otherwise(value)
    return fixed.with_columns(
        pl.when(mst).then(value).otherwise(pl.col('Value')).alias('Value'),
        pl.when(mst).then(pl.lit('CEUD Table 19 tonne-km split by fuel (territories: CER marine demand by fuel)'))
        .otherwise(pl.col('Source')).alias('Source'),
    )


def _split_air_node(fixed: pl.DataFrame, tf: pl.DataFrame, region: str) -> pl.DataFrame:
    """Freight.Air -> Fixed Ratio k*tkm node + '.Aircraft' Tech Compete child (module docstring)."""
    parent = f'CIMS.CAN.{region}.Transportation Freight.Freight.Air'
    child = parent + AIRCRAFT_SUFFIX
    at_parent = pl.col('Branch') == parent
    if fixed.filter(at_parent).is_empty():
        return fixed
    s = tf.filter((pl.col('province') == region) & (pl.col('variable') == 'air_intensity'))
    s = pd.Series(s['value'].to_list(), index=s['year'].to_list(), dtype=float).sort_index()
    if DATA_START not in s.index:
        raise ValueError(f'{region}: no {DATA_START} freight-air intensity.')
    i0 = float(s[DATA_START])
    last = _tf_mod.LAST_HIST_YEAR
    years = list(range(DATA_START, _tf_mod.PROJ_HORIZON + 1))
    s = s.reindex(years).ffill()

    is_tech = pl.col('Technology').fill_null('') != ''
    param = pl.col('Parameter').fill_null('')
    stays = at_parent & ~is_tech & param.is_in(['service_provide', 'competition'])
    jcims_base = _base_request(fixed, parent, AIR_BASE_TECH)
    eff_saving = 1.0 - _base_request(fixed, parent, AIR_EFFICIENT_TECH) / jcims_base

    fixed = fixed.with_columns(pl.col('_order').cast(pl.Float64))
    provide = fixed.filter(at_parent & (param == 'service_provide'))
    competition = fixed.filter(at_parent & (param == 'competition'))
    o_comp = float(competition['_order'][0])

    child_header = pl.concat([
        provide.with_columns(pl.lit(AIRCRAFT_UNIT).alias('Unit')),
        competition.with_columns(pl.lit('Tech Compete').alias('Value')),
    ]).with_columns(
        pl.lit(child).alias('Branch'), pl.lit(AIRCRAFT_SERVICE).alias('Service'),
        pl.Series('_order', [o_comp + 0.5, o_comp + 0.6]),
    )
    req = is_tech & (param == 'service_request')
    moved = fixed.filter(at_parent & ~stays).with_columns(
        pl.lit(child).alias('Branch'), pl.lit(AIRCRAFT_SERVICE).alias('Service'),
        pl.when(req).then((pl.col('Value').cast(pl.Float64) * i0 / jcims_base).cast(pl.Utf8))
        .otherwise(pl.col('Value')).alias('Value'),
        pl.when(req).then(pl.lit(f'CEUD {DATA_START} intensity x JCIMS ratio'))
        .otherwise(pl.col('Source')).alias('Source'),
    )
    parent_rows = fixed.filter(stays).with_columns(
        pl.when(param == 'competition').then(pl.lit('Fixed Ratio')).otherwise(pl.col('Value')).alias('Value'),
    )
    index = [float(s[y]) / i0 / (1.0 - air_efficient_share(region, min(y, last)) * eff_saving) for y in years]
    request = pl.DataFrame({
        'Branch': parent, 'Type': 'Service', 'Region': region,
        'Sector': 'Transportation Freight', 'Service': 'Air', 'Technology': '',
        'Parameter': 'service_request', 'Context': '', 'Sub_Context': '', 'Target': child,
        'Source': ['CEUD' if y <= last else 'Assumptions' for y in years],
        'Unit': f'{AIRCRAFT_UNIT} per k*tkm',
        'Year': [str(y) for y in years],
        'Value': [str(v) for v in index],
        '_order': [o_comp + 0.1 + i * 1e-5 for i in range(len(years))],
    })
    return pl.concat([
        fixed.filter(~at_parent), parent_rows,
        request.select(fixed.columns).cast(parent_rows.schema),
        child_header.select(fixed.columns).cast(parent_rows.schema), moved,
    ]).sort('_order')


# ── region assembler ───────────────────────────────────────────────────────────

def _assemble_region(
    fixed: pl.DataFrame,
    tf: pl.DataFrame,
    multipliers: pl.DataFrame,
    feedstock_demand: pd.DataFrame,
    feedstock_last_hist_year: int,
    region: str,
) -> pl.DataFrame:
    """
    Build the complete model-inputs DataFrame for one region by interleaving
    fixed structural data with pipeline-derived rows at the correct positions.
    """
    # ── branch strings ─────────────────────────────────────────────────────────
    b_sector  = f'CIMS.CAN.{region}.Transportation Freight'
    b_freight = f'{b_sector}.Freight'
    b_land    = f'{b_freight}.Land'
    b_lm      = f'{b_land}.Light Medium'
    b_heavy   = f'{b_land}.Heavy'
    b_trucks  = f'{b_heavy}.Trucks'

    # ── insertion-point discovery ──────────────────────────────────────────────
    # sector level: competition and service_request rows (Service='')
    sector_competition_max = _find_max_order(fixed, '', 'competition') or 0.0
    sector_sr_max          = _find_max_order(fixed, '', 'service_request') or 0.0

    # Freight / Land / Heavy service competition rows
    freight_competition_max = _find_max_order(fixed, 'Freight', 'competition') or 0.0
    land_competition_max    = _find_max_order(fixed, 'Land', 'competition') or 0.0

    # ── build pipeline rows ────────────────────────────────────────────────────

    # 1. Total k*tkm: before all fixed data
    total_ktkm_rows = _build_total_ktkm_rows(
        tf, region,
        start_order=float(fixed['_order'].min()) - 1000.0,
    )

    # 2. Price multipliers: just after sector-level competition row
    price_rows = _build_price_mult_rows(
        multipliers, region,
        start_order=sector_competition_max + 0.5,
    )

    # 2b. Feedstock: just after price multipliers, on the sector's own branch
    feedstock_rows = _build_feedstock_rows(
        tf, feedstock_demand, feedstock_last_hist_year, region,
        start_order=sector_competition_max + 0.6,
    )

    # 3. Off-Road service_request: right after the sector's service_request to Freight
    offroad_sr_rows = _build_sr_rows(
        tf, region,
        variables=['Freight.Off-Road'],
        branch=b_sector,
        branch_type='Sector',
        service='',
        var_to_target={'Freight.Off-Road': f'{b_sector}.Off Road'},
        start_order=sector_sr_max + 0.5,
    )

    # 4. Freight sub-service shares: Land, Marine, Air — after Freight competition
    freight_mode_sr_rows = _build_sr_rows(
        tf, region,
        variables=['Freight.Land', 'Freight.Marine', 'Freight.Air'],
        branch=b_freight,
        branch_type='Service',
        service='Freight',
        var_to_target={
            'Freight.Land':   f'{b_freight}.Land',
            'Freight.Marine': f'{b_freight}.Marine',
            'Freight.Air':    f'{b_freight}.Air',
        },
        start_order=freight_competition_max + 0.5,
    )

    # 5. Land sub-service shares: Light Medium, Heavy — after Land competition
    land_sr_rows = _build_sr_rows(
        tf, region,
        variables=['Freight.Land.Light Medium', 'Freight.Land.Heavy'],
        branch=b_land,
        branch_type='Service',
        service='Land',
        var_to_target={
            'Freight.Land.Light Medium': b_lm,
            'Freight.Land.Heavy':        b_heavy,
        },
        start_order=land_competition_max + 0.5,
    )

    # 6. Heavy service Trucks/Rail competition (market_share_total year 2000)
    heavy_mst_rows = _build_heavy_mst_rows(tf, fixed, region, branch=b_heavy)

    # 7. Light Medium tech market_share_total (year 2000)
    lm_mst_rows = _build_lm_mst_rows(tf, fixed, region, branch=b_lm)

    # 8. Light Medium tech output (all years, fleet-average per-vehicle productivity)
    lm_out_rows = _build_lm_output_rows(tf, fixed, region, branch=b_lm)

    # 9. Trucks tech output (all years, fleet-average per-vehicle productivity)
    trucks_out_rows = _build_trucks_output_rows(tf, fixed, region, branch=b_trucks)

    # ── combine and sort ───────────────────────────────────────────────────────
    all_frames = [
        fixed.cast({'_order': pl.Float64}),
        total_ktkm_rows,
        price_rows,
        feedstock_rows,
        offroad_sr_rows,
        freight_mode_sr_rows,
        land_sr_rows,
        heavy_mst_rows,
        lm_mst_rows,
        lm_out_rows,
        trucks_out_rows,
    ]

    combined = pl.concat(
        [f for f in all_frames if len(f) > 0],
        how='diagonal_relaxed',
    ).sort('_order')

    return combined.select(OUTPUT_COLS)


# ── main ───────────────────────────────────────────────────────────────────────

def main() -> dict[str, pl.DataFrame]:
    """Assemble transportation freight model inputs and write one CSV per region."""
    print('=' * 60)
    print('TRANSPORTATION FREIGHT MODEL INPUTS')
    print('=' * 60)

    print('\nLoading pipeline data...')
    _tf_results = _tf_mod.main(export_csv=False)
    tf = pl.concat(list(_tf_results.values()), how='diagonal_relaxed')
    tf = tf.with_columns(
        pl.when(pl.col('year') <= _tf_mod.LAST_HIST_YEAR)
        .then(pl.lit('CEUD'))
        .otherwise(pl.lit('Assumptions'))
        .alias('source')
    )

    print('  Loading energy price multipliers...')
    multipliers = pl.from_pandas(_energy_price_mod.load_multipliers())
    print(f'  Freight pipeline: {len(tf):,} rows, '
          f'regions: {sorted(tf["province"].unique().to_list())}')

    feedstock_demand = _cer_resd_mod.load_feedstock_demand()
    feedstock_demand = feedstock_demand[feedstock_demand['Node'] == '.Transportation Freight']
    feedstock_last_hist_year = (
        int(feedstock_demand['Year'].max()) if len(feedstock_demand) else _tf_mod.LAST_HIST_YEAR
    )
    print(f'  Feedstock data: {len(feedstock_demand):,} rows, '
          f'last historical year: {feedstock_last_hist_year}')

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results: dict[str, pl.DataFrame] = {}

    for region, template in sorted(FIXED_TEMPLATE.items()):
        fixed_path = FIXED_INPUT_DIR / f'transportation_freight_{template.lower()}.csv'
        if not fixed_path.exists():
            print(f'  Skipping {region} — fixed data not found: {fixed_path.name}')
            continue
        if region not in tf['province'].unique().to_list():
            print(f'  Skipping {region} — no pipeline data for this region')
            continue

        try:
            print(f'\n{region}:')
            print('  Flattening fixed data...')
            fixed = read_fixed_data_file(fixed_path).with_row_index('_order')
            fixed = _hydrogen_from(fixed)
            fixed = _offroad_to_gasoline(fixed, region)
            fixed = _apply_marine_base_shares(fixed, tf, region)
            fixed = _split_air_node(fixed, tf, region)

            print('  Assembling...')
            output = _assemble_region(
                fixed, tf, multipliers, feedstock_demand, feedstock_last_hist_year, region,
            )

            out_path = OUTPUT_DIR / f'transportation-freight_{paths.region_file_code(region)}.csv'
            output = collapse_constant_years(output)
            write_model_csv(output, str(out_path))
            print(f'  Wrote {len(output):,} rows -> {out_path.name}')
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
