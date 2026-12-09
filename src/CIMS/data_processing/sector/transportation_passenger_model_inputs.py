"""
Transportation Passenger Pipeline — Model Inputs

Combines fixed structural parameters with CEUD pipeline data into
CIMS-formatted CSVs (one per region).

Sources
-------
Fixed structural parameters
    extracted/legacy/fixed-data/transportation_passenger/transportation_passenger_{region}.csv
    Flattened from wide (2000–2050 year columns) to long format.
    Every region has its own fixed-data file.

Total k*pkm  (service_request rows, Region level)
    processed via transportation_passenger pipeline  →  variable = 'total_kpkm'
    Placed before the Transportation Passenger sector block.

Energy price multipliers  (multiplier_price rows)
    processed/energy-prices/energy-price-multipliers.csv
    Inserted after the sector header (service_provide / competition).

Mode service_request  (Urban / Intercity Land / Intercity Air / International Air fractions)
    pipeline  →  variables 'Mode.Urban', 'Mode.Intercity Land', 'Mode.Intercity Air',
                 'Mode.International Air'
    Inserted after the Mode service header (service_provide / competition).

Urban / Intercity Land / Intercity Air / International Air tech market_share_total  (year 2000 only)
    Spliced after the 'lifetime' row for each technology in those services.

Passenger Vehicles tech market_share_total (year 2000) + output (all years)
    Spliced after the 'lifetime' row for each technology.

Passenger Vehicle Motors tech market_share_total (year 2000) + output (all years)
    market_share_total per technology; output is the fleet-average distance
    (service-level from pipeline, duplicated for each motor technology).

Transit.Public Bus tech market_share_total (year 2000) + output (all years)
    Fuel-share market_share_total per technology (defaulting to 0 for techs
    absent from CEUD); avg k*pkm-per-bus output duplicated for each technology.
    Technologies that already carry an output row in the fixed data are skipped.

Intercity Bus tech market_share_total (year 2000) + output (all years)
    Same pattern as Public Bus.

Intercity Rail tech market_share_total (year 2000 only)
    Rail tech defaults inserted after each technology's lifetime row.
    Output is already present in the fixed data.

Output columns
--------------
Branch, Type, Region, Sector, Service, Technology, Parameter,
Context, Sub_Context, Target, Source, Unit, Year, Value
"""



import numpy as np
import pandas as pd
import polars as pl

# ── path setup ─────────────────────────────────────────────────────────────────
from CIMS.data_processing.utils.flatten_fixed_data import read_fixed_data_file

import CIMS.data_processing.source.nrcan.ceud.transportation_passenger.transportation_passenger as _tp_mod

import CIMS.data_processing.sector.transportation_passenger_calibration as _calibration_mod

import CIMS.data_processing.source.energy_prices.load as _energy_price_mod

import CIMS.data_processing.source.cer.cer_resd_demand as _cer_resd_mod

from CIMS.data_processing.common import paths
from CIMS.data_processing.utils import estimated_shares
from CIMS.data_processing.utils.controls_conversions import DATA_START, PROJECTION_END
from CIMS.data_processing.utils.currency import write_model_csv
from CIMS.data_processing.utils.collapse_constant_years import collapse_constant_years
from CIMS.data_processing.utils.feedstock_demand import build_feedstock_rows

# ── configuration ──────────────────────────────────────────────────────────────
FIXED_INPUT_DIR = paths.FIXED_DATA / 'transportation_passenger'
OUTPUT_DIR      = paths.MODEL_SECTOR / 'transportation-passenger'

OUTPUT_COLS = [
    'Branch', 'Type', 'Region', 'Sector', 'Service', 'Technology',
    'Parameter', 'Context', 'Sub_Context', 'Target', 'Source', 'Unit',
    'Year', 'Value',
]

# Every region maps to its own fixed-data file.
FIXED_TEMPLATE: dict[str, str] = {
    'AB': 'AB', 'BC': 'BC', 'MB': 'MB', 'NB': 'NB', 'NL': 'NL',
    'NS': 'NS', 'NT': 'NT', 'NU': 'NU', 'ON': 'ON', 'PE': 'PE',
    'QC': 'QC', 'SK': 'SK', 'YT': 'YT',
}

# Energies whose price target is region-specific (CIMS.CAN.{region}.{energy})
REGION_SPECIFIC_ENERGIES: set[str] = {
    'Electricity', 'Biodiesel',
    'Ethanol', 'Hydrogen',
}

# Pipeline category → fixed-data Technology name for the Urban service.
URBAN_CAT_TO_TECH: dict[str, str] = {
    'Walk Cycle':            'Walk Cycle Urban',
    'Passenger Vehicle SOV': 'Passenger Vehicle Urban SOV',
    'Passenger Vehicle HOV': 'Passenger Vehicle Urban HOV',
    'Public Transit':        'Public Transit Urban',
}

# Pipeline category → fixed-data Technology name for the Intercity Land service.
INTERCITY_LAND_CAT_TO_TECH: dict[str, str] = {
    'Bus Intercity':     'Bus Intercity',
    'Rail Intercity':    'Rail Intercity',
    'Passenger Vehicle': 'Passenger Vehicle Intercity',
}


# Air: each air mode node (pkm) is split into a Fixed Ratio pkm node and a Tech Compete
# child that holds the aircraft techs. The parent requests the child at a load-factor
# index, CEUD intensity(y) / intensity(2000), for that segment (domestic / international),
# held after the last CEUD year. Node-level requests are not vintage-weighted, so the
# whole fleet follows CEUD's intensity trend; putting the trend on the techs' own fuel
# requests would only reach new aircraft (30-year lifetimes). The child's service is
# pkm at the 2000 load factor. Tech fuel requests are set so the base tech uses CEUD's
# 2000 intensity; the other techs keep their JCIMS ratio to it.
#   service name -> load_projection_params() key of that segment's intensity (MJ/pkm)
AIR_SEGMENT_INTENSITY: dict[str, str] = {
    'Intercity Air':     'air_intensity_mj_per_kpkm',
    'International Air': 'air_international_intensity_mj_per_kpkm',
}
AIR_BASE_TECH = 'Air Intercity'
AIRCRAFT_SUFFIX = '.Aircraft'
AIRCRAFT_UNIT = 'k*pkm (2000 load factor)'

# Estimated historical share of Air Intercity Efficient in the fleet: a judgement in
# config/activity-share/transportation-passenger-estimated-share.csv (the Aircraft
# nodes), also the FIC fit target (written by transportation_passenger_calibration.py).
# The load-factor index is divided by (1 - share x (1 - Efficient/base fuel ratio)), so
# CEUD's intensity decline is not counted twice and air energy still equals CEUD when the
# fleet follows this share. Change the shares -> rebuild both.
AIR_EFFICIENT_TECH = 'Air Intercity Efficient'


def air_efficient_share(region: str, service: str, year: int) -> float:
    """Estimated fleet share of Air Intercity Efficient at the service's Aircraft node (config)."""
    node = f'Transportation Passenger.Mode.{service}{AIRCRAFT_SUFFIX}'
    return estimated_shares.shares('transportation-passenger', region, node, year).get(AIR_EFFICIENT_TECH, 0.0)


def aircraft_service(service: str) -> str:
    """Service name of the Tech Compete child under an air mode node."""
    return f'{service} Aircraft'


# ── helpers ────────────────────────────────────────────────────────────────────

def _air_intensity_series(params: dict) -> dict[str, pd.Series]:
    """Segment intensity (MJ/pkm) for every model year: CEUD to LAST_HIST_YEAR, then held."""
    out: dict[str, pd.Series] = {}
    years = list(range(DATA_START, PROJECTION_END + 1))
    for service, key in AIR_SEGMENT_INTENSITY.items():
        s = params.get(key)
        if s is None or s.dropna().empty:
            raise ValueError(f'No CEUD air intensity {key!r} for {service}.')
        s = s.dropna()
        s = s[(s.index >= DATA_START) & (s.index <= _tp_mod.LAST_HIST_YEAR)]
        if DATA_START not in s.index:
            raise ValueError(f'{key!r} has no {DATA_START} value.')
        out[service] = s.reindex(years).ffill()
    return out


def _split_air_nodes(fixed: pl.DataFrame, region: str,
                     intensity: dict[str, pd.Series]) -> pl.DataFrame:
    """Split each air mode node into a Fixed Ratio pkm node and its '.Aircraft' child
    (see AIR_SEGMENT_INTENSITY)."""
    for service, s in intensity.items():
        parent = f'CIMS.CAN.{region}.Transportation Passenger.Mode.{service}'
        child = parent + AIRCRAFT_SUFFIX
        at_parent = pl.col('Branch') == parent
        if fixed.filter(at_parent).is_empty():
            continue
        is_tech = pl.col('Technology').fill_null('') != ''
        param = pl.col('Parameter').fill_null('')
        stays = at_parent & ~is_tech & param.is_in(['service_provide', 'competition'])

        def _request(tech: str) -> float:
            r = fixed.filter(at_parent & is_tech & (pl.col('Technology') == tech)
                             & (param == 'service_request'))
            if len(r) != 1:
                raise ValueError(f'{parent}: expected one {tech} service_request, got {len(r)}.')
            return float(r['Value'][0])
        jcims_base = _request(AIR_BASE_TECH)
        eff_saving = 1.0 - _request(AIR_EFFICIENT_TECH) / jcims_base
        i0 = float(s[DATA_START])

        provide = fixed.filter(at_parent & (param == 'service_provide'))
        competition = fixed.filter(at_parent & (param == 'competition'))
        o_comp = float(competition['_order'][0])

        # Child: header rows (copies of the parent's), then everything else that was
        # at the parent -- node parameters (discount rate, heterogeneity) and the techs.
        child_header = pl.concat([
            provide.with_columns(pl.lit(AIRCRAFT_UNIT).alias('Unit')),
            competition.with_columns(pl.lit('Tech Compete').alias('Value')),
        ]).with_columns(
            pl.lit(child).alias('Branch'), pl.lit(aircraft_service(service)).alias('Service'),
            pl.Series('_order', [o_comp + 0.5, o_comp + 0.6]),
        )
        moved = fixed.filter(at_parent & ~stays).with_columns(
            pl.lit(child).alias('Branch'), pl.lit(aircraft_service(service)).alias('Service'),
            pl.col('_order').cast(pl.Float64),
            pl.when(is_tech & (param == 'service_request'))
            .then((pl.col('Value').cast(pl.Float64) * i0 / jcims_base).cast(pl.Utf8))
            .otherwise(pl.col('Value')).alias('Value'),
            pl.when(is_tech & (param == 'service_request'))
            .then(pl.lit(f'CEUD {DATA_START} intensity x JCIMS ratio'))
            .otherwise(pl.col('Source')).alias('Source'),
        )
        # Parent: Fixed Ratio, requesting the child at the load-factor index.
        parent_rows = fixed.filter(stays).with_columns(
            pl.col('_order').cast(pl.Float64),
            pl.when(param == 'competition').then(pl.lit('Fixed Ratio'))
            .otherwise(pl.col('Value')).alias('Value'),
        )
        # Load-factor index, net of the estimated Efficient share; held after the last
        # CEUD year at its last value.
        last = _tp_mod.LAST_HIST_YEAR
        index = pd.Series({
            y: float(s[min(y, last)]) / i0 / (1.0 - air_efficient_share(region, service, min(y, last)) * eff_saving)
            for y in s.index
        })
        request = pl.DataFrame({
            'Branch': parent, 'Type': 'Service', 'Region': region,
            'Sector': 'Transportation Passenger', 'Service': service, 'Technology': '',
            'Parameter': 'service_request', 'Context': '', 'Sub_Context': '', 'Target': child,
            'Source': ['CEUD' if y <= _tp_mod.LAST_HIST_YEAR else 'Assumptions' for y in index.index],
            'Unit': f'{AIRCRAFT_UNIT} per k*pkm',
            'Year': [str(y) for y in index.index],
            'Value': [str(float(v)) for v in index.values],
            '_order': [o_comp + 0.1 + i * 1e-5 for i in range(len(index))],
        })
        fixed = pl.concat([
            fixed.filter(~at_parent).with_columns(pl.col('_order').cast(pl.Float64)),
            parent_rows, request.select(fixed.columns).cast(parent_rows.schema),
            child_header.select(fixed.columns).cast(parent_rows.schema), moved,
        ]).sort('_order')
    return fixed


def _apply_ldv_onroad_factor(
    fixed: pl.DataFrame, tp: pl.DataFrame, region: str,
    pv_mst: pl.DataFrame, pvm_mst: pl.DataFrame,
) -> tuple[pl.DataFrame, float]:
    """Scale every Passenger Vehicle Motors fuel request by one constant per region so the
    model's base-year LDV energy per vkm equals CEUD's on-road value (cars + passenger
    light trucks, without propane/NG).

    Model MJ/vkm (base year) = 10 x sum_size(share x motor request per vkm / 10)
                                  x sum_motor(share x GJ per 100 vkm-car-eq), all from the
    inputs themselves (no model run). The sales-based motor shares are untouched; the
    factor is constant over time (on-road vs rated gap).
    """
    def _shares(rows: pl.DataFrame) -> dict[str, float]:
        r = rows.filter(pl.col('Year').cast(pl.Int32, strict=False) == DATA_START)
        return {t: float(v) for t, v in r.select('Technology', 'Value').iter_rows()}

    def _requests(service: str) -> dict[str, float]:
        r = fixed.filter((pl.col('Service') == service) & (pl.col('Parameter') == 'service_request')
                         & (pl.col('Technology').fill_null('') != '')
                         & (pl.col('Year').is_null() | (pl.col('Year').fill_null('') == '')
                            | (pl.col('Year') == str(DATA_START))))
        out: dict[str, float] = {}
        for t, v in r.select('Technology', 'Value').iter_rows():
            out[t] = out.get(t, 0.0) + float(v)
        return out

    size_share, motor_share = _shares(pv_mst), _shares(pvm_mst)
    size_req, motor_gj = _requests('Passenger Vehicles'), _requests('Passenger Vehicle Motors')
    careq_per_vkm = sum(s * size_req.get(t, 0.0) / 10.0 for t, s in size_share.items())
    gj_per_100 = sum(s * motor_gj.get(t, 0.0) for t, s in motor_share.items())
    model_mj = 10.0 * careq_per_vkm * gj_per_100

    ceud = tp.filter((pl.col('province') == region) & (pl.col('variable') == 'ldv_onroad_intensity')
                     & (pl.col('year') == DATA_START))
    if len(ceud) == 0 or model_mj <= 0:
        print(f'  LDV on-road factor: no CEUD {DATA_START} intensity for {region}; left at 1')
        return fixed, 1.0
    factor = float(ceud['value'][0]) / model_mj
    print(f'  LDV on-road factor: CEUD {float(ceud["value"][0]):.3f} / model {model_mj:.3f} MJ/vkm = {factor:.4f}')

    is_motor_req = ((pl.col('Service') == 'Passenger Vehicle Motors') & (pl.col('Parameter') == 'service_request')
                    & (pl.col('Technology').fill_null('') != ''))
    fixed = fixed.with_columns(
        pl.when(is_motor_req).then((pl.col('Value').cast(pl.Float64) * factor).cast(pl.Utf8))
        .otherwise(pl.col('Value')).alias('Value'),
        pl.when(is_motor_req).then(pl.col('Source').fill_null('') + pl.lit(' x CEUD on-road factor'))
        .otherwise(pl.col('Source')).alias('Source'),
    )
    return fixed, factor


EPA_REAL_WORLD_FILE = paths.EXTRACTED / 'gov-usa/epa/table_export.csv'
EFFICIENCY_CLASSES = ('Low', 'Medium', 'High')
_EPA_CLASS_CACHE: dict = {}


def _epa_class_fit() -> tuple[pd.DataFrame, pd.Series]:
    """EPA new gasoline vehicles by model year: production share of each efficiency class
    (engine packages mapped as in the calibration targets) and production-weighted
    real-world fuel use per mile. All vehicle types, 2000 on. Returns (shares [year x class],
    gallons per mile [year])."""
    if 'fit' in _EPA_CLASS_CACHE:
        return _EPA_CLASS_CACHE['fit']
    e = pd.read_csv(EPA_REAL_WORLD_FILE, na_values=['-'])
    e['cls'] = e['Engine Package'].map(_calibration_mod.EPA_ENGINE_PACKAGE_TO_EFFICIENCY)
    e['year'] = pd.to_numeric(e['Model Year'], errors='coerce')
    e['prod'] = pd.to_numeric(e['Production (000)'], errors='coerce')
    e['gpm'] = 1 / pd.to_numeric(e['Real-World MPG'], errors='coerce')
    e = e.dropna(subset=['cls', 'year', 'prod', 'gpm'])
    e = e[(e['year'] >= DATA_START) & (e['prod'] > 0)]
    e['year'] = e['year'].astype(int)
    shares = e.groupby(['year', 'cls'])['prod'].sum().unstack().reindex(columns=list(EFFICIENCY_CLASSES)).fillna(0)
    shares = shares.div(shares.sum(axis=1), axis=0)
    gpm = e.groupby('year').apply(lambda g: (g['gpm'] * g['prod']).sum() / g['prod'].sum())
    _EPA_CLASS_CACHE['fit'] = (shares, gpm)
    return shares, gpm


def _apply_epa_class_intensities(fixed: pl.DataFrame, region: str) -> pl.DataFrame:
    """Re-estimate the gasoline Low/Medium/High fuel requests from EPA real-world data.

    The JCIMS class intensities are constant and too close together: with the observed class
    mix they make new gasoline vehicles 8-9% more fuel-hungry than EPA's real-world trend from
    2010 on. Keeping one constant per class, fit the three to EPA (least squares, non-negative):
    class share x intensity = EPA production-weighted real-world fuel per mile, by model year.
    Only the relative values matter (the on-road factor, applied next, sets the level to CEUD
    in the base year), so the fit is scaled to the current class values and applied as one
    multiplier per class. Diesel classes get the same multipliers (keeps the diesel:gasoline
    ratio). Hybrids, plug-ins and electric are unchanged.

    Checked against CEUD (Dec 2026): LDV gasoline mean absolute gap 2001-2023 32 -> 19 PJ, better
    in 8 of 10 CEUD regions. What is left (model ~2-3% high before 2013, ~2-3% low after 2017,
    incl. CEUD's 2020 step) is not vehicle technology and is left to the CER calibration residual.
    """
    from scipy.optimize import nnls
    is_req = ((pl.col('Service') == 'Passenger Vehicle Motors') & (pl.col('Parameter') == 'service_request'))
    base = {}
    for c in EFFICIENCY_CLASSES:
        v = fixed.filter(is_req & (pl.col('Technology') == f'Gasoline_{c} Efficiency'))['Value']
        if len(v) == 0:
            print(f'  EPA class intensities: no Gasoline_{c} Efficiency request for {region}; skipped')
            return fixed
        base[c] = float(v.cast(pl.Float64)[0])
    shares, gpm = _epa_class_fit()
    i0 = np.array([base[c] for c in EFFICIENCY_CLASSES])
    a = shares[list(EFFICIENCY_CLASSES)].to_numpy()
    model_now = a @ i0
    target = gpm.to_numpy() * model_now.sum() / gpm.sum()      # EPA trend at the current level
    x, _ = nnls(a, target)
    mult = {c: float(x[i] / i0[i]) for i, c in enumerate(EFFICIENCY_CLASSES)}
    print('  EPA class intensities: multipliers ' + ', '.join(f'{c} {m:.3f}' for c, m in mult.items())
          + f' (fit/EPA {float((a @ x / target).min()):.3f}-{float((a @ x / target).max()):.3f})')
    expr = pl.col('Value')
    src = pl.col('Source')
    for c, m in mult.items():
        hit = is_req & pl.col('Technology').is_in([f'Gasoline_{c} Efficiency', f'Diesel_{c} Efficiency'])
        expr = pl.when(hit).then((pl.col('Value').cast(pl.Float64) * m).cast(pl.Utf8)).otherwise(expr)
        src = pl.when(hit).then(pl.col('Source').fill_null('') + pl.lit(' x EPA real-world class factor')).otherwise(src)
    return fixed.with_columns(expr.alias('Value'), src.alias('Source'))


def _hold_legacy_zero_tail(fixed: pl.DataFrame, region: str) -> pl.DataFrame:
    """Hold the 2015 value flat where a legacy tech fuel request drops to 0 from 2020.

    The legacy fixed data leaves the 2020-2050 columns of the bus / light rail / intercity bus
    fuel requests at 0 (meaning "no new value"), and the flattener interpolates 2015 -> 0, so
    buses bought after ~2016 would use almost no fuel. Every year after 2015 gets the 2015 value.
    """
    is_req = ((pl.col('Parameter') == 'service_request') & (pl.col('Technology').fill_null('') != '')
              & (pl.col('Year').fill_null('') != ''))
    key = ['Branch', 'Technology', 'Target']
    yr = pl.col('Year').cast(pl.Int32, strict=False)
    val = pl.col('Value').cast(pl.Float64, strict=False)
    pts = (fixed.filter(is_req & yr.is_in([2015, 2020]))
           .group_by(key).agg(val.filter(yr == 2015).first().alias('v15'),
                              val.filter(yr == 2020).first().alias('v20')))
    hold = pts.filter((pl.col('v15') > 0) & (pl.col('v20') == 0)).select(key + ['v15'])
    if len(hold) == 0:
        return fixed
    print(f'  Held 2015 fuel request flat after 2015 for {len(hold)} legacy rows (were 0 from 2020)')
    fixed = fixed.join(hold, on=key, how='left')
    fix = is_req & pl.col('v15').is_not_null() & (yr > 2015)
    return fixed.with_columns(
        pl.when(fix).then(pl.col('v15').cast(pl.Utf8)).otherwise(pl.col('Value')).alias('Value'),
    ).drop('v15')


def _apply_transit_factor(
    fixed: pl.DataFrame, tp: pl.DataFrame, region: str,
    pb_mst: pl.DataFrame, transit_sr_rows: pl.DataFrame,
) -> tuple[pl.DataFrame, float]:
    """Scale every Public Bus fuel request by one constant per region so the model's base-year
    Transit energy per pkm equals CEUD's (school bus + urban transit, all fuels).

    The Transit node serves school bus and urban transit pkm but has only urban-bus techs
    (~1.27 MJ/pkm) and Rapid Transit; CEUD's blend is ~1.1 because school buses use ~0.5.
    Model base-year MJ/pkm = PB fraction x sum(PB share x request) + RT fraction x RT request,
    all from the inputs. Rapid Transit is left as is; the factor goes on Public Bus only.
    """
    def _y0(rows: pl.DataFrame, col: str) -> dict[str, float]:
        r = rows.filter(pl.col('Year').cast(pl.Int32, strict=False) == DATA_START)
        return {k: float(v) for k, v in r.select(col, 'Value').iter_rows()}

    def _requests(service: str) -> dict[str, float]:
        r = fixed.filter((pl.col('Service') == service) & (pl.col('Parameter') == 'service_request')
                         & (pl.col('Technology').fill_null('') != '')
                         & (pl.col('Year') == str(DATA_START)))
        out: dict[str, float] = {}
        for t, v in r.select('Technology', 'Value').iter_rows():
            out[t] = out.get(t, 0.0) + float(v)
        return out

    split = {t.split('.')[-1]: v for t, v in _y0(transit_sr_rows, 'Target').items()}
    pb_share = _y0(pb_mst, 'Technology')
    pb_req, rt_req = _requests('Public Bus'), _requests('Rapid Transit')
    i_pb = sum(s * pb_req.get(t, 0.0) for t, s in pb_share.items())
    i_rt = max(rt_req.values()) if rt_req else 0.0
    f_pb, f_rt = split.get('Public Bus', 0.0), split.get('Rapid Transit', 0.0)

    ceud = tp.filter((pl.col('province') == region) & (pl.col('variable') == 'transit_intensity')
                     & (pl.col('year') == DATA_START))
    if len(ceud) == 0 or f_pb * i_pb <= 0:
        print(f'  Transit factor: no CEUD {DATA_START} intensity for {region}; left at 1')
        return fixed, 1.0
    i_ceud = float(ceud['value'][0])
    factor = (i_ceud - f_rt * i_rt) / (f_pb * i_pb)
    print(f'  Transit factor: CEUD {i_ceud:.3f} MJ/pkm; model PB {i_pb:.3f} x {f_pb:.3f} '
          f'+ RT {i_rt:.3f} x {f_rt:.3f} -> PB factor {factor:.4f}')

    is_pb_req = ((pl.col('Service') == 'Public Bus') & (pl.col('Parameter') == 'service_request')
                 & (pl.col('Technology').fill_null('') != ''))
    fixed = fixed.with_columns(
        pl.when(is_pb_req).then((pl.col('Value').cast(pl.Float64) * factor).cast(pl.Utf8))
        .otherwise(pl.col('Value')).alias('Value'),
        pl.when(is_pb_req).then(pl.col('Source').fill_null('') + pl.lit(' x CEUD transit factor'))
        .otherwise(pl.col('Source')).alias('Source'),
    )
    return fixed, factor


def _empty_frame() -> pl.DataFrame:
    return pl.DataFrame({c: pl.Series([], dtype=pl.Utf8) for c in OUTPUT_COLS + ['_order']})


def _find_max_order(df: pl.DataFrame, service: str, parameter: str) -> float | None:
    """Return the max _order value for rows matching service + parameter."""
    mask = (
        (pl.col('Service').fill_null('') == service) &
        (pl.col('Parameter').fill_null('') == parameter)
    )
    subset = df.filter(mask)
    if len(subset) == 0:
        return None
    return float(subset['_order'].max())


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
        t = r['Technology']
        o = float(r['_order'])
        if t not in result or o > result[t]:
            result[t] = o
    return result


def _techs_with_existing_output(fixed: pl.DataFrame, service_name: str) -> set[str]:
    """Return the set of technology names that already have an output row in the fixed data."""
    mask = (
        (pl.col('Service').fill_null('') == service_name) &
        pl.col('Technology').is_not_null() &
        (pl.col('Technology').fill_null('') != '') &
        (pl.col('Parameter').fill_null('') == 'output')
    )
    return set(fixed.filter(mask)['Technology'].unique().to_list())


def _build_total_kpkm_rows(tp: pl.DataFrame, region: str,
                            start_order: float) -> pl.DataFrame:
    """Region-level service_request rows from the total_kpkm pipeline variable."""
    data = (
        tp.filter(
            (pl.col('province') == region) &
            (pl.col('variable') == 'total_kpkm') &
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
        pl.lit('Transportation Passenger').alias('Sector'),
        pl.lit('').alias('Service'),
        pl.lit('').alias('Technology'),
        pl.lit('service_request').alias('Parameter'),
        pl.lit('').alias('Context'),
        pl.lit('').alias('Sub_Context'),
        pl.lit(f'CIMS.CAN.{region}.Transportation Passenger').alias('Target'),
        pl.col('source').alias('Source'),
        pl.col('unit').alias('Unit'),
        pl.col('year').cast(pl.String).alias('Year'),
        pl.col('value').cast(pl.String).alias('Value'),
        pl.Series('_order', [start_order + i for i in range(n)],
                  dtype=pl.Float64).alias('_order'),
    ])


def _build_price_mult_rows(multipliers: pl.DataFrame, region: str,
                            start_order: float) -> pl.DataFrame:
    """multiplier_price rows for the Transportation Passenger sector."""
    data = (
        multipliers
        .filter((pl.col('Sector') == 'Transportation Passenger') & (pl.col('Region') == region))
        .sort('Energy', 'Year')
    )
    n = len(data)
    if n == 0:
        return _empty_frame()
    return data.select([
        pl.lit(f'CIMS.CAN.{region}.Transportation Passenger').alias('Branch'),
        pl.lit('Sector').alias('Type'),
        pl.lit(region).alias('Region'),
        pl.lit('Transportation Passenger').alias('Sector'),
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


def _build_mode_sr_rows(tp: pl.DataFrame, region: str,
                         start_order: float) -> pl.DataFrame:
    """
    service_request rows for Urban, Intercity Land, Intercity Air and International
    Air mode shares.

    These rows come from the Mode service and point to each transport-mode sub-service.
    Rows are sorted by variable then year so all Urban years precede all Intercity years.
    """
    var_to_target = {
        'Mode.Urban':
            f'CIMS.CAN.{region}.Transportation Passenger.Mode.Urban',
        'Mode.Intercity Land':
            f'CIMS.CAN.{region}.Transportation Passenger.Mode.Intercity Land',
        'Mode.Intercity Air':
            f'CIMS.CAN.{region}.Transportation Passenger.Mode.Intercity Air',
        'Mode.International Air':
            f'CIMS.CAN.{region}.Transportation Passenger.Mode.International Air',
    }
    data = (
        tp.filter(
            (pl.col('province') == region) &
            pl.col('variable').is_in(list(var_to_target.keys())) &
            (pl.col('parameter') == 'service_request')
        )
        .sort(['variable', 'year'])
    )
    if len(data) == 0:
        return _empty_frame()

    rows: list[dict] = []
    for i, r in enumerate(data.iter_rows(named=True)):
        rows.append({
            'Branch':      f'CIMS.CAN.{region}.Transportation Passenger.Mode',
            'Type':        'Service',
            'Region':      region,
            'Sector':      'Transportation Passenger',
            'Service':     'Mode',
            'Technology':  '',
            'Parameter':   'service_request',
            'Context':     '',
            'Sub_Context': '',
            'Target':      var_to_target[r['variable']],
            'Source':      r['source'],
            'Unit':        r['unit'],
            'Year':        str(r['year']),
            'Value':       str(r['value']),
            '_order':      start_order + i * 1e-4,
        })
    return pl.DataFrame(rows) if rows else _empty_frame()


def _build_transit_sr_rows(tp: pl.DataFrame, region: str,
                            start_order: float) -> pl.DataFrame:
    """
    service_request rows for Public Bus and Rapid Transit from the Transit service.

    These replace the fixed-data Transit service_request (which only covers Rapid
    Transit with hardcoded benchmark values).  Pipeline provides dynamic annual
    values for both PB and RT for historical years; the last historical value is
    held constant through PROJECTION_END so CIMS has coverage for all years.
    """
    cat_to_target = {
        'Public Bus':    f'CIMS.CAN.{region}.Transportation Passenger.Transit.Public Bus',
        'Rapid Transit': f'CIMS.CAN.{region}.Transportation Passenger.Transit.Rapid Transit',
    }
    data = (
        tp.filter(
            (pl.col('province') == region) &
            (pl.col('variable') == 'Transit') &
            (pl.col('parameter') == 'service_request') &
            pl.col('category').is_in(list(cat_to_target.keys()))
        )
        .sort(['category', 'year'])
    )
    if len(data) == 0:
        return _empty_frame()

    all_years = list(range(DATA_START, PROJECTION_END + 1))
    rows: list[dict] = []
    counter = 0
    for cat, target in cat_to_target.items():
        cat_rows = data.filter(pl.col('category') == cat)
        if len(cat_rows) == 0:
            continue
        yr_map: dict[int, dict] = {r['year']: r for r in cat_rows.iter_rows(named=True)}
        last_r = cat_rows.row(-1, named=True)
        unit = last_r['unit'] or '%'
        for yr in all_years:
            if yr in yr_map:
                r = yr_map[yr]
                val, src = r['value'], r['source']
            else:
                val, src = last_r['value'], 'Assumptions'
            rows.append({
                'Branch':      f'CIMS.CAN.{region}.Transportation Passenger.Transit',
                'Type':        'Service',
                'Region':      region,
                'Sector':      'Transportation Passenger',
                'Service':     'Transit',
                'Technology':  '',
                'Parameter':   'service_request',
                'Context':     '',
                'Sub_Context': '',
                'Target':      target,
                'Source':      src,
                'Unit':        unit,
                'Year':        str(yr),
                'Value':       str(val),
                '_order':      start_order + counter * 1e-4,
            })
            counter += 1
    return pl.DataFrame(rows) if rows else _empty_frame()


def _build_statcan_pvm_base_shares(tp: pl.DataFrame | None = None) -> pl.DataFrame:
    """Build year-2000 market_share_total rows from calibration's EPA shares
    (diesel from CEUD, as in the calibration targets, when tp is given)."""
    calibration_shares = _calibration_mod._build_statcan_vehicle_motor_shares(tp)
    base = calibration_shares.filter(
        (pl.col('Service') == 'Passenger Vehicle Motors')
        & (pl.col('Parameter') == 'calibration_market_share_new')
        & (pl.col('Year').cast(pl.Int32, strict=False) == DATA_START)
    )
    if len(base) == 0:
        raise ValueError(
            f'No StatCan/EPA Passenger Vehicle Motors calibration shares found for {DATA_START}.'
        )

    result = base.select([
        pl.col('Region').alias('province'),
        pl.lit('Passenger Vehicle Motors').alias('variable'),
        pl.col('Technology').alias('category'),
        pl.lit('market_share_total').alias('parameter'),
        pl.col('Unit').alias('unit'),
        pl.col('Source').alias('source'),
        pl.col('Year').cast(pl.Int32).alias('year'),
        pl.col('Value').cast(pl.Float64).alias('value'),
    ])

    check = result.group_by('province').agg(
        pl.col('value').sum().alias('market_share_sum')
    )
    bad = check.filter((pl.col('market_share_sum') - 1.0).abs() > 1e-9)
    if len(bad) > 0:
        raise ValueError(
            f'{DATA_START} Passenger Vehicle Motors shares do not sum to 1: '
            f'{bad.to_dicts()}'
        )
    return result


def _build_mst_rows(
    tp: pl.DataFrame,
    fixed: pl.DataFrame,
    region: str,
    variable: str,
    service_name: str,
    branch: str,
    cat_to_tech: dict[str, str] | None = None,
    default_technology: str | None = None,
) -> pl.DataFrame:
    """
    market_share_total rows (year 2000 only) for every technology in service_name.

    Each row is assigned _order = that technology's lifetime max + 0.5 so it
    lands immediately after lifetime and before any subsequent fixed-data rows.
    Technologies absent from the pipeline data receive value 0.

    default_technology : if the pipeline reports zero activity for every
        technology in this competition (e.g. no Transit.Public Bus or
        Intercity Rail data for a territory), that's a missing-data gap, not
        a real 0-share competition -- some technology must hold the base-year
        share. `default_technology` names which one falls back to 1 in that
        case (the conventional/incumbent option, e.g. diesel).

    Technologies that already have their own market_share_total row directly
    in fixed_data (e.g. NT/NU/YT/SK's Rail Intercity Diesel, sourced JCIMS)
    are skipped here entirely, rather than getting a second CEUD-sourced row
    alongside the fixed_data one for the same Branch/Technology/Year.
    """
    tech_lifetime_max = _tech_lifetime_orders(fixed, service_name)
    if not tech_lifetime_max:
        return _empty_frame()

    fixed_mst_techs = set(
        fixed.filter(
            (pl.col('Service') == service_name) &
            (pl.col('Parameter') == 'market_share_total') &
            pl.col('Technology').is_not_null() &
            (pl.col('Technology') != '')
        )['Technology'].to_list()
    )

    # Invert cat_to_tech so we can look up pipeline category by tech name.
    tech_to_cat: dict[str, str] = (
        {v: k for k, v in cat_to_tech.items()} if cat_to_tech else {}
    )

    data = tp.filter(
        (pl.col('province') == region) &
        (pl.col('variable') == variable) &
        (pl.col('parameter') == 'market_share_total') &
        (pl.col('year') == 2000)
    )

    # Build category → (value, source, unit) lookup from pipeline.
    # Key is the RAW pipeline category (before any mapping).
    pipeline_by_cat: dict[str, tuple[float, str, str]] = {}
    default_unit = '%'
    for r in data.iter_rows(named=True):
        pipeline_by_cat[r['category']] = (float(r['value']), r['source'], r['unit'])
        default_unit = r['unit'] or default_unit

    rows: list[dict] = []
    for tech, lifetime_max in tech_lifetime_max.items():
        if tech in fixed_mst_techs:
            continue
        # Map tech → pipeline category.
        cat = tech_to_cat.get(tech, tech)
        entry = pipeline_by_cat.get(cat, (0.0, 'CEUD', default_unit))
        val, src, unit = entry
        rows.append({
            'Branch':      branch,
            'Type':        'Service',
            'Region':      region,
            'Sector':      'Transportation Passenger',
            'Service':     service_name,
            'Technology':  tech,
            'Parameter':   'market_share_total',
            'Context':     '',
            'Sub_Context': '',
            'Target':      '',
            'Source':      src,
            'Unit':        unit,
            'Year':        str(DATA_START),
            'Value':       str(val),
            '_order':      lifetime_max + 0.5,
        })

    if default_technology and rows and all(float(r['Value']) == 0.0 for r in rows):
        for r in rows:
            if r['Technology'] == default_technology:
                r['Value'] = '1'
                break

    # Renormalize to sum to 1: the pipeline source can report a real share
    # for a technology (e.g. Ferry Urban under Transit.Public Bus) that has
    # no fixed_data lifetime row and so never enters `rows` at all, leaving
    # the technologies that *are* defined short of 1 (e.g. NT/NU/YT Public
    # Bus summing to ~0.9928 instead of 1).
    total = sum(float(r['Value']) for r in rows)
    if total > 0 and abs(total - 1.0) > 1e-9:
        for r in rows:
            r['Value'] = str(float(r['Value']) / total)

    return pl.DataFrame(rows) if rows else _empty_frame()


def _build_output_rows(
    tp: pl.DataFrame,
    fixed: pl.DataFrame,
    region: str,
    variable: str,
    service_name: str,
    branch: str,
    per_tech: bool = False,
    cat_to_tech: dict[str, str] | None = None,
) -> pl.DataFrame:
    """
    output rows (all years) for technologies in service_name.

    per_tech=True  — each technology gets its own pipeline values (matched by
                     category == tech name, or via cat_to_tech inversion).
    per_tech=False — a single service-level pipeline series (category == '') is
                     duplicated for every technology that lacks an output row in
                     the fixed data.

    In both cases, technologies that already have an output row in the fixed
    data are skipped to avoid duplicates.

    Rows are ordered at lifetime_max + 0.6 + i * 1e-4 (after market_share_total
    at + 0.5) for each technology.
    """
    tech_lifetime_max = _tech_lifetime_orders(fixed, service_name)
    existing_output = _techs_with_existing_output(fixed, service_name)
    techs_to_process = {t: o for t, o in tech_lifetime_max.items()
                        if t not in existing_output}
    if not techs_to_process:
        return _empty_frame()

    tech_to_cat: dict[str, str] = (
        {v: k for k, v in cat_to_tech.items()} if cat_to_tech else {}
    )

    data = tp.filter(
        (pl.col('province') == region) &
        (pl.col('variable') == variable) &
        (pl.col('parameter') == 'output')
    ).sort('year')

    rows: list[dict] = []

    if per_tech:
        for tech, lifetime_max in techs_to_process.items():
            cat = tech_to_cat.get(tech, tech)
            tech_data = data.filter(pl.col('category') == cat)
            if len(tech_data) == 0:
                continue
            unit = tech_data['unit'][0] or ''
            src  = tech_data['source'][0] or 'CEUD'
            for i, r in enumerate(tech_data.iter_rows(named=True)):
                rows.append({
                    'Branch':      branch,
                    'Type':        'Service',
                    'Region':      region,
                    'Sector':      'Transportation Passenger',
                    'Service':     service_name,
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
    else:
        # Service-level output duplicated across all eligible technologies.
        svc_data = data.filter(pl.col('category') == '')
        if len(svc_data) == 0:
            return _empty_frame()
        unit = svc_data['unit'][0] or ''
        src  = svc_data['source'][0] or 'CEUD'
        svc_rows = svc_data.iter_rows(named=True)
        svc_list = list(svc_rows)

        for tech, lifetime_max in techs_to_process.items():
            for i, r in enumerate(svc_list):
                rows.append({
                    'Branch':      branch,
                    'Type':        'Service',
                    'Region':      region,
                    'Sector':      'Transportation Passenger',
                    'Service':     service_name,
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


def _build_feedstock_rows(
    tp: pl.DataFrame,
    feedstock_demand: pd.DataFrame,
    feedstock_last_hist_year: int,
    region: str,
    start_order: float,
) -> pl.DataFrame:
    """
    Feedstock service rows for the Transportation Passenger sector (CER
    vFsDmd-CIMS.csv, via cer_resd_demand.load_feedstock_demand()), tied to
    the same 'total_kpkm' driver _build_total_kpkm_rows() already uses.
    """
    feedstock_region = feedstock_demand.loc[
        feedstock_demand['Region'] == region, ['Variable', 'Year', 'Value']
    ]
    if feedstock_region.empty:
        return pl.DataFrame()

    data = (
        tp.filter(
            (pl.col('province') == region) &
            (pl.col('variable') == 'total_kpkm') &
            (pl.col('parameter') == 'service_request')
        )
        .with_columns(pl.col('year').cast(pl.Int64), pl.col('value').cast(pl.Float64))
        .sort('year')
    )
    if len(data) == 0:
        return pl.DataFrame()
    scale_unit = data['unit'][0] or 'k*pkm'
    scale_series = pd.Series(data['value'].to_list(), index=data['year'].to_list())

    return build_feedstock_rows(
        sector_branch=f'CIMS.CAN.{region}.Transportation Passenger',
        sector_name='Transportation Passenger',
        region=region,
        feedstock=feedstock_region,
        scale_series=scale_series,
        scale_unit=scale_unit,
        last_hist_year=feedstock_last_hist_year,
        start_order=start_order,
    )


def _assemble_region(
    fixed: pl.DataFrame,
    tp: pl.DataFrame,
    multipliers: pl.DataFrame,
    feedstock_demand: pd.DataFrame,
    feedstock_last_hist_year: int,
    region: str,
    air_intensity: dict[str, pd.Series],
) -> pl.DataFrame:
    """
    Build the complete model-inputs DataFrame for one region by interleaving
    fixed structural data with pipeline-derived rows at the correct positions.
    """
    # ── branch strings ─────────────────────────────────────────────────────────
    b_mode = f'CIMS.CAN.{region}.Transportation Passenger.Mode'
    b_urban = f'{b_mode}.Urban'
    b_il    = f'{b_mode}.Intercity Land'
    b_ia    = f'{b_mode}.Intercity Air'
    b_ina   = f'{b_mode}.International Air'
    b_pv    = f'CIMS.CAN.{region}.Transportation Passenger.Passenger Vehicles'
    b_pvm   = f'CIMS.CAN.{region}.Transportation Passenger.Passenger Vehicle Motors'
    b_pb    = f'CIMS.CAN.{region}.Transportation Passenger.Transit.Public Bus'
    b_ib    = f'CIMS.CAN.{region}.Transportation Passenger.Intercity Bus'
    b_ir    = f'CIMS.CAN.{region}.Transportation Passenger.Intercity Rail'

    # Remove fixed-data Transit service_request rows — replaced by pipeline values
    # that cover both Public Bus and Rapid Transit for all years 2000–2100.
    fixed = fixed.filter(
        ~(
            (pl.col('Service').fill_null('') == 'Transit') &
            (pl.col('Parameter').fill_null('') == 'service_request') &
            (pl.col('Technology').fill_null('') == '')
        )
    )

    # Legacy bus / light rail fuel requests that drop to 0 from 2020 -> hold 2015.
    fixed = _hold_legacy_zero_tail(fixed, region)

    # Air mode nodes -> Fixed Ratio pkm node + '.Aircraft' Tech Compete child.
    fixed = _split_air_nodes(fixed, region, air_intensity)

    # ── insertion-point discovery ──────────────────────────────────────────────
    sector_competition_max  = _find_max_order(fixed, '', 'competition') or 0.0
    mode_competition_max    = _find_max_order(fixed, 'Mode', 'competition') or 0.0
    transit_competition_max = _find_max_order(fixed, 'Transit', 'competition') or 0.0

    # ── build pipeline rows ────────────────────────────────────────────────────
    # 1. Total k*pkm: before all fixed data
    total_kpkm_rows = _build_total_kpkm_rows(
        tp, region,
        start_order=float(fixed['_order'].min()) - 1000.0,
    )

    # 2. Price multipliers: just after sector-level competition row
    price_rows = _build_price_mult_rows(
        multipliers, region,
        start_order=sector_competition_max + 0.5,
    )

    # 2b. Feedstock: just after price multipliers, on the sector's own branch
    feedstock_rows = _build_feedstock_rows(
        tp, feedstock_demand, feedstock_last_hist_year, region,
        start_order=sector_competition_max + 0.6,
    )

    # 3. Mode service_request: just after Mode competition row
    mode_sr_rows = _build_mode_sr_rows(
        tp, region,
        start_order=mode_competition_max + 0.5,
    )

    # 3b. Transit service_request (Public Bus + Rapid Transit): just after Transit competition row
    transit_sr_rows = _build_transit_sr_rows(
        tp, region,
        start_order=transit_competition_max + 0.5,
    )

    # 4–6. Mode sub-service tech market_share_total (year 2000)
    urban_mst = _build_mst_rows(
        tp, fixed, region,
        variable='Mode.Urban', service_name='Urban', branch=b_urban,
        cat_to_tech=URBAN_CAT_TO_TECH,
    )
    il_mst = _build_mst_rows(
        tp, fixed, region,
        variable='Mode.Intercity Land', service_name='Intercity Land', branch=b_il,
        cat_to_tech=INTERCITY_LAND_CAT_TO_TECH,
    )
    ia_mst = _build_mst_rows(
        tp, fixed, region,
        variable='Mode.Intercity Air', service_name=aircraft_service('Intercity Air'),
        branch=b_ia + AIRCRAFT_SUFFIX,
    )
    ina_mst = _build_mst_rows(
        tp, fixed, region,
        variable='Mode.International Air', service_name=aircraft_service('International Air'),
        branch=b_ina + AIRCRAFT_SUFFIX,
    )

    # 7. Passenger Vehicles: market_share_total + per-technology output
    pv_mst = _build_mst_rows(
        tp, fixed, region,
        variable='Passenger Vehicles', service_name='Passenger Vehicles', branch=b_pv,
    )
    pv_out = _build_output_rows(
        tp, fixed, region,
        variable='Passenger Vehicles', service_name='Passenger Vehicles', branch=b_pv,
        per_tech=True,
    )

    # 8. Passenger Vehicle Motors: market_share_total + service-level output
    pvm_mst = _build_mst_rows(
        tp, fixed, region,
        variable='Passenger Vehicle Motors', service_name='Passenger Vehicle Motors',
        branch=b_pvm,
    )
    pvm_out = _build_output_rows(
        tp, fixed, region,
        variable='Passenger Vehicle Motors', service_name='Passenger Vehicle Motors',
        branch=b_pvm,
        per_tech=False,
    )

    # 9. Transit.Public Bus: market_share_total + service-level output
    pb_mst = _build_mst_rows(
        tp, fixed, region,
        variable='Transit.Public Bus', service_name='Public Bus', branch=b_pb,
        default_technology='Bus Urban Diesel',
    )
    pb_out = _build_output_rows(
        tp, fixed, region,
        variable='Transit.Public Bus', service_name='Public Bus', branch=b_pb,
        per_tech=False,
    )

    # 10. Intercity Bus: market_share_total + service-level output
    ib_mst = _build_mst_rows(
        tp, fixed, region,
        variable='Intercity Bus', service_name='Intercity Bus', branch=b_ib,
    )
    ib_out = _build_output_rows(
        tp, fixed, region,
        variable='Intercity Bus', service_name='Intercity Bus', branch=b_ib,
        per_tech=False,
    )

    # 11. Intercity Rail: market_share_total only (output already in fixed data)
    ir_mst = _build_mst_rows(
        tp, fixed, region,
        variable='Intercity Rail', service_name='Intercity Rail', branch=b_ir,
        default_technology='Rail Intercity Diesel',
    )

    # 12. Gasoline/diesel class intensities from EPA real-world data, then the constant LDV
    #     on-road factor on the motor fuel requests (base year = CEUD).
    fixed = _apply_epa_class_intensities(fixed, region)
    fixed, _ = _apply_ldv_onroad_factor(fixed, tp, region, pv_mst, pvm_mst)

    # 13. Constant transit factor on the Public Bus fuel requests (base year = CEUD).
    fixed, _ = _apply_transit_factor(fixed, tp, region, pb_mst, transit_sr_rows)

    # ── combine and sort ───────────────────────────────────────────────────────
    all_frames = [
        fixed.cast({'_order': pl.Float64}),
        total_kpkm_rows,
        price_rows,
        feedstock_rows,
        mode_sr_rows,
        transit_sr_rows,
        urban_mst,
        il_mst,
        ia_mst,
        ina_mst,
        pv_mst, pv_out,
        pvm_mst, pvm_out,
        pb_mst, pb_out,
        ib_mst, ib_out,
        ir_mst,
    ]

    combined = pl.concat(
        [f for f in all_frames if len(f) > 0],
        how='diagonal_relaxed',
    ).sort('_order')

    return combined.select(OUTPUT_COLS)


# ── main ───────────────────────────────────────────────────────────────────────

def main() -> dict[str, pl.DataFrame]:
    """Assemble transportation passenger model inputs and write one CSV per region."""
    print('=' * 60)
    print('TRANSPORTATION PASSENGER MODEL INPUTS')
    print('=' * 60)

    print('\nLoading pipeline data...')
    _tp_results = _tp_mod.main(export_csv=False)
    tp = pl.concat(list(_tp_results.values()), how='diagonal_relaxed')
    tp = tp.with_columns(
        pl.when(pl.col('year') <= _tp_mod.LAST_HIST_YEAR)
        .then(pl.lit('CEUD'))
        .otherwise(pl.lit('Assumptions'))
        .alias('source')
    )

    # Passenger Vehicle Motors uses StatCan/EPA shares, not CEUD defaults.
    tp = tp.filter(
        ~(
            (pl.col('variable') == 'Passenger Vehicle Motors')
            & (pl.col('parameter') == 'market_share_total')
        )
    )
    tp = pl.concat(
        [tp, _build_statcan_pvm_base_shares(tp)],
        how='diagonal_relaxed',
    )

    air_intensity = _air_intensity_series(_tp_mod.load_projection_params())

    multipliers = pl.from_pandas(_energy_price_mod.load_multipliers())
    print(f'  Transportation passenger data: {len(tp):,} rows, '
          f'regions: {sorted(tp["province"].unique().to_list())}')

    feedstock_demand = _cer_resd_mod.load_feedstock_demand()
    feedstock_demand = feedstock_demand[feedstock_demand['Node'] == '.Transportation Passenger']
    feedstock_last_hist_year = (
        int(feedstock_demand['Year'].max()) if len(feedstock_demand) else _tp_mod.LAST_HIST_YEAR
    )
    print(f'  Feedstock data: {len(feedstock_demand):,} rows, '
          f'last historical year: {feedstock_last_hist_year}')

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results: dict[str, pl.DataFrame] = {}

    for region, template in sorted(FIXED_TEMPLATE.items()):
        fixed_path = FIXED_INPUT_DIR / f'transportation_passenger_{template.lower()}.csv'
        if not fixed_path.exists():
            print(f'  ⚠  Skipping {region} — fixed data not found: {fixed_path.name}')
            continue
        if region not in tp['province'].unique().to_list():
            print(f'  ⚠  Skipping {region} — no pipeline data for this region')
            continue

        try:
            print(f'\n{region}:')
            print('  Flattening fixed data...')
            fixed = read_fixed_data_file(fixed_path).with_row_index('_order')

            print('  Assembling...')
            output = _assemble_region(
                fixed, tp, multipliers, feedstock_demand, feedstock_last_hist_year, region,
                air_intensity,
            )

            out_path = OUTPUT_DIR / f'transportation-passenger_{paths.region_file_code(region)}.csv'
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
