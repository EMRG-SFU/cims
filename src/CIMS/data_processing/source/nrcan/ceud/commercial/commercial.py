"""
Commercial Pipeline

Extracts and processes commercial building data from the NRCan CEUD
(Comprehensive Energy Use Database) for all Canadian regions.

Key behavioural notes
---------------------
- AT (Atlantic) groups NB + NS + PE + NL together.
- BC groups BC + Territories together.
- BC has Marine and Cold climate HVAC (75 % Marine / 25 % Cold floorspace split).
- NG heating is split by efficiency tier using config/assumption/ng-eff-assumptions-commercial.csv.
- Hot water technologies are NOT split by building shell type.
- All intermediate data is held as Polars DataFrames in long format:
      (region, variable, category, parameter, unit, year, value)

Suppression handling
--------------------
CER shares (vDmd-CIMS.csv commercial Space Heating / Water Heating demand):
    Loaded via _build_comm_cer_shares(), which sums CER's per-activity-sector
    demand by fuel/geo/year -- no suppression codes to handle (CER's export
    is already clean numeric). A zero group total (no measured demand for a
    fuel/geo/year) still yields a real 0.0 share rather than an undefined
    one; a geo missing from the CSV entirely yields NaN, handled by the
    population-proxy fallback in the disaggregation step.

CEUD technology splits (NRCan Excel):
    Steam energy shares are occasionally suppressed for small territories.
    When a steam share exists for some years but is null for others, the
    null years are recovered as 1 − sum(all other known fuel shares),
    ensuring fuel-type shares sum to 1 for every year.
"""

from pathlib import Path
from typing import Optional
import polars as pl
import pandas as pd
import numpy as np

from CIMS.data_processing.utils.extractors.nrcan_ceud import (
    get_row_series, row_to_series, pct_series, find_row_indices, extract_year_cols, _to_float,
)
from CIMS.data_processing.utils.output_builder import pl_to_series, pl_get_scalar
from CIMS.data_processing.utils.csv_io import read_dict_rows, iter_dict_rows
from CIMS.data_processing.utils.extractors.stats_can import build_population_shares
from CIMS.data_processing.utils.data_extensions import (
    extend_series_trend_dampener,
    load_cagr_assumptions,
    compute_cagr,
    extend_cagr_periods,
)
from CIMS.data_processing.common import paths
from CIMS.data_processing.utils.controls_conversions import DATA_START, PROJECTION_END
from CIMS.data_processing.utils.controls_conversions import load_control_config

CONTROLS = load_control_config()

# ==============================================================================
# CONFIGURATION
# ==============================================================================

FIXED_DATA_DIR   = paths.FIXED_DATA / 'commercial'
SOURCE_DIR        = paths.EXTRACTED / 'gov-can/nrcan/ceud/commercial'
ASSUMPTIONS_CSV  = paths.ASSUMPTIONS / 'commercial-assumptions.csv'
ACTIVITY_CAGR_CSV = paths.ASSUMPTIONS / 'activity-cagr-projections.csv'
NG_EFFICIENCY_CSV = paths.ASSUMPTIONS / 'ng-eff-assumptions-commercial.csv'
OUTPUT_DIR       = paths.PROCESSED / 'gov-can/nrcan/ceud'
CER_DEMAND_CSV = paths.EXTRACTED / 'gov-can/cer/demand-data-update/vDmd-CIMS.csv'
POP_CSV        = paths.EXTRACTED / 'gov-can/statcan/population/1710000901.csv'
YEARS            = list(range(DATA_START, PROJECTION_END + 1))
LAST_HIST_YEAR   = CONTROLS["last_data_year"]["ceud"]

# Per-region overrides — explicit annual rate per period, bypasses computed CAGR.
CAGR_OVERRIDES: dict[str, tuple[float, ...]] = {
}

REGIONS = {
    'AB': 'Alberta',
    'AT': 'Atlantic',
    'BC': 'British Columbia',
    'MB': 'Manitoba',
    'ON': 'Ontario',
    'QC': 'Quebec',
    'SK': 'Saskatchewan',
}

ACTIVITY_MAPPING = {
    'Wholesale Trade':                      'Wholesale',
    'Retail Trade':                         'Retail',
    'Transportation and Warehousing':       'Transportation and Warehousing',
    'Information and Cultural Industries':  'Information and Cultural',
    'Offices':                              'Offices',
    'Educational Services':                 'Educational',
    'Health Care and Social Assistance':    'Healthcare and Social Assistance',
    'Arts, Entertainment and Recreation':   'Arts Entertainment and Recreation',
    'Accommodation and Food Services':      'Accommodation and Food Services',
    'Other Services':                       'Other Services',
}

TOTAL_FLOORSPACE_TABLE = 1
END_USE_TABLE     = 2
FLOORSPACE_TABLES = [4, 6, 8, 10, 12, 14, 16, 18, 20, 22]
HVAC_TABLE       = 24
HOT_WATER_TABLE   = 26
AUX_EQUIPMENT_TABLE = 28
LIGHTING_TABLE    = 31

FILE_NAME_MAP = {'BC': 'bct', 'AT': 'atl'}

# ==============================================================================
# END-USE INTENSITY CONSTANTS -- Lighting / Hot Water / Auxiliary Equipment
# ==============================================================================
#
# CEUD Table 2 reports region-wide totals for Lighting and Water Heating
# secondary energy use, and for "Auxiliary Equipment" -- a single lumped
# category that lumps Refrigeration, Cooking and Plug Load together with no
# further public breakdown. There is no CEUD source that reports these three
# separately.
#
# The constants below convert those CEUD energy totals (PJ) into the
# Buildings -> {Lighting, Hot Water, Refrigeration, Cooking, Plug Load}
# service_request intensities (m2 or "unit" per m2 of floorspace) that
# extracted/legacy/fixed-data/commercial previously hardcoded. They come from the
# technology-level service_request (GJ per unit/m2) and year-2000
# market_share_total values already in that fixed data, which are identical
# across all 13 regions for every end-use except Hot Water (whose technology
# mix is itself CEUD-derived per region -- see hot_water_tech below) --
# so they're captured here once as the shared national engineering factors,
# and used to back the top-level intensity out of each region's own CEUD
# energy total: intensity = energy / (floorspace * weighted_gj_per_unit).

# Weighted GJ per service_request "unit", from each end-use's year-2000
# technology market_share_total x its own GJ/unit (Refrigeration: 100%
# Existing; Cooking: 76.6% Electric + 23.4% NG; Plug Load: 100% Std Eff).
AUX_TECH_GJ_PER_UNIT: dict[str, float] = {
    'refrigeration': 1.818181818,
    'cooking':       0.766 * 1.428571429 + 0.234 * 1.818181818,
    'plug_load':     0.014043,
}

# Cooking fuel mix, by region and year, from CEUD Table 28 (Auxiliary
# Equipment by energy source). Auxiliary Equipment's natural gas and "Other"
# (propane) are taken to be all Cooking -- Refrigeration and Plug Load are
# electric -- and the rest of Cooking's energy (its share of Auxiliary
# Equipment, _aux_energy_shares) is electric. Each fuel's energy is turned
# into service with its technology's GJ per unit, so the shares are service
# shares, as market_share_total is. COOKING_TECH_GJ_PER_UNIT is the fixed-data
# service_request of each Buildings.Cooking technology.
COOKING_TECH_GJ_PER_UNIT: dict[str, float] = {
    'Electric': 1.428571429,
    'NG':       1.818181818,
    'Propane':  1.818181818,
}


def cooking_fuel_service(cooking_gj: float, gas_gj: float, propane_gj: float) -> dict[str, float]:
    """Cooking service units by technology for one region-year.

    Electric is what is left of cooking_gj after gas and propane (0 if they
    use all of it).
    """
    gas_gj, propane_gj = max(gas_gj, 0.0), max(propane_gj, 0.0)
    energy = {'Electric': max(cooking_gj - gas_gj - propane_gj, 0.0),
              'NG': gas_gj, 'Propane': propane_gj}
    return {t: e / COOKING_TECH_GJ_PER_UNIT[t] for t, e in energy.items()}

# Lighting: estimated technology mix.
# CEUD doesn't survey commercial lighting by technology, so the Lighting
# node's Incandescent and CFL / Fluorescent / LED mix is an estimate (one
# national curve; every region has the same Lighting technologies and the same
# 2000 base mix). It is used twice, so the two always agree:
#   1. As the fit target: write_estimated_market_shares() writes it as
#      estimated_market_share_total to LIGHTING_ESTIMATED_DIR, which
#      src/CIMS/calibration/estimated_market_share_calibration.py fits FICs to.
#   2. To turn CEUD lighting energy into Buildings -> Lighting service:
#      GJ per unit = sum(share x technology GJ/unit) for that year
#      (_lighting_gj_per_unit). Once the FICs reproduce the mix, modelled
#      lighting energy equals CEUD's in every year.
# This replaces a hand-set LIGHTING_GJ_PER_M2 path (0.165 in 2000 to 0.120 from
# 2020), which wasn't consistent with the base mix (0.75 x 0.201 + 0.25 x 0.117
# = 0.180 GJ/unit), so the model started ~9% above CEUD.
#
# Shape (2000 = the fixed-data base mix, kept as is):
#   LED: zero until LED_START, then a logistic rising to LED_MAX, half-way at
#        LED_MID, rescaled so it starts from zero at LED_START.
#   Incandescent and CFL: declines LIGHTING_INC_DECLINE a year from 2000, plus
#        LIGHTING_INC_DECLINE_LED a year once LED is available.
#   Fluorescent: the rest, so it rises, peaks around 2015 and falls as LED takes
#        over.
# Evidence is thin: no Canadian lamp-type survey was found (CIBEUS 2000 reports
# only lighting conservation features); U.S. CBECS has standard fluorescent in
# over 70% of lit commercial floor space since 1995. The 75% Incandescent and
# CFL base mix is likely high but is kept to match the base-year inputs.
LIGHTING_ESTIMATED_DIR = paths.CALIBRATION_TARGETS / 'calibration-estimated/commercial'
LIGHTING_TECHS = ('Incandescent and CFL', 'Fluorescent', 'LED')
LIGHTING_BASE_MIX = {'Incandescent and CFL': 0.75, 'Fluorescent': 0.25, 'LED': 0.0}
LIGHTING_ESTIMATE_YEARS = (2000, 2024)   # years written as fit targets
LED_START, LED_MID, LED_WIDTH, LED_MAX = 2008, 2020.0, 2.6, 0.80
LIGHTING_INC_DECLINE, LIGHTING_INC_DECLINE_LED = 0.035, 0.09


def estimated_lighting_shares(year: int) -> dict[str, float]:
    """Estimated Lighting technology mix in `year` (held at the last estimate year after it)."""
    y = min(max(year, LIGHTING_ESTIMATE_YEARS[0]), LIGHTING_ESTIMATE_YEARS[1])
    t0 = LIGHTING_ESTIMATE_YEARS[0]
    g = lambda t: 1.0 / (1.0 + np.exp(-(t - LED_MID) / LED_WIDTH))
    led = 0.0 if y <= LED_START else LED_MAX * (g(y) - g(LED_START)) / (1.0 - g(LED_START))
    inc = (LIGHTING_BASE_MIX['Incandescent and CFL']
           * np.exp(-LIGHTING_INC_DECLINE * (y - t0))
           * np.exp(-LIGHTING_INC_DECLINE_LED * max(0, y - LED_START)))
    shares = {'Incandescent and CFL': float(inc), 'LED': float(led)}
    shares['Fluorescent'] = 1.0 - shares['Incandescent and CFL'] - shares['LED']
    return {t: shares[t] for t in LIGHTING_TECHS}


def _lighting_tech_gj(region: str) -> dict[str, float]:
    """Each Lighting technology's fixed-data service_request (GJ per unit of service)."""
    rows = read_dict_rows(FIXED_DATA_DIR / f'commercial_{region.lower()}.csv')
    gj: dict[str, float] = {}
    for r in rows:
        if (r['Branch'].endswith('.Commercial.Buildings.Lighting') and r['Technology']
                and r['Parameter'] == 'service_request'):
            try:
                gj[r['Technology']] = gj.get(r['Technology'], 0.0) + float(r['2000'])
            except (TypeError, ValueError):
                continue
    return gj


def _lighting_gj_per_unit(region: str, year: int) -> float:
    """GJ per unit of Lighting service in `year` for the estimated technology mix."""
    gj = _lighting_tech_gj(region)
    missing = [t for t in LIGHTING_TECHS if t not in gj]
    if missing:
        raise KeyError(f"{region}: no fixed-data Lighting service_request for {missing}")
    return sum(s * gj[t] for t, s in estimated_lighting_shares(year).items())


# Motive Power (CEUD Auxiliary Motors: fans and pumps).
# Buildings -> Motive Power is derived from CEUD Auxiliary Motors energy, in
# place of the fixed-data HVAC technology -> Motive Power requests (1 unit per
# GJ of heat, which tied motors to heating). Hot Water technologies keep their
# small fixed-data request (HOT_WATER_MOTIVE_PER_UNIT); it is subtracted so the
# total still matches CEUD.
# Motive Power's technologies (fixed data): a base mix in 2000 of a technology
# that can no longer be bought (Low Eff, unavailable 2001) and one that can
# (High Eff). The retiring technology's base stock is assumed to retire
# linearly over its lifetime and all new stock is the other technology, so
# electricity = GJ_new x service + (GJ_old - GJ_new) x old units remaining,
# which gives the service each year in closed form (_motive_power_service).
# The model retires surplus stock early when demand dips, so its Low Eff runs
# out a little sooner than this and its electricity runs slightly lower.
HOT_WATER_MOTIVE_PER_UNIT = 0.003435932


def _motive_power_techs(region: str) -> dict[str, dict[str, float]]:
    """{tech: {gj, share, lifetime, unavailable}} for the Motive Power node, from fixed data."""
    rows = read_dict_rows(FIXED_DATA_DIR / f'commercial_{region.lower()}.csv')
    params = {'service_request': 'gj', 'market_share_total': 'share',
              'lifetime': 'lifetime', 'unavailable': 'unavailable'}
    techs: dict[str, dict[str, float]] = {}
    for r in rows:
        if (r['Branch'].endswith('.Commercial.Motive Power') and r['Technology']
                and r['Parameter'] in params):
            try:
                v = float(r['2000'])
            except (TypeError, ValueError):
                continue
            techs.setdefault(r['Technology'], {})[params[r['Parameter']]] = v
    return techs


def _motive_power_service(energy: pd.Series, region: str) -> dict[int, float]:
    """
    {year: total Motive Power service} whose electricity matches `energy`
    (CEUD Auxiliary Motors, GJ), given the base mix retiring as described above.
    """
    techs = _motive_power_techs(region)
    retiring = {t: p for t, p in techs.items() if p.get('unavailable', 9999) <= DATA_START + 1}
    new = [t for t in techs if t not in retiring]
    if len(new) != 1 or not retiring or any(k not in p for p in techs.values()
                                            for k in ('gj', 'lifetime')):
        raise ValueError(f"{region}: unexpected Motive Power technologies {techs}")
    gj_new = techs[new[0]]['gj']
    e0 = float(energy[DATA_START])
    s0 = e0 / sum(p.get('share', 0.0) * p['gj'] for p in techs.values())
    out = {}
    for y, e in energy.dropna().items():
        old = {t: p.get('share', 0.0) * s0 * max(0.0, 1.0 - (y - DATA_START) / p['lifetime'])
               for t, p in retiring.items()}
        new_units = (float(e) - sum(u * retiring[t]['gj'] for t, u in old.items())) / gj_new
        out[int(y)] = new_units + sum(old.values())
    return out


# --- Estimated LEED shell shares (FIC fit target) ----------------------------
# Buildings -> Shell -> <activity> competes Std, LEED Silver (available 2010)
# and LEED Platinum (2015). Left to cost competition, LEED takes ~50% of new
# floor space from 2010 (~20% of all floor space by 2022), several times all
# the floor area ever LEED-certified in Canada. Targets come from certified
# gross floor area (CaGBC / USGBC, all LEED types, Canada):
#   cumulative ~13 M m2 at the 1,000th project (May 2013), 34.4 M m2 at
#   2,586 projects (end 2015), 46.8 M m2 at 3,254 projects (end 2018);
#   certified in the year: 5.4 M m2 in 2016 (406 projects at the 2015 average
#   size), 3.2 M m2 in 2021, 5.3 M m2 in 2022, 7.9 M m2 in 2023.
# The area certified each year is a smoothed fit to these anchors
# (leed_certified_area: least squares with a penalty on the second difference
# of the annual area, LEED_SMOOTHING), so the implied LEED share of new
# construction changes gradually instead of jumping with year-to-year
# certification counts, which lag construction by 1-2 years. Only
# LEED_NEW_COMMERCIAL_FRACTION of that area is counted as new commercial
# shells (the rest is existing-building, interiors and residential
# certification). Platinum is ~7-9% of certified projects (30 of 406 in
# 2016; 92 of 1,000 by 2013): LEED_PLATINUM_FRACTION of area certified from
# Platinum's availability year goes to LEED Platinum; Certified, Silver and
# Gold go to LEED Silver. Area certified before LEED Silver is available
# (2005-09, ~0.2% of 2010 floor space) stays Std. The share of all floor
# space is the cumulative LEED area over national CEUD floor space, applied
# alike to every region and activity (no regional or by-activity data).
LEED_CERTIFIED_YEARS = (2005, 2023)   # first certifications (LEED Canada 2004) to last data
# Cumulative certified area (M m2) before time t (2016.0 = end of 2015), and weight.
LEED_CUMULATIVE_ANCHORS = [(2013.4, 13.3, 1.0), (2016.0, 34.4, 3.0), (2019.0, 46.8, 3.0)]
# Area certified in the year (M m2), and weight.
LEED_ANNUAL_ANCHORS = {2016: (5.4, 1.0), 2021: (3.2, 1.0), 2022: (5.3, 1.0), 2023: (7.9, 1.0)}
LEED_SMOOTHING = 1.0
LEED_NEW_COMMERCIAL_FRACTION = 0.75
LEED_PLATINUM_FRACTION = 0.08
LEED_AVAILABLE = {'LEED Silver': 2010, 'LEED Platinum': 2015}
SHELL_TECHS = ('Std', 'LEED Silver', 'LEED Platinum')
SHELL_ESTIMATE_YEARS = (2000, LEED_CERTIFIED_YEARS[1])


def leed_certified_area() -> dict[int, float]:
    """LEED-certified floor area (M m2) in each year, smoothed through the anchors.

    Minimizes the relative misfit to LEED_CUMULATIVE_ANCHORS and
    LEED_ANNUAL_ANCHORS plus LEED_SMOOTHING x the second difference of the
    annual area, with the area kept non-negative.
    """
    from scipy.optimize import lsq_linear
    years = list(range(LEED_CERTIFIED_YEARS[0], LEED_CERTIFIED_YEARS[1] + 1))
    rows, targets = [], []
    for t, cum, w in LEED_CUMULATIVE_ANCHORS:
        rows.append([w * min(1.0, max(0.0, t - y)) / cum for y in years]); targets.append(w)
    for year, (area, w) in LEED_ANNUAL_ANCHORS.items():
        rows.append([w * (y == year) / area for y in years]); targets.append(w)
    # Anchors are scaled to 1, the smoothing rows to a typical annual area (~5 M m2).
    smooth = LEED_SMOOTHING * np.diff(np.eye(len(years)), 2, axis=0) / 5.0
    a = np.vstack([np.array(rows), smooth])
    b = np.concatenate([targets, np.zeros(smooth.shape[0])])
    fit = lsq_linear(a, b, bounds=(0.0, np.inf)).x
    return dict(zip(years, fit.tolist()))


def estimated_shell_shares(national_floorspace: dict[int, float]) -> dict[int, dict[str, float]]:
    """Estimated Std / LEED Silver / LEED Platinum share of all floor space, by year.

    national_floorspace: total CEUD commercial floor space (m2) by year.
    """
    certified = leed_certified_area()
    silver = platinum = 0.0
    out = {}
    for y in range(SHELL_ESTIMATE_YEARS[0], SHELL_ESTIMATE_YEARS[1] + 1):
        area = certified.get(y, 0.0) * 1e6 * LEED_NEW_COMMERCIAL_FRACTION
        if y >= LEED_AVAILABLE['LEED Platinum']:
            platinum += area * LEED_PLATINUM_FRACTION
            silver += area * (1 - LEED_PLATINUM_FRACTION)
        elif y >= LEED_AVAILABLE['LEED Silver']:
            silver += area
        fs = national_floorspace[y]
        out[y] = {'Std': 1 - (silver + platinum) / fs, 'LEED Silver': silver / fs,
                  'LEED Platinum': platinum / fs}
    return out


# --- Estimated refrigeration mix (FIC fit target) ----------------------------
# Buildings -> Refrigeration competes Existing (1.818 GJ/unit), New (1.538),
# Super Eff (1.176) and Retrofit existing to Super Eff. Left alone, the model
# retires Existing by ~2015 (it used to be unavailable after 2001), a one-time
# ~15% efficiency step. No Canadian survey of commercial refrigeration
# efficiency by vintage was found, so the mix is an assumption: Existing stays
# in stock much longer (exponential decline, REFRIG_EXISTING_TAU years), Super
# Eff rises to about what the model chooses on cost (~7-8%), and New is the
# rest, so it ramps up later than before.
REFRIG_TECHS = ('Existing', 'New', 'Super Eff', 'Retrofit existing to Super Eff')
REFRIG_ESTIMATE_YEARS = (2000, 2024)
REFRIG_EXISTING_TAU = 12.0
REFRIG_SUPER_MAX, REFRIG_SUPER_TAU = 0.075, 7.0


def estimated_refrigeration_shares(year: int) -> dict[str, float]:
    """Estimated Refrigeration technology mix in `year` (held at the last estimate year after it)."""
    t = min(max(year, REFRIG_ESTIMATE_YEARS[0]), REFRIG_ESTIMATE_YEARS[1]) - REFRIG_ESTIMATE_YEARS[0]
    existing = float(np.exp(-t / REFRIG_EXISTING_TAU))
    super_eff = float(REFRIG_SUPER_MAX * (1.0 - np.exp(-t / REFRIG_SUPER_TAU)))
    return {'Existing': existing, 'New': 1.0 - existing - super_eff, 'Super Eff': super_eff,
            'Retrofit existing to Super Eff': 0.0}


def _refrigeration_gj_per_unit(region: str, year: int) -> float:
    """GJ per unit of Refrigeration service at the estimated mix in `year`."""
    rate = _tech_fuel_per_unit(region, '.Buildings.Refrigeration')
    return sum(share * rate[tech] for tech, share in estimated_refrigeration_shares(year).items())


def _shell_activity_nodes(region: str) -> list[str]:
    """The region's Shell -> <activity> nodes (those competing LEED shells)."""
    rows = read_dict_rows(FIXED_DATA_DIR / f'commercial_{region.lower()}.csv')
    return sorted({r['Branch'] for r in rows
                   if '.Commercial.Buildings.Shell.' in r['Branch']
                   and r['Technology'] == 'LEED Silver'})


def _national_floorspace(results) -> dict[int, float]:
    total: dict[int, float] = {}
    for df in results.values():
        fs = df.filter(pl.col('variable') == 'total_floorspace')
        for y, v in zip(fs['year'].to_list(), fs['value'].to_list()):
            total[int(y)] = total.get(int(y), 0.0) + float(v)
    return total


def _estimate_row(branch, region, service, tech, source, year, share):
    return {'Branch': branch, 'Type': 'Service', 'Region': region, 'Sector': 'Commercial',
            'Service': service, 'Technology': tech,
            'Parameter': 'estimated_market_share_total', 'Context': '', 'Sub_Context': '',
            'Target': '', 'Source': source, 'Unit': '%', 'Year': year, 'Value': share}


def write_estimated_market_shares(results) -> Path:
    """Write the estimated Lighting, Refrigeration and Shell mixes as
    estimated_market_share_total, one file per region."""
    LIGHTING_ESTIMATED_DIR.mkdir(parents=True, exist_ok=True)
    first, last = LIGHTING_ESTIMATE_YEARS
    shell = estimated_shell_shares(_national_floorspace(results))
    shell_source = 'Estimate: LEED-certified floor area, CaGBC/USGBC (commercial.py)'
    for region in results:
        rows = [
            _estimate_row(f'CIMS.CAN.{region}.Commercial.Buildings.Lighting', region, 'Lighting',
                          tech, 'Estimate: commercial lighting mix (commercial.py)', year, share)
            for year in range(first, last + 1)
            for tech, share in estimated_lighting_shares(year).items()
        ]
        rows += [
            _estimate_row(f'CIMS.CAN.{region}.Commercial.Buildings.Refrigeration', region,
                          'Refrigeration', tech,
                          'Estimate: commercial refrigeration mix (commercial.py)', year, share)
            for year in range(REFRIG_ESTIMATE_YEARS[0], REFRIG_ESTIMATE_YEARS[1] + 1)
            for tech, share in estimated_refrigeration_shares(year).items()
        ]
        for node in _shell_activity_nodes(region):
            rows += [_estimate_row(node, region, node.rsplit('.', 1)[-1], tech, shell_source,
                                   year, shares[tech])
                     for year, shares in shell.items() for tech in SHELL_TECHS]
        pd.DataFrame(rows).to_csv(
            LIGHTING_ESTIMATED_DIR / f'estimated_market_share_total_{region.lower()}.csv', index=False)
    return LIGHTING_ESTIMATED_DIR

# National split of "Auxiliary Equipment" energy across Refrigeration /
# Cooking / Plug Load. Backed out from the ratios previously applied
# identically (as a fixed, unit-level split) across 12 of the 13 regions in
# extracted/legacy/fixed-data/commercial -- BC's fixed file diverged from this shared
# pattern. Cooking:Refrigeration is constant; Plug Load:Refrigeration grows
# over time (plug load intensity was assumed to triple from 2000-2040, flat
# after) and is interpolated between these checkpoint years.
AUX_SPLIT_YEARS: list[int] = [2000, 2005, 2010, 2015, 2020, 2025, 2030, 2035, 2040, 2045, 2050]
COOK_TO_REFRIG_UNIT_RATIO: float = 0.033538333 / 0.034414309
PLUG_TO_REFRIG_UNIT_RATIO: list[float] = [
    v / 0.034414309 for v in
    (4.301788657, 6.063233959, 7.417562032, 8.560236378, 9.567396056,
     10.47819105, 11.31591393, 12.09575663, 12.82827926, 12.82827926, 12.82827926)
]


SPACE_HEATING_TABLE = 25

# Table 1's provincial Heating Degree-Day Index (1.0 = climate normal). Emitted
# as its own variable so commercial_model_inputs.py can both weather-normalise
# the HVAC intensity below and drive the Weather (<climate>) nodes that carry
# year-to-year weather variation past CIMS's vintage weighting -- the same
# arrangement residential_heating_intensity.py uses.
HDD_LABEL = 'Heating Degree-Day Index'


def _aux_energy_shares(year: int) -> dict[str, float]:
    """
    Fraction of Auxiliary Equipment energy attributed to each of
    Refrigeration / Cooking / Plug Load for a given year, per the national
    split above. Interpolates PLUG_TO_REFRIG_UNIT_RATIO between its
    checkpoint years (flat outside [2000, 2050]) and converts the resulting
    unit-level split into an energy-level split via AUX_TECH_GJ_PER_UNIT.
    """
    plug_ratio = float(np.interp(year, AUX_SPLIT_YEARS, PLUG_TO_REFRIG_UNIT_RATIO))

    e_refrig = 1.0 * AUX_TECH_GJ_PER_UNIT['refrigeration']
    e_cook   = COOK_TO_REFRIG_UNIT_RATIO * AUX_TECH_GJ_PER_UNIT['cooking']
    e_plug   = plug_ratio * AUX_TECH_GJ_PER_UNIT['plug_load']
    total = e_refrig + e_cook + e_plug

    return {
        'refrigeration': e_refrig / total,
        'cooking':       e_cook / total,
        'plug_load':     e_plug / total,
    }


# ==============================================================================
# HELPERS
# ==============================================================================


def _long(region: str, variable: str, category: str, parameter: str,
          unit: str, series: pd.Series, source: str = 'CEUD') -> pl.DataFrame:
    """
    Convert a year-indexed pd.Series to a Polars long-format DataFrame.

    Builds directly from Python lists to avoid the pyarrow dependency that
    pl.from_pandas() requires for object-dtype string columns.
    """
    years  = [int(y)   for y, v in series.items() if pd.notna(v)]
    values = [float(v) for y, v in series.items() if pd.notna(v)]
    n = len(years)
    return pl.DataFrame({
        'region':    [region]    * n,
        'variable':  [variable]  * n,
        'category':  [category]  * n,
        'parameter': [parameter] * n,
        'unit':      [unit]      * n,
        'source':    [source]    * n,
        'year':      years,
        'value':     values,
    }).with_columns(pl.col('year').cast(pl.Int32))


# ==============================================================================
# PARAMETER LOADING
# ==============================================================================

def load_projection_params(assumptions_csv: Path = ASSUMPTIONS_CSV,
                           activity_cagr_csv: Path = ACTIVITY_CAGR_CSV) -> dict:
    """
    Load commercial projection parameters.

    Floorspace uses the shared activity CAGR file (config/assumption/activity-cagr-projections.csv),
    sector 'Commercial': CAGR Period, dampener periods — same pattern as activity scripts.

    Building shell uses config/assumption/commercial-assumptions.csv.

    Returns
    -------
    dict with keys 'floorspace' and 'building_shell_shares'.
    Empty dict if files not found.
    """
    def parse_pct(val) -> float | None:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return None
        s = str(val).strip()
        if s.lower() in ('trend', 'remainder', ''):
            return None
        try:
            return float(s.replace('%', '').strip()) / 100.0
        except ValueError:
            return None

    def parse_year(val) -> int | None:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return None
        s = str(val).strip().lower()
        if s == 'first':
            return LAST_HIST_YEAR + 1
        try:
            return int(float(s))
        except ValueError:
            return None

    def parse_period(row, prefix) -> tuple[int, int] | None:
        start = parse_year(row.get(f'{prefix} start'))
        end   = parse_year(row.get(f'{prefix} end'))
        if start is None or end is None:
            return None
        return start, end + 1

    try:
        raw = pd.read_csv(assumptions_csv)
    except FileNotFoundError:
        return {}

    params = {}

    # -- 1. Floorspace — activity-style CAGR (config/assumption/activity-cagr-projections.csv)
    cagr_start, cagr_end, periods = load_cagr_assumptions('Commercial', activity_cagr_csv)
    params['floorspace'] = {
        'cagr_start': cagr_start,
        'cagr_end':   cagr_end,
        'periods':    periods,
    }

    # -- 2. Building shell shares — trend then dampener, per activity ----------
    bs_rows = raw[raw['Variable'] == 'Building Shell']
    first_bs     = bs_rows.iloc[0]
    trend_yrs    = parse_period(first_bs, '1st period') or (LAST_HIST_YEAR + 1, 2031)
    decline1_yrs = parse_period(first_bs, '2nd period') or (2031, 2051)
    decline2_yrs = parse_period(first_bs, '3rd period') or (2051, 2101)

    activity_rates = {}
    for _, row in bs_rows.iterrows():
        activity = str(row['Variable.1']).strip()
        r1 = parse_pct(row['2nd period rate'])
        r2 = parse_pct(row['3rd period rate'])
        activity_rates[activity] = (
            r1 if r1 is not None else -0.10,
            r2 if r2 is not None else -0.10,
        )

    params['building_shell_shares'] = {
        'method': 'trend_dampener',
        'trend_start': 2000,
        'trend_end': LAST_HIST_YEAR,
        'trend_period': trend_yrs,
        'activity_rates': activity_rates,
        'decline1_years': decline1_yrs,
        'decline2_years': decline2_yrs,
    }

    return params
def load_ng_efficiency_splits(ng_efficiency_csv: Path = NG_EFFICIENCY_CSV) -> dict:
    """
    Load NG efficiency tier splits from the assumptions CSV.

    Returns
    -------
    dict  { year: {'low': float, 'medium': float, 'high': float} }
    Falls back to equal thirds if the file cannot be read.
    """
    TECH_KEY_MAP = {
        'Natural Gas_Furnace_Low Efficiency':    'low',
        'Natural Gas_Furnace_Medium Efficiency': 'medium',
        'Natural Gas_Furnace_High Efficiency':   'high',
    }
    default = {year: {'low': 1/3, 'medium': 1/3, 'high': 1/3} for year in YEARS}

    try:
        df = pl.read_csv(str(ng_efficiency_csv), has_header=True)
    except Exception:
        return default

    tech_col = df.columns[0]
    year_cols = df.columns[1:]
    splits: dict[int, dict[str, float]] = {}

    for row in df.iter_rows(named=True):
        tech_name = str(row[tech_col]).strip().lstrip('\ufeff')
        tier = TECH_KEY_MAP.get(tech_name)
        if tier is None:
            continue
        for yr_str in year_cols:
            try:
                yr = int(yr_str)
                val = row[yr_str]
                if val is not None:
                    splits.setdefault(yr, {})[tier] = float(val)
            except (ValueError, TypeError):
                continue

    if not splits:
        return default

    last_year = max(splits.keys())
    last_vals  = splits[last_year]
    for year in YEARS:
        if year not in splits:
            splits[year] = last_vals.copy()

    return splits


# ==============================================================================
# TABLE LOADING
# ==============================================================================

def load_tables(region_code: str) -> dict:
    """Load and clean CEUD Excel sheets for a commercial region."""
    region_lower = FILE_NAME_MAP.get(region_code.upper(), region_code.lower())
    file_path = SOURCE_DIR / f"com_{region_lower}_e.xls"

    if not file_path.exists():
        raise FileNotFoundError(f"Data file not found: {file_path}")

    table_numbers = ([TOTAL_FLOORSPACE_TABLE] + [END_USE_TABLE] + FLOORSPACE_TABLES +
                      [HVAC_TABLE] + [HOT_WATER_TABLE] + [AUX_EQUIPMENT_TABLE] + [LIGHTING_TABLE] + [SPACE_HEATING_TABLE])
    table_names = [f"Table {n}" for n in sorted(set(table_numbers))]

    def load_and_clean(sheet_name: str) -> pl.DataFrame:
        df = pl.read_excel(str(file_path), sheet_name=sheet_name, has_header=False)
        data_cols = df.columns[2:]
        cast_exprs = []
        for c in data_cols:
            if df[c].dtype in (pl.String, pl.Utf8):
                cast_exprs.append(
                    pl.col(c)
                    .str.strip_chars()
                    .cast(pl.Float64, strict=False)
                )
        if cast_exprs:
            df = df.with_columns(cast_exprs)
        return df

    return {name: load_and_clean(name) for name in table_names}


# ==============================================================================
# EXTRACTION — FLOORSPACE
# ==============================================================================

def extract_floorspace(region: str, tables: dict) -> list[pl.DataFrame]:
    """
    Extract total commercial floorspace and per-activity floorspace shares.

    Returns
    -------
    list of pl.DataFrame in long format.
    """
    t1 = tables[f"Table {TOTAL_FLOORSPACE_TABLE}"]
    total_raw = row_to_series(t1, "Total Floor Space (million m2)") * 1e6
    frames = [_long(region, 'total_floorspace', '', 'service_request', 'm2', total_raw)]

    cims_activities = list(ACTIVITY_MAPPING.values())
    for tbl_num, cims_name in zip(FLOORSPACE_TABLES, cims_activities):
        tbl = tables[f"Table {tbl_num}"]
        raw = row_to_series(tbl, "Floor Space (million m2)") * 1e6
        frames.append(_long(region, 'floorspace_by_activity', cims_name,
                            'service_request', 'm2', raw))

    return frames


# ==============================================================================
# EXTRACTION — HEATING DEGREE-DAY INDEX
# ==============================================================================

def extract_hdd_index(region: str, tables: dict) -> list[pl.DataFrame]:
    """
    Extract Table 1's Heating Degree-Day Index (1.0 = climate normal).

    Historical years only -- no projection is applied (future weather is
    unknown), so commercial_model_inputs.py holds the mean of the last
    HDD_PROJECTION_YEARS constant beyond CEUD's cutoff.
    """
    t1 = tables[f"Table {TOTAL_FLOORSPACE_TABLE}"]
    hdd = row_to_series(t1, HDD_LABEL).dropna()
    return [_long(region, 'hdd_index', '', 'weather_factor', 'index', hdd)]


# ==============================================================================
# EXTRACTION — LIGHTING ENERGY INTENSITY
# ==============================================================================
def extract_lighting_intensity(region: str, tables: dict) -> list[pl.DataFrame]:
    """Extract annual Buildings -> Lighting service_request from CEUD Table 31.

    CEUD reports this series directly as Energy Intensity (GJ/m2), so no
    General Area / Service Lighting / High Bay weighting is applied.
    """
    t31 = tables[f"Table {LIGHTING_TABLE}"]
    intensity = row_to_series(t31, "Energy Intensity (GJ/m2)")
    return [_long(region, 'lighting_intensity', '',
                  'service_request', 'GJ/m2', intensity)]


# ==============================================================================
# EXTRACTION — END-USE ENERGY (LIGHTING / WATER HEATING / AUXILIARY EQUIPMENT)
# ==============================================================================

def extract_end_use_energy(region: str, tables: dict) -> list[pl.DataFrame]:
    """
    Extract region-wide Lighting, Water Heating, Auxiliary Equipment and
    Space Cooling secondary energy use (all activity types combined) from
    Table 2.

    Lighting / Water Heating / Auxiliary Equipment / Auxiliary Motors feed
    compute_enduse_service_requests(), which converts them into the
    Buildings -> {Lighting, Hot Water, Refrigeration, Cooking, Plug Load,
    Motive Power} service_request intensities. Space Cooling feeds the
    Weather -> Cooling service_request in commercial_model_inputs.py.

    Returns
    -------
    list of pl.DataFrame in long format, values in GJ.
    """
    t2 = tables[f"Table {END_USE_TABLE}"]
    lighting = row_to_series(t2, "Lighting", match_n=0) * 1e6
    water    = row_to_series(t2, "Water Heating", match_n=0) * 1e6
    aux      = row_to_series(t2, "Auxiliary Equipment", match_n=0) * 1e6
    motors   = row_to_series(t2, "Auxiliary Motors", match_n=0) * 1e6
    cooling  = row_to_series(t2, "Space Cooling", match_n=0) * 1e6
    street   = row_to_series(t2, "Street Lighting", match_n=0) * 1e6

    # Auxiliary Equipment by energy source (energy rows, not the shares below
    # them): natural gas and Other (propane), for the Cooking fuel mix.
    t28 = tables[f"Table {AUX_EQUIPMENT_TABLE}"]

    def _aux_fuel(label):
        try:
            v = row_to_series(t28, label, match_n=0) * 1e6
        except KeyError:
            return aux * 0.0
        return v.where(v >= 0).fillna(0.0)   # suppressed (X) -> 0

    aux_gas = _aux_fuel("Natural Gas")
    aux_propane = _aux_fuel("Other2")

    return [
        _long(region, 'lighting_energy', '', 'service_request', 'GJ', lighting),
        _long(region, 'water_heating_energy', '', 'service_request', 'GJ', water),
        _long(region, 'aux_equipment_energy', '', 'service_request', 'GJ', aux),
        _long(region, 'aux_motors_energy', '', 'service_request', 'GJ', motors),
        _long(region, 'space_cooling_energy', '', 'service_request', 'GJ', cooling),
        _long(region, 'street_lighting_energy', '', 'service_request', 'GJ', street),
        _long(region, 'aux_gas_energy', '', 'service_request', 'GJ', aux_gas),
        _long(region, 'aux_propane_energy', '', 'service_request', 'GJ', aux_propane),
    ]


def _row_to_series_by_prefix(table: pl.DataFrame, label: str, match_n: int = 0) -> pd.Series:
    """
    Like row_to_series(), but falls back to a prefix match when no row label
    equals `label` exactly. CEUD activity-type row labels occasionally carry
    a trailing footnote digit that varies by table (e.g. "Offices2" in one
    table, "Offices3" in another), so an exact match is tried first and a
    startswith() match is used only if that fails.
    """
    idxs = find_row_indices(table, label)
    if len(idxs) <= match_n:
        label_col = table.columns[1]
        idxs = (
            table.select(pl.col(label_col).cast(pl.Utf8).str.strip_chars().alias('lab'))
                 .with_row_index('row')
                 .filter(pl.col('lab').str.starts_with(label))
                 .select('row')['row'].to_list()
        )
    if len(idxs) <= match_n:
        raise KeyError(f"Label '{label}' not found (need #{match_n + 1}, got {len(idxs)})")

    arr = table.to_numpy()
    years = extract_year_cols(table)
    return pd.Series({y: _to_float(arr[idxs[match_n], c]) for y, c in years})


def extract_space_heating_by_activity(region: str, tables: dict) -> list[pl.DataFrame]:
    """
    Extract Space Heating secondary energy use by activity type (Table 25) --
    the CEUD source compute_hvac_intensity() uses to calibrate
    Buildings.Shell.<Activity> -> HVAC service_request rates.
    """
    tbl = tables[f"Table {SPACE_HEATING_TABLE}"]
    frames = []
    for ceud_label, cims_name in ACTIVITY_MAPPING.items():
        try:
            series = _row_to_series_by_prefix(tbl, ceud_label) * 1e6
        except KeyError:
            continue
        frames.append(_long(region, 'space_heating_by_activity', cims_name,
                            'service_request', 'GJ', series))
    return frames


# ==============================================================================
# EXTRACTION — BUILDING SHELL SHARES
# ==============================================================================

def extract_building_shell_shares(region: str,
                                   floorspace_df: pl.DataFrame) -> list[pl.DataFrame]:
    """
    Compute each activity's fraction of total floorspace.

    Parameters
    ----------
    floorspace_df : pl.DataFrame
        Output of extract_floorspace — must contain both 'total_floorspace'
        and 'floorspace_by_activity' rows.

    Returns
    -------
    list of pl.DataFrame
    """
    total_s = pl_to_series(
        floorspace_df.filter(pl.col('variable') == 'total_floorspace')
    )

    frames = []
    for cims_name in ACTIVITY_MAPPING.values():
        act_s = pl_to_series(
            floorspace_df.filter(
                (pl.col('variable') == 'floorspace_by_activity') &
                (pl.col('category') == cims_name)
            )
        )
        share = act_s / total_s.replace(0, np.nan)
        frames.append(_long(region, 'building_shell_shares', cims_name,
                            'market_share_total', '%', share))

    return frames


# ==============================================================================
# EXTRACTION — HVAC TECHNOLOGIES
# ==============================================================================

def extract_hvac_technologies(region: str, tables: dict,
                               ng_splits: dict) -> list[pl.DataFrame]:
    """
    Extract HVAC technology shares from Table 24, which provides the
    region-level weighted average shares directly.

    NG total share is split into Low / Medium / High efficiency tiers
    using ng_splits. Steam is treated as NG Cogeneration.
    BC gets both Cold (Table 24) and Marine (also Table 24) climate frames.

    Parameters
    ----------
    ng_splits : dict
        Output of load_ng_efficiency_splits().

    Returns
    -------
    list of pl.DataFrame
    """
    is_bc = region.upper() == 'BC'
    tbl = tables[f"Table {HVAC_TABLE}"]

    def _safe_pct(label, n=0):
        try:
            return pct_series(tbl, label, match_n=n)
        except KeyError:
            return pd.Series(dtype=float)

    def _split_ng(ng_total: pd.Series):
        ng_low, ng_med, ng_high = {}, {}, {}
        for year, val in ng_total.items():
            if pd.isna(val):
                ng_low[year] = ng_med[year] = ng_high[year] = np.nan
            else:
                sp = ng_splits.get(int(year), {'low': 1/3, 'medium': 1/3, 'high': 1/3})
                ng_low[year]  = val * sp['low']
                ng_med[year]  = val * sp['medium']
                ng_high[year] = val * sp['high']
        return pd.Series(ng_low), pd.Series(ng_med), pd.Series(ng_high)

    # Table 24 Shares (%) section — match_n=1 selects the Shares rows
    elec  = _safe_pct("Electricity",                n=1)
    ng_t  = _safe_pct("Natural Gas",                n=1)
    lfo   = _safe_pct("Light Fuel Oil and Kerosene", n=1)
    hfo   = _safe_pct("Heavy Fuel Oil",              n=1)
    steam = _safe_pct("Steam",                       n=1)
    other = _safe_pct("Other2",                      n=1)

    # If steam exists but has suppressed (NaN) years, recover those years as
    # the remainder so shares sum to 1.
    if not steam.dropna().empty:
        known = elec.add(ng_t, fill_value=0).add(lfo, fill_value=0) \
                    .add(hfo, fill_value=0).add(other, fill_value=0)
        steam = steam.fillna((1.0 - known).clip(lower=0))

    # Steam → NG Cogeneration; Other → Propane
    ng_lo, ng_md, ng_hi = _split_ng(ng_t)

    tech_shares = {
        'Natural Gas_Furnace_Low Efficiency':       ng_lo,
        'Natural Gas_Furnace_Medium Efficiency':    ng_md,
        'Natural Gas_Furnace_High Efficiency':      ng_hi,
        'Natural Gas_Cogeneration':                 steam,
        'Light Fuel Oil_Furnace_Low Efficiency':    lfo,
        'Light Fuel Oil_Furnace_Medium Efficiency': pd.Series(dtype=float),
        'Heavy Fuel Oil_Furnace_Low Efficiency':    hfo,
        'Heavy Fuel Oil_Furnace_Medium Efficiency': pd.Series(dtype=float),
        'Propane_Furnace_Medium Efficiency':        other,
        'Propane_Furnace_High Efficiency':          pd.Series(dtype=float),
        'Electricity_Furnace_High Efficiency':      elec,
        'Electricity_GSHP':                         pd.Series(dtype=float),
        'Electricity_ASHP_Natural Gas_Backup':      pd.Series(dtype=float),
        'Electricity_ASHP_Electricity_Backup':      pd.Series(dtype=float),
        'Natural Gas_ASHP_Natural Gas_Backup':      pd.Series(dtype=float),
    }

    frames = []
    for tech, s in tech_shares.items():
        if s.dropna().empty:
            continue
        frames.append(_long(region, 'hvac_cold', tech,
                            'market_share_total', '%', s))

    if is_bc:
        marine_shares = {
            'Natural Gas_Furnace_Low Efficiency':       ng_lo,
            'Natural Gas_Furnace_Medium Efficiency':    ng_md,
            'Natural Gas_Furnace_High Efficiency':      ng_hi,
            'Natural Gas_Cogeneration':                 steam,
            'Light Fuel Oil_Furnace_Low Efficiency':    lfo,
            'Light Fuel Oil_Furnace_Medium Efficiency': pd.Series(dtype=float),
            'Heavy Fuel Oil_Furnace_Low Efficiency':    hfo,
            'Heavy Fuel Oil_Furnace_Medium Efficiency': pd.Series(dtype=float),
            'Propane_Furnace_Medium Efficiency':        other,
            'Propane_Furnace_High Efficiency':          pd.Series(dtype=float),
            'Electricity_Furnace_High Efficiency':      elec,
            'Electricity_GSHP':                         pd.Series(dtype=float),
            'Electricity_ASHP':                         pd.Series(dtype=float),
            'Natural Gas_ASHP':                         pd.Series(dtype=float),
        }
        for tech, s in marine_shares.items():
            if s.dropna().empty:
                continue
            frames.append(_long(region, 'hvac_marine', tech,
                                'market_share_total', '%', s))

    return frames


# ==============================================================================
# EXTRACTION — HOT WATER
# ==============================================================================

def extract_hot_water(region: str, tables: dict) -> list[pl.DataFrame]:
    """
    Extract commercial hot water technology shares from Table 26.

    Steam is treated as a proxy for NG medium-efficiency boilers.

    Returns
    -------
    list of pl.DataFrame
    """
    tbl = tables[f"Table {HOT_WATER_TABLE}"]

    def _hw(label, n=1):
        try:
            return pct_series(tbl, label, match_n=n)
        except KeyError:
            return pd.Series(dtype=float)

    elec  = _hw("Electricity")
    ng    = _hw("Natural Gas")
    lfo   = _hw("Light Fuel Oil and Kerosene")
    hfo   = _hw("Heavy Fuel Oil")
    steam = _hw("Steam")
    other = _hw("Other2")

    if not steam.dropna().empty:
        known = elec.add(ng, fill_value=0).add(lfo, fill_value=0) \
                    .add(hfo, fill_value=0).add(other, fill_value=0)
        steam = steam.fillna((1.0 - known).clip(lower=0))

    # Steam → NG medium efficiency proxy
    ng_med = ng.add(steam, fill_value=0)

    hot_water_tech = {
        'Electricity_Boiler_High Efficiency':       elec,
        'Natural Gas_Boiler_Medium Efficiency':     ng_med,
        'Light Fuel Oil_Boiler_Medium Efficiency':  lfo,
        'Heavy Fuel Oil_Boiler_Medium Efficiency':  hfo,
        'Propane_Boiler_Medium Efficiency':         other,
        'Electricity_ASHP':                         pd.Series(dtype=float),
    }

    frames = []
    for tech, s in hot_water_tech.items():
        if not s.dropna().empty:
            frames.append(_long(region, 'hot_water_tech', tech,
                                'market_share_total', '%', s))

    return frames


# ==============================================================================
# PROJECTION EXTENSIONS
# ==============================================================================

def apply_extensions(df: pl.DataFrame, region: str, params: dict) -> pl.DataFrame:
    """
    Apply projection extensions to a region's long-format DataFrame.

    Parameters
    ----------
    df : pl.DataFrame
        Region data in long format (historical only).
    region : str
        Upper-case region code.
    params : dict
        Output of load_projection_params().

    Returns
    -------
    pl.DataFrame
        Historical data combined with projected rows through 2100.
    """
    if not params:
        return df

    frames = [df]

    def _series(variable: str, category: str) -> pd.Series:
        subset = df.filter(
            (pl.col('variable') == variable) & (pl.col('category') == category)
        )
        return pl_to_series(subset).sort_index()

    def _apply(variable: str, category: str, fn, **kwargs) -> pl.DataFrame:
        s = _series(variable, category)
        if s.dropna().empty:
            return pl.DataFrame()
        max_hist = int(s.dropna().index.max())
        extended = fn(s, base_year=max_hist, **kwargs)
        new = extended[extended.index > max_hist]
        if new.empty:
            return pl.DataFrame()
        meta = df.filter(
            (pl.col('variable') == variable) & (pl.col('category') == category)
        ).head(1)
        if len(meta) == 0:
            return pl.DataFrame()
        parameter = pl_get_scalar(meta, 'parameter')
        unit      = pl_get_scalar(meta, 'unit')
        return _long(region, variable, category, parameter, unit, new)

    # 1. Total floorspace — activity-style CAGR (same pattern as activity scripts)
    fs_params = params.get('floorspace', {})
    if fs_params:
        _cagr_start = fs_params['cagr_start']
        _cagr_end   = fs_params['cagr_end']
        _periods    = fs_params['periods']

        def _extend_floorspace(series, base_year,
                               cs=_cagr_start, ce=_cagr_end, p=_periods):
            raw_cagr = compute_cagr(series, cs, min(ce, base_year))
            base_val = float(series[base_year])
            # anchor_year=base_year: some regions' raw CEUD source lags a
            # year behind the sector-wide cutoff `p` was written against
            # (e.g. Atlantic stops at 2022 while `p` assumes history through
            # 2023) — anchoring here starts the projection right after this
            # region's own last historical year instead of leaving a gap.
            projected = extend_cagr_periods(
                base_val, raw_cagr, p, CAGR_OVERRIDES.get(region),
                anchor_year=base_year,
            )
            return pd.concat([series, projected]).sort_index()

        frames.append(_apply('total_floorspace', '', _extend_floorspace))

    # 2. Lighting intensity and Water Heating / Auxiliary Equipment energy.
    #    Hold Table 31 lighting intensity constant beyond the last historical
    #    year. Energy totals retain the existing flat-intensity projection.
    floorspace_full = pl.concat([f for f in frames if len(f) > 0], how='diagonal_relaxed')
    floorspace_series = pl_to_series(
        floorspace_full.filter(pl.col('variable') == 'total_floorspace')
    ).sort_index()

    def _extend_flat_intensity(series, base_year, floorspace=floorspace_series):
        base_fs = float(floorspace[base_year])
        intensity = float(series[base_year]) / base_fs if base_fs else 0.0
        future_years = [y for y in floorspace.index if y > base_year]
        projected = pd.Series({y: intensity * float(floorspace[y]) for y in future_years})
        return pd.concat([series, projected]).sort_index()

    for var in ('lighting_energy', 'water_heating_energy', 'aux_equipment_energy',
                'aux_motors_energy', 'space_cooling_energy', 'aux_gas_energy',
                'aux_propane_energy', 'street_lighting_energy'):
        frames.append(_apply(var, '', _extend_flat_intensity))

    # Table 31 already reports GJ/m2, so projections hold the last historical
    # value constant instead of multiplying it by projected floorspace.
    def _extend_flat_value(series, base_year):
        future_years = [y for y in floorspace_series.index if y > base_year]
        projected = pd.Series({y: float(series[base_year]) for y in future_years})
        return pd.concat([series, projected]).sort_index()

    frames.append(_apply('lighting_intensity', '', _extend_flat_value))

    # 3. Building shell shares — trend then dampener, per activity
    bs_params = params.get('building_shell_shares', {})
    if bs_params:
        trend_kwargs_base = dict(
            trend_start  = bs_params.get('trend_start', 2000),
            trend_end    = bs_params.get('trend_end', LAST_HIST_YEAR),
            trend_period = bs_params.get('trend_period', (LAST_HIST_YEAR + 1, 2031)),
        )
        activity_rates = bs_params.get('activity_rates', {})
        decline1_yrs   = bs_params.get('decline1_years', (2031, 2051))
        decline2_yrs   = bs_params.get('decline2_years', (2051, 2101))

        activities = list(ACTIVITY_MAPPING.values())
        declining  = [a for a in activities if a != 'Other Services']

        projected_declining: dict[str, pd.Series] = {}
        for activity in declining:
            s = _series('building_shell_shares', activity)
            if s.dropna().empty:
                continue
            r1, r2 = activity_rates.get(activity, (-0.10, -0.10))
            td_kwargs = {
                **trend_kwargs_base,
                'decline_periods': [
                    (decline1_yrs[0], decline1_yrs[1], r1),
                    (decline2_yrs[0], decline2_yrs[1], r2),
                ],
            }
            max_hist_bs = int(s.dropna().index.max())
            ext = extend_series_trend_dampener(s, base_year=max_hist_bs, **td_kwargs)
            projected_declining[activity] = ext
            frames.append(_apply('building_shell_shares', activity,
                                 extend_series_trend_dampener, **td_kwargs))

        # Other Services = 1 - sum(all other activities)
        if projected_declining:
            max_hist = int(df.filter(pl.col('variable') == 'building_shell_shares')
                           ['year'].max())
            other_vals: dict[int, float] = {}
            for yr in range(max_hist + 1, PROJECTION_END + 1):
                total_other = 0.0
                for s in projected_declining.values():
                    v = s.get(yr) if yr in s.index else np.nan
                    if pd.notna(v):
                        total_other += float(v)
                other_vals[yr] = max(0.0, 1.0 - total_other)
            other_series = pd.Series(other_vals)
            meta = df.filter(
                (pl.col('variable') == 'building_shell_shares') &
                (pl.col('category') == 'Other Services')
            ).head(1)
            if len(meta) > 0:
                frames.append(_long(region, 'building_shell_shares', 'Other Services',
                                    pl_get_scalar(meta, 'parameter'),
                                    pl_get_scalar(meta, 'unit'),
                                    other_series))

    # 4. Space Heating by activity — hold energy intensity (GJ per m2 of that
    #    activity's own floorspace) constant beyond the last historical year,
    #    same rationale as step 2. Activity floorspace = total_floorspace x
    #    building_shell_shares(activity), using the (now projected) series
    #    from steps 1 and 3 above.
    shares_and_floorspace = pl.concat([f for f in frames if len(f) > 0], how='diagonal_relaxed')
    floorspace_series = pl_to_series(
        shares_and_floorspace.filter(pl.col('variable') == 'total_floorspace')
    ).sort_index()

    for activity in ACTIVITY_MAPPING.values():
        share_series = pl_to_series(
            shares_and_floorspace.filter(
                (pl.col('variable') == 'building_shell_shares') & (pl.col('category') == activity)
            )
        ).sort_index()
        if share_series.dropna().empty:
            continue
        activity_floorspace = (floorspace_series * share_series).dropna()

        def _extend_activity_flat_intensity(series, base_year, fs=activity_floorspace):
            base_fs = float(fs[base_year]) if base_year in fs.index else 0.0
            intensity = float(series[base_year]) / base_fs if base_fs else 0.0
            future_years = [y for y in fs.index if y > base_year]
            projected = pd.Series({y: intensity * float(fs[y]) for y in future_years})
            return pd.concat([series, projected]).sort_index()

        frames.append(_apply('space_heating_by_activity', activity, _extend_activity_flat_intensity))

    return pl.concat([f for f in frames if f is not None and len(f) > 0],
                     how='diagonal_relaxed')


# ==============================================================================
# COMBINE — BUILDINGS -> {LIGHTING, HOT WATER, REFRIGERATION, COOKING,
#           PLUG LOAD} SERVICE_REQUEST INTENSITIES
# ==============================================================================

def _year_indexed(df: pl.DataFrame, variable: str, category: str = '') -> pd.Series:
    subset = df.filter((pl.col('variable') == variable) & (pl.col('category') == category))
    return pl_to_series(subset).sort_index()


def compute_enduse_service_requests(df: pl.DataFrame, region: str) -> pl.DataFrame:
    """
    Convert CEUD lighting energy into Buildings -> Lighting service demand
    using that year's GJ per unit for the estimated lighting technology mix
    (_lighting_gj_per_unit); Refrigeration likewise
    (_refrigeration_gj_per_unit). CEUD Street Lighting gives Street Lighting.
    Combine CEUD water_heating_energy / aux_equipment_energy with the fixed
    national technology energy factors (AUX_TECH_GJ_PER_UNIT) and this region's
    own hot_water_tech mix (each year's) to back out the remaining Buildings -> {Hot Water,
    Refrigeration, Cooking, Plug Load} service_request intensities. Cooking
    uses this region's own fuel mix from CEUD Table 28 (cooking_fuel_service),
    also emitted as the cooking_tech service shares. The intensities (m2 or
    "unit" per m2 of floorspace) replace constants extracted/legacy/fixed-data/commercial
    used to hardcode. CEUD Auxiliary Motors gives
    Buildings -> Motive Power (_motive_power_service).

    Must be called on a region's FULLY DISAGGREGATED frame (i.e. after
    disaggregate_commercial()) so that Hot Water reflects that specific
    region's own fuel mix rather than its parent AT/BCT aggregate.
    """
    floorspace = _year_indexed(df, 'total_floorspace')
    lighting_e = _year_indexed(df, 'lighting_energy')
    water_e    = _year_indexed(df, 'water_heating_energy')
    aux_e      = _year_indexed(df, 'aux_equipment_energy')
    aux_gas    = _year_indexed(df, 'aux_gas_energy')
    aux_prop   = _year_indexed(df, 'aux_propane_energy')

    # Hot Water fuel per unit of service, each year, at that year's service
    # shares (hot_water_tech after energy_to_service_shares). Fuel only: the
    # pumps' Motive Power is CEUD Auxiliary Motors, not Water Heating.
    hw_rate = _tech_fuel_per_unit(region, '.Buildings.Hot Water')
    hw_gj_by_year: dict[int, float] = {}
    for r in df.filter(pl.col('variable') == 'hot_water_tech').iter_rows(named=True):
        v = r['value']
        if v is not None and v == v:   # drop null/NaN shares
            y = int(r['year'])
            hw_gj_by_year[y] = hw_gj_by_year.get(y, 0.0) + v * hw_rate.get(r['category'], 0.0)
    hw_last = hw_gj_by_year[max(hw_gj_by_year)] if hw_gj_by_year else 0.0

    years = sorted(
        set(floorspace.dropna().index) & set(lighting_e.dropna().index) &
        set(water_e.dropna().index) & set(aux_e.dropna().index)
    )

    lighting_vals, hw_vals, refrig_vals, cook_vals, plug_vals = {}, {}, {}, {}, {}
    cook_shares: dict[str, dict[int, float]] = {t: {} for t in COOKING_TECH_GJ_PER_UNIT}
    for y in years:
        fs = float(floorspace[y])
        if not fs:
            continue

        lighting_vals[y] = float(lighting_e[y]) / (fs * _lighting_gj_per_unit(region, y))

        shares = _aux_energy_shares(y)
        aux_gj = float(aux_e[y])
        gas_gj = max(float(aux_gas.get(y, 0.0) or 0.0), 0.0)
        prop_gj = max(float(aux_prop.get(y, 0.0) or 0.0), 0.0)
        cook_gj = shares['cooking'] * aux_gj
        # Where gas + propane exceed Cooking's share of Auxiliary Equipment
        # (ON 2000 only), Cooking takes them all and Refrigeration / Plug Load
        # give up the difference, so Auxiliary Equipment still totals CEUD.
        other_scale = 1.0
        if gas_gj + prop_gj > cook_gj and aux_gj > cook_gj:
            other_scale = max(aux_gj - gas_gj - prop_gj, 0.0) / (aux_gj - cook_gj)
            cook_gj = gas_gj + prop_gj
        refrig_vals[y] = other_scale * shares['refrigeration'] * aux_gj / (
            fs * _refrigeration_gj_per_unit(region, y)
        )
        cook_service = cooking_fuel_service(cook_gj, gas_gj, prop_gj)
        cook_total = sum(cook_service.values())
        cook_vals[y] = cook_total / fs
        for tech, units in cook_service.items():
            cook_shares[tech][y] = units / cook_total if cook_total else 0.0
        plug_vals[y] = other_scale * shares['plug_load'] * aux_gj / (
            fs * AUX_TECH_GJ_PER_UNIT['plug_load']
        )

        hw_gj_per_unit = hw_gj_by_year.get(y, hw_last)
        if hw_gj_per_unit > 0:
            hw_vals[y] = float(water_e[y]) / (fs * hw_gj_per_unit)

    # Commercial -> Street Lighting: CEUD Street Lighting energy (all
    # electricity), per m2 of floor space; its one technology requests 1 GJ
    # of electricity per GJ of service.
    street_e = _year_indexed(df, 'street_lighting_energy')
    street_vals = {y: float(street_e[y]) / float(floorspace[y])
                   for y in years if y in street_e.index and float(floorspace[y])
                   and street_e[y] == street_e[y]}

    # Buildings -> Motive Power: the service matching CEUD Auxiliary Motors,
    # less what Hot Water's technologies already request.
    motive_vals = {}
    motors_e = _year_indexed(df, 'aux_motors_energy')
    if not motors_e.dropna().empty and DATA_START in motors_e.index:
        service = _motive_power_service(motors_e, region)
        for y in years:
            fs = float(floorspace[y])
            if fs and y in service:
                hw_units = hw_vals.get(y, 0.0) * fs * HOT_WATER_MOTIVE_PER_UNIT
                motive_vals[y] = max(0.0, service[y] - hw_units) / fs

    frames = [
        _long(region, 'lighting_service_request', '', 'service_request', 'm2', pd.Series(lighting_vals)),
        _long(region, 'refrigeration_service_request', '', 'service_request', 'unit', pd.Series(refrig_vals)),
        _long(region, 'cooking_service_request', '', 'service_request', 'unit', pd.Series(cook_vals)),
        *[_long(region, 'cooking_tech', tech, 'market_share_total', '%', pd.Series(v))
          for tech, v in cook_shares.items()],
        _long(region, 'plug_load_service_request', '', 'service_request', 'unit', pd.Series(plug_vals)),
    ]
    if hw_vals:
        frames.append(_long(region, 'hot_water_service_request', '', 'service_request', 'unit',
                            pd.Series(hw_vals)))
    if motive_vals:
        frames.append(_long(region, 'motive_power_service_request', '', 'service_request', 'unit',
                            pd.Series(motive_vals)))
    if street_vals:
        frames.append(_long(region, 'street_lighting_service_request', '', 'service_request',
                            'GJ', pd.Series(street_vals)))

    return pl.concat(frames, how='diagonal_relaxed')


# ==============================================================================
# COMBINE — SHELL -> HVAC SERVICE_REQUEST INTENSITY
# ==============================================================================

_AUX_HVAC_TARGETS = {'Motive Power', 'Cooling'}


def _tech_fuel_per_unit(region: str, branch_suffix: str) -> dict[str, float]:
    """Fuel per unit of service for each technology at one node, from fixed data.

    Sums each technology's 2000 service_request over every target except
    Motive Power / Cooling, so a cogen technology's negative Electricity credit
    nets in and HVAC's auxiliary energy (not part of CEUD's heating fuel) is
    left out.
    """
    rate: dict[str, float] = {}
    for r in read_dict_rows(FIXED_DATA_DIR / f'commercial_{region.lower()}.csv'):
        if not r['Branch'].endswith(branch_suffix) or r['Parameter'] != 'service_request':
            continue
        if not r['Technology'] or r['Target'].split('.')[-1] in _AUX_HVAC_TARGETS:
            continue
        rate[r['Technology']] = rate.get(r['Technology'], 0.0) + float(r['2000'])
    return rate


# CEUD reports space and water heating by FUEL, so hvac_cold / hvac_marine /
# hot_water_tech come out of extraction as each fuel's share of energy use.
# market_share_total is a share of SERVICE (heat delivered), and a technology
# delivers 1 / (fuel per unit) units of heat per GJ of fuel, so
#   service share_i = (energy share_i / fuel_per_unit_i) / sum_j(...)
# using the model's own fuel per unit, so that the model, run at these
# shares, burns each fuel in CEUD's proportions.
SERVICE_SHARE_VARIABLES = {
    'hvac_cold': '.HVAC (Cold)',
    'hvac_marine': '.HVAC (Marine)',
    'hot_water_tech': '.Buildings.Hot Water',
}


def energy_to_service_shares(df: pl.DataFrame, region: str) -> pl.DataFrame:
    """Convert the region's fuel-energy technology shares to service shares."""
    out = df
    for var, suffix in SERVICE_SHARE_VARIABLES.items():
        mask = pl.col('variable') == var
        if df.filter(mask).is_empty():
            continue
        rate = _tech_fuel_per_unit(region, suffix)
        missing = set(df.filter(mask)['category'].unique().to_list()) - set(rate)
        if missing:
            raise ValueError(f"{region} {var}: no fixed-data fuel per unit for {sorted(missing)}")
        rows = df.filter(mask).with_columns(
            (pl.col('value') / pl.col('category').replace_strict(rate, return_dtype=pl.Float64))
            .alias('value'))
        total = rows.group_by('year').agg(pl.col('value').sum().alias('_total'))
        rows = (rows.join(total, on='year', how='left')
                .with_columns(pl.when(pl.col('_total') > 0)
                              .then(pl.col('value') / pl.col('_total'))
                              .otherwise(None).alias('value'))
                .drop('_total'))
        out = pl.concat([out.filter(~mask), rows.select(out.columns)], how='vertical_relaxed')
    return out


def _hvac_fuel_conversion_factor(df: pl.DataFrame, region: str) -> pd.Series:
    """
    Weighted-average 'fuel-in per useful-heat-out' factor for HVAC (Cold)'s
    own technology mix, indexed by year.

    CEUD's Space Heating figures (space_heating_by_activity) are secondary
    energy -- actual fuel burned -- but the Shell -> HVAC (Cold)
    service_request feeds assessed_demand, a pre-efficiency 'useful heat'
    quantity in the model's internal accounting. HVAC (Cold)'s own
    technologies then multiply assessed_demand by their own service_request
    rate (>1 for anything below 100% efficient) to get actual fuel
    consumption. Calibrating the Shell -> HVAC rate directly against CEUD's
    fuel figure therefore double-counts efficiency: once implicitly (CEUD
    already reflects real-world efficiency), once again via HVAC's own
    technology conversion. Dividing target_energy by this factor before
    rescaling backs out the useful-heat level so HVAC's own conversion
    reproduces CEUD's fuel total instead of overshooting it.

    Each technology's fuel per unit (_tech_fuel_per_unit) weighted by this
    region's own hvac_cold service shares in `df` (the HVAC calibration
    targets, after energy_to_service_shares), held at the last year with
    shares after that.
    """
    rate = _tech_fuel_per_unit(region, '.HVAC (Cold)')
    factor_by_year: dict[int, float] = {}
    for r in df.filter(pl.col('variable') == 'hvac_cold').iter_rows(named=True):
        v = r['value']
        if v is not None and v == v:   # skip null / NaN
            y = int(r['year'])
            factor_by_year[y] = factor_by_year.get(y, 0.0) + v * rate.get(r['category'], 0.0)

    if not factor_by_year:
        return pd.Series({y: 1.0 for y in YEARS})

    last_factor = factor_by_year[max(factor_by_year)]
    return pd.Series({y: factor_by_year.get(y, last_factor) for y in YEARS})


def compute_hvac_intensity(df: pl.DataFrame, region: str) -> pl.DataFrame:
    """
    Space-heating intensity of each commercial activity -- GJ of *useful heat*
    per m2 of that activity's floor space, per year.

    This is the CEUD quantity commercial_model_inputs.py calibrates the
    Buildings.Shell.<Activity> -> HVAC service_request rates against. It stays
    an intensity here (not a per-technology rate): the sector module holds the
    fixed data, so it rescales every shell tier (Std / LEED Silver / LEED
    Platinum, and BC's Cold/Marine split) off its own JCIMS ratios to match
    this level -- the same division of labour residential_heating_intensity.py
    has with residential_model_inputs.py.

    Activity floor space is derived on the fly as total_floorspace x
    building_shell_shares(activity) rather than carried through as its own
    projected variable.

    Divides CEUD's Table 25 Space Heating energy by
    _hvac_fuel_conversion_factor: that figure is secondary energy (fuel
    already burned), but the Shell -> HVAC service_request feeds HVAC's
    assessed_demand, a pre-efficiency 'useful heat' quantity HVAC's own
    technologies then convert back to fuel. Calibrating against the fuel
    figure directly would count efficiency twice.

    Must be called on a region's FULLY DISAGGREGATED frame, like
    compute_enduse_service_requests().

    Returns
    -------
    pl.DataFrame with variable 'hvac_intensity', category = CIMS activity
    name (ACTIVITY_MAPPING values), unit GJ/m2.
    """
    floorspace = _year_indexed(df, 'total_floorspace')
    conversion_factor = _hvac_fuel_conversion_factor(df, region)

    frames = []
    for activity in ACTIVITY_MAPPING.values():
        target_energy = _year_indexed(df, 'space_heating_by_activity', activity)
        shell_share   = _year_indexed(df, 'building_shell_shares', activity)
        years = sorted(
            set(floorspace.dropna().index) & set(target_energy.dropna().index) &
            set(shell_share.dropna().index)
        )
        activity_floorspace = pd.Series({
            y: float(floorspace[y]) * float(shell_share[y])
            for y in years if float(floorspace[y]) * float(shell_share[y])
        })
        intensity = pd.Series({
            y: (float(target_energy[y]) / float(conversion_factor[y])) / activity_floorspace[y]
            for y in activity_floorspace.index
        })
        if len(intensity):
            frames.append(_long(region, 'hvac_intensity', activity,
                                'service_request', 'GJ/m2', intensity))

    return pl.concat(frames, how='diagonal_relaxed') if frames else pl.DataFrame()


# ==============================================================================
# COOLING — FUEL PER UNIT OF COOLING SERVICE
# ==============================================================================

def _cooling_gj_per_unit(region: str) -> float:
    """
    Fuel per unit of Cooling service for the Cooling node's own technology
    mix: each Cooling technology's fixed-data service_request summed over its
    fuels, weighted by its year-2000 market_share_total (98 % Std at 0.18 GJ
    electricity + 2 % NG chiller at 1.11 GJ gas in most regions; 100 % Std in
    the Atlantic provinces, NU and YT). 0.0 if the fixed data has no Cooling node.

    commercial_model_inputs.py uses it to turn CEUD Table 2 Space Cooling
    (space_cooling_energy) into the Weather -> Cooling service_request.
    """
    rows = read_dict_rows(FIXED_DATA_DIR / f'commercial_{region.lower()}.csv')
    rate: dict[str, float] = {}
    share: dict[str, float] = {}
    for r in rows:
        if not r['Branch'].endswith('.Commercial.Cooling') or not r['Technology']:
            continue
        try:
            v = float(r['2000'])
        except (TypeError, ValueError):
            continue
        if r['Parameter'] == 'service_request':
            rate[r['Technology']] = rate.get(r['Technology'], 0.0) + v
        elif r['Parameter'] == 'market_share_total':
            share[r['Technology']] = v
    return sum(s * rate.get(t, 0.0) for t, s in share.items())


# ==============================================================================
# MAIN EXTRACTION FUNCTION
# ==============================================================================

def extract_all_data(
    region_code: str,
    apply_projections: bool = True,
    projection_params: Optional[dict] = None,
    ng_efficiency_splits: Optional[dict] = None,
) -> pl.DataFrame:
    """
    Extract all commercial data for a region into a single long-format DataFrame.

    Parameters
    ----------
    region_code : str
        Region identifier (e.g. 'AB', 'BC').
    apply_projections : bool
    projection_params : dict, optional
    ng_efficiency_splits : dict, optional

    Returns
    -------
    pl.DataFrame
        Columns: region, variable, category, parameter, unit, source, year, value.
    """
    region = region_code.upper()
    if region not in REGIONS:
        raise ValueError(f"Invalid region code: {region_code}. "
                         f"Valid codes: {list(REGIONS.keys())}")

    is_bc = region == 'BC'

    if ng_efficiency_splits is None:
        ng_efficiency_splits = load_ng_efficiency_splits()

    tables = load_tables(region)

    # -- Floorspace & shell shares -------------------------------------------
    floorspace_frames = extract_floorspace(region, tables)
    floorspace_df = pl.concat(floorspace_frames)

    shell_frames = extract_building_shell_shares(region, floorspace_df)
    shell_df = pl.concat(shell_frames)

    # -- HVAC ----------------------------------------------------------------
    hvac_frames = extract_hvac_technologies(region, tables, ng_efficiency_splits)

    # -- Hot water -----------------------------------------------------------
    hw_frames = extract_hot_water(region, tables)

    # -- End-use energy (Lighting / Water Heating / Auxiliary Equipment -------
    # -- totals, and Space Heating by activity)
    end_use_frames = extract_end_use_energy(region, tables)
    lighting_intensity_frames = extract_lighting_intensity(region, tables)
    space_heating_frames = extract_space_heating_by_activity(region, tables)
    hdd_frames = extract_hdd_index(region, tables)

    # Assemble — floorspace_by_activity was only needed to derive shell shares.
    # Activity-level floorspace for HVAC calibration is instead derived on
    # the fly (total_floorspace x building_shell_shares) in
    # compute_hvac_intensity(), so it doesn't need to be carried
    # through as its own projected/disaggregated variable.
    total_floorspace_frames = [f for f in floorspace_frames
                               if f['variable'][0] == 'total_floorspace']
    all_frames = (total_floorspace_frames + shell_frames + hvac_frames + hw_frames +
                  end_use_frames + lighting_intensity_frames + space_heating_frames +
                  hdd_frames)
    df = pl.concat(all_frames, how='diagonal_relaxed')

    if apply_projections:
        if projection_params is None:
            projection_params = load_projection_params()
        df = apply_extensions(df, region, projection_params)

    return df.sort(['region', 'variable', 'category', 'year'])


# ==============================================================================
# BATCH EXTRACTION
# ==============================================================================

def extract_all_regions(
    region_codes: Optional[list[str]] = None,
    apply_projections: bool = True,
) -> dict[str, pl.DataFrame]:
    """
    Extract data for multiple commercial regions.

    Returns
    -------
    dict mapping region code → pl.DataFrame
    """
    if region_codes is None:
        region_codes = list(REGIONS.keys())

    params    = load_projection_params() if apply_projections else None
    ng_splits = load_ng_efficiency_splits()
    results, failed = {}, []

    for region in region_codes:
        try:
            results[region] = extract_all_data(region, apply_projections,
                                               params, ng_splits)
        except Exception as exc:
            failed.append((region, str(exc)))

    return results

# ==============================================================================
# COMMERCIAL REGION DISAGGREGATION
# ==============================================================================
#
# Splits two aggregated CEUD regions into individual provinces/territories:
#
#   AT (Atlantic) → NL, PE, NS, NB
#   BC (BC + Territories) → BC, YT, NT, NU
#
# Rules per variable:
#   total_floorspace          → split by population share
#   floorspace_by_activity    → identical shares within group (copy parent value
#                               scaled by total_floorspace split)
#   building_shell_shares     → identical across all sub-regions
#   hdd_index                 → identical across all sub-regions
#   hvac_cold                 → split by CER Space Heating fuel-demand share,
#                               renormalized (energy_to_service_shares converts
#                               to service shares afterwards, as for every region)
#   hvac_marine               → BC only (dropped for YT/NT/NU and AT provinces)
#   hot_water_tech            → split by CER Water Heating fuel-demand share,
#                               renormalized (then energy_to_service_shares)
#
# ==============================================================================

# CIMS commercial activity sector names as they appear in CER's vDmd-CIMS.csv
# 'Sector' column. Overlaps ACTIVITY_MAPPING's CEUD-side keys except for two
# sectors CER names differently (Transportation and Warehousing → Warehousing
# and Storage; Other Services → Other Commercial). Summing demand across
# these mirrors the CEUD-derived hvac_cold/hot_water_tech shares themselves,
# which are already region-wide totals across every commercial activity.
CER_COMMERCIAL_SECTORS = {
    'Wholesale Trade', 'Retail Trade', 'Warehousing and Storage',
    'Information and Cultural Industries', 'Offices', 'Educational Services',
    'Health Care and Social Assistance', 'Arts, Entertainment and Recreation',
    'Accommodation and Food Services', 'Other Commercial',
}

# CER's vDmd-CIMS.csv 'Area' names that differ from the Stats Can population
# geo names already used as COMM_REGION_MAP keys elsewhere in this module.
# Names not listed here (PEI, Nova Scotia, New Brunswick, Nunavut) match as-is.
CER_AREA_NAME: dict[str, str] = {
    'Newfoundland and Labrador': 'Newfoundland',
    'Yukon':                     'Yukon Territory',
    'Northwest Territories':     'Northwest Territory',
}

# CER's raw 'Fuel' values folded into a canonical group before computing
# shares. 'steam' and 'kerosene' are minor fuels (~0.1% and ~1.5% of national
# commercial space heat) with no CEUD technology category of their own --
# folded into Natural Gas / Light Fuel Oil respectively, mirroring the
# steam-as-NG-proxy and kerosene/oil grouping already used elsewhere in this
# file for CEUD Table 24/26 (see extract_hvac_technologies, extract_hot_water).
CER_RAW_FUEL_GROUP: dict[str, str] = {
    'Natural Gas':    'Natural Gas',
    'steam':          'Natural Gas',
    'Electric':       'Electric',
    'Light Fuel Oil': 'Light Fuel Oil',
    'kerosene':       'Light Fuel Oil',
    'Heavy Fuel Oil': 'Heavy Fuel Oil',
    'LPG':            'LPG',
}

# CER fuel group → CEUD commercial category names
COMM_CER_FUEL_TO_CEUD = {
    'Natural Gas': [
        'Natural Gas_Furnace_Low Efficiency',
        'Natural Gas_Furnace_Medium Efficiency',
        'Natural Gas_Furnace_High Efficiency',
        'Natural Gas_Cogeneration',
        'Natural Gas_ASHP_Natural Gas_Backup',
        'Natural Gas_ASHP',
        'Natural Gas_Boiler_Medium Efficiency',
    ],
    'Light Fuel Oil': [
        'Light Fuel Oil_Furnace_Low Efficiency',
        'Light Fuel Oil_Furnace_Medium Efficiency',
        'Light Fuel Oil_Boiler_Medium Efficiency',
    ],
    'Heavy Fuel Oil': [
        'Heavy Fuel Oil_Furnace_Low Efficiency',
        'Heavy Fuel Oil_Furnace_Medium Efficiency',
        'Heavy Fuel Oil_Boiler_Medium Efficiency',
    ],
    'LPG': [
        'Propane_Furnace_Medium Efficiency',
        'Propane_Furnace_High Efficiency',
        'Propane_Boiler_Medium Efficiency',
    ],
    'Electric': [
        'Electricity_Furnace_High Efficiency',
        'Electricity_ASHP_Natural Gas_Backup',
        'Electricity_ASHP_Electricity_Backup',
        'Electricity_ASHP',
        'Electricity_GSHP',
        'Electricity_Boiler_High Efficiency',
    ],
}

# Variables identical across sub-regions (shares copied as-is)
COMM_IDENTICAL_VARIABLES = {
    'building_shell_shares',
    'lighting_intensity',
    'hdd_index',
}

# Absolute quantities split by population share when disaggregating AT/BCT
# into individual provinces/territories. lighting_energy / water_heating_energy
# / aux_equipment_energy / aux_motors_energy / space_cooling_energy are CEUD
# region-wide totals (like total_floorspace), not technology shares, so they're
# apportioned the same way.
COMM_POP_SPLIT_VARIABLES = {
    'total_floorspace', 'floorspace_by_activity',
    'lighting_energy', 'water_heating_energy', 'aux_equipment_energy',
    'aux_motors_energy', 'space_cooling_energy', 'space_heating_by_activity',
    'aux_gas_energy', 'aux_propane_energy', 'street_lighting_energy',
}

# Market share variables renormalized after the AT / BC split
COMM_MARKET_SHARE_VARIABLES = {
    'hvac_cold',
    'hot_water_tech',
}

# hvac_marine is BC-only — dropped for all other sub-regions
MARINE_ONLY_REGIONS = {'BC'}

# Maps aggregated CEUD region → individual sub-region codes and their
# full names as they appear in the Stats Can population CSV (CER_AREA_NAME
# translates these to the corresponding vDmd-CIMS.csv 'Area' spelling)
COMM_REGION_MAP = {
    'AT': {
        'Newfoundland and Labrador': 'NL',
        'Prince Edward Island':      'PE',
        'Nova Scotia':               'NS',
        'New Brunswick':             'NB',
    },
    'BC': {
        'Yukon':                 'YT',
        'Northwest Territories': 'NT',
        'Nunavut':               'NU',
        # BC itself stays as BC — handled separately
    },
}

COMM_PROJECTION_END = 2100


def _build_comm_cer_shares(cer_csv: Path, enduse: str) -> pd.DataFrame:
    """
    Load CER's vDmd-CIMS.csv commercial demand for one enduse ('Space
    Heating' or 'Water Heating'), aggregate across CIMS commercial activity
    sectors (CER_COMMERCIAL_SECTORS) and fold minor fuels into their
    canonical group (CER_RAW_FUEL_GROUP), and return each sub-region's fuel
    share within its parent AT/BC-territory disaggregation group.

    Returns
    -------
    pd.DataFrame with columns: year, geo, fuel, group, share
        geo   -- CER Area name (see CER_AREA_NAME for the mapping from the
                 Stats Can population geo names used elsewhere in this module)
        fuel  -- canonical fuel group name (COMM_CER_FUEL_TO_CEUD key)
        share = this geo's fraction of the group (AT or BC-territories) total
        for this fuel/year.
    """
    df = pd.read_csv(cer_csv, sep=';')
    df = df[
        df['Sector'].isin(CER_COMMERCIAL_SECTORS) & (df['Enduse'] == enduse)
    ].copy()
    df['fuel'] = df['Fuel'].map(CER_RAW_FUEL_GROUP)
    df = df[df['fuel'].notna()]

    # Aggregate across activity sectors and folded fuels
    agg = (
        df.groupby(['Year', 'Area', 'fuel'])['Data']
        .sum()
        .reset_index()
        .rename(columns={'Year': 'year', 'Area': 'geo', 'Data': 'demand_TJ'})
    )

    # Assign each geo to its parent group
    at_geos   = {CER_AREA_NAME.get(g, g) for g in COMM_REGION_MAP['AT']}
    terr_geos = {CER_AREA_NAME.get(g, g) for g in COMM_REGION_MAP['BC']}

    def get_group(geo):
        if geo in at_geos:
            return 'AT'
        if geo in terr_geos:
            return 'BC_terr'
        return None

    agg['group'] = agg['geo'].apply(get_group)
    agg = agg[agg['group'].notna()].copy()

    # Group total per fuel/year within each parent group
    group_total = (
        agg.groupby(['year', 'fuel', 'group'])['demand_TJ']
        .sum()
        .rename('group_total')
        .reset_index()
    )
    agg = agg.merge(group_total, on=['year', 'fuel', 'group'])
    agg['share'] = agg['demand_TJ'] / agg['group_total'].replace(0, np.nan)
    # A zero group total means nobody in the group had measurable demand for
    # this fuel/year (e.g. Natural Gas across Atlantic Canada in 2000, before
    # any province's distribution network existed) -- that's a real 0% share
    # for every geo, not an undefined one.
    agg.loc[agg['group_total'] == 0, 'share'] = 0.0

    return agg[['year', 'geo', 'fuel', 'group', 'share']].copy()


def _build_comm_cat_to_fuel_map() -> dict:
    """Invert COMM_CER_FUEL_TO_CEUD into {category: fuel}."""
    cat_to_fuel = {}
    for fuel, cats in COMM_CER_FUEL_TO_CEUD.items():
        for cat in cats:
            cat_to_fuel[cat] = fuel
    return cat_to_fuel

def disaggregate_commercial(
    region_dfs: dict,
    cer_csv: Path,
    pop_csv: Path,
) -> dict:
    """
    Split AT and BC CEUD commercial data into individual provinces/territories.

    Parameters
    ----------
    region_dfs : dict
        Output of extract_all_data for each region — keys are region codes
        ('AB', 'AT', 'BC', etc.), values are pl.DataFrames.
    cer_csv : Path
        Path to CER's vDmd-CIMS.csv (commercial Space Heating / Water Heating
        demand by fuel, activity sector, and province/territory).
    pop_csv : Path
        Path to population CSV (Statistics Canada table 17-10-0009-01).

    Returns
    -------
    dict
        Same structure as region_dfs but with AT and BC replaced by their
        constituent provinces/territories. BC itself is kept; only the
        territory sub-regions are added.
        Keys: 'AB', 'BC', 'MB', 'NB', 'NL', 'NS', 'NT', 'NU', 'ON', 'QC',
              'PE', 'SK', 'YT'
    """
    cer_heat_shares  = _build_comm_cer_shares(cer_csv, 'Space Heating')
    cer_water_shares = _build_comm_cer_shares(cer_csv, 'Water Heating')
    cer_shares_by_variable = {
        'hvac_cold':      cer_heat_shares,
        'hot_water_tech': cer_water_shares,
    }
    cat_to_fuel  = _build_comm_cat_to_fuel_map()

    # Build population shares for each group
    at_pop = build_population_shares(
        pop_csv,
        regions=list(COMM_REGION_MAP['AT'].keys()),
        projection_end=COMM_PROJECTION_END,
    )
    terr_pop = build_population_shares(
        pop_csv,
        regions=list(COMM_REGION_MAP['BC'].keys()),
        projection_end=COMM_PROJECTION_END,
    )

    results = {}

    # Keep non-AT, non-BC regions unchanged
    for code, df in region_dfs.items():
        if code not in ('AT', 'BC'):
            results[code] = df

    # ------------------------------------------------------------------
    # Split AT → NL, PE, NS, NB
    # ------------------------------------------------------------------
    if 'AT' in region_dfs:
        at_df = region_dfs['AT']
        at_pd = at_df.to_pandas()
        at_pd = at_pd[at_pd['year'] <= COMM_PROJECTION_END].copy()

        at_cer_shares = {
            var: shares[shares['group'] == 'AT'].copy()
            for var, shares in cer_shares_by_variable.items()
        }

        for geo_name, prov_code in COMM_REGION_MAP['AT'].items():
            sub_df = at_pd.copy()
            sub_df['region'] = prov_code
            cer_geo = CER_AREA_NAME.get(geo_name, geo_name)

            def get_cer_share_at(row, geo=cer_geo, shares_by_var=at_cer_shares):
                fuel = cat_to_fuel.get(row['category'])
                shares = shares_by_var.get(row['variable'])
                if fuel is None or shares is None:
                    return np.nan
                mask = (
                    (shares['geo'] == geo) &
                    (shares['fuel'] == fuel)
                )
                available = shares[mask].sort_values('year')
                if available.empty:
                    return np.nan
                yr_match = available[available['year'] == row['year']]
                if not yr_match.empty:
                    return float(yr_match.iloc[0]['share'])
                return float(available.iloc[-1]['share'])

            def get_pop_share_at(row, geo=geo_name):
                try:
                    return at_pop.loc[
                        (at_pop['territory'] == geo) &
                        (at_pop['year'] == row['year']),
                        'pop_share'
                    ].iloc[0]
                except (IndexError, KeyError):
                    avail = at_pop[at_pop['territory'] == geo]
                    return float(avail.iloc[-1]['pop_share']) if not avail.empty else np.nan

            def apply_share_at(row, _get_pop=get_pop_share_at, _get_cer=get_cer_share_at):
                var = row['variable']
                if var in COMM_IDENTICAL_VARIABLES:
                    return row['value']
                if var in COMM_POP_SPLIT_VARIABLES:
                    return row['value'] * _get_pop(row)
                if var == 'hvac_marine':
                    return np.nan
                return row['value'] * _get_cer(row)

            sub_df['value'] = sub_df.apply(apply_share_at, axis=1)
            # Drop marine rows for Atlantic
            sub_df = sub_df[sub_df['variable'] != 'hvac_marine']
            results[prov_code] = pl.from_pandas(sub_df)

    # ------------------------------------------------------------------
    # Split BC territories → YT, NT, NU  (BC itself kept unchanged)
    # ------------------------------------------------------------------
    if 'BC' in region_dfs:
        bc_df = region_dfs['BC']
        bc_pd = bc_df.to_pandas()
        bc_pd = bc_pd[bc_pd['year'] <= COMM_PROJECTION_END].copy()

        terr_cer_shares = {
            var: shares[shares['group'] == 'BC_terr'].copy()
            for var, shares in cer_shares_by_variable.items()
        }

        # Build BC-only population share from full population CSV
        # BC's share of (BC + territories) total
        bc_and_terr = ['British Columbia'] + list(COMM_REGION_MAP['BC'].keys())
        bc_terr_pop = build_population_shares(
            pop_csv,
            regions=bc_and_terr,
            projection_end=COMM_PROJECTION_END,
        )

        def get_pop_share_bc_province(row):
            try:
                return bc_terr_pop.loc[
                    (bc_terr_pop['territory'] == 'British Columbia') &
                    (bc_terr_pop['year'] == row['year']),
                    'pop_share'
                ].iloc[0]
            except (IndexError, KeyError):
                avail = bc_terr_pop[bc_terr_pop['territory'] == 'British Columbia']
                return float(avail.iloc[-1]['pop_share']) if not avail.empty else np.nan

        def apply_share_bc_province(row):
            var = row['variable']
            if var in COMM_IDENTICAL_VARIABLES:
                return row['value']
            if var in COMM_POP_SPLIT_VARIABLES:
                return row['value'] * get_pop_share_bc_province(row)
            # BC keeps marine, hvac_cold and hot_water_tech stay as BCT values
            # (territories are cold-only; BC retains its marine/cold split)
            return row['value']

        bc_split = bc_pd.copy()
        bc_split['region'] = 'BC'
        bc_split['value'] = bc_split.apply(apply_share_bc_province, axis=1)
        results['BC'] = pl.from_pandas(bc_split)

        # Territory population shares relative to (BC + territories) total
        # so each territory gets its fraction of the full BCT floorspace
        terr_names = list(COMM_REGION_MAP['BC'].keys())
        terr_of_bct_pop = build_population_shares(
            pop_csv,
            regions=bc_and_terr,
            projection_end=COMM_PROJECTION_END,
        )

        for geo_name, terr_code in COMM_REGION_MAP['BC'].items():
            sub_df = bc_pd.copy()
            sub_df['region'] = terr_code
            cer_geo = CER_AREA_NAME.get(geo_name, geo_name)

            def get_cer_share_bc(row, geo=cer_geo, shares_by_var=terr_cer_shares):
                fuel = cat_to_fuel.get(row['category'])
                shares = shares_by_var.get(row['variable'])
                if fuel is None or shares is None:
                    return np.nan
                mask = (
                    (shares['geo'] == geo) &
                    (shares['fuel'] == fuel)
                )
                available = shares[mask].sort_values('year')
                if available.empty:
                    return np.nan
                yr_match = available[available['year'] == row['year']]
                if not yr_match.empty:
                    return float(yr_match.iloc[0]['share'])
                return float(available.iloc[-1]['share'])

            def get_pop_share_bc(row, geo=geo_name):
                try:
                    return terr_of_bct_pop.loc[
                        (terr_of_bct_pop['territory'] == geo) &
                        (terr_of_bct_pop['year'] == row['year']),
                        'pop_share'
                    ].iloc[0]
                except (IndexError, KeyError):
                    avail = terr_of_bct_pop[terr_of_bct_pop['territory'] == geo]
                    return float(avail.iloc[-1]['pop_share']) if not avail.empty else np.nan
              
            def apply_share_bc(row, _get_pop=get_pop_share_bc, _get_cer=get_cer_share_bc):
                var = row['variable']
                if var in COMM_IDENTICAL_VARIABLES:
                    return row['value']
                if var in COMM_POP_SPLIT_VARIABLES:
                    return row['value'] * _get_pop(row)
                if var == 'hvac_marine':
                    return np.nan
                return row['value'] * _get_cer(row)

            sub_df['value'] = sub_df.apply(apply_share_bc, axis=1)
            # Drop marine rows for territories
            sub_df = sub_df[sub_df['variable'] != 'hvac_marine']
            results[terr_code] = pl.from_pandas(sub_df)

    # ------------------------------------------------------------------
    # Renormalization for market share variables
    # ------------------------------------------------------------------
    # AT and BC sub-regions were split using CER fuel-demand shares, so their
    # shares no longer sum to 1: renormalize per region/year. They are still
    # fuel-energy shares here, like the non-split regions' Table 24 shares;
    # energy_to_service_shares() converts every region to service shares.
    disaggregated_codes = (
        set(COMM_REGION_MAP['AT'].values()) |
        set(COMM_REGION_MAP['BC'].values()) |
        {'BC'}
    )
    for code in list(results.keys()):
        if code not in disaggregated_codes:
            continue
        df_pd = results[code].to_pandas()
        changed = False

        for var in COMM_MARKET_SHARE_VARIABLES:
            var_mask = df_pd['variable'] == var
            if not var_mask.any():
                continue
            changed = True
            totals = (
                df_pd[var_mask]
                .groupby(['region', 'year'])['value']
                .sum()
                .rename('total')
                .reset_index()
            )
            df_pd = df_pd.merge(totals, on=['region', 'year'], how='left')
            df_pd.loc[var_mask, 'value'] = (
                df_pd.loc[var_mask, 'value'] /
                df_pd.loc[var_mask, 'total'].replace(0, np.nan)
            )
            df_pd = df_pd.drop(columns='total')

        if changed:
            results[code] = pl.from_pandas(df_pd)

    return results

# ==============================================================================
# MAIN
# ==============================================================================

def main(
    region_codes: Optional[list[str]] = None,
    output_dir: Path = OUTPUT_DIR,
    apply_projections: bool = True,
    export_csv: bool = True,
) -> dict[str, pl.DataFrame]:
    """
    Run the full commercial pipeline and optionally export a combined CSV.
    """
    if region_codes is None:
        region_codes = list(REGIONS.keys())

    if export_csv:
        output_dir.mkdir(parents=True, exist_ok=True)

    params    = load_projection_params() if apply_projections else None
    ng_splits = load_ng_efficiency_splits()
    results, failed, all_frames = {}, [], []

    for region in region_codes:
        try:
            df = extract_all_data(region, apply_projections, params, ng_splits)
            results[region] = df
            all_frames.append(df)
        except Exception as exc:
            failed.append((region, str(exc)))

    # Disaggregate AT → NL/PE/NS/NB and BC territories → YT/NT/NU
    if not failed or any(r not in [f[0] for f in failed] for r in ['AT', 'BC']):
        results = disaggregate_commercial(results, CER_DEMAND_CSV, POP_CSV)

    # Buildings -> {Lighting, Hot Water, Refrigeration, Cooking, Plug Load}
    # intensities and the per-activity space-heating intensity, computed per
    # final (post-disaggregation) region so Hot Water reflects each region's
    # own hot_water_tech mix and HVAC its own technology mix.
    for region, region_df in list(results.items()):
        region_df = energy_to_service_shares(region_df, region)
        enduse_rows = compute_enduse_service_requests(region_df, region)
        hvac_rows = compute_hvac_intensity(region_df, region)
        results[region] = pl.concat([region_df, enduse_rows, hvac_rows], how='diagonal_relaxed')

    # FIC fit targets: the lighting and refrigeration mixes used for the
    # conversions above, and the LEED shell shares from certification data.
    out = write_estimated_market_shares(results)
    print(f"   Estimated lighting and shell mixes:  {out}")

    all_frames = list(results.values())

    if export_csv and all_frames:
        combined = pl.concat(all_frames, how='diagonal_relaxed')
        combined = combined.with_columns(
            pl.when(pl.col('year') <= LAST_HIST_YEAR)
            .then(pl.lit('CEUD'))
            .otherwise(pl.lit('Assumptions'))
            .alias('source')
        )
        combined = combined.sort(['region', 'variable', 'category', 'year'])
        output_file = output_dir / "commercial.csv"
        output_file.parent.mkdir(parents=True, exist_ok=True)
        print(f"\n✅ Commercial extraction complete")
        print(f"   Total rows:          {combined.height:,}")
        print(f"   Regions processed:   {combined['region'].n_unique()}")
        print(f"   Variables:           {sorted(combined['variable'].unique().to_list())}")
        print(f"   Years covered:       {combined['year'].min()} – {combined['year'].max()}")
        print(f"   Saved to:            {output_file}")
        combined = combined.rename({
            'region': 'Region', 'variable': 'Variable', 'category': 'Category',
            'parameter': 'Parameter', 'unit': 'Unit', 'source': 'Source',
            'year': 'Year', 'value': 'Value',
        })
        combined.write_csv(str(output_file))

    if failed:
        print(f"\n⚠️  Failed regions ({len(failed)}):")
        for region, err in failed:
            print(f"   • {region}: {err}")

    return results


if __name__ == "__main__":
    main()
