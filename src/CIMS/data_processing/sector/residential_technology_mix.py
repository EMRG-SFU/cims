"""
Residential technology mixes from data
======================================

The technology mixes that come from data rather than judgement, built with
CIMS's own stock accounting (base stock retires linearly over its lifetime;
new stock survives on CIMS's logistic retirement curve):

  Cooling.Room / Cooling.Central   CEUD Table 27 new-unit and stock efficiencies,
                                   CEUD Room / Central unit stock (cooling_mix)
  Refrigerators, Freezers, Ranges  CEUD appliance stock and energy (appliance_mixes)
  Clothes Washing, Dishwashing.Machine, Non-appliance Hot Water
                                   NRCan ENERGY STAR shipment shares, CEUD appliance
                                   counts, and the Water Heating solve against CEUD
                                   Table 10 (water_heating)

Used by both builds, so they always agree:
  - residential_model_inputs.py, for the conversions from CEUD energy to service
    (cooling and Non-appliance Hot Water intensity, appliance units per
    dwelling, the Ranges 2000 gas / electric split, Cooling Existing availability);
  - residential_calibration.py, which writes the mixes as
    calibration_market_share_total (target_rows).

Inputs: the processed CEUD residential frame (residential.main(export_csv=False),
not projected) and the region's legacy fixed data (technology GJ/unit, lifetimes,
availability, 2000 shares). water_heating uses read-only helpers that stay in
residential_model_inputs.py (imported when it runs, so there is no import cycle).
"""
from __future__ import annotations

import math
from typing import Optional

import polars as pl

import CIMS.data_processing.source.nrcan.ceud.residential.residential as _residential_mod
from CIMS.data_processing.utils.controls_conversions import DATA_START


# ── Hot-water appliance technology mix, by year ───────────────────────────────
# The 2000 technologies at Clothes Washing, Dishwashing.Machine and Non-
# appliance Hot Water ("Existing", "Std use") are unavailable from 2001 and
# retire over their lifetimes, and their replacements send far less hot water
# to Water Heating (a washer: 19.9 GJ -> 5.3 / 3.4). _replace_wh_intensity
# therefore needs each year's technology mix, not the 2000 one. The mix is
# rebuilt here with CIMS's own stock accounting (base stock retires linearly
# over its lifetime; new stock survives on CIMS's logistic retirement curve),
# with new purchases split by NRCan's ENERGY STAR share of Canadian shipments.
# The same mix is written as calibration_market_share_total (target_rows), so
# the conversion and the fitted model agree.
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
SOURCE_APPLIANCES = ('NRCan ENERGY STAR shipment shares + stock turnover '
                     '(residential_technology_mix.py)')
SOURCE_NAHW = 'CEUD Table 10 water heating + stock turnover (residential_technology_mix.py)'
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
#   1. As the calibration target (calibration_market_share_total).
#   2. To turn CEUD cooling energy into cooling service (_replace_cooling_intensity):
#      GJ per unit = sum(share x technology GJ/unit) for that year.
# The resulting stock is ~0.9 SEER less efficient than CEUD's by 2022: SEER 14
# / EER 12 aren't available until 2015, and CEUD's stock turns over faster
# than CIMS's lifetimes (18 yr Central, 13 yr Room).
COOLING_KINDS = ('Room', 'Central')
COOLING_DENSITIES = ('High Density', 'LowMed Density')
SOURCE_COOLING = ('CEUD Table 27 new-unit efficiencies + stock turnover '
                  '(residential_technology_mix.py)')


def cooling_branch(region: str, density: str, kind: str) -> str:
    return f'CIMS.CAN.{region}.Residential.Dwellings.Building Type.{density}.Cooling.{kind}'


def cooling_mix(fixed: pl.DataFrame, residential: pl.DataFrame, region: str) -> dict[str, dict]:
    """{kind: {'shares': {year: {tech: share}}, 'gj': {tech: GJ/unit}, 'existing': tech,
    'existing_until': first year Existing can't be bought}} for Room and Central."""
    lo, hi = DATA_START, _residential_mod.LAST_HIST_YEAR
    out = {}
    for kind in COOLING_KINDS:
        branch = cooling_branch(region, 'LowMed Density', kind)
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


def cooling_gj_per_unit(mix: dict, year: int) -> float:
    shares = mix['shares']
    y = min(max(year, min(shares)), max(shares))
    return sum(s * mix['gj'][t] for t, s in shares[y].items())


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
#   1. As the calibration target (calibration_market_share_total).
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
SOURCE_TURNOVER_APPLIANCE = ('CEUD appliance stock and energy + stock turnover '
                             '(residential_technology_mix.py)')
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


def appliance_mixes(fixed: pl.DataFrame, residential: pl.DataFrame, region: str) -> dict[str, dict]:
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


# ── Hot-water appliances and Non-appliance Hot Water: the Water Heating solve ──

def water_heating(fixed: pl.DataFrame, residential: pl.DataFrame, region: str) -> Optional[dict]:
    """
    Non-appliance Hot Water units per household, and the Clothes Washing,
    Dishwashing.Machine and Non-appliance Hot Water mixes, so that Water
    Heating's total demand matches CEUD's "Total Water Heating Energy Use"
    (Table 10). See residential_model_inputs._replace_wh_intensity for the
    method. The Non-appliance Hot Water mix falls out of the same solve: the
    2000 technologies retire linearly and all new stock is the one technology
    left. None when the region's data is incomplete.

    Returns {'units': {year: units per household}, 'mixes': {branch: {year: {tech: share}}}}.
    """
    from CIMS.data_processing.sector.residential_model_inputs import (
        _ceud_series, _weighted_tech_factor_2000, _build_wh_tech_mst_rows,
        _reanchored_factor, _fixed_value_by_year)
    dwellings_branch = f'CIMS.CAN.{region}.Residential.Dwellings'
    nahw_target = f'{dwellings_branch}.Non-appliance Hot Water'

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
        return None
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
        return None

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
        return None
    return {'units': unit_by_year,
            'mixes': {cw_branch: cw_mix, dwm_branch: dwm_mix, nahw_target: nahw_mix},
            'sources': {cw_branch: SOURCE_APPLIANCES, dwm_branch: SOURCE_APPLIANCES,
                        nahw_target: SOURCE_NAHW}}


# ── calibration targets ───────────────────────────────────────────────────────

def _target_rows(branch: str, region: str, shares: dict[int, dict[str, float]],
                 source: str) -> list[dict]:
    service = branch.rsplit('.', 1)[-1]
    return [
        {'Branch': branch, 'Type': 'Service', 'Region': region, 'Sector': 'Residential',
         'Service': service, 'Technology': tech,
         'Parameter': 'calibration_market_share_total', 'Context': '', 'Sub_Context': '',
         'Target': '', 'Source': source, 'Unit': '%', 'Year': str(year), 'Value': str(share)}
        for year, by_tech in sorted(shares.items()) for tech, share in sorted(by_tech.items())
    ]


def target_rows(fixed: pl.DataFrame, residential: pl.DataFrame, region: str) -> list[dict]:
    """calibration_market_share_total rows for every mix in this module (one region)."""
    rows: list[dict] = []
    for kind, m in cooling_mix(fixed, residential, region).items():
        for density in COOLING_DENSITIES:
            rows += _target_rows(cooling_branch(region, density, kind), region, m['shares'], SOURCE_COOLING)
    for node, m in appliance_mixes(fixed, residential, region).items():
        rows += _target_rows(m['branch'], region, m['shares'], SOURCE_TURNOVER_APPLIANCE)
    wh = water_heating(fixed, residential, region)
    if wh:
        for branch, shares in wh['mixes'].items():
            rows += _target_rows(branch, region, shares, wh['sources'][branch])
    return rows
