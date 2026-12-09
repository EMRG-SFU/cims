"""
Light industrial energy level (Brad 2026-12-06, IA34).

The ratio file sizes each product's services per million dollars of GDP from 2018-22
CEUD intensities without CEUD's "other" fuels, held constant (L3). At the stock the
calibration aims for, that leaves the sector's energy well below StatCan RESD (29% in
2000, 15% in 2019 in the first full run), a gap the FIC fits cannot close. This module
sets the level, province by province and year by year:

  1. services: what each product's service requests use, by fuel, at that year's
     target shares (data nodes), estimated shares (assumed nodes), and the steam
     node's 2000 boiler shares; summed over products at that year's GDP;
  2. k = RESD energy (less feedstock) / (services + the ratio file's residual), so the
     ratio file's split between services and the energy no service represents holds;
  3. the product service requests are scaled by k;
  4. the leftover by fuel is recalculated after scaling: RESD by fuel less the scaled
     services' use of it (none where the services already use more, and the other fuels'
     leftovers scaled down so the sector total still equals RESD), split among the
     products by each one's share of that fuel (light-industrial-product-energy.csv,
     as IA32), and requested per million dollars of the product's GDP.

RESD by fuel is smoothed first (3-year centred mean through 2024), and steps 1-4 close
each year exactly to the smoothed values at that year's GDP and shares. GDP is not
smoothed: the model multiplies the requests by actual GDP. After 2024, k and the
leftover intensities (GJ per million dollars of sector GDP) hold their 2020-24 mean (as IA21).
"""
from __future__ import annotations

from functools import lru_cache

import pandas as pd

from CIMS.data_processing.common import paths
from CIMS.data_processing.model import structure as st
from CIMS.data_processing.utils import techdb_export as tx

LAST, SMOOTH, HELD = 2024, 3, range(2020, 2025)
TERRITORIES = ('NT', 'YT', 'NU')
TERRITORY_MARKUP = 2.0
PROVINCES = ('AB', 'BC', 'MB', 'NB', 'NL', 'NS', 'ON', 'PE', 'QC', 'SK')
CALC_YEARS = range(2000, LAST + 1)
FUEL_OF_TARGET = {'pipeline-gas': 'Natural Gas', 'diesel': 'Diesel', 'gasoline': 'Gasoline',
                  'Diesel_Industrial': 'Diesel'}
SKIP_FUELS = {'Hydrogen', 'VOM'}
ESTIMATED_FILE = paths.CONFIG / 'activity-share' / 'light-industrial-estimated-share.csv'


def _h():
    from CIMS.data_processing.sector import light_industrial_hierarchy as h
    return h


def fuel_of(target: str) -> str:
    name = target.rsplit('.', 1)[-1]
    return FUEL_OF_TARGET.get(name, name)


# ── shares by year ───────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def _estimated() -> pd.DataFrame:
    return pd.read_csv(ESTIMATED_FILE, encoding='utf-8-sig')


def estimated_shares(node_t: str, year: int) -> dict[str, float]:
    d = _estimated()
    d = d[d['node'] == node_t]
    if d.empty:
        return {}
    anchors = sorted(int(c) for c in d.columns if c.isdigit())
    y = min(max(year, anchors[0]), anchors[-1])
    lo = max(a for a in anchors if a <= y)
    hi = min(a for a in anchors if a >= y)
    w = 0.0 if hi == lo else (y - lo) / (hi - lo)
    v = {r['archetype']: float(r[str(lo)]) * (1 - w) + float(r[str(hi)]) * w for _, r in d.iterrows()}
    t = sum(v.values())
    return {k: x / t for k, x in v.items() if x > 0} if t > 0 else {}


@lru_cache(maxsize=None)
def shares(node_t: str, region: str, year: int) -> tuple[tuple[str, float], ...]:
    h = _h()
    r = h.rel(node_t).removeprefix('service.')
    s = {}
    if r in h.DATA_TARGET_NODES:
        s = h.target_shares(r, region, year)
    if not s:
        s = estimated_shares(node_t, year)
    if not s:
        s = h.base_year_shares(node_t, region)
    return tuple(sorted(s.items()))


# ── energy per unit of service ───────────────────────────────────────────────

@lru_cache(maxsize=None)
def steam_energy(region: str, year: int = 2000) -> tuple[tuple[str, float], ...]:
    """GJ by fuel per GJ of steam at that year's steam-node shares (IA45): the steam fuel
    targets' smoothed fuel mix, split into boilers, efficient boilers, and CHP by year
    (techdb_steam.stock_shares, as the steam node's market-share targets), with each
    technology's fuel and electricity per GJ of steam (CHP electricity a credit). Years
    outside the targets take the nearest year's."""
    from CIMS.data_processing.utils import techdb_steam as ts
    by_year = ts.smooth_fuel_mix(ts._calibration_steam_by_year('Light Industrial', region))
    if not by_year:
        return ()
    y = min(by_year, key=lambda v: (abs(v - year), -v))
    shares = ts.stock_shares('Light Industrial', by_year[y], region, y)
    names = {n: (a, f) for n, a, f, _ in ts.STEAM_TECHS}
    label = {'coal': 'Thermal Coal'}
    out: dict[str, float] = {}
    for tech, s in shares.items():
        a, f = names[tech]
        spec = ts.tech_spec(a, f)
        if f != 'electricity':
            fu = label.get(f, ts.FUELS[f]['calib'][0])
            if fu not in SKIP_FUELS:
                out[fu] = out.get(fu, 0.0) + s * spec['fuel']
        out['Electricity'] = out.get('Electricity', 0.0) + s * spec['electricity']
    return tuple(sorted(out.items()))


@lru_cache(maxsize=None)
def node_energy(node_t: str, region: str, year: int, depth: int = 0) -> tuple[tuple[str, float], ...]:
    """GJ by fuel per unit of a node's service at that year's shares."""
    h = _h()
    head_b = h.head(region)
    if node_t == f'{h.HEAD_T}.service.steam':
        return steam_energy(region, year)
    out: dict[str, float] = {}
    if depth > 6:
        return ()
    sr = tx._tables()[1]
    for a, s in shares(node_t, region, year):
        if s <= 0:
            continue
        k, _ = tx.unit_factor(a, node_t)
        for carrier, q in tx.sec_by_carrier(a).items():
            tgt = tx.carrier_target(carrier, a, region, head_b)
            if tgt is None:
                continue
            if tgt.startswith(head_b + '.'):
                child = '<sector>.' + '.'.join(tgt.split('.')[3:])
                for f, e in node_energy(child, region, year, depth + 1):
                    out[f] = out.get(f, 0.0) + s * q / k * e
                continue
            f = fuel_of(tgt)
            if f not in SKIP_FUELS:
                out[f] = out.get(f, 0.0) + s * q / k
        req = sr[(sr['archetype'] == a) & sr['node'].str.startswith(h.HEAD_T + '.')
                 & ((sr['at-node'] == '') | (sr['at-node'] == node_t))]
        for child, q in zip(req['node'], req['quantity_f']):
            if pd.isna(q) or q == 0:
                continue
            for f, e in node_energy(child, region, year, depth + 1):
                out[f] = out.get(f, 0.0) + s * float(q) / k * e
    return tuple(sorted(out.items()))


# ── activity ─────────────────────────────────────────────────────────────────

@lru_cache(maxsize=None)
def gdp(region: str) -> pd.DataFrame:
    """Product GDP (million 2017 CAD) by year: columns year, product, gdp."""
    h = _h()
    a = h.activity()
    tot = a[(a['Variable'] == 'Light Industrial') & (a['Region'] == region)].set_index('Year')['Value']
    rows = []
    for prod in h.MECS_SECTOR:
        old = [c['old-branch'] for c in st.crosswalk() if c['new-branch'] == f'{h.NAME}.product.{prod}'][0]
        sh = a[(a['Variable'] == old) & (a['Region'] == region)].set_index('Year')['Value']
        for y in tot.index:
            v = float(tot[y]) * float(sh.get(y, 0.0) or 0.0)
            rows.append((int(y), prod, v if pd.notna(v) else 0.0))
    return pd.DataFrame(rows, columns=['year', 'product', 'gdp'])


# ── the level ────────────────────────────────────────────────────────────────

def _smooth(series: dict[int, float], year: int) -> float | None:
    if year > LAST:
        v = [series[y] for y in HELD if y in series]
    else:
        v = [series[y] for y in range(year - SMOOTH // 2, year + SMOOTH // 2 + 1)
             if y in series and 2000 <= y <= LAST]
    return sum(v) / len(v) if v else None


@lru_cache(maxsize=None)
def _years(region: str) -> dict:
    """year -> (smoothed RESD by fuel, services' use by fuel at actual GDP and that year's
    shares, the ratio file's residual, sector GDP)."""
    h = _h()
    s = h.service_shares()
    s = s[s['region'] == region]
    resd = h.cer_fuels()
    resd = resd[(resd['Region'] == region) & resd['Year'].between(2000, LAST)]
    if resd.empty:
        return {}
    # smooth RESD by fuel first (3-year centred mean), then close each year to it
    raw = resd.pivot_table(index='Year', columns='Variable', values='Value', aggfunc='sum').fillna(0.0)
    raw.index = raw.index.astype(int)
    g = gdp(region)
    out = {}
    for y in CALC_YEARS:
        gy = g[g['year'] == y].set_index('product')['gdp']
        gtot = float(gy.sum())
        target = pd.Series({f: _smooth(raw[f].to_dict(), y) for f in raw.columns}).dropna()
        if gtot <= 0 or target.sum() <= 0:
            continue
        services: dict[str, float] = {}
        residual = 0.0
        for r in s.itertuples():
            prod = r.branch.rsplit('.', 1)[-1]
            q = float(r.value) * float(gy.get(prod, 0.0))
            if q == 0:
                continue
            if r.target == 'residual-fuel':
                residual += q
                continue
            for f, e in node_energy(r.target, region, y):
                services[f] = services.get(f, 0.0) + q * e
        if sum(services.values()) + residual > 0:
            out[y] = (target, services, residual, gtot)
    return out


def _k(target, services, residual) -> float:
    return float(target.sum()) / (sum(services.values()) + residual)


@lru_cache(maxsize=1)
def national_k() -> dict[int, float]:
    """The provinces' k: their smoothed RESD over their services and residual, summed."""
    num, den = {}, {}
    for r in PROVINCES:
        for y, (t, sv, res, _) in _years(r).items():
            num[y] = num.get(y, 0.0) + float(t.sum())
            den[y] = den.get(y, 0.0) + sum(sv.values()) + res
    return {y: num[y] / den[y] for y in num if den[y] > 0}


def territory_markup() -> float:
    """Territories' energy per unit of modelled service relative to the provinces' (colder,
    remote, diesel-heated). Judged, Brad 2026-12-06 (IA34); the pooled RESD estimate,
    3.09, leaned on YT's and NU's noisy series."""
    return TERRITORY_MARKUP


@lru_cache(maxsize=None)
def level(region: str) -> tuple[dict[int, float], dict[int, dict[str, float]], list]:
    """(k by model year, leftover GJ per million dollars of sector GDP by year and fuel, notes).

    Provinces: k closes each year to smoothed RESD. Territories: k = national k x the
    territory markup, so the sector total follows the services, not their noisy RESD; the
    leftover is then k x the ratio residual, split by fuel as in the provinces."""
    h = _h()
    notes = []
    terr = region in TERRITORIES
    kn, mk = (national_k(), territory_markup()) if terr else ({}, 1.0)
    k_raw, left_raw = {}, {}
    for y, (target, services, residual, gtot) in _years(region).items():
        if terr:
            if y not in kn:
                continue
            k = kn[y] * mk
        else:
            k = _k(target, services, residual)
        k_raw[y] = k
        diff = {f: float(v) - k * services.get(f, 0.0) for f, v in target.items()}
        for f, d_ in diff.items():
            if d_ < 0:
                notes.append((region, f'{y} {f}: scaled services use {k * services.get(f, 0):,.0f} GJ, more than '
                                      f'RESD {target[f]:,.0f}; no leftover (the share fits correct the mix)'))
        # clipping those at zero would put the total above RESD: the positive gaps are
        # scaled so the leftover total is k x the ratio residual (provinces: RESD less the scaled services)
        pos = {f: d_ for f, d_ in diff.items() if d_ > 0}
        if not pos:   # every fuel over: the leftover at RESD's mix
            pos = {f: float(v) for f, v in target.items() if v > 0}
        room = k * residual
        f_ = room / sum(pos.values()) if pos else 0.0
        left_raw[y] = {f: d_ * f_ / gtot for f, d_ in pos.items()}
    if terr:
        notes.append((region, f'k = national k x territory markup {mk:.3f} (IA34)'))
    ks, lefts = {}, {}
    fuels = sorted({f for d in left_raw.values() for f in d})
    for y in h.MODEL_YEARS:
        if y <= LAST:
            if k_raw:   # years with no RESD (NU after about 2010) take the nearest year's
                n = min(k_raw, key=lambda yy: (abs(yy - y), -yy))
                ks[y], lefts[y] = k_raw[n], left_raw[n]
            continue
        if not any(yy in k_raw for yy in HELD):   # no RESD in 2020-24 (NU): hold 2024's carried value
            if LAST in ks:
                ks[y], lefts[y] = ks[LAST], lefts[LAST]
            continue
        ks[y] = _smooth(k_raw, y)          # after 2024: the 2020-24 mean
        lefts[y] = {f: v for f in fuels if (v := _smooth({yy: d.get(f, 0.0) for yy, d in left_raw.items()}, y))}
    return ks, lefts, notes


@lru_cache(maxsize=None)
def fuel_split(region: str) -> dict[str, dict[str, float]]:
    """fuel -> product -> share of the sector's use of that fuel (2018-22 GDP x CEUD
    intensity, light-industrial-product-energy.csv; by GDP for fuels no product uses)."""
    h = _h()
    e = pd.read_csv(paths.CONFIG / 'activity-share' / 'light-industrial-product-energy.csv', encoding='utf-8-sig')
    e = e[e['region'] == region]
    gp = h.product_gdp(region)
    raw: dict[str, dict[str, float]] = {}
    for r in e.itertuples():
        raw.setdefault(r.fuel, {})[r.product] = float(r.value) * gp.get(r.product, 0.0)
    out = {}
    for f, d in raw.items():
        t = sum(d.values())
        if t > 0:
            out[f] = {p: v / t for p, v in d.items() if v > 0}
    tot = sum(gp.values())
    out['_gdp'] = {p: v / tot for p, v in gp.items() if v > 0} if tot > 0 else {}
    return out
