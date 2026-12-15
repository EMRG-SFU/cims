"""
Mining on the new CIMS hierarchy (Phase 3a, mining plan C:\\_dev\\phase-3a_mining_plan.md;
Brad 2026-12-09). Decisions M1 to M14 in src/CIMS/data_processing/docs/decisions.md.

Used by sector/mining_model_inputs.py and sector/mining_calibration.py when
config/mapping/sector.csv sets Mining to ``structure-source = hierarchy``.

Structure (config/model-structure/hierarchy-node.csv):

    mining (Sector, unit 'sector')             the region requests it at 1 (M13)
      product (Fixed Ratio)                    requests each product in its own unit, by year
        iron-ore -> open-pit                   t concentrate (M2)
        metal -> open-pit, underground         t ore
        potash -> conventional, solution       t K2O
        uranium -> underground                 t U
        diamond -> open-pit, underground       t ore
        aggregate -> open-pit                  t aggregate
        other-non-metallic -> simplified-extraction   t product (M3)
      service: extraction, mine-haulage, crushing, milling, separation, tailings-disposal,
        pelletizing, crystallization, drying, compaction, steam, on-site-power,
        off-road-transport, machine-drive.*, hvac.*

Each product node requests its routes at the activity's route split
(source/activity/mining.py), plus its residual energy (M6). A service node is built in
a region only if something there requests it (``reachable``).

Energy (M5): CEEDC's national energy by fuel for each NAICS group
(extracted/ceedc/naics-2025/mining_2122-2123_gj.csv), split among the provinces and
products by the archetypes' own use of that fuel times production (coal mining's C5,
product by product). The sector-head targets are the sum over products.

Residual (M6, as coal mining's C2 and C11): each product node requests what its CEEDC
energy has beyond the archetypes, split at the target's fuel mix: electricity onto the
machine-drive nodes by the BCS 2007 metal-mining shares of the electricity no archetype
holds (90%) and directly for lighting, controls, and the rest (10%); diesel onto
off-road transport (GJ mobile work); natural gas onto HVAC heating (mine air heating);
other fuels directly. A centred 3-year mean of the residual per unit to 2024, then the
2020-24 mean.

Off-grid power (M8): config/activity-share/mining-off-grid-share.csv moves a share of
the electricity onto service.on-site-power (product shares for the residual; the
electricity-weighted regional share for the technologies' own electricity).
"""
from __future__ import annotations

import csv
from functools import lru_cache

import pandas as pd
import polars as pl

from CIMS.data_processing.common import paths
from CIMS.data_processing.model import structure as st
from CIMS.data_processing.utils import techdb_export as tx

DISPLAY = 'Mining'
NAME = SECTOR = 'mining'
HEAD_T = st.head_template(NAME)
P = f'{HEAD_T}.product'
S = f'{HEAD_T}.service'
CEEDC_FILE = paths.EXTRACTED / 'ceedc' / 'naics-2025' / 'mining_2122-2123_gj.csv'
CEEDC_PROV_FILE = paths.EXTRACTED / 'ceedc' / 'naics-2025' / 'mining-oil-gas_21_gj-prov.csv'
SCALE_FILE = paths.CONFIG / 'activity-share' / 'mining-request-scale.csv'
# factors that change by year (linear between anchor years, held outside them)
SCALE_YEAR_FILE = paths.CONFIG / 'activity-share' / 'mining-request-scale-year.csv'
OFF_GRID_FILE = paths.CONFIG / 'activity-share' / 'mining-off-grid-share.csv'
ESTIMATED_FILE = paths.CONFIG / 'activity-share' / 'mining-estimated-share.csv'
BASE_SHARE_FILE = paths.CONFIG / 'model-parameter' / 'industrial-base-year-share.csv'
CEEDC_FUEL = {'Coal': 'Thermal Coal', 'Coke': 'Coke', 'Diesel': 'Diesel', 'Elec': 'Electricity',
              'Gasoline': 'Gasoline', 'HFO': 'Heavy Fuel Oil', 'MD': 'Light Fuel Oil', 'NG': 'Natural Gas',
              'Petcoke': 'Petroleum Coke', 'Propane': 'LPG', 'Butane': 'LPG'}
CARRIER_FUEL = {'electricity': 'Electricity', 'diesel': 'Diesel', 'natural-gas': 'Natural Gas',
                'lpg': 'LPG', 'propane': 'LPG', 'gasoline': 'Gasoline', 'heavy-fuel-oil': 'Heavy Fuel Oil',
                'gas-oil': 'Light Fuel Oil', 'coal': 'Thermal Coal', 'coke': 'Coke', 'petroleum-coke': 'Petroleum Coke'}
DIESEL_FUELS = {'Diesel', 'Biodiesel', 'Renewable Diesel'}
GASOLINE_FUELS = {'Gasoline', 'Ethanol', 'Renewable Gasoline'}
CEEDC_LAST = 2024
LAST_DATA_YEAR = 2024
SMOOTH = 3
HELD = range(2020, 2025)
MODEL_YEARS = range(2000, 2101)
# M5: products and the CEEDC NAICS each draws on; metal and uranium share 2122's codes
PRODUCTS = ['iron-ore', 'metal', 'potash', 'uranium', 'diamond', 'aggregate', 'other-non-metallic']
GROUPS = {
    'iron-ore': (['iron-ore'], ['21221']),
    'metal-uranium': (['metal', 'uranium'], ['21222', '21223', '21229']),
    'potash': (['potash'], ['212396']),
    'diamond': (['diamond'], ['212392']),
    'aggregate': (['aggregate'], ['21231', '212323']),
    'other-non-metallic': (['other-non-metallic'], ['212326', '212393', '212394', '212395', '212397', '212398']),
}
GROUP_OF = {p: g for g, (ps, _) in GROUPS.items() for p in ps}
# M6: BCS 2007 metal mining, electricity no archetype holds, by end use
# (reference/machine-drive-share.csv: end-use share x no-archetype share), 90% of the
# residual electricity; the other 10% (lighting, controls, shops) goes to the grid directly
MD_SPLIT = {'pumps': 0.053 * 0.1378, 'fans-and-blowers': 0.0625 * 0.9162, 'compressed-air': 0.0402,
            'materials-handling': 0.0365, 'materials-processing': 0.0}
MD_SHARE = 0.9
GENSET = 'reciprocating-engine_generator'   # M31: split from combustion-turbine_simple-cycle
# M12: the separation and crystallization technology each route's flow uses
SEP_TECH = {'mine_iron-ore': 'separator_gravity-magnetic', 'mine_diamond-open-pit': 'separator_gravity-magnetic',
            'mine_diamond-underground': 'separator_gravity-magnetic', 'mine_open-pit-metal': 'flotation-cell_froth',
            'mine_underground-metal': 'flotation-cell_froth'}
SEP = f'{S}.separation'
# Nodes whose electricity stays on the grid (M8, M39): on-site power itself, and steam, which
# on-site power's steam turbines request back (a steam <-> on-site power loop CIMS can't break)
NO_OFFGRID_REROUTE = (f'{S}.on-site-power', f'{S}.steam')
OWN = 'own'   # request-scale key for an archetype's own energy (M32); 'own:<carrier>' for one carrier (M35)
SEP_BY_PRODUCT = {'diamond': 'separator_gravity-magnetic', 'iron-ore': 'separator_gravity-magnetic',
                  'metal': 'flotation-cell_froth'}
CRYST_TECH = {f'{P}.potash.conventional': 'flotation-cell_potash', f'{P}.potash.solution': 'evaporator_crystallizer'}
PELLET = f'{S}.pelletizing'
HEAT = f'{S}.hvac.heating'
# M40 (Brad 2026-12-15): off-grid and off-pipeline sites heat at their own node, on propane,
# diesel, or off-grid power, never pipeline gas. A product's share of its heat that goes there
# is its off-pipeline share (mining-heat-propane-share.csv: uranium 1.0, metal 0.6); in the
# regions with no gas network every product's heat goes there.
HEAT_OG = f'{S}.hvac.heating-off-grid'
NO_GAS_REGIONS = ('NL', 'NT', 'NU', 'YT')
HEAT_SHARE_FILE = paths.CONFIG / 'activity-share' / 'mining-heat-propane-share.csv'


@lru_cache(maxsize=1)
def _heat_propane() -> dict:
    return {(r['region'], r['product']): float(r['share']) for r in _read(HEAT_SHARE_FILE)} \
        if HEAT_SHARE_FILE.exists() else {}


def heat_propane(product: str, region: str) -> float:
    """Off-pipeline share of a product's heat in a region (it goes to the off-grid heating
    node): 1 where the region has no gas network; else a region row beats an 'all' row."""
    if region in NO_GAS_REGIONS:
        return 1.0
    t = _heat_propane()
    return t.get((region, product), t.get(('all', product), 0.0))
PELLET_FUEL = {'heavy-fuel-oil': 'HFO', 'coal': 'Coal', 'coke': 'Coke', 'natural-gas': 'NG'}


# ── cached lookups into the technology exporter (its pandas filters are slow in loops) ──

@lru_cache(maxsize=None)
def _techs_at(t: str) -> tuple:
    return tuple(tx.technologies_at(t))


@lru_cache(maxsize=None)
def _base_arch(tech: str, t: str) -> tuple:
    return tuple(tx.base_archetype(tech, t))


@lru_cache(maxsize=None)
def _archs_at(t: str) -> tuple:
    return tuple(tx.archetypes_at(t))


@lru_cache(maxsize=None)
def _sec_for_cached(a: str, variant) -> tuple:
    return tuple(sorted(tx.sec_for(a, variant).items()))


def _sec_for(a: str, variant=None) -> dict:
    return dict(_sec_for_cached(a, variant))


@lru_cache(maxsize=None)
def _unit_factor(a: str, t: str) -> tuple:
    return tuple(tx.unit_factor(a, t))


def head(region: str) -> str:
    return st.branch(HEAD_T, region)


def _read(path) -> list[dict]:
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def in_region(n: dict, region: str) -> bool:
    regs = n['regions'].split(';')
    return 'all' in regs or region in regs


def _node(template: str) -> dict | None:
    return next((x for x in st.nodes(NAME) if x['branch'] == template), None)


def to_template(branch_name: str) -> str:
    return '<sector>.' + '.'.join(branch_name.split('.')[3:])


# ── activity ─────────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def activity() -> pd.DataFrame:
    import CIMS.data_processing.source.activity.mining as act
    return act.main().to_pandas()


@lru_cache(maxsize=None)
def route_series(region: str, route: str) -> pd.Series:
    a = activity()
    s = a[(a['Region'] == region) & (a['Route'] == route)].set_index('Year')['Value']
    return s.astype(float)


@lru_cache(maxsize=None)
def product_series(region: str, product: str) -> pd.Series:
    a = activity()
    s = a[(a['Region'] == region) & (a['Product'] == f'{P}.{product}')].groupby('Year')['Value'].sum()
    return s.astype(float)


def routes_of(product: str) -> list[str]:
    return [n['branch'] for n in st.nodes(NAME)
            if n['branch'].startswith(f'{P}.{product}.') and n['branch'].count('.') == f'{P}.{product}'.count('.') + 1]


@lru_cache(maxsize=None)
def present_routes(region: str) -> frozenset:
    a = activity()
    a = a[(a['Region'] == region) & (a['Year'].between(2000, 2050))]
    return frozenset(a.groupby('Route')['Value'].max().loc[lambda s: s > 0].index)


def present_products(region: str) -> list[str]:
    return [p for p in PRODUCTS if any(r.startswith(f'{P}.{p}.') for r in present_routes(region))]


def regions() -> list[str]:
    return sorted(set(activity()['Region']))


def route_share(region: str, route: str, year: int) -> float:
    product = route.rsplit('.', 1)[0].removeprefix(P + '.')
    tot = float(product_series(region, product).get(year, 0.0))
    return float(route_series(region, route).get(year, 0.0)) / tot if tot > 0 else 0.0


# ── provincial factors ───────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def _scales() -> dict[tuple[str, str, str], float]:
    return {(r['region'], r['archetype'], r['request']): float(r['factor']) for r in _read(SCALE_FILE)}


@lru_cache(maxsize=1)
def _year_scales() -> dict[tuple[str, str, str], tuple]:
    out: dict[tuple[str, str, str], list] = {}
    if SCALE_YEAR_FILE.exists():
        for r in _read(SCALE_YEAR_FILE):
            out.setdefault((r['region'], r['archetype'], r['request']), []).append((int(r['year']), float(r['factor'])))
    return {k: tuple(sorted(v)) for k, v in out.items()}


def year_path(region: str, archetype: str, node_template: str) -> tuple | None:
    """The (year, factor) anchors for a request whose factor changes by year, or None."""
    s = _year_scales()
    return s.get((region, archetype, node_template), s.get(('all', archetype, node_template)))


def _at(path: tuple, year: int) -> float:
    if year <= path[0][0]:
        return path[0][1]
    for (y0, f0), (y1, f1) in zip(path, path[1:]):
        if y0 <= year <= y1:
            return f0 + (f1 - f0) * (year - y0) / (y1 - y0)
    return path[-1][1]


def request_scale(region: str, archetype: str, node_template: str, year: int | None = None) -> float:
    """Factor on one archetype request; a region row beats an 'all' row. A request with a
    year path (mining-request-scale-year.csv) takes that year's factor too (2000's when no
    year is given)."""
    s = _scales()
    f = s.get((region, archetype, node_template), s.get(('all', archetype, node_template), 1.0))
    path = year_path(region, archetype, node_template)
    if path:
        f *= _at(path, 2000 if year is None else year)
    return f


@lru_cache(maxsize=1)
def _off_grid() -> list[dict]:
    return _read(OFF_GRID_FILE)


def off_grid(region: str, product: str) -> tuple[float, str]:
    """(share of the product's electricity made on site, generator fuel carrier)."""
    rows = [r for r in _off_grid() if r['region'] == region]
    every = [r for r in _off_grid() if r['region'] == 'all']
    # region and product, then region 'all' products, then an 'all' region row for the product (M33)
    hit = next((r for r in rows if r['product'] == f'{P}.{product}'), None) \
        or next((r for r in rows if r['product'] == 'all'), None) \
        or next((r for r in every if r['product'] == f'{P}.{product}'), None)
    return (float(hit['share']), hit['generator-fuel']) if hit else (0.0, 'diesel')


def genset_fuel_per_gj() -> float:
    """GJ of fuel per GJ of electricity from the genset archetype (its own fuel; the variants carry the same)."""
    return sum(q for c, q in tx.sec_by_carrier(GENSET).items() if c != 'electricity')


# ── which nodes a region has ─────────────────────────────────────────────────

def _usable(tech: str, region: str, node_template: str) -> bool:
    """False for technologies whose own carriers point at a node of this sector the region lacks."""
    a, c = _base_arch(tech, node_template)
    if region in NO_GAS_REGIONS and node_template.startswith(S + '.') \
            and _sec_for(a, c).get('natural-gas', 0.0) > 0:
        return False   # M40: no gas network, so no gas-fired technology at a service node
    for carrier in _sec_for(a, c):
        tgt = tx.carrier_target(carrier, a, region, head(region))
        if tgt is not None and tgt.startswith(head(region) + '.'):
            if to_template(tgt) not in reachable_base(region):
                return False
    return True


@lru_cache(maxsize=None)
def _own_requests(a: str, node_template: str, region: str, year: int | None = None) -> tuple:
    r = tx.service_requests_of(a)
    r = r[r['node'].str.startswith(HEAD_T + '.')
          & ((r['at-node'] == '') | (r['at-node'] == node_template))]
    out = []
    for n, q in zip(r['node'], r['quantity_f']):
        if pd.isna(q) or q == 0:
            continue
        f = request_scale(region, a, n, year)
        if f != 0 or year_path(region, a, n):
            if n == HEAT:
                # M40: the product's off-pipeline share of its heat goes to the off-grid node
                lp = heat_propane(_product_of(node_template), region) if '.product.' in (node_template or '') else \
                    (1.0 if region in NO_GAS_REGIONS else 0.0)
                if lp < 1.0:
                    out.append((HEAT, float(q) * f * (1.0 - lp)))
                if lp > 0.0:
                    out.append((HEAT_OG, float(q) * f * lp))
                continue
            out.append((n, float(q) * f))
    return tuple(out)


def _residual_targets(region: str) -> set[str]:
    out = {f'{S}.machine-drive.{k}' for k, v in MD_SPLIT.items() if v > 0}
    out |= {f'{S}.off-road-transport', HEAT_OG if region in NO_GAS_REGIONS else HEAT}
    if any(off_grid(region, p)[0] > 0 for p in present_products(region)):
        out.add(f'{S}.on-site-power')
    return out


@lru_cache(maxsize=None)
def _named_techs(t: str) -> frozenset:
    """Technologies the base-year shares, the estimated shares, or the derived shares name at a node."""
    names = {r['archetype'] for r in _base_rows() if r['branch'] == t}
    names |= set(_estimated().loc[_estimated()['node'] == t, 'technology'])
    if t == f'{S}.separation':
        names |= set(SEP_TECH.values())
    elif t == f'{S}.crystallization':
        names |= set(CRYST_TECH.values())
    elif t == PELLET:
        names |= {f'pellet-plant_induration_{c}' for c in PELLET_FUEL}
    elif t == f'{S}.on-site-power':
        names |= {f'{GENSET}_diesel', f'{GENSET}_natural-gas'}
    return frozenset(names)


@lru_cache(maxsize=None)
def reachable_base(region: str) -> frozenset:
    """Every node something in the region requests: walked from the present routes through
    the archetypes' own requests and their carriers to this sector's nodes (steam), plus the
    residual's targets (M6) and on-site power where a share is off grid (M8); ancestors too."""
    seen, todo = set(), list(present_routes(region)) + sorted(_residual_targets(region))
    while todo:
        t = todo.pop()
        if t in seen:
            continue
        seen.add(t)
        named = _named_techs(t)
        for tech, a, variant in _techs_at(t):
            # carriers into this sector's nodes (steam) count only for technologies the
            # stock or the estimates name, so a steam-turbine drive at a pump node does
            # not build a steam node everywhere
            if not named or tech in named:
                for carrier in _sec_for(a, variant):
                    tgt = tx.carrier_target(carrier, a, region, head(region))
                    if tgt is not None and tgt.startswith(head(region) + '.'):
                        todo.append(to_template(tgt))
            for child, _ in _own_requests(a, t, region):
                todo.append(child)
    out = set()
    for t in seen:
        parts = t.split('.')
        for i in range(2, len(parts) + 1):
            out.add('.'.join(parts[:i]))
    return frozenset(x for x in out if _node(x) is not None)


def has_node(template: str, region: str) -> bool:
    n = _node(template)
    return n is not None and in_region(n, region) and template in reachable_base(region)


@lru_cache(maxsize=None)
def archetypes(node_template: str, region: str) -> tuple:
    return tuple([t for t, _, _ in _techs_at(node_template) if _usable(t, region, node_template)])


# ── shares ───────────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def _base_rows() -> list[dict]:
    return [r for r in _read(BASE_SHARE_FILE) if r['sector'] == NAME]


@lru_cache(maxsize=1)
def _estimated() -> pd.DataFrame:
    return pd.read_csv(ESTIMATED_FILE, encoding='utf-8-sig')


def _norm(v: dict[str, float], node_template: str, region: str) -> dict[str, float]:
    usable = set(archetypes(node_template, region))
    v = {k: x for k, x in v.items() if k in usable and x > 0}
    t = sum(v.values())
    return {k: x / t for k, x in v.items()} if t > 0 else {}


def judged_estimated(node_template: str, region: str, year: int) -> dict[str, float]:
    return dict(_judged(node_template, region, year))


@lru_cache(maxsize=None)
def _judged(node_template: str, region: str, year: int) -> tuple:
    return tuple(sorted(_judged_calc(node_template, region, year).items()))


def _judged_calc(node_template: str, region: str, year: int) -> dict[str, float]:
    d = _estimated()
    d = d[d['node'] == node_template]
    own = d[d['region'] == region]
    d = own if len(own) else d[d['region'] == 'all']
    if d.empty:
        return {}
    anchors = sorted(int(c) for c in d.columns if c.isdigit())
    y = min(max(year, anchors[0]), anchors[-1])
    lo = max(a for a in anchors if a <= y)
    hi = min(a for a in anchors if a >= y)
    w = 0.0 if hi == lo else (y - lo) / (hi - lo)
    return _norm({r['technology']: float(r[str(lo)]) * (1 - w) + float(r[str(hi)]) * w for _, r in d.iterrows()},
                 node_template, region)


@lru_cache(maxsize=1)
def ceedc_national() -> pd.DataFrame:
    """CEEDC national energy, GJ, by year, NAICS, and CEEDC fuel code."""
    d = pd.read_csv(CEEDC_FILE, dtype={'naics': str})
    return d[d['fuel'].isin(CEEDC_FUEL)]


# provinces whose pellet plants burn the solid fuels (coke breeze, coal): StatCan 16-10-0030
# puts all metal-ore coke and coal in NL from 2019 (IOC, Labrador City; QC zero), and the
# 2018-19 step from coke to coal (9.4 PJ of coke, then 3.9 coke and 5.7 coal) keeps the total
# (Brad 2026-12-10)
PELLET_SOLID_REGIONS = ('NL',)
PELLET_SOLID = ('coal', 'coke')


def _pellet_output(region: str, year: int) -> float:
    y = min(max(year, 2000), 2100)
    return float(product_series(region, 'iron-ore').get(y, 0.0)) * request_scale(region, 'mine_iron-ore', PELLET, y)


def pellet_shares(year: int, region: str) -> dict[str, float]:
    """M9: the pellet plants' fuels from CEEDC iron ore mining's HFO, coal, coke, and gas.
    Coke and coal go to the PELLET_SOLID_REGIONS' plants (up to all of their fuel); the
    liquid and gas fuels fill the rest of their need and all of the other provinces'."""
    d = ceedc_national()
    y = min(max(year, 2000), CEEDC_LAST)
    v = d[(d['year'] == y) & (d['naics'] == '21221')].groupby('fuel')['value'].sum()
    fuel = {c: float(v.get(code, 0.0)) for c, code in PELLET_FUEL.items()}
    tot = sum(fuel.values())
    if tot <= 0:
        return {}
    solid = sum(fuel[c] for c in PELLET_SOLID) / tot
    out_all = sum(_pellet_output(r, year) for r in regions())
    out_solid = sum(_pellet_output(r, year) for r in PELLET_SOLID_REGIONS)
    s_reg = min(1.0, solid * out_all / out_solid) if out_solid > 0 else 0.0
    rest = {c: fuel[c] for c in fuel if c not in PELLET_SOLID}
    rest_tot = sum(rest.values())
    if region in PELLET_SOLID_REGIONS:
        w = {c: s_reg * fuel[c] / (solid * tot) for c in PELLET_SOLID if solid > 0}
        w.update({c: (1 - s_reg) * q / rest_tot for c, q in rest.items() if rest_tot > 0})
    else:
        left = solid * out_all - s_reg * out_solid   # solids the solid regions can't take
        others = out_all - out_solid
        x = min(1.0, left / others) if others > 0 and left > 0 else 0.0
        w = {c: x * fuel[c] / (solid * tot) for c in PELLET_SOLID if solid > 0}
        w.update({c: (1 - x) * q / rest_tot for c, q in rest.items() if rest_tot > 0})
    return _norm({f'pellet-plant_induration_{c}': q for c, q in w.items()}, PELLET, region)


def _flows_to(node_template: str, region: str, year: int, tech_of) -> dict[str, float]:
    """Derived shares at a shared node: each present route's flow to the node (production x
    route share x its request), filed under the technology tech_of(route, archetype) gives."""
    w: dict[str, float] = {}
    for route in present_routes(region):
        q = float(route_series(region, route).get(min(max(year, 2000), 2100), 0.0))
        if q <= 0:
            continue
        for a in _archs_at(route):
            for child, r in _own_requests(a, route, region, year):
                if child == node_template:
                    t = tech_of(route, a)
                    if t:
                        w[t] = w.get(t, 0.0) + q * r
    return _norm(w, node_template, region)


def _heat_gas_shares(region: str, year: int | None) -> dict[str, float]:
    """The heating node's gas heaters: judged estimates, else the base-year rows."""
    if year is not None:
        j = judged_estimated(HEAT, region, year)
        if j:
            return j
    rows = [r for r in _base_rows() if r['branch'] == HEAT]
    own = [r for r in rows if r['region'] == region] or [r for r in rows if r['region'] == 'all']
    return _norm({r['archetype']: float(r['value']) for r in own}, HEAT, region)


@lru_cache(maxsize=None)
def _residuals_cached(region: str, product: str) -> tuple:
    return tuple(sorted((y, tuple(sorted(v.items()))) for y, v in residuals(region, product, []).items()))


def derived_shares(node_template: str, region: str, year: int) -> dict[str, float]:
    return dict(_derived_shares(node_template, region, year))


@lru_cache(maxsize=None)
def _derived_shares(node_template: str, region: str, year: int) -> tuple:
    return tuple(sorted(_derived_shares_calc(node_template, region, year).items()))


def _derived_shares_calc(node_template: str, region: str, year: int) -> dict[str, float]:
    if node_template == f'{S}.separation':
        return _flows_to(node_template, region, year, lambda route, a: SEP_TECH.get(a))
    if node_template == f'{S}.crystallization':
        return _flows_to(node_template, region, year, lambda route, a: CRYST_TECH.get(route))
    if node_template == PELLET:
        return pellet_shares(year, region)
    if node_template == f'{S}.on-site-power':
        w: dict[str, float] = {}
        for p in present_products(region):
            s, fuel = off_grid(region, p)
            if s > 0:
                e = product_energy_bu(region, p, year).get('Electricity_offgrid', 0.0)
                e *= float(product_series(region, p).get(min(max(year, 2000), 2100), 0.0))
                k = f'{GENSET}_{fuel}'
                w[k] = w.get(k, 0.0) + e
        return _norm(w, node_template, region)
    return {}


def base_year_shares(node_template: str, region: str) -> dict[str, float]:
    return dict(_base_shares(node_template, region))


@lru_cache(maxsize=None)
def _base_shares(node_template: str, region: str) -> tuple:
    return tuple(sorted(_base_calc(node_template, region).items()))


def _base_calc(node_template: str, region: str) -> dict[str, float]:
    d = derived_shares(node_template, region, 2000)
    if d:
        return d
    rows = [r for r in _base_rows() if r['branch'] == node_template]
    own = [r for r in rows if r['region'] == region] or [r for r in rows if r['region'] == 'all']
    s = _norm({r['archetype']: float(r['value']) for r in own}, node_template, region)
    if not s:
        archs = archetypes(node_template, region)
        s = {archs[0]: 1.0} if archs else {}
    return s


def shares_in(node_template: str, region: str, year: int | None) -> dict[str, float]:
    if year is not None:
        return derived_shares(node_template, region, year) or judged_estimated(node_template, region, year) \
            or base_year_shares(node_template, region)
    return base_year_shares(node_template, region)


# ── bottom-up energy ─────────────────────────────────────────────────────────

def node_energy(node_template: str, region: str, year: int | None = None, depth: int = 0,
                ctx: str | None = None) -> dict[str, float]:
    """GJ by CIMS fuel per unit of a Tech Compete node, at the year's shares, through the
    node's requests to this sector's nodes and its carriers into them (steam)."""
    return dict(_node_energy(node_template, region, year, depth, ctx))


@lru_cache(maxsize=None)
def _node_energy(node_template: str, region: str, year: int | None, depth: int, ctx: str | None = None) -> tuple:
    """ctx: the product whose route the traversal came from; at the heating node it picks that
    product's own separator (SEP_BY_PRODUCT); heating splits at the request (M40)."""
    out: dict[str, float] = {}
    if depth > 8:
        return ()
    if node_template == SEP and ctx in SEP_BY_PRODUCT:
        # M31: a product's ore goes through its own separator, not the node's blend (diamond
        # ore in ON and QC had taken the metal mines' flotation, 0.5 GJ/t of electricity)
        sh = {SEP_BY_PRODUCT[ctx]: 1.0}
    else:
        sh = shares_in(node_template, region, year)
    for tech, s in sh.items():
        a, variant = _base_arch(tech, node_template)
        k, _ = _unit_factor(a, node_template)
        own = request_scale(region, a, OWN, year)
        for carrier, q in _sec_for(a, variant).items():
            q *= own * request_scale(region, a, f'{OWN}:{carrier}', year)
            tgt = tx.carrier_target(carrier, a, region, head(region))
            if tgt is not None and tgt.startswith(head(region) + '.'):
                child = to_template(tgt)
                if has_node(child, region):
                    for f, e in node_energy(child, region, year, depth + 1, ctx).items():
                        out[f] = out.get(f, 0.0) + s * q / k * e
                continue
            f = CARRIER_FUEL.get(carrier)
            if f:
                out[f] = out.get(f, 0.0) + s * q / k
        for child, q in _own_requests(a, node_template, region, year):
            if has_node(child, region):
                for f, e in node_energy(child, region, year, depth + 1, ctx).items():
                    out[f] = out.get(f, 0.0) + s * q / k * e
    return tuple(sorted(out.items()))


@lru_cache(maxsize=None)
def _route_energy(region: str, route: str, year: int) -> tuple:
    return tuple(sorted(node_energy(route, region, year, ctx=_product_of(route)).items()))


def _product_of(route: str) -> str:
    return route.split('.product.', 1)[1].split('.')[0]


@lru_cache(maxsize=None)
def product_energy_bu_cached(region: str, product: str, year: int) -> tuple:
    """GJ by fuel per product unit, at the year's route split and shares, with the
    off-grid electricity made by the gensets (M8). 'Electricity_offgrid' records the GJ of
    electricity made on site (not a fuel)."""
    y = min(max(year, 2000), LAST_DATA_YEAR)
    out: dict[str, float] = {}
    for route in routes_of(product):
        sh = route_share(region, route, max(year, 2000))
        if sh <= 0 or route not in present_routes(region):
            continue
        for f, e in _route_energy(region, route, y):
            out[f] = out.get(f, 0.0) + sh * e
    s, fuel = off_grid(region, product)
    if s > 0 and out.get('Electricity', 0.0) > 0:
        e = out['Electricity'] * s
        out['Electricity'] -= e
        f = CARRIER_FUEL[fuel]
        out[f] = out.get(f, 0.0) + e * genset_fuel_per_gj()
        out['Electricity_offgrid'] = e
    return tuple(sorted(out.items()))


def product_energy_bu(region: str, product: str, year: int) -> dict[str, float]:
    return dict(product_energy_bu_cached(region, product, year))


# ── CEEDC energy split (M5) ──────────────────────────────────────────────────

@lru_cache(maxsize=1)
def ceedc_groups() -> pd.DataFrame:
    """CEEDC national energy, GJ, by year, group, and CIMS fuel."""
    d = ceedc_national().copy()
    code_group = {c: g for g, (_, codes) in GROUPS.items() for c in codes}
    d['group'] = d['naics'].map(code_group)
    d = d.dropna(subset=['group'])
    d['fuel'] = d['fuel'].map(CEEDC_FUEL)
    return d.groupby(['year', 'group', 'fuel'], as_index=False)['value'].sum()


@lru_cache(maxsize=1)
def split_energy() -> pd.DataFrame:
    """M5: GJ by region, product, year, and CIMS fuel (2000-2100). Each group's national
    energy by fuel goes to the (region, product) pairs by the archetypes' use of that fuel x
    production; fuels the archetypes do not use, by their total energy x production. After
    CEEDC's last year: that year's energy x the growth of the group's bottom-up energy at
    that year's intensities."""
    nat = ceedc_groups()
    regs = regions()
    rows = []
    for g, (prods, _) in GROUPS.items():
        pairs = [(r, p) for r in regs for p in prods if p in present_products(r)]
        if not pairs:
            continue
        for y in MODEL_YEARS:
            ny = min(y, CEEDC_LAST)
            fuels = nat[(nat['year'] == ny) & (nat['group'] == g)].set_index('fuel')['value']
            bu = {rp: product_energy_bu(rp[0], rp[1], ny) for rp in pairs}
            prod_ref = {rp: float(product_series(*rp).get(ny, 0.0)) for rp in pairs}
            prod_now = {rp: float(product_series(*rp).get(y, 0.0)) for rp in pairs}
            tot = lambda b: sum(v for k, v in b.items() if k != 'Electricity_offgrid')
            ref_w = sum(tot(bu[rp]) * prod_ref[rp] for rp in pairs)
            now_w = sum(tot(bu[rp]) * prod_now[rp] for rp in pairs)
            scale = now_w / ref_w if ref_w > 0 else 0.0
            for f, v in fuels.items():
                v = float(v) * scale
                if v <= 0:
                    continue
                w = {rp: bu[rp].get(f, 0.0) * prod_now[rp] for rp in pairs}
                if sum(w.values()) <= 0:
                    w = {rp: tot(bu[rp]) * prod_now[rp] for rp in pairs}
                if sum(w.values()) <= 0:
                    w = {rp: prod_now[rp] for rp in pairs}
                wt = sum(w.values())
                if wt <= 0:
                    continue
                for rp, wr in w.items():
                    if wr > 0:
                        rows.append((rp[0], rp[1], y, f, v * wr / wt))
    return pd.DataFrame(rows, columns=['Region', 'product', 'Year', 'fuel', 'Value'])


def ceedc_energy(d: pd.DataFrame) -> pd.DataFrame:
    """Replace the Mining rows of a cer_resd_demand frame with the M5 split (summed over
    products), in the frame's columns. The diesel pool is split by each province's own CER
    mix of diesel, biodiesel, and renewable diesel; fuels CEEDC does not report (lubricants,
    kerosene) keep their CER rows."""
    d = d.copy()
    d['Value'] = pd.to_numeric(d['Value'], errors='coerce').fillna(0.0)
    mine = d['Node'] == '.Mining'
    ceedc_fuels = set(CEEDC_FUEL.values()) | DIESEL_FUELS
    keep = mine & ~d['Variable'].isin(ceedc_fuels)
    blend = d[mine & d['Variable'].isin(DIESEL_FUELS)].groupby(['Region', 'Year', 'Variable'])['Value'].sum()
    template = d[mine].iloc[0]
    years = set(d.loc[mine, 'Year'].astype(int))
    e = split_energy()
    e = e[e['Year'].isin(years)].groupby(['Region', 'Year', 'fuel'], as_index=False)['Value'].sum()
    rows = []
    for r in e.itertuples():
        parts = [(r.fuel, 1.0)]
        if r.fuel == 'Diesel':
            try:
                mix = blend.loc[(r.Region, r.Year)]
                mix = mix[mix > 0]
                if len(mix) and mix.sum() > 0:
                    parts = list((mix / mix.sum()).items())
            except KeyError:
                pass
        for var, share in parts:
            row = template.copy()
            row['Region'], row['Year'], row['Variable'], row['Value'] = r.Region, r.Year, var, r.Value * share
            if 'Source' in row.index:
                row['Source'] = ('CEEDC NAICS 2122-2123 national energy by fuel and NAICS group, split by the '
                                 'archetypes\' use x production (mining build, M5)')
            rows.append(row)
    return pd.concat([d[~mine], d[keep], pd.DataFrame(rows)], ignore_index=True)


def product_targets(region: str, product: str) -> dict[int, dict[str, float]]:
    e = split_energy()
    e = e[(e['Region'] == region) & (e['product'] == product)]
    out: dict[int, dict[str, float]] = {}
    for r in e.itertuples():
        out.setdefault(int(r.Year), {})[r.fuel] = out.get(int(r.Year), {}).get(r.fuel, 0.0) + r.Value
    return out


# ── residual (M6) ────────────────────────────────────────────────────────────

def _smoothed(series: dict[int, float], year: int) -> float | None:
    if year > LAST_DATA_YEAR:
        vals = [series[y] for y in HELD if y in series]
    else:
        vals = [series[y] for y in range(year - SMOOTH // 2, year + SMOOTH // 2 + 1)
                if 2000 <= y <= LAST_DATA_YEAR and y in series]
    return sum(vals) / len(vals) if vals else None


def residuals(region: str, product: str, log: list) -> dict[int, dict[str, float]]:
    """Residual GJ per product unit by fuel and model year (M6; no clipping, as C11)."""
    prod = product_series(region, product)
    tg = product_targets(region, product)
    per_u: dict[str, dict[int, float]] = {}
    for y in range(2000, LAST_DATA_YEAR + 1):
        p = float(prod.get(y, 0.0))
        if p <= 0 or y not in tg:
            continue
        bu = {k: v for k, v in product_energy_bu(region, product, y).items() if k != 'Electricity_offgrid'}
        tgt = {f: v / p for f, v in tg[y].items() if v > 0}
        T, B = sum(tgt.values()), sum(bu.values())
        room = T - B
        if room < 0:
            log.append((f'{region} {product}', f'{y}: the archetypes use {B:.4g} GJ/unit, more than the target '
                                               f'{T:.4g}; no residual'))
            room = 0.0
        for f, v in tgt.items():
            per_u.setdefault(f, {})[y] = room * v / T if T > 0 else 0.0
            used = bu.get(f, 0.0) + per_u[f][y]
            if abs(used / v - 1) > 0.25:
                log.append((f'{region} {product}', f'{y} {f}: modelled {used:.4g} GJ/unit vs target {v:.4g} '
                                                   f'({used / v - 1:+.0%}); left to the share fits'))
    out: dict[int, dict[str, float]] = {}
    last = None
    for y in MODEL_YEARS:
        vals = {f: _smoothed(s, y) for f, s in per_u.items()}
        vals = {f: v for f, v in vals.items() if v is not None}
        if not vals and last is not None:
            vals = last
        out[y] = vals
        last = vals or last
    return out


@lru_cache(maxsize=None)
def fuel_node(fuel: str, region: str) -> str:
    from CIMS.data_processing.model import fuel_blend as fb
    from CIMS.data_processing.utils.calibration_helpers import fuel_target
    mkt = fb.market(DISPLAY)
    if fuel == 'Natural Gas':
        return fb.node(region, mkt, 'pipeline-gas')
    if fuel in DIESEL_FUELS:
        return fb.node(region, mkt, 'diesel')
    if fuel in GASOLINE_FUELS:
        return fb.node(region, mkt, 'gasoline')
    return fuel_target(region, fuel)


# ── model-file rows ──────────────────────────────────────────────────────────

def product_request_rows(region: str, log: list) -> list[dict]:
    out = []
    b = f'{head(region)}.product'
    for p in present_products(region):
        pb = f'{b}.{p}'
        unit = _node(f'{P}.{p}')['service-unit']
        for y, v in product_series(region, p).items():
            if 2000 <= int(y) <= 2100:
                out.append(st.row(b, region, SECTOR, 'service_request', v, service='product', target=pb, unit=unit,
                                  year=int(y), source='source/activity/mining.py (M4; placeholder until StatCan 16-10-0022 is added)'))
        for route in routes_of(p):
            if route not in present_routes(region):
                continue
            for y in range(2000, 2101):
                out.append(st.row(pb, region, SECTOR, 'service_request', route_share(region, route, y), service=p,
                                  target=st.branch(route, region), unit=unit, year=y,
                                  source='source/activity/mining.py route split (config/activity-share/mining-route-split.csv)'))
        out += _residual_rows(region, p, pb, log)
    return out


def _per_unit(node_template: str, region: str, year: int, fuel: str) -> float:
    return node_energy(node_template, region, year).get(fuel, 0.0)


def _residual_rows(region: str, product: str, pb: str, log: list) -> list[dict]:
    out = []
    s_off, _ = off_grid(region, product)
    md_tot = sum(MD_SPLIT.values())
    cache: dict[int, dict] = {}
    per_year: dict[int, dict] = {}
    for y, res in residuals(region, product, log).items():
        yy = min(y, LAST_DATA_YEAR)
        if yy not in cache:
            cache[yy] = {
                'md': {k: _per_unit(f'{S}.machine-drive.{k}', region, yy, 'Electricity') for k in MD_SPLIT},
                'road': _per_unit(f'{S}.off-road-transport', region, yy, 'Diesel'),
                'heat': node_energy(HEAT, region, yy).get('Natural Gas', 0.0) if region not in NO_GAS_REGIONS
                        else sum(node_energy(HEAT_OG, region, yy).get(k, 0.0) for k in ('LPG', 'Diesel')),
            }
        c = cache[yy]
        by: dict[str, tuple[float, str, str]] = {}

        def add(t, q, unit, why):
            prev = by.get(t, (0.0, unit, why))[0]
            by[t] = (prev + q, unit, why)
        for f, q in res.items():
            if q <= 0:
                continue
            if f == 'Electricity':
                for k, sh in MD_SPLIT.items():
                    if sh > 0 and c['md'].get(k):
                        add(f'{head(region)}.service.machine-drive.{k}', q * MD_SHARE * sh / md_tot / c['md'][k],
                            _node(f'{S}.machine-drive.{k}')['service-unit'],
                            'CEEDC electricity beyond the archetypes x BCS 2007 metal-mining shares (M6)')
                direct = q * (1 - MD_SHARE)
                add(fuel_node('Electricity', region), direct * (1 - s_off), 'GJ', 'CEEDC electricity beyond the archetypes: other uses (M6)')
                if s_off > 0:
                    add(f'{head(region)}.service.on-site-power', direct * s_off, 'GJ electricity',
                        'CEEDC electricity beyond the archetypes: other uses, made off grid (M6, M8)')
            elif f == 'Diesel' and c['road'] > 0:
                add(f'{head(region)}.service.off-road-transport', q / c['road'], 'GJ mobile work',
                    'CEEDC diesel beyond the archetypes, as mobile work (M6)')
            elif f == 'Natural Gas' and c['heat'] > 0:
                if region in NO_GAS_REGIONS:
                    add(st.branch(HEAT_OG, region), q / c['heat'], 'GJ heat',
                        'CEEDC natural gas beyond the archetypes, as off-grid heat: no gas network here (M6, M40)')
                else:
                    add(f'{head(region)}.service.hvac.heating', q / c['heat'], 'GJ heat',
                        'CEEDC natural gas beyond the archetypes, as mine air and building heat (M6)')
            else:
                add(fuel_node(f, region), q, 'GJ', f'CEEDC {f} beyond the archetypes (M6)')
        per_year[y] = by
    # every target in every year, zeros included: a year with no residual (the archetypes over
    # the target) must say 0, or the model fills it from the other years' rows (M43)
    targets = {}
    for by in per_year.values():
        for t, (q, unit, why) in by.items():
            if q > 0:
                targets.setdefault(t, (unit, why))
    for y, by in per_year.items():
        for t, (unit, why) in targets.items():
            q = max(by.get(t, (0.0,))[0], 0.0)
            out.append(st.row(pb, region, SECTOR, 'service_request', q, service=product, target=t, unit=unit,
                              year=y, source=f'{why}; 3-yr centred mean, 2020-24 mean after 2024'))
    return out


@lru_cache(maxsize=1)
def _feedstock() -> pd.DataFrame:
    import CIMS.data_processing.source.cer.cer_resd_demand as cer
    return cer.load_feedstock_demand()


def feedstock_rows(region: str, log: list) -> list[dict]:
    """Lubricants (CER vFsDmd, 2018-22 mean) by product: split by the products' modelled
    energy, per product unit (IA27 shape; no supply-and-use split for mining yet)."""
    from CIMS.data_processing.utils.calibration_helpers import fuel_target
    f = _feedstock()
    f = f[(f['Node'] == '.Mining') & (f['Region'] == region) & f['Year'].between(2018, 2022)]
    if f.empty:
        return []
    e = split_energy()
    e = e[(e['Region'] == region) & e['Year'].between(2018, 2022)].groupby('product')['Value'].sum()
    out = []
    for feed, v in (f.groupby('Variable')['Value'].sum() / 5).items():
        if v <= 0 or e.sum() <= 0:
            continue
        for p, ep in e.items():
            prod = product_series(region, p)
            pm = float(prod[(prod.index >= 2018) & (prod.index <= 2022)].mean()) if len(prod) else 0.0
            if pm <= 0:
                continue
            out.append(st.row(f'{head(region)}.product.{p}', region, SECTOR, 'service_request', v * ep / e.sum() / pm,
                              service=p, target=fuel_target(region, feed), unit='GJ',
                              source='CER vFsDmd 2018-22 mean, split by the products\' modelled energy (IA27 shape, mining build)'))
    return out


def tech_rows(region: str, log: list) -> list[dict]:
    out = []
    fracs = offgrid_fractions(region)
    on_site = f'{head(region)}.service.on-site-power'
    grid = fuel_node('Electricity', region)
    for n in st.nodes(NAME):
        if n['competition'] != 'Tech Compete' or not has_node(n['branch'], region):
            continue
        shares = base_year_shares(n['branch'], region)
        rows = tx.tech_rows(n['branch'], region, SECTOR, head(region), market_share_2000=shares, log=log)
        keep = set(archetypes(n['branch'], region))
        for a in sorted({r['Technology'] for r in rows} - keep):
            log.append((a, f'{region}: requests a node mining does not have here; left out at {n["branch"]}'))
        rows = [r for r in rows if r['Technology'] in keep]
        kept = []
        for r in rows:
            if r['Parameter'] == 'service_request' and r['Target'].startswith(head(region) + '.'):
                t = to_template(r['Target'])
                ba = _base_arch(r['Technology'], n['branch'])[0]
                parts = [(t, 1.0, r)]
                if t == HEAT:
                    # M40: the off-pipeline share of a route's heat goes to the off-grid node
                    lp = heat_propane(_product_of(n['branch']), region) if '.product.' in n['branch'] \
                        else (1.0 if region in NO_GAS_REGIONS else 0.0)
                    parts = []
                    if lp < 1.0:
                        parts.append((HEAT, 1.0 - lp, r))
                    if lp > 0.0:
                        r2 = dict(r)
                        r2['Target'] = st.branch(HEAT_OG, region)
                        r2['Source'] += f'; x {lp:.3g} off-grid heating (mining-heat-propane-share.csv, M40)'
                        parts.append((HEAT_OG, lp, r2))
                    if lp < 1.0 and lp > 0.0:
                        r['Source'] += f'; x {1 - lp:.3g} on the gas network (M40)'
                for tt, w, rr in parts:
                    if not has_node(tt, region):
                        log.append((rr['Technology'], f'{region}: request to {tt} dropped (node not built here)'))
                        continue
                    path = year_path(region, ba, t)
                    if path:
                        # one row a year: the factor changes by year (mining-request-scale-year.csv)
                        v0 = float(rr['Value']) * w
                        for y in MODEL_YEARS:
                            ry = dict(rr)
                            ry['Year'], ry['Value'] = str(y), str(v0 * request_scale(region, ba, t, y))
                            ry['Source'] += '; x yearly factor (config/activity-share/mining-request-scale-year.csv)'
                            kept.append(ry)
                        continue
                    f = request_scale(region, ba, t) * w
                    if f == 0:
                        continue
                    if f != 1.0:
                        rr['Value'] = str(float(rr['Value']) * f)
                        if request_scale(region, ba, t) != 1.0:
                            rr['Source'] += f'; x {request_scale(region, ba, t)} (config/activity-share/mining-request-scale.csv)'
                    kept.append(rr)
                continue
            elif r['Parameter'] == 'service_request' and 'specific-energy-consumption[' in r['Source']:
                # the archetype's own energy, scaled by region (request 'own', M32)
                ba = _base_arch(r['Technology'], n['branch'])[0]
                carrier = r['Source'].split('specific-energy-consumption[', 1)[1].split(']', 1)[0]
                f = request_scale(region, ba, OWN) * request_scale(region, ba, f'{OWN}:{carrier}')
                if f == 0:
                    continue
                if f != 1.0:
                    r['Value'] = str(float(r['Value']) * f)
                    r['Source'] += f'; x {f} own energy (config/activity-share/mining-request-scale.csv)'
            fr = fracs.get(n['branch'])
            if (fr and r['Parameter'] == 'service_request' and r['Target'] == grid
                    and n['branch'] not in NO_OFFGRID_REROUTE and float(r['Value']) > 0):
                # M40: this node's own off-grid share of its electricity, by year: the share of
                # its electricity that goes to products made off grid (offgrid_fractions)
                v = float(r['Value'])
                for y in MODEL_YEARS:
                    fy = fr[min(y, LAST_DATA_YEAR)]
                    for tgt, val, unit, why in ((grid, v * (1 - fy), r['Unit'], f'x {1 - fy:.3g} on the grid'),
                                                (on_site, v * fy, 'GJ electricity', f'x {fy:.3g} made off grid')):
                        ry = dict(r)
                        ry['Target'], ry['Value'], ry['Unit'], ry['Year'] = tgt, str(val), unit, str(y)
                        ry['Source'] += f'; {why} (node share, mining-off-grid-share.csv, M8, M40)'
                        kept.append(ry)
                continue
            kept.append(r)
        out += kept
    return out


def _elec_nodes(node_template: str, region: str, year: int, depth: int = 0, ctx: str | None = None) -> dict[str, float]:
    """GJ of grid electricity drawn at each node of this sector per unit of a node, through
    its technologies' requests (the electricity part of node_energy, kept by node)."""
    return dict(_elec_nodes_c(node_template, region, year, depth, ctx))


@lru_cache(maxsize=None)
def _elec_nodes_c(node_template: str, region: str, year: int, depth: int, ctx: str | None) -> tuple:
    out: dict[str, float] = {}
    if depth > 8:
        return ()
    sh = {SEP_BY_PRODUCT[ctx]: 1.0} if node_template == SEP and ctx in SEP_BY_PRODUCT \
        else shares_in(node_template, region, year)
    for tech, s in sh.items():
        a, variant = _base_arch(tech, node_template)
        k, _ = _unit_factor(a, node_template)
        own = request_scale(region, a, OWN, year)
        for carrier, q in _sec_for(a, variant).items():
            q *= own * request_scale(region, a, f'{OWN}:{carrier}', year)
            tgt = tx.carrier_target(carrier, a, region, head(region))
            if tgt is not None and tgt.startswith(head(region) + '.'):
                child = to_template(tgt)
                if has_node(child, region):
                    for nn, e in _elec_nodes(child, region, year, depth + 1, ctx).items():
                        out[nn] = out.get(nn, 0.0) + s * q / k * e
                continue
            if carrier == 'electricity':
                out[node_template] = out.get(node_template, 0.0) + s * q / k
        for child, q in _own_requests(a, node_template, region, year):
            if has_node(child, region):
                for nn, e in _elec_nodes(child, region, year, depth + 1, ctx).items():
                    out[nn] = out.get(nn, 0.0) + s * q / k * e
    return tuple(sorted(out.items()))


@lru_cache(maxsize=None)
def offgrid_fractions(region: str) -> dict[str, dict[int, float]]:
    """M40: each node's off-grid share of its grid electricity by year, 2000-2024: the
    electricity it draws for each product (routes and the product's residual services) times
    that product's off-grid share, over all it draws. Replaces one regional average (M8),
    which put Voisey's Bay's diesel on Labrador's iron ore mines."""
    md_tot = sum(MD_SPLIT.values())
    num: dict[str, dict[int, float]] = {}
    den: dict[str, dict[int, float]] = {}
    if not any(off_grid(region, p)[0] > 0 for p in present_products(region)):
        return {}
    for p in present_products(region):
        s_p, _ = off_grid(region, p)
        res = dict(_residuals_cached(region, p))
        for y in range(2000, LAST_DATA_YEAR + 1):
            qp = float(product_series(region, p).get(y, 0.0))
            if qp <= 0:
                continue
            e: dict[str, float] = {}
            for route in routes_of(p):
                sh = route_share(region, route, y)
                if sh <= 0 or route not in present_routes(region):
                    continue
                for nn, v in _elec_nodes(route, region, y, ctx=p).items():
                    e[nn] = e.get(nn, 0.0) + sh * v
            r = dict(res.get(y, ()))
            q_el = r.get('Electricity', 0.0)
            for k, shk in MD_SPLIT.items():
                node = f'{S}.machine-drive.{k}'
                per = _per_unit(node, region, y, 'Electricity')
                if shk > 0 and per and q_el > 0 and has_node(node, region):
                    units = q_el * MD_SHARE * shk / md_tot / per
                    for nn, v in _elec_nodes(node, region, y).items():
                        e[nn] = e.get(nn, 0.0) + units * v
            for nn, v in e.items():
                num.setdefault(nn, {})[y] = num.get(nn, {}).get(y, 0.0) + qp * v * s_p
                den.setdefault(nn, {})[y] = den.get(nn, {}).get(y, 0.0) + qp * v
    out: dict[str, dict[int, float]] = {}
    for nn, d in den.items():
        fr, last = {}, 0.0
        for y in range(2000, LAST_DATA_YEAR + 1):
            if d.get(y, 0.0) > 0:
                last = num[nn].get(y, 0.0) / d[y]
            fr[y] = last
        if any(v > 0 for v in fr.values()):
            out[nn] = fr
    return out


@lru_cache(maxsize=None)
def regional_off_grid(region: str) -> float:
    """Electricity-weighted off-grid share for the technologies' own electricity (M8), 2015-19."""
    num = den = 0.0
    for p in present_products(region):
        s, _ = off_grid(region, p)
        for y in range(2015, 2020):
            bu = product_energy_bu(region, p, y)
            e = (bu.get('Electricity', 0.0) + bu.get('Electricity_offgrid', 0.0)) * float(product_series(region, p).get(y, 0.0))
            num += s * e
            den += e
    return num / den if den > 0 else 0.0


def estimated_share_rows(regions_, years=range(2000, 2025)) -> pl.DataFrame:
    """estimated_market_share_total: judged (mining-estimated-share.csv) and derived (M9, M12)."""
    rows = []
    judged = set(_estimated()['node'])
    derived = {f'{S}.separation', f'{S}.crystallization', PELLET, f'{S}.on-site-power'}
    for region in regions_:
        for t in sorted(judged | derived):
            if not has_node(t, region):
                continue
            techs = archetypes(t, region)
            for y in years:
                sh = derived_shares(t, region, y) if t in derived else (derived_shares(t, region, y)
                                                                         or judged_estimated(t, region, y))
                if not sh:
                    continue
                src = ('Estimate: derived from the product flows and CEEDC fuels (M9, M12)' if t in derived
                       else 'Estimate: config/activity-share/mining-estimated-share.csv (judgement)')
                for tech in techs:
                    a, _ = _base_arch(tech, t)
                    if tx.first_year(a) > y:
                        continue
                    rows.append(st.row(st.branch(t, region), region, SECTOR, 'estimated_market_share_total',
                                       sh.get(tech, 0.0), service=t.rsplit('.', 1)[-1], technology=tech,
                                       unit='%', year=y, source=src))
    return pl.DataFrame(rows, schema={c: pl.Utf8 for c in st.OUTPUT_COLS})


def node_rows(region: str) -> list[dict]:
    """structure.node_rows, for the nodes the region has."""
    return [r for r in st.node_rows(NAME, SECTOR, region) if has_node(to_template(r['Branch']), region)]


def prune(rows: list[dict], region: str, log: list) -> list[dict]:
    """Drop Tech Compete nodes nothing requests in the region (a residual target with no
    residual there, say), with their rows, until none is left; then Fixed Ratio parents
    with no child left."""
    rows = list(rows)
    while True:
        comp = {r['Branch']: r['Value'] for r in rows if r['Parameter'] == 'competition'}
        req = {r['Target'] for r in rows if r['Parameter'] == 'service_request' and r['Target']}
        req.add(head(region))
        drop = {b for b, c in comp.items() if c == 'Tech Compete' and b not in req}
        if not drop:
            break
        for b in sorted(drop):
            log.append((region, f'{to_template(b)} built but not requested; left out'))
        rows = [r for r in rows if r['Branch'] not in drop]
    comp = {r['Branch']: r['Value'] for r in rows if r['Parameter'] == 'competition'}
    keep_parent = {b for b in comp if any(o.startswith(b + '.') for o in comp)}
    drop = {b for b, c in comp.items() if c == 'Fixed Ratio' and b not in keep_parent
            and b not in {r['Target'] for r in rows if r['Parameter'] == 'service_request'}}
    return [r for r in rows if r['Branch'] not in drop]


# ── one region's model rows: the single definition of what is built ─────────

def region_rows(region: str, log: list) -> list[dict]:
    """Every mining row of one region's model file except the price multipliers, pruned.

    mining_model_inputs writes these; built_branches reads the node list from the same
    call, so the calibration files can never name a node the model files lack (M45)."""
    rows = [st.row(f'CIMS.CAN.{region}', region, SECTOR, 'service_request', 1.0, type_='Region',
                   target=head(region), unit='sector',
                   source='M13: the region requests the mining head at 1; the products carry their own units')]
    rows += node_rows(region)
    rows.append(st.row(head(region), region, SECTOR, 'service_request', 1.0, type_='Sector',
                       target=f'{head(region)}.product', unit='sector', source='M13'))
    rows += product_request_rows(region, log)
    rows += feedstock_rows(region, log)
    rows += tech_rows(region, log)
    return prune(rows, region, log)


@lru_cache(maxsize=None)
def built_branches(region: str) -> frozenset:
    """Branches the region's model file has (region_rows), for the calibration files."""
    return frozenset(r['Branch'] for r in region_rows(region, []))
