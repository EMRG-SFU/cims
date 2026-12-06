"""
Coal mining on the new CIMS hierarchy (Phase 3a, coal mining plan; Brad 2026-12-04).

Used by sector/coal_mining_model_inputs.py and sector/coal_mining_calibration.py when
config/mapping/sector.csv sets Coal Mining to ``structure-source = hierarchy``.

Structure (config/model-structure/hierarchy-node.csv; units t of marketable coal):

    coal-mining (Sector)                        requested by the region: production (kt x 1000)
      product (Fixed Ratio)
        raw-product -> extraction (Tech Compete)          detailed chain: AB, BC, SK (C1)
        size-reduced-product -> crushing (Tech Compete)
        coal-preparation -> washing, drying, tailings     AB and BC: the metallurgical share
        simplified-extraction (Tech Compete)              NB and NS: whole mines (C1)
        raw-product.mine-methane (Tech Compete, t CH4)    requested by the extraction archetypes
      service: mine-haulage, off-road-transport (requested by the extraction archetypes),
        machine-drive.{compressed-air, fans-and-blowers, materials-handling,
        materials-processing, pumps}, hvac.{heating, cooling}, lighting

Ratios: config/activity-share/coal-mining-chain.csv (legacy fixed data); the product
node requests coal preparation at the province's metallurgical share by year
(source/activity/coal_mining.py), and HVAC and lighting per tonne from the legacy
fixed data (C2; 1.4 GJ per kt each; lighting restated in Mlm-h at T12 efficacy).

Residual energy (C2). The archetypes give energy per tonne bottom up. At the 2000
stock shares, the build works out each province's energy per tonne by fuel, and the
product node requests what the CER sector energy has beyond it:
  * electricity: on the machine-drive nodes, split by the BCS 2007 coal-mining
    end-use shares (reference/machine-drive-share.csv: fans 22.9%, materials
    processing 51.4%, materials handling 15.8%, compressed air 0.8%), and directly
    for the rest (lighting, controls, and other uses, 9.1%);
  * other fuels: directly, natural gas, diesel, and gasoline through the regional
    industrial blend nodes (IA26).
  A fuel the archetypes already use more of than the CER target gets no residual
  (results/logs/coal-mining_hierarchy-build.csv lists them). By year: a centred
  3-year mean of the residual per tonne through 2024, then the 2020-24 mean.

Energy data stay on the CER demand files (energy-source = cer): StatCan RESD and NRCan
CEUD have no coal-mining split (IA29 open for coal). AB and SK use BC's energy per
tonne by fuel (proxy_cer; drying fuels by the metallurgical share), since their CER
energy is about a tenth of BC's per tonne (Brad 2026-12-05, fix 1).

Provincial request factors (config/activity-share/coal-mining-request-scale.csv)
scale an archetype's request to a node in one province: open-pit haulage is 6 t moved
per t coal in AB and 3 t in SK, against the database's 10 (fix 2).
"""
from __future__ import annotations

import csv
from functools import lru_cache

import pandas as pd
import polars as pl

from CIMS.data_processing.common import paths
from CIMS.data_processing.model import structure as st
from CIMS.data_processing.utils import techdb_export as tx

DISPLAY = 'Coal Mining'
NAME = SECTOR = 'coal-mining'
HEAD_T = st.head_template(NAME)
CHAIN_FILE = paths.CONFIG / 'activity-share' / 'coal-mining-chain.csv'
SCALE_FILE = paths.CONFIG / 'activity-share' / 'coal-mining-request-scale.csv'
# CER energy per tonne in AB and SK is about a tenth of BC's and far below what the
# mines' equipment uses, so their energy is BC's per tonne by fuel, year by year
# (Brad 2026-12-05, fix 1). Drying fuels follow the metallurgical share (thermal
# dryers serve washed metallurgical coal).
PROXY_REGIONS = {'AB': 'BC', 'SK': 'BC'}
DRYING_FUELS = {'Natural Gas', 'Thermal Coal'}
BASE_SHARE_FILE = paths.CONFIG / 'model-parameter' / 'industrial-base-year-share.csv'
DETAILED, SIMPLIFIED, MET_REGIONS = ('AB', 'BC', 'SK'), ('NB', 'NS'), ('AB', 'BC')
LAST_DATA_YEAR = 2024
SMOOTH = 3
HELD = range(2020, 2025)
MODEL_YEARS = range(2000, 2101)
# legacy fixed data: Coal -> HVAC and Coal -> Lighting, 1.396649 GJ per kt each
LEGACY_GJ_PER_T = 1.396649 / 1000
HVAC_SPLIT = {'hvac.heating': 0.95, 'hvac.cooling': 0.05}     # old HVAC -> Space Heating / Cooling
LIGHTING_GJ_PER_MLMH = 0.0585                                  # lighting_fluorescent-t12
# BCS 2007 coal mining, share of process electricity by end use (reference/machine-drive-share.csv)
MD_SPLIT = {'compressed-air': 0.0083, 'fans-and-blowers': 0.229, 'materials-handling': 0.158,
            'materials-processing': 0.5137, 'pumps': 0.0}
MD_OTHER = 0.0909
CARRIER_FUEL = {'electricity': 'Electricity', 'diesel': 'Diesel', 'natural-gas': 'Natural Gas',
                'lpg': 'LPG', 'propane': 'LPG', 'gasoline': 'Gasoline', 'heavy-fuel-oil': 'Heavy Fuel Oil',
                'gas-oil': 'Light Fuel Oil', 'coal': 'Thermal Coal'}
DIESEL_FUELS = {'Diesel', 'Biodiesel', 'Renewable Diesel'}
GASOLINE_FUELS = {'Gasoline', 'Ethanol', 'Renewable Gasoline'}


def head(region: str) -> str:
    return st.branch(HEAD_T, region)


def rel(template: str) -> str:
    return template.removeprefix(HEAD_T + '.')


def _read(path) -> list[dict]:
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def in_region(n: dict, region: str) -> bool:
    regs = n['regions'].split(';')
    return 'all' in regs or region in regs


def node(rel_name: str) -> dict | None:
    return next((n for n in st.nodes(NAME) if n['branch'] == f'{HEAD_T}.{rel_name}'), None)


def has_node(node_template: str, region: str) -> bool:
    n = next((x for x in st.nodes(NAME) if x['branch'] == node_template), None)
    return n is not None and in_region(n, region)


# ── activity ─────────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def activity() -> pd.DataFrame:
    import CIMS.data_processing.source.activity.coal_mining as act
    return act.main().to_pandas()


def production_t(region: str) -> pd.Series:
    a = activity()
    s = a[(a['Variable'] == 'Coal Mining') & (a['Region'] == region)].set_index('Year')['Value']
    return s.astype(float) * 1000.0


def met_share(region: str) -> pd.Series:
    a = activity()
    s = a[(a['Variable'] == 'Coal Mining.Coal.Metallurgical Finishing') & (a['Region'] == region)]
    return s.set_index('Year')['Value'].astype(float)


# ── fuels ────────────────────────────────────────────────────────────────────

def proxy_cer(d: pd.DataFrame) -> pd.DataFrame:
    """Replace the '.Coal Mining' rows of PROXY_REGIONS in a cer_resd_demand frame with the
    proxy region's energy per tonne by fuel and year x the region's production; drying fuels
    also x the ratio of metallurgical shares. Other nodes' rows (Raw Product.Transportation)
    for those regions are dropped. Returns a new frame (GJ, the same columns)."""
    d = d.copy()
    d['Value'] = pd.to_numeric(d['Value'], errors='coerce').fillna(0.0)
    keep = ~(d['Region'].isin(PROXY_REGIONS) & d['Node'].str.startswith('.Coal Mining'))
    out = [d[keep]]
    for region, proxy in PROXY_REGIONS.items():
        src = d[(d['Region'] == proxy) & (d['Node'] == '.Coal Mining')].copy()
        p_src, p_dst = production_t(proxy), production_t(region)
        m_src, m_dst = met_share(proxy), met_share(region)
        def factor(row):
            y = int(row['Year'])
            if p_src.get(y, 0) <= 0:
                return 0.0
            f = p_dst.get(y, 0.0) / p_src[y]
            if row['Variable'] in DRYING_FUELS:
                ms = m_src.get(y, 0.0)
                f *= (m_dst.get(y, 0.0) / ms) if ms > 0 else 0.0
            return f
        src['Value'] = src['Value'] * src.apply(factor, axis=1)
        src['Region'] = region
        # the diesel pool at the proxy's intensity, split by the region's own CER mix of
        # diesel, biodiesel, and renewable diesel (blending follows provincial rules)
        own = d[(d['Region'] == region) & (d['Node'] == '.Coal Mining') & d['Variable'].isin(DIESEL_FUELS)]
        own_mix = own.groupby(['Year', 'Variable'])['Value'].sum()
        is_d = src['Variable'].isin(DIESEL_FUELS)
        pool = src[is_d].groupby('Year')['Value'].sum()
        rows = []
        for y, tot in pool.items():
            mix = own_mix.get(y)
            if mix is None or mix.sum() <= 0:
                mix = pd.Series({'Diesel': 1.0})
            base = src[is_d & (src['Year'] == y)].iloc[0]
            for v, q in (mix / mix.sum()).items():
                r = base.copy()
                r['Variable'], r['Value'] = v, tot * q
                rows.append(r)
        src = pd.concat([src[~is_d], pd.DataFrame(rows)], ignore_index=True)
        if 'Source' in src.columns:
            src['Source'] = f'{proxy} energy per tonne (CER demand files) x {region} production (coal-mining fix 1)'
        out.append(src)
    return pd.concat(out, ignore_index=True)


@lru_cache(maxsize=1)
def cer_fuels() -> pd.DataFrame:
    """Coal-mining energy by region, year, and fuel (GJ; CER demand files, sector node;
    AB and SK at BC's energy per tonne)."""
    import CIMS.data_processing.source.cer.cer_resd_demand as cer
    d = proxy_cer(cer.main())
    d = d[d['Node'] == '.Coal Mining'].copy()
    d['fuel'] = d['Variable'].map(lambda v: 'Diesel' if v in DIESEL_FUELS else
                                  'Gasoline' if v in GASOLINE_FUELS else v)
    return d.groupby(['Region', 'Year', 'fuel'], as_index=False)['Value'].sum()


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


# ── stock shares ─────────────────────────────────────────────────────────────

def _usable(a: str, region: str) -> bool:
    """False for archetypes that request a node this sector does not have (steam drives)."""
    for carrier in tx.sec_by_carrier(a):
        tgt = tx.carrier_target(carrier, a, region, head(region))
        if tgt is not None and tgt.startswith(head(region) + '.'):
            t = '<sector>.' + '.'.join(tgt.split('.')[3:])
            if not has_node(t, region):
                return False
    return True


def archetypes(node_template: str, region: str) -> list[str]:
    return [a for a in tx.archetypes_at(node_template) if _usable(a, region)]


@lru_cache(maxsize=1)
def _base_rows() -> list[dict]:
    return [r for r in _read(BASE_SHARE_FILE) if r['sector'] == NAME]


def _haulage_shares(region: str) -> dict[str, float]:
    """Diesel trucks for open-pit tonnage, hoists for underground, by the extraction shares
    and each extraction archetype's haulage request (t moved per t coal)."""
    ext = base_year_shares(f'{HEAD_T}.product.raw-product.extraction', region)
    sr = tx._tables()[1]
    moved = {}
    for a, s in ext.items():
        q = sr[(sr['archetype'] == a) & (sr['node'] == f'{HEAD_T}.service.mine-haulage')]['quantity_f']
        moved[a] = s * (float(q.iloc[0]) if len(q) else 0.0) \
            * request_scale(region, a, f'{HEAD_T}.service.mine-haulage')
    op = moved.get('mine_open-pit-coal-excavation', 0.0)
    ug = moved.get('mine_underground-coal-cutting', 0.0)
    tot = op + ug
    if tot <= 0:
        return {}
    return {k: v for k, v in {'haul-truck_diesel': op / tot, 'hoist': ug / tot}.items() if v > 0}


def base_year_shares(node_template: str, region: str) -> dict[str, float]:
    if node_template == f'{HEAD_T}.service.mine-haulage':
        s = _haulage_shares(region)
        if s:
            return s
    rows = [r for r in _base_rows() if r['branch'] == node_template]
    own = [r for r in rows if r['region'] == region] or [r for r in rows if r['region'] == 'all']
    usable = set(archetypes(node_template, region))
    shares = {r['archetype']: float(r['value']) for r in own if r['archetype'] in usable}
    if not shares:
        archs = archetypes(node_template, region)
        shares = {archs[0]: 1.0} if archs else {}
    t = sum(shares.values())
    return {a: v / t for a, v in shares.items()} if t > 0 else {}


# ── bottom-up energy at the 2000 stock ───────────────────────────────────────

@lru_cache(maxsize=1)
def _scales() -> dict[tuple[str, str, str], float]:
    return {(r['region'], r['archetype'], r['request']): float(r['factor']) for r in _read(SCALE_FILE)}


def request_scale(region: str, archetype: str, node_template: str) -> float:
    """Provincial factor on an archetype's request to a node (coal-mining-request-scale.csv)."""
    return _scales().get((region, archetype, node_template), 1.0)


def _own_requests(a: str, node_template: str, region: str) -> list[tuple[str, float]]:
    """(node template, quantity per unit) the archetype requests of this sector's nodes,
    with the province's request factors."""
    sr = tx._tables()[1]
    prefix = HEAD_T + '.'
    r = sr[(sr['archetype'] == a) & sr['node'].str.startswith(prefix)
           & ((sr['at-node'] == '') | (sr['at-node'] == node_template))]
    return [(n, float(q) * request_scale(region, a, n)) for n, q in zip(r['node'], r['quantity_f'])
            if pd.notna(q) and q != 0]


def node_energy(node_template: str, region: str, depth: int = 0) -> dict[str, float]:
    """GJ by fuel per unit of a Tech Compete node, at the 2000 stock shares."""
    out: dict[str, float] = {}
    if depth > 6:
        return out
    for a, s in base_year_shares(node_template, region).items():
        k, _ = tx.unit_factor(a, node_template)
        for carrier, q in tx.sec_by_carrier(a).items():
            f = CARRIER_FUEL.get(carrier)
            if f:
                out[f] = out.get(f, 0.0) + s * q / k
        for child, q in _own_requests(a, node_template, region):
            if has_node(child, region):
                for f, e in node_energy(child, region, depth + 1).items():
                    out[f] = out.get(f, 0.0) + s * q / k * e
    return out


@lru_cache(maxsize=None)
def chain(region: str) -> list[tuple[str, str, float]]:
    """(from template, to template, t per t) for the region (coal-mining-chain.csv)."""
    return [(r['branch'], r['target'], float(r['value'])) for r in _read(CHAIN_FILE) if r['region'] == region]


def _tech_compete_per_t(region: str, met: float) -> dict[str, float]:
    """Units of each Tech Compete node per tonne of product, through the Fixed Ratio chain."""
    ch = chain(region)
    out: dict[str, float] = {}

    def walk(t: str, q: float):
        n = next((x for x in st.nodes(NAME) if x['branch'] == t), None)
        if n is None or not in_region(n, region):
            return
        if n['competition'] == 'Tech Compete':
            out[t] = out.get(t, 0.0) + q
            return
        for a, b, v in ch:
            if a == t:
                walk(b, q * v)
    for a, b, v in ch:
        if a == f'{HEAD_T}.product':
            walk(b, v)
    if region in MET_REGIONS and met > 0:
        walk(f'{HEAD_T}.product.coal-preparation', met)
    return out


def general_requests(region: str) -> dict[str, float]:
    """The product node's HVAC and lighting requests per tonne (legacy fixed data)."""
    out = {f'{HEAD_T}.service.{k}': LEGACY_GJ_PER_T * v for k, v in HVAC_SPLIT.items()}
    out[f'{HEAD_T}.service.lighting'] = LEGACY_GJ_PER_T / LIGHTING_GJ_PER_MLMH
    return out


def bottom_up(region: str, met: float) -> dict[str, float]:
    """GJ by fuel per tonne of product at the 2000 stock shares (without the residual)."""
    out: dict[str, float] = {}
    nodes = _tech_compete_per_t(region, met)
    for t, q in general_requests(region).items():
        nodes[t] = nodes.get(t, 0.0) + q
    for t, q in nodes.items():
        for f, e in node_energy(t, region).items():
            out[f] = out.get(f, 0.0) + q * e
    return out


def md_elec_per_unit(region: str) -> dict[str, float]:
    """Electricity (GJ) per GJ of service at each machine-drive node, at the 2000 shares."""
    return {k: node_energy(f'{HEAD_T}.service.machine-drive.{k}', region).get('Electricity', 0.0)
            for k in MD_SPLIT}


def _smoothed(series: dict[int, float], year: int) -> float | None:
    if year > LAST_DATA_YEAR:
        vals = [series[y] for y in HELD if y in series]
    else:
        vals = [series[y] for y in range(year - SMOOTH // 2, year + SMOOTH // 2 + 1)
                if 2000 <= y <= LAST_DATA_YEAR and y in series]
    return sum(vals) / len(vals) if vals else None


def residuals(region: str, log: list | None = None) -> dict[int, dict[str, float]]:
    """Residual GJ per tonne by fuel and model year (C2)."""
    log = log if log is not None else []
    prod = production_t(region)
    met = met_share(region)
    e = cer_fuels()
    e = e[e['Region'] == region]
    per_t: dict[str, dict[int, float]] = {}
    for y in range(2000, LAST_DATA_YEAR + 1):
        p = float(prod.get(y, 0.0))
        if p <= 0:
            continue
        bu = bottom_up(region, float(met.get(y, 0.0)))
        for f, v in e[e['Year'] == y].groupby('fuel')['Value'].sum().items():
            r = v / p - bu.get(f, 0.0)
            if r < 0 and v > 0:
                log.append((region, f'{y} {f}: the archetypes use {bu.get(f, 0):.4f} GJ/t, more than the CER '
                                    f'{v / p:.4f} GJ/t; no residual'))
            per_t.setdefault(f, {})[y] = max(r, 0.0)
        for f in bu:
            if f not in set(e[e['Year'] == y]['fuel']) and bu[f] > 0:
                log.append((region, f'{y} {f}: the archetypes use {bu[f]:.4f} GJ/t; the CER has none'))
    out: dict[int, dict[str, float]] = {}
    last = None
    for y in MODEL_YEARS:
        vals = {f: _smoothed(s, y) for f, s in per_t.items()}
        vals = {f: v for f, v in vals.items() if v is not None}
        if not vals and last is not None:
            vals = last
        out[y] = vals
        last = vals or last
    return out


# ── model-file rows ──────────────────────────────────────────────────────────

def product_request_rows(region: str, log: list) -> list[dict]:
    b = f'{head(region)}.product'
    out = []
    for a, t, v in chain(region):
        if a == HEAD_T + '.product' or has_node(a, region):
            out.append(st.row(st.branch(a, region), region, SECTOR, 'service_request', v,
                              service=a.rsplit('.', 1)[-1], target=st.branch(t, region), unit='t',
                              source='config/activity-share/coal-mining-chain.csv'))
    if region in MET_REGIONS:
        for y, v in met_share(region).items():
            if 2000 <= int(y) <= 2100:
                out.append(st.row(b, region, SECTOR, 'service_request', v, service='product',
                                  target=f'{head(region)}.product.coal-preparation', unit='t', year=int(y),
                                  source='source/activity/coal_mining.py: metallurgical share of production'))
    for t, q in general_requests(region).items():
        out.append(st.row(b, region, SECTOR, 'service_request', q, service='product', target=st.branch(t, region),
                          unit=st.node_of(st.branch(t, region))['service-unit'],
                          source='legacy fixed data: Coal -> HVAC and Lighting, 1.4 GJ per kt (C2; lighting at T12 efficacy)'))
    md_e = md_elec_per_unit(region)
    md_tot = sum(MD_SPLIT.values()) + MD_OTHER
    for y, res in residuals(region, log).items():
        by_target: dict[str, tuple[float, str]] = {}
        for f, q in res.items():
            if q <= 0:
                continue
            if f == 'Electricity':
                for k, share in MD_SPLIT.items():
                    if share > 0 and md_e.get(k):
                        t = f'{head(region)}.service.machine-drive.{k}'
                        by_target[t] = (q * share / md_tot / md_e[k], 'GJ',
                                        'CER electricity beyond the archetypes x BCS 2007 coal-mining end-use share')
                t = fuel_node(f, region)
                prev = by_target.get(t, (0.0, 'GJ', ''))[0]
                by_target[t] = (prev + q * MD_OTHER / md_tot, 'GJ', 'CER electricity beyond the archetypes: other uses')
                continue
            t = fuel_node(f, region)
            prev = by_target.get(t, (0.0, 'GJ', ''))[0]
            by_target[t] = (prev + q, 'GJ', f'CER {f} beyond the archetypes')
        for t, (q, unit, why) in by_target.items():
            out.append(st.row(b, region, SECTOR, 'service_request', q, service='product', target=t, unit=unit,
                              year=y, source=f'{why} (C2; 3-yr centred mean, 2020-24 mean after 2024)'))
    return out


def tech_rows(region: str, log: list) -> list[dict]:
    out = []
    for n in st.nodes(NAME):
        if n['competition'] != 'Tech Compete' or not in_region(n, region):
            continue
        shares = base_year_shares(n['branch'], region)
        rows = tx.tech_rows(n['branch'], region, SECTOR, head(region), market_share_2000=shares, log=log)
        for r in rows:
            if r['Parameter'] == 'service_request' and r['Target'].startswith(head(region) + '.'):
                t = '<sector>.' + '.'.join(r['Target'].split('.')[3:])
                f = request_scale(region, r['Technology'], t)
                if f != 1.0:
                    r['Value'] = str(float(r['Value']) * f)
                    r['Source'] += f'; x {f} (config/activity-share/coal-mining-request-scale.csv)'
        keep = set(archetypes(n['branch'], region))
        dropped = {r['Technology'] for r in rows} - keep
        for a in sorted(dropped):
            log.append((a, f'requests a node coal mining does not have; left out at {n["branch"]}'))
        # requests to nodes this region lacks (mine methane outside the detailed chain) go too
        rows = [r for r in rows if r['Technology'] in keep]
        bad = {r['Technology'] for r in rows if r['Parameter'] == 'service_request'
               and r['Target'].startswith(head(region) + '.')
               and not has_node('<sector>.' + '.'.join(r['Target'].split('.')[3:]), region)}
        for a in sorted(bad):
            log.append((a, f'{region}: requests a node this region does not have'))
        out += [r for r in rows if not (r['Parameter'] == 'service_request' and r['Technology'] in bad
                                        and r['Target'].startswith(head(region) + '.')
                                        and not has_node('<sector>.' + '.'.join(r['Target'].split('.')[3:]), region))]
    return out


def market_share_target_rows(regions, years=range(2000, 2025)) -> pl.DataFrame:
    """C3: mine methane all unabated in the calibration years (no recovery reported)."""
    rows = []
    t = f'{HEAD_T}.product.raw-product.mine-methane'
    for region in regions:
        if not has_node(t, region):
            continue
        for a in archetypes(t, region):
            for y in years:
                if tx.first_year(a) > y:
                    continue
                rows.append(st.row(st.branch(t, region), region, SECTOR, 'calibration_market_share_total',
                                   1.0 if a == 'no-abatement_coal-mine-methane' else 0.0,
                                   service='mine-methane', technology=a, unit='%', year=y,
                                   source='C3: no coal-mine methane recovery reported in the NIR'))
    return pl.DataFrame(rows, schema={c: pl.Utf8 for c in st.OUTPUT_COLS})
