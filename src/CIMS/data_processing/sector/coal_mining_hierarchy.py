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
  The residual is the target total less the archetypes' total, split at the target's
  fuel mix (C11, Brad 2026-12-09, as light industry's IA51): no fuel is clipped, the
  total matches the target, and single fuels can sit above or below it
  (results/logs/coal-mining_hierarchy-build.csv lists those more than 25% off). The
  archetypes' energy is at each year's shares (estimated shares at the assumed nodes,
  the dryers' CEEDC split, the haulage split). By year: a centred 3-year mean of the
  residual per tonne through 2024, then the 2020-24 mean.

Energy: CEEDC's national coal-mining (NAICS 2121) energy by fuel, split among the
provinces by the archetypes' own use of each fuel at the province's production
(ceedc_energy; C5). StatCan RESD and NRCan CEUD have no coal-mining split, and the CER
demand files give AB and SK about a tenth of BC's energy per tonne.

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
ESTIMATED_FILE = paths.CONFIG / 'activity-share' / 'coal-mining-estimated-share.csv'
NIR_FILE = paths.PROCESSED / 'gov-can' / 'eccc' / 'nir' / 'nir-to-cims.csv'
PROVINCE_NAME = {'AB': 'Alberta', 'BC': 'British Columbia', 'SK': 'Saskatchewan', 'NB': 'New Brunswick',
                 'NS': 'Nova Scotia'}
OPEN_PIT, UNDERGROUND = 'mine_open-pit-coal-excavation', 'mine_underground-coal-cutting'
METHANE_FLOOR = 0.1
# Coal-mining energy: CEEDC's national NAICS 2121 energy by fuel (CEEDC NAICS 2025 calc
# workbook), split among the provinces by the archetypes' own use of that fuel at each
# province's production, chain, and haulage (fuels the archetypes do not use: by
# production). It replaces the CER demand files, which give AB and SK about a tenth of
# BC's energy per tonne (Brad 2026-12-05).
CEEDC_FILE = paths.EXTRACTED / 'ceedc' / 'naics-2025' / 'coal-mining_2121_gj.csv'
CEEDC_FUEL = {'Coal': 'Thermal Coal', 'Coke': 'Coke', 'Diesel': 'Diesel', 'Elec': 'Electricity',
              'Gasoline': 'Gasoline', 'HFO': 'Heavy Fuel Oil', 'MD': 'Light Fuel Oil', 'NG': 'Natural Gas',
              'Petcoke': 'Petroleum Coke', 'Propane': 'LPG', 'Butane': 'LPG'}
CEEDC_LAST = 2024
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

@lru_cache(maxsize=1)
def ceedc_national() -> pd.DataFrame:
    """CEEDC national coal-mining energy, GJ, by year and CIMS fuel."""
    d = pd.read_csv(CEEDC_FILE)
    d['fuel'] = d['fuel'].map(CEEDC_FUEL)
    d = d.dropna(subset=['fuel'])
    return d.groupby(['year', 'fuel'], as_index=False)['value'].sum()


def ceedc_energy(d: pd.DataFrame) -> pd.DataFrame:
    """Replace the coal-mining rows of a cer_resd_demand frame with CEEDC's national energy by
    fuel, split among the provinces by the archetypes' use of that fuel x production (by
    production for fuels they do not use). The diesel pool is split by each province's own CER
    mix of diesel, biodiesel, and renewable diesel. Fuels CEEDC does not report (lubricants,
    kerosene) keep their CER rows. After CEEDC's last year, the national energy per tonne of
    that year x national production. GJ, the same columns."""
    d = d.copy()
    d['Value'] = pd.to_numeric(d['Value'], errors='coerce').fillna(0.0)
    coal = d['Node'].str.startswith('.Coal Mining')
    regions = sorted(set(d.loc[coal, 'Region']) | set(DETAILED) | set(SIMPLIFIED))
    ceedc_fuels = set(CEEDC_FUEL.values()) | DIESEL_FUELS
    keep_cer = coal & (d['Node'] == '.Coal Mining') & ~d['Variable'].isin(ceedc_fuels)
    out = [d[~coal], d[keep_cer]]
    nat = ceedc_national()
    template = d[coal & (d['Node'] == '.Coal Mining')].iloc[0]
    years = sorted(set(d.loc[coal, 'Year'].astype(int)))
    prod = {r: production_t(r) for r in regions}
    met = {r: met_share(r) for r in regions}
    blend = d[coal & (d['Node'] == '.Coal Mining') & d['Variable'].isin(DIESEL_FUELS)]
    blend = blend.groupby(['Region', 'Year', 'Variable'])['Value'].sum()
    rows = []
    for y in years:
        ny = min(y, CEEDC_LAST)
        tot_now = sum(float(prod[r].get(y, 0.0)) for r in regions)
        tot_ref = sum(float(prod[r].get(ny, 0.0)) for r in regions)
        scale = tot_now / tot_ref if tot_ref > 0 else 0.0
        fuels = nat[nat['year'] == ny].set_index('fuel')['value'] * scale
        bu = {r: bottom_up(r, float(met[r].get(y, 0.0)), y) for r in regions if prod[r].get(y, 0.0) > 0}
        for f, v in fuels.items():
            if v <= 0:
                continue
            w = {r: b.get(f, 0.0) * float(prod[r][y]) for r, b in bu.items()}
            if sum(w.values()) <= 0:
                w = {r: float(prod[r][y]) for r in bu}
            wt = sum(w.values())
            for r, wr in w.items():
                q = v * wr / wt
                if q <= 0:
                    continue
                if f == 'Diesel':
                    try:
                        mix = blend.loc[(r, y)]
                    except KeyError:
                        mix = pd.Series(dtype=float)
                    mix = mix[mix > 0] if len(mix) else mix
                    mix = mix / mix.sum() if len(mix) and mix.sum() > 0 else pd.Series({'Diesel': 1.0})
                    parts = mix.items()
                else:
                    parts = [(f, 1.0)]
                for var, share in parts:
                    row = template.copy()
                    row['Region'], row['Year'], row['Variable'], row['Value'] = r, y, var, q * share
                    if 'Source' in row.index:
                        row['Source'] = ('CEEDC NAICS 2121 national energy by fuel, split by the archetypes\' '
                                         'use x production (coal-mining build)')
                    rows.append(row)
    out.append(pd.DataFrame(rows))
    return pd.concat(out, ignore_index=True)


@lru_cache(maxsize=1)
def cer_fuels() -> pd.DataFrame:
    """Coal-mining energy by region, year, and fuel (GJ; CEEDC national, split by province)."""
    import CIMS.data_processing.source.cer.cer_resd_demand as cer
    d = ceedc_energy(cer.main())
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

def _usable(tech: str, region: str, node_template: str = '') -> bool:
    """False for technologies that request a node this sector does not have (steam drives)."""
    a, c = tx.base_archetype(tech, node_template) if node_template else (tech, None)
    for carrier in tx.sec_for(a, c):
        tgt = tx.carrier_target(carrier, a, region, head(region))
        if tgt is not None and tgt.startswith(head(region) + '.'):
            t = '<sector>.' + '.'.join(tgt.split('.')[3:])
            if not has_node(t, region):
                return False
    return True


def archetypes(node_template: str, region: str) -> list[str]:
    """The CIMS technologies at a node (fuel variants expanded) this region can use."""
    return [t for t, _, _ in tx.technologies_at(node_template) if _usable(t, region, node_template)]


DRYING = f'{HEAD_T}.product.coal-preparation.drying'
DRYER = 'dryer_fluid-bed-coal'


def dryer_coal_share(year: int) -> float:
    """Coal's share of the dryers' fuel: CEEDC coal / (coal + natural gas), national (C8);
    held at the nearest CEEDC year outside 2000-2024."""
    d = ceedc_national()
    y = min(max(year, 2000), CEEDC_LAST)
    v = d[d['year'] == y].set_index('fuel')['value']
    coal, gas = float(v.get('Thermal Coal', 0.0)), float(v.get('Natural Gas', 0.0))
    return coal / (coal + gas) if coal + gas > 0 else 0.0


# ── off-road equipment from CEEDC's LPG (C18) ─────────────────────────────────────────
OFFROAD = f'{HEAD_T}.service.off-road-transport'
SPARK, DIESEL_EQ = 'mobile-equipment_spark-ignition', 'mobile-equipment_diesel'


def _offroad_units_per_t(region: str, year: int) -> float:
    """Units of off-road work per tonne of product in a province and year, from the
    extraction archetypes' requests at that year's shares."""
    if not has_node(OFFROAD, region):
        return 0.0
    met = float(met_share(region).get(year, 0.0))
    units = 0.0
    for t, q in _tech_compete_per_t(region, met).items():
        if t == OFFROAD:
            continue
        for tech, s in shares_in(t, region, year).items():
            a, _ = tx.base_archetype(tech, t)
            k, _ = tx.unit_factor(a, t)
            units += sum(q * s * r / k for child, r in _own_requests(a, t, region) if child == OFFROAD)
    return units


def _spark_lpg_per_unit() -> float:
    """LPG (GJ) per unit of off-road work for the spark-ignition (LPG) equipment."""
    a, c = tx.base_archetype(SPARK, OFFROAD)
    k, _ = tx.unit_factor(a, OFFROAD)
    return sum(q / k for carrier, q in tx.sec_for(a, c).items() if CARRIER_FUEL.get(carrier) == 'LPG')


@lru_cache(maxsize=None)
def offroad_lpg_share(year: int) -> float:
    """Share of off-road work done by LPG equipment: CEEDC's national LPG / (the LPG
    equipment's LPG per unit x the sector's off-road work), national, capped at 1. All of
    CEEDC's LPG is taken as off-road equipment (forklifts and small mobile equipment); the
    rest of the work is diesel. Held at the nearest CEEDC year outside 2000-2024."""
    y = min(max(year, 2000), CEEDC_LAST)
    d = ceedc_national()
    lpg = float(d[(d['year'] == y) & (d['fuel'] == 'LPG')]['value'].sum())
    e = _spark_lpg_per_unit()
    work = sum(float(production_t(r).get(y, 0.0)) * _offroad_units_per_t(r, y) for r in DETAILED + SIMPLIFIED)
    if lpg <= 0 or e <= 0 or work <= 0:
        return 0.0
    return min(lpg / (e * work), 1.0)


def offroad_shares(region: str, year: int) -> dict[str, float]:
    """Off-road stock shares in a year: LPG equipment at CEEDC's LPG, diesel the rest."""
    c = offroad_lpg_share(year)
    usable = set(archetypes(OFFROAD, region))
    s = {SPARK: c, DIESEL_EQ: 1 - c}
    return {k: v for k, v in s.items() if k in usable and v > 0}


@lru_cache(maxsize=1)
def _estimated() -> pd.DataFrame:
    return pd.read_csv(ESTIMATED_FILE, encoding='utf-8-sig')


def estimated_shares(node_template: str, region: str, year: int) -> dict[str, float]:
    """The judged estimated shares at an assumed node (coal-mining-estimated-share.csv),
    linear between the anchor years, held outside them; empty if the node has none."""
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
    v = {r['technology']: float(r[str(lo)]) * (1 - w) + float(r[str(hi)]) * w for _, r in d.iterrows()}
    usable = set(archetypes(node_template, region))
    v = {k: x for k, x in v.items() if k in usable and x > 0}
    t = sum(v.values())
    return {k: x / t for k, x in v.items()} if t > 0 else {}


def shares_in(node_template: str, region: str, year: int | None) -> dict[str, float]:
    """Stock shares used for the bottom-up energy (and so for sizing the residual): in a
    given year, the dryers' coal and gas split from CEEDC, the off-road LPG and diesel split
    from CEEDC's LPG (C18), the haulage split from that year's extraction shares, and the
    estimated shares at the assumed nodes; the 2000 shares otherwise."""
    if year is not None:
        if node_template == OFFROAD:
            o_ = offroad_shares(region, year)
            if o_:
                return o_
        if node_template == f'{HEAD_T}.service.mine-haulage':
            h_ = _haulage_shares(region, year)
            if h_:
                return h_
        est = estimated_shares(node_template, region, year)
        if est:
            return est
    s = base_year_shares(node_template, region)
    if node_template == DRYING and year is not None:
        c = dryer_coal_share(year)
        fired = s.get(f'{DRYER}_coal', 0.0) + s.get(f'{DRYER}_natural-gas', 0.0)
        if fired > 0:
            s = dict(s)
            s[f'{DRYER}_coal'], s[f'{DRYER}_natural-gas'] = fired * c, fired * (1 - c)
    return s


@lru_cache(maxsize=1)
def _base_rows() -> list[dict]:
    return [r for r in _read(BASE_SHARE_FILE) if r['sector'] == NAME]


def _haulage_shares(region: str, year: int | None = None) -> dict[str, float]:
    """Diesel trucks for open-pit tonnage, hoists for underground, by the extraction shares
    (2000, or the estimated shares of a year) and each extraction archetype's haulage
    request (t moved per t coal)."""
    ext_t = f'{HEAD_T}.product.raw-product.extraction'
    ext = (estimated_shares(ext_t, region, year) if year is not None else {}) \
        or base_year_shares(ext_t, region)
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
    if node_template == OFFROAD:
        s = offroad_shares(region, 2000)
        if s:
            return s
    if node_template == DRYING:
        c = dryer_coal_share(2000)
        usable = set(archetypes(node_template, region))
        s = {f'{DRYER}_coal': c, f'{DRYER}_natural-gas': 1 - c}
        s = {k: v for k, v in s.items() if k in usable and v > 0}
        if s:
            return s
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


def node_energy(node_template: str, region: str, depth: int = 0, year: int | None = None) -> dict[str, float]:
    """GJ by fuel per unit of a Tech Compete node, at the 2000 stock shares (the dryers'
    fuel split by year when a year is given)."""
    out: dict[str, float] = {}
    if depth > 6:
        return out
    for tech, s in shares_in(node_template, region, year).items():
        a, variant = tx.base_archetype(tech, node_template)
        k, _ = tx.unit_factor(a, node_template)
        for carrier, q in tx.sec_for(a, variant).items():
            f = CARRIER_FUEL.get(carrier)
            if f:
                out[f] = out.get(f, 0.0) + s * q / k
        for child, q in _own_requests(a, node_template, region):
            if has_node(child, region):
                for f, e in node_energy(child, region, depth + 1, year).items():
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


def bottom_up(region: str, met: float, year: int | None = None) -> dict[str, float]:
    """GJ by fuel per tonne of product at the 2000 stock shares (without the residual)."""
    out: dict[str, float] = {}
    nodes = _tech_compete_per_t(region, met)
    for t, q in general_requests(region).items():
        nodes[t] = nodes.get(t, 0.0) + q
    for t, q in nodes.items():
        for f, e in node_energy(t, region, year=year).items():
            out[f] = out.get(f, 0.0) + q * e
    return out


def md_elec_per_unit(region: str, year: int | None = None) -> dict[str, float]:
    """Electricity (GJ) per GJ of service at each machine-drive node, at the shares of a year."""
    return {k: node_energy(f'{HEAD_T}.service.machine-drive.{k}', region, year=year).get('Electricity', 0.0)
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
        bu = bottom_up(region, float(met.get(y, 0.0)), y)
        # C11 (as light industry's IA51): the residual is the target total less the archetypes'
        # total, split by fuel at the target's mix. No fuel is clipped: the total matches the
        # target, and single fuels can sit above or below it (the share fits correct the mix).
        tgt = {f: v / p for f, v in e[e['Year'] == y].groupby('fuel')['Value'].sum().items() if v > 0}
        T, B = sum(tgt.values()), sum(bu.values())
        room = T - B
        if room < 0:
            log.append((region, f'{y}: the archetypes use {B:.4f} GJ/t, more than the target {T:.4f} GJ/t; '
                                f'no residual'))
            room = 0.0
        for f, v in tgt.items():
            per_t.setdefault(f, {})[y] = room * v / T if T > 0 else 0.0
            used = bu.get(f, 0.0) + per_t[f][y]
            if abs(used / v - 1) > 0.25:
                log.append((region, f'{y} {f}: modelled {used:.4f} GJ/t vs target {v:.4f} ({used / v - 1:+.0%}); '
                                    f'left to the share fits'))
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
    md_by_year = {}
    md_tot = sum(MD_SPLIT.values()) + MD_OTHER
    for y, res in residuals(region, log).items():
        yy = min(y, LAST_DATA_YEAR)
        if yy not in md_by_year:
            md_by_year[yy] = md_elec_per_unit(region, yy)
        md_e = md_by_year[yy]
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
        # C10: the open-pit mine's seam methane by year, scaled to the NIR
        mf = methane_factor(region)
        if mf:
            mm = f'{head(region)}.product.raw-product.mine-methane'
            base = [r for r in rows if r['Technology'] == OPEN_PIT and r['Parameter'] == 'service_request'
                    and r['Target'] == mm]
            if base:
                rows = [r for r in rows if r not in base]
                q0 = float(base[0]['Value'])
                for y, f in mf.items():
                    r2 = dict(base[0])
                    r2['Year'], r2['Value'] = str(y), str(q0 * f)
                    r2['Source'] = base[0]['Source'] + f'; x {f:.3g} to match the NIR coal-mining CH4 (C10)'
                    rows.append(r2)
        for r in rows:
            if r['Parameter'] == 'service_request' and r['Target'].startswith(head(region) + '.') \
                    and not (r['Technology'] == OPEN_PIT and r['Target'].endswith('.mine-methane')):
                t = '<sector>.' + '.'.join(r['Target'].split('.')[3:])
                f = request_scale(region, tx.base_archetype(r['Technology'], n['branch'])[0], t)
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


def estimated_share_rows(regions, years=range(2000, 2025)) -> pl.DataFrame:
    """estimated_market_share_total at the assumed nodes (coal-mining-estimated-share.csv,
    and mine haulage from the extraction shares), for estimated_market_share_calibration.py."""
    rows = []
    nodes = sorted(set(_estimated()['node'])) + [f'{HEAD_T}.service.mine-haulage']
    for region in regions:
        for t in nodes:
            if not has_node(t, region):
                continue
            techs = archetypes(t, region)
            for y in years:
                sh = _haulage_shares(region, y) if t.endswith('.mine-haulage') else estimated_shares(t, region, y)
                if not sh:
                    continue
                for tech in techs:
                    rows.append(st.row(st.branch(t, region), region, SECTOR, 'estimated_market_share_total',
                                       sh.get(tech, 0.0), service=t.rsplit('.', 1)[-1], technology=tech,
                                       unit='%', year=y,
                                       source='Estimate: config/activity-share/coal-mining-estimated-share.csv (judgement)'))
    return pl.DataFrame(rows, schema={c: pl.Utf8 for c in st.OUTPUT_COLS})


# ── coal-mine methane (C10) ──────────────────────────────────────────────────

@lru_cache(maxsize=None)
def nir_ch4(region: str) -> dict[int, float]:
    """NIR coal-mining CH4 (t) by year for a province (nir-to-cims.csv, the source stage)."""
    d = pd.read_csv(NIR_FILE)
    d = d[(d['CIMS Branch'] == f'CIMS.CAN.{PROVINCE_NAME[region]}.Coal Mining') & (d['Variable'] == 'CH4')]
    return {int(y): float(v) for y, v in zip(d['Year'], d['Value'])}


def _seam_ch4(archetype: str) -> float:
    sr = tx._tables()[1]
    q = sr[(sr['archetype'] == archetype) & (sr['node'] == f'{HEAD_T}.product.raw-product.mine-methane')]['quantity_f']
    return float(q.iloc[0]) if len(q) else 0.0


@lru_cache(maxsize=None)
def methane_factor(region: str) -> dict[int, float]:
    """Factor on the open-pit mine's seam-methane request, by year, so the province's
    mine methane at that year's extraction shares matches the NIR: (NIR CH4 - underground
    methane at the database's 7.2 kg/t) / open-pit methane at its 0.21 kg/t, floored at
    METHANE_FLOOR. Gassy metallurgical mines (BC) come out well above 1, lignite (SK) below.
    After the last NIR year, the mean of its last five years; before, the first year's."""
    if region not in DETAILED:
        return {}
    prod = production_t(region)
    nir = nir_ch4(region)
    op_q, ug_q = _seam_ch4(OPEN_PIT), _seam_ch4(UNDERGROUND)
    ext_t = f'{HEAD_T}.product.raw-product.extraction'
    known = {}
    for y, ch4 in sorted(nir.items()):
        p = float(prod.get(y, 0.0))
        if p <= 0 or y < 2000:
            continue
        ext = estimated_shares(ext_t, region, y) or base_year_shares(ext_t, region)
        op = p * ext.get(OPEN_PIT, 0.0) * op_q
        ug = p * ext.get(UNDERGROUND, 0.0) * ug_q
        if op > 0:
            known[y] = max((ch4 - ug) / op, METHANE_FLOOR)
    if not known:
        return {}
    first, last = min(known), max(known)
    tail = [known[y] for y in sorted(known)[-5:]]
    out = {}
    for y in MODEL_YEARS:
        if y in known:
            out[y] = known[y]
        elif y > last:
            out[y] = sum(tail) / len(tail)
        elif y < first:
            out[y] = known[first]
        else:
            lo = max(k for k in known if k < y)
            hi = min(k for k in known if k > y)
            out[y] = known[lo] + (known[hi] - known[lo]) * (y - lo) / (hi - lo)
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


def dryer_estimated_rows(regions, years=range(2000, 2025)) -> pl.DataFrame:
    """C8: the coal dryers' coal and gas split, from CEEDC's coal and natural gas by year, as
    estimated shares (C12, as light industry's IA44: a share derived from fuel use, not observed)."""
    rows = []
    for region in regions:
        if not has_node(DRYING, region):
            continue
        techs = archetypes(DRYING, region)
        for y in years:
            c = dryer_coal_share(y)
            want = {f'{DRYER}_coal': c, f'{DRYER}_natural-gas': 1 - c}
            for t in techs:
                a, _ = tx.base_archetype(t, DRYING)
                if tx.first_year(a) > y:
                    continue
                rows.append(st.row(st.branch(DRYING, region), region, SECTOR, 'estimated_market_share_total',
                                   want.get(t, 0.0), service='drying', technology=t, unit='%', year=y,
                                   source='Estimate (C8, C12): CEEDC coal mining coal / (coal + natural gas), national'))
    return pl.DataFrame(rows, schema={c: pl.Utf8 for c in st.OUTPUT_COLS})


def offroad_estimated_rows(regions, years=range(2000, 2025)) -> pl.DataFrame:
    """C18: the off-road equipment's LPG and diesel split, from CEEDC's LPG by year, as
    estimated shares (a share derived from fuel use, not observed; as the dryers, C12)."""
    rows = []
    for region in regions:
        if not has_node(OFFROAD, region):
            continue
        techs = archetypes(OFFROAD, region)
        for y in years:
            c = offroad_lpg_share(y)
            want = {SPARK: c, DIESEL_EQ: 1 - c}
            for t in techs:
                a, _ = tx.base_archetype(t, OFFROAD)
                if tx.first_year(a) > y:
                    continue
                rows.append(st.row(st.branch(OFFROAD, region), region, SECTOR, 'estimated_market_share_total',
                                   want.get(t, 0.0), service='off-road-transport', technology=t, unit='%', year=y,
                                   source='Estimate (C18): CEEDC coal mining LPG / LPG equipment use per unit of '
                                          'off-road work, national; diesel the rest'))
    return pl.DataFrame(rows, schema={c: pl.Utf8 for c in st.OUTPUT_COLS})
