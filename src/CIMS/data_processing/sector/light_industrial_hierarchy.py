"""
Light Industrial built from the hierarchy (Phase 3a, sector 1)

Used by ``light_industrial_model_inputs.py`` and ``light_industrial_calibration.py``
when config/mapping/sector.csv sets Light Industrial to ``structure-source =
hierarchy``. Branches follow IA9 (``CIMS.CAN.<R>.light-industrial....``), and so does the
Sector column (``light-industrial``): the model's validator requires the Sector to
appear in the branch path, so D5 in the Phase 3a decision log is revised.

Structure (config/model-structure/hierarchy-node.csv)
-----------------------------------------------------
    light-industrial (Sector)
      product (Fixed Ratio)            the product mix: StatCan GDP shares, as before
        <7 products> (Fixed Ratio)     request services directly (hierarchy item H4)
      service (Fixed Ratio, no requests: groups the services)
        heat (Fixed Ratio, groups the six heat sub-nodes)
          drying, process-heating, baking-frying-roasting, forming-pressing,
          metal-melting, heat-treatment            (Tech Compete, GJ process heat)
        steam, machine-drive, hvac.heating, hvac.cooling, refrigeration,
        lighting, off-road-transport               (Tech Compete)

Natural gas, diesel, and gasoline are requested from the regional blend nodes of the
industrial fuel market, CIMS.CAN.<R>.fuel-blend.industrial.{pipeline-gas, diesel, gasoline} (IA26,
model/fuel_blend.py); the pipeline-gas node carries the old Methane Blend's technologies.

Each product's requests come from config/activity-share/light-industrial-service-share.csv
(the provincial ratio file, per million 2017 CAD GDP, held constant: L3). The share
of each product's energy that no service represents is requested as fuel directly,
at the province's light-industrial fuel mix in each year (L2 option a; IA21: a 3-year
centred mean to 2024, then the 2020-24 mean).

Energy data: the sector's energy by province and fuel comes from cer_resd_demand,
which, with Light Industrial set to energy-source = resd (config/mapping/sector.csv),
holds StatCan RESD "All other manufacturing" (CEEDC filled) and StatCan biomass, not
the CER demand files (stats_can/resd_sector_demand.py).

Feedstock (IA27): each product requests the sector's feedstock (lubricants and asphalt:
StatCan 25-10-0027 manufacturing use x the sector's supply and use share) in a ratio per million 2017 CAD GDP, so the products add up to
the province's RESD total (2018-22 mean). The split among products is each product's
share of the province's light-industrial purchases of that product in the StatCan
supply and use tables (36-10-0478, use at purchaser prices, 2018-22): Lubricants and
other petroleum refinery products for lubricants, Asphalt for asphalt. Where the
province's light-industrial industries buy none, Canada's split is used; where
Canada's buy none either, the split follows GDP (judgement, logged).

Technologies: steam from utils/techdb_steam.py (renamed onto the new branch); every
other competition from utils/techdb_export.py.

Base-year (2000) shares and the market-share targets
-----------------------------------------------------
Data targets (L4; D8: graded US proxy, overridden by any share set in the
estimated-share notebook):
  * heat sub-nodes: electricity share of process heating from MECS 2018 (by each
    product's MECS sector, weighted by the region's product requests to the node);
    the fuel part split by the province's combustion-fuel mix that year
    (5-year centred mean). Each carrier's energy goes to its conventional archetype
    (HEAT_STOCK), then becomes an output share through that archetype's energy use
    per unit of the node's service.
  * HVAC heating: the same fuel mix, with electricity at the electricity
    share of the sector's energy less its motor and lighting use (judgement).
  * off-road transport: CEUD-style split of mobile work between diesel (25.65%
    efficiency) and LPG (70% of LPG at 18.5%), from the province's diesel and
    LPG.
  * drying and process heating also hold steam-heated stock (indirect steam dryers,
    lumber kilns for wood products, steam-heated heat exchangers): the steam-delivered
    share of the node's demand (tools/move_process_steam_to_heat.py moved it from the
    products' steam requests, and from wood products' wood waste burned in boilers).
  * steam: techdb_steam, as before.
Assumed (no target; Brad sets them in the estimated-share notebook, option 2b):
  machine drive, lighting, refrigeration, HVAC cooling, forming-pressing.
  Their 2000 shares are judgement rows in
  config/model-parameter/industrial-base-year-share.csv.
"""
from __future__ import annotations

import csv
from functools import lru_cache

import pandas as pd
import polars as pl

from CIMS.data_processing.common import paths
from CIMS.data_processing.model import structure as st
from CIMS.data_processing.utils import techdb_export as tx
from CIMS.data_processing.utils import techdb_steam

DISPLAY = 'Light Industrial'         # display name (sector.csv, the build's lookups)
NAME = 'light-industrial'            # hierarchy name (IA9)
SECTOR = NAME                        # Sector column: the validator needs the Sector in the
                                     # branch path (branch_path_missing_sector), so D5 is revised
HEAD_T = st.head_template(NAME)
SHARE_FILE = paths.CONFIG / 'activity-share' / 'light-industrial-service-share.csv'
BASE_SHARE_FILE = paths.CONFIG / 'model-parameter' / 'industrial-base-year-share.csv'
MECS_FILE = paths.EXTRACTED / 'gov-usa/eia/mecs/2018/doe_2021_mecs-2018-energy-footprint.csv'
SUT_FILE = paths.EXTRACTED / 'gov-can/statcan/supply-use/36100478_use_asphalt-lubricants.csv'
FEEDSTOCK_PRODUCT = {'Lubricants': ('MPG3241A8', 'MPG324116'), 'Asphalt': ('MPG3241A1',)}
PROVINCE = {'NL': 'Newfoundland and Labrador', 'PE': 'Prince Edward Island', 'NS': 'Nova Scotia',
            'NB': 'New Brunswick', 'QC': 'Quebec', 'ON': 'Ontario', 'MB': 'Manitoba',
            'SK': 'Saskatchewan', 'AB': 'Alberta', 'BC': 'British Columbia', 'YT': 'Yukon',
            'NT': 'Northwest Territories', 'NU': 'Nunavut'}


def ioic_product(naics: str) -> str | None:
    """The light-industrial product an IOIC industry (its NAICS digits) belongs to, or None.

    Follows the ratio note's CEUD mapping (Brad 2026-12-03): converted paper and
    fabricated metal to furniture-printing-and-machinery, resin and synthetic rubber to
    rubber-and-plastics, the rest of manufacturing n.e.c. to electronics-and-other.
    Primary metals, pulp and paper, petroleum, chemicals (other than resin and
    pharmaceuticals), and non-metallic minerals are other sectors.
    """
    rules = [('311', 'food-tobacco-and-beverage'), ('312', 'food-tobacco-and-beverage'),
             ('313', 'leather-and-textiles'), ('314', 'leather-and-textiles'),
             ('315', 'leather-and-textiles'), ('316', 'leather-and-textiles'),
             ('31A', 'leather-and-textiles'), ('31B', 'leather-and-textiles'),
             ('321', 'wood-products'), ('3222', 'furniture-printing-and-machinery'),
             ('323', 'furniture-printing-and-machinery'), ('332', 'furniture-printing-and-machinery'),
             ('333', 'furniture-printing-and-machinery'), ('337', 'furniture-printing-and-machinery'),
             ('326', 'rubber-and-plastics'), ('3252', 'rubber-and-plastics'),
             ('336', 'transportation-equipment'), ('334', 'electronics-and-other'),
             ('335', 'electronics-and-other'), ('339', 'electronics-and-other'),
             ('3254', 'electronics-and-other')]
    for prefix, prod in rules:
        if naics.startswith(prefix):
            return prod
    return None

FEEDSTOCK_FUELS = {'Asphalt', 'Lubricants'}
MOBILE_FUELS = {'Diesel', 'Biodiesel', 'Renewable Diesel'}
GASOLINE_FUELS = {'Gasoline', 'Ethanol', 'Renewable Gasoline'}

# Product -> MECS 2018 footprint sector (as the ratio note maps them)
MECS_SECTOR = {
    'food-tobacco-and-beverage': 'food_beverage',
    'leather-and-textiles': 'textiles',
    'rubber-and-plastics': 'plastics_rubber',
    'furniture-printing-and-machinery': 'machinery',
    'transportation-equipment': 'transportation_equipment',
    'electronics-and-other': 'computers_electronics_electrical',
    'wood-products': 'forest_products',
}

# Heat sub-node: carrier class -> the archetype that carries that class's stock
# (conventional archetypes; judgement where a node has none for a carrier).
HEAT_STOCK = {
    'heat.drying': {'gas': 'dryer_direct-fired', 'biomass': 'dryer_solid-fuel',
                    'electricity': 'dryer_electric'},
    'heat.process-heating': {'gas': 'cleaning-system', 'electricity': 'radio-frequency-heater_food'},
    'heat.baking-frying-roasting': {'gas': 'oven_fuel-fired', 'electricity': 'oven_electric'},
    'heat.metal-melting': {'gas': 'melting-furnace_crucible-gas-fired', 'coke': 'melting-furnace_cupola',
                           'electricity': 'melting-furnace_induction'},
    'heat.heat-treatment': {'gas': 'furnace_heat-treatment', 'electricity': 'induction-heater_reheating'},
    'hvac.heating': {'gas': 'hvac-heater_fuel-fired', 'electricity': 'resistance-heater_hvac'},
}
# fuel -> carrier class for HEAT_STOCK (fuels a node has no archetype for go to gas)
FUEL_CLASS = {'Natural Gas': 'gas', 'Solid Biomass': 'biomass', 'Coke': 'coke',
              'Thermal Coal': 'coke', 'Petroleum Coke': 'coke', 'Electricity': 'electricity'}
DATA_TARGET_NODES = set(HEAT_STOCK) | {'off-road-transport'}
ASSUMED_NODES = {'machine-drive', 'lighting', 'refrigeration', 'hvac.cooling', 'heat.forming-pressing'}
SMOOTH_YEARS = 5


def _read(path) -> list[dict]:
    with open(path, encoding='utf-8-sig', newline='') as fh:
        return list(csv.DictReader(fh))


def head(region: str) -> str:
    return st.branch(HEAD_T, region)


def rel(template: str) -> str:
    return template.removeprefix(HEAD_T + '.')


# ── fuel mix (StatCan RESD through cer_resd_demand) ────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def cer_fuels() -> pd.DataFrame:
    """Light Industrial energy by region, year, and fuel (GJ), less feedstock (cer_resd_demand: StatCan RESD).

    The sector node holds every end use (cer_resd_demand sums all end uses into a
    sector-only mapping); its Motive Power node is a part of it, so it is not added.
    """
    import CIMS.data_processing.source.cer.cer_resd_demand as cer
    d = cer.main()
    d = d[(d['Node'] == '.Light Industrial') & ~d['Variable'].isin(FEEDSTOCK_FUELS)]
    d = d.assign(Value=pd.to_numeric(d['Value'], errors='coerce').fillna(0.0))
    return d.groupby(['Region', 'Year', 'Variable'], as_index=False)['Value'].sum()


def fuel_mix(region: str, years, exclude=()) -> dict[str, float]:
    """Fuel shares (sum 1) over the given years, leaving out the fuels in exclude."""
    d = cer_fuels()
    d = d[(d['Region'] == region) & d['Year'].isin(list(years)) & ~d['Variable'].isin(exclude)]
    tot = d.groupby('Variable')['Value'].sum()
    tot = tot[tot > 0]
    return (tot / tot.sum()).to_dict() if tot.sum() > 0 else {}


def fuel_node(fuel: str, region: str) -> str:
    """The model node a fuel is requested from in this sector."""
    from CIMS.data_processing.model import fuel_blend as fb
    if fuel == 'Natural Gas':
        return fb.node(region, fb.market(DISPLAY), 'pipeline-gas')
    if fuel in MOBILE_FUELS:
        return fb.node(region, fb.market(DISPLAY), 'diesel')
    if fuel in GASOLINE_FUELS:
        return fb.node(region, fb.market(DISPLAY), 'gasoline')
    from CIMS.data_processing.utils.calibration_helpers import fuel_target
    return fuel_target(region, fuel)


# ── records ─────────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def service_shares() -> pd.DataFrame:
    d = pd.DataFrame(_read(SHARE_FILE))
    d['value'] = pd.to_numeric(d['value'])
    return d


@lru_cache(maxsize=1)
def judged_base_shares() -> dict[tuple[str, str], float]:
    """(node template, archetype) -> 2000 share, from industrial-base-year-share.csv (all regions)."""
    out = {}
    for r in _read(BASE_SHARE_FILE):
        if r['sector'] == NAME and r['region'] in ('all', ''):
            out[(r['branch'], r['archetype'])] = float(r['value'])
    return out


@lru_cache(maxsize=1)
def mecs_electric_share() -> dict[str, float]:
    """Electricity share of process-heating input (fuel + electricity) by MECS sector, 2018."""
    m = pd.read_csv(MECS_FILE)
    m = m[(m['flow'] == 'input') & (m['end_use'] == 'process_heating') & m['type'].isin(['fuel', 'electricity'])]
    p = m.pivot_table(index='name', columns='type', values='value', aggfunc='sum').fillna(0.0)
    return (p['electricity'] / (p['electricity'] + p['fuel'])).to_dict()


def product_weights(region: str, node_template: str) -> dict[str, float]:
    """Each product's share of the region's requests to a node (2018-22 GDP x ratio)."""
    s = service_shares()
    s = s[(s['region'] == region) & (s['target'] == node_template)]
    gdp = product_gdp(region)
    w = {r.branch.rsplit('.', 1)[-1]: r.value * gdp.get(r.branch.rsplit('.', 1)[-1], 0.0)
         for r in s.itertuples()}
    tot = sum(w.values())
    return {k: v / tot for k, v in w.items()} if tot > 0 else {}


PRODUCT_ENERGY_FILE = paths.CONFIG / 'activity-share' / 'light-industrial-product-energy.csv'


@lru_cache(maxsize=None)
def product_fuel_shares(region: str, product: str) -> dict[tuple[int, str], float]:
    """{(year, fuel): the product's share of the sector's use of that fuel}: CEUD intensity
    (light-industrial-product-energy.csv) x the product's GDP that year, over all products,
    as for the product energy targets (IA32)."""
    e = pd.read_csv(PRODUCT_ENERGY_FILE, encoding='utf-8-sig')
    e = e[e['region'] == region]
    a = activity()
    tot = a[(a['Variable'] == 'Light Industrial') & (a['Region'] == region)].set_index('Year')['Value']
    gdp = {}
    for prod in MECS_SECTOR:
        old = [c['old-branch'] for c in st.crosswalk() if c['new-branch'] == f'{NAME}.product.{prod}'][0]
        sh = a[(a['Variable'] == old) & (a['Region'] == region)].set_index('Year')['Value']
        gdp[prod] = {int(y): float(tot[y]) * float(sh[y]) for y in tot.index
                     if y in sh.index and pd.notna(sh[y]) and pd.notna(tot[y])}
    out = {}
    for y in sorted({y for g in gdp.values() for y in g}):
        q = e.assign(q=e['value'] * e['product'].map(lambda p_: gdp.get(p_, {}).get(y, 0.0)))
        by = q.groupby('fuel')['q'].sum()
        mine = q[q['product'] == product].set_index('fuel')['q']
        for f, v in mine.items():
            if by.get(f, 0.0) > 0:
                out[(y, f)] = float(v / by[f])
    return out


@lru_cache(maxsize=None)
def product_gdp(region: str) -> dict[str, float]:
    """2018-22 mean GDP by product (million 2017 CAD), from the ratio file's provincial rows."""
    import CIMS.data_processing.source.activity.light_industrial as act
    a = activity()
    tot = a[(a['Variable'] == 'Light Industrial') & (a['Region'] == region) & a['Year'].between(2018, 2022)]['Value'].mean()
    out = {}
    for prod in MECS_SECTOR:
        old = [c['old-branch'] for c in st.crosswalk() if c['new-branch'] == f'{NAME}.product.{prod}'][0]
        share = a[(a['Variable'] == old) & (a['Region'] == region) & a['Year'].between(2018, 2022)]['Value'].mean()
        out[prod] = float(tot) * float(share) if pd.notna(share) and pd.notna(tot) else 0.0
    return out


@lru_cache(maxsize=1)
def activity() -> pd.DataFrame:
    import CIMS.data_processing.source.activity.light_industrial as act
    a = act.main().to_pandas()
    a['Year'] = pd.to_numeric(a['Year'])
    a['Value'] = pd.to_numeric(a['Value'], errors='coerce')
    return a


# ── feedstock ───────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def sut_use() -> pd.DataFrame:
    """2018-22 mean purchases ($ thousand) by geography, feedstock, and light-industrial product."""
    d = pd.read_csv(SUT_FILE, dtype=str)
    d = d[d['REF_DATE'].isin([str(y) for y in range(2018, 2023)])]
    d['VALUE'] = pd.to_numeric(d['VALUE'], errors='coerce').fillna(0.0)
    d['code'] = d['Product'].str.extract(r'\[(\w+)\]')[0]
    d['naics'] = d['Industry'].str.extract(r'\[BS(\w+)\]')[0].fillna('')
    d['product'] = d['naics'].map(lambda n: ioic_product(n) if n else None)
    d = d[d['product'].notna()]
    rows = []
    for feed, codes in FEEDSTOCK_PRODUCT.items():
        x = d[d['code'].isin(codes)].groupby(['GEO', 'product'], as_index=False)['VALUE'].sum()
        x['VALUE'] /= 5
        x['feedstock'] = feed
        rows.append(x)
    return pd.concat(rows, ignore_index=True)


@lru_cache(maxsize=1)
def resd_feedstock() -> pd.DataFrame:
    """Light Industrial feedstock (load_feedstock_demand: StatCan 25-10-0027 x supply and use) by region and fuel, 2018-22 mean, GJ."""
    import CIMS.data_processing.source.cer.cer_resd_demand as cer
    f = cer.load_feedstock_demand()
    f = f[(f['Node'] == '.Light Industrial') & f['Year'].between(2018, 2022)]
    return f.groupby(['Region', 'Variable'], as_index=False)['Value'].sum().assign(Value=lambda x: x['Value'] / 5)


def feedstock_ratios(region: str, log: list | None = None) -> list[tuple[str, str, float, str]]:
    """(product, feedstock, GJ per million 2017 CAD GDP, how the split was found)."""
    log = log if log is not None else []
    gdp = product_gdp(region)
    use = sut_use()
    out = []
    for r in resd_feedstock()[resd_feedstock()['Region'] == region].itertuples():
        if r.Value <= 0:
            continue
        how = f'StatCan 36-10-0478 {PROVINCE[region]}'
        u = use[(use['GEO'] == PROVINCE[region]) & (use['feedstock'] == r.Variable)]
        u = u[u['product'].map(lambda p: gdp.get(p, 0.0) > 0).astype(bool)] if len(u) else u
        if u['VALUE'].sum() <= 0:
            how = 'StatCan 36-10-0478 Canada (the province\'s light-industrial industries buy none)'
            u = use[(use['GEO'] == 'Canada') & (use['feedstock'] == r.Variable)]
            u = u[u['product'].map(lambda p: gdp.get(p, 0.0) > 0).astype(bool)] if len(u) else u
        if u['VALUE'].sum() > 0:
            split = dict(zip(u['product'], u['VALUE'] / u['VALUE'].sum()))
        else:
            how = 'GDP shares (judgement: no supply and use purchases)'
            tot = sum(gdp.values())
            split = {p: g / tot for p, g in gdp.items() if g > 0}
            log.append(('feedstock', f'{region} {r.Variable}: no purchases in the supply and use tables; split by GDP'))
        for prod, share in split.items():
            if share > 0 and gdp.get(prod, 0) > 0:
                out.append((prod, r.Variable, r.Value * share / gdp[prod], how))
    return out


def feedstock_rows(region: str, log: list) -> list[dict]:
    from CIMS.data_processing.utils.calibration_helpers import fuel_target
    rows = []
    for prod, feed, q, how in feedstock_ratios(region, log):
        rows.append(st.row(f'{head(region)}.product.{prod}', region, SECTOR, 'service_request', q,
                           service=prod, target=fuel_target(region, feed), unit='GJ',
                           source=f'StatCan 25-10-0027 feedstock 2018-22 split by {how} (IA27)'))
    return rows


# ── machine-drive target ────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def mecs_motor_share() -> dict[str, float]:
    """Machine-drive share of each MECS 2018 sector's electricity input."""
    m = pd.read_csv(MECS_FILE)
    e = m[(m['flow'] == 'input') & (m['type'] == 'electricity')]
    tot = e.groupby('name')['value'].sum()
    md = e[e['end_use'] == 'process_machine drive'].groupby('name')['value'].sum()
    return (md / tot).fillna(0.0).to_dict()


# ── shares ──────────────────────────────────────────────────────────────────

def target_shares(node_rel: str, region: str, year: int) -> dict[str, float]:
    """Archetype shares at a data-target node in one year (empty if no data)."""
    return dict(_target_shares(node_rel, region, year))


@lru_cache(maxsize=None)
def _target_shares(node_rel: str, region: str, year: int) -> tuple[tuple[str, float], ...]:
    return tuple(_target_shares_calc(node_rel, region, year).items())


def _target_shares_calc(node_rel: str, region: str, year: int) -> dict[str, float]:
    years = range(year - SMOOTH_YEARS // 2, year + SMOOTH_YEARS // 2 + 1)
    if node_rel == 'off-road-transport':
        mix = fuel_mix(region, years)
        diesel = sum(mix.get(f, 0.0) for f in MOBILE_FUELS) * 0.2565
        lpg = mix.get('LPG', 0.0) * 0.7 * 0.185
        tot = diesel + lpg
        if tot <= 0:
            return {}
        return {'mobile-equipment_diesel': diesel / tot, 'mobile-equipment_spark-ignition': lpg / tot}
    stock = HEAT_STOCK[node_rel]
    if node_rel == 'hvac.heating':
        mix = fuel_mix(region, years, exclude=MOBILE_FUELS | {'LPG'})
        elec = mix.pop('Electricity', 0.0) * 0.1          # judgement: most electricity is motors and lighting
    else:
        w = product_weights(region, f'{HEAD_T}.service.{node_rel}')
        es = mecs_electric_share()
        elec = sum(wt * es.get(MECS_SECTOR[p], 0.0) for p, wt in w.items()) if w else 0.0
        mix = fuel_mix(region, years, exclude=MOBILE_FUELS | {'Electricity'})
    # wood waste burned in boilers (BIOMASS_STEAM_SHARE) reaches the heat nodes as steam, not
    # as a direct fuel (IA33)
    from CIMS.data_processing.utils.mecs_steam_calibration import _bio_steam_share
    if 'Solid Biomass' in mix:
        mix['Solid Biomass'] *= 1.0 - _bio_steam_share('.Light Industrial', region)
    tot = sum(mix.values())
    shares: dict[str, float] = {}
    node_t = f'{HEAD_T}.service.{node_rel}'
    a = _stock_archetype(node_t, stock, 'electricity', year)
    if a and elec > 0:
        shares[a] = elec
    fuel_part = 1.0 - elec
    for fuel, s in mix.items():
        a = _stock_archetype(node_t, stock, FUEL_CLASS.get(fuel, 'gas'), year) \
            or _stock_archetype(node_t, stock, 'gas', year)
        if a:
            shares[a] = shares.get(a, 0.0) + fuel_part * s / (tot or 1.0)
    shares = _vintage_split(node_t, shares, year)
    # energy shares -> output shares: each archetype's energy over its energy per GJ of service
    for a in list(shares):
        k, _ = tx.unit_factor(a, node_t)
        per_unit = sum(tx.sec_by_carrier(a).values()) / k
        shares[a] = shares[a] / per_unit if per_unit > 0 else 0.0
    t = sum(shares.values())
    shares = {a: v / t for a, v in shares.items()} if t > 0 else {}
    # steam-delivered process heat (tools/move_process_steam_to_heat.py): its share of the
    # node's demand goes to the node's steam-heated archetype
    steam = {a: v for a, v in steam_heat_share(region, node_t).items() if tx.first_year(a) <= year} \
        if node_rel in STEAM_HEATED else {}
    # older-stock variants of the steam-heated technologies (IA45): these shares are already
    # output shares, so the vintage split applies to them directly
    for base, v in list(steam.items()):
        vs = {x: f for x, f in vintage_shares(node_t, base, year).items() if f > 0}
        if vs:
            steam[base] = v * max(1.0 - sum(vs.values()), 0.0)
            for x, f in vs.items():
                steam[x] = steam.get(x, 0.0) + v * f
    s_steam = sum(steam.values())
    if s_steam > 0:
        shares = {a: v * (1 - s_steam) for a, v in shares.items()}
        for a, v in steam.items():
            shares[a] = shares.get(a, 0.0) + v
    return shares


VINTAGE_FILE = paths.CONFIG / 'activity-share' / 'light-industrial-vintage.csv'


@lru_cache(maxsize=1)
def _vintage() -> pd.DataFrame:
    return pd.read_csv(VINTAGE_FILE, encoding='utf-8-sig') if VINTAGE_FILE.exists() else pd.DataFrame()


def _vintage_of(node_t: str, a: str) -> bool:
    """Whether a technology is a base or variant in the node's vintage schedule."""
    v = _vintage()
    return (not v.empty) and bool(((v['node'] == node_t) & ((v['base'] == a) | (v['variant'] == a))).any())


def vintage_shares(node_t: str, base: str, year: int) -> dict[str, float]:
    """{variant: share of the base's class stock} in a year (anchors interpolated, held
    outside 2000-2024), from light-industrial-vintage.csv (IA43)."""
    v = _vintage()
    if v.empty:
        return {}
    v = v[(v['node'] == node_t) & (v['base'] == base)]
    if v.empty:
        return {}
    anchors = sorted(int(c) for c in v.columns if c.isdigit())
    y = min(max(year, anchors[0]), anchors[-1])
    lo = max(a for a in anchors if a <= y)
    hi = min(a for a in anchors if a >= y)
    w = 0.0 if hi == lo else (y - lo) / (hi - lo)
    return {r['variant']: float(r[str(lo)]) * (1 - w) + float(r[str(hi)]) * w for _, r in v.iterrows()}


def _vintage_split(node_t: str, energy: dict[str, float], year: int) -> dict[str, float]:
    """Split each class stock's energy share among its base archetype and its vintage
    variants (older stock, efficiency variants), so their OUTPUT shares within the class
    follow light-industrial-vintage.csv; each takes energy in proportion to output x its
    own energy per unit of service (IA43)."""
    out = dict(energy)
    for base, e in energy.items():
        vs = vintage_shares(node_t, base, year)
        if not vs or e <= 0:
            continue
        parts = {base: max(1.0 - sum(vs.values()), 0.0), **vs}
        pu = {}
        for a in parts:
            k, _ = tx.unit_factor(a, node_t)
            pu[a] = sum(tx.sec_by_carrier(a).values()) / k
        den = sum(parts[a] * pu[a] for a in parts)
        if den <= 0:
            continue
        for a in parts:
            out[a] = e * parts[a] * pu[a] / den
    return out


# steam-heated archetype at each heat node; per-product exceptions in STEAM_HEATED_BY_PRODUCT
STEAM_HEATED = {'heat.process-heating': 'heat-exchanger_steam-heated', 'heat.drying': 'dryer_indirect-steam'}
STEAM_HEATED_BY_PRODUCT = {('heat.drying', 'wood-products'): 'kiln_lumber-steam'}   # IA33
STEAM_TAG = 'process heat from steam: '


def steam_heat_share(region: str, node_t: str) -> dict[str, float]:
    """Steam-delivered share of a heat node's demand in a region, by steam-heated archetype
    (2018-22 product GDP weights)."""
    node_rel = rel(node_t).removeprefix('service.')
    s = service_shares()
    s = s[(s['region'] == region) & (s['target'] == node_t)]
    gdp = product_gdp(region)
    prod = s['branch'].str.rsplit('.', n=1).str[-1]
    q = s['value'] * prod.map(lambda p: gdp.get(p, 0.0))
    tot = q.sum()
    if tot <= 0:
        return {}
    out: dict[str, float] = {}
    for p, v in q[s['request'].str.startswith(STEAM_TAG)].groupby(prod).sum().items():
        a = STEAM_HEATED_BY_PRODUCT.get((node_rel, p), STEAM_HEATED[node_rel])
        out[a] = out.get(a, 0.0) + float(v / tot)
    return {a: v for a, v in out.items() if v > 0}


def steam_by_product(region: str, year: int) -> dict[str, float]:
    """GJ of steam each product's requests call for at that year's GDP, before k (IA50):
    direct requests to the steam node plus steam-delivered heat at its steam-heated
    archetype's steam use (the products' own archetypes, not the node average)."""
    from CIMS.data_processing.sector import light_industrial_level as lv
    s = service_shares()
    s = s[s['region'] == region]
    g = lv.gdp(region)
    gy = g[g['year'] == year].set_index('product')['gdp']
    steam_node = f'{HEAD_T}.service.steam'
    out: dict[str, float] = {}
    for r in s.itertuples():
        p = r.branch.rsplit('.', 1)[-1]
        q = float(r.value) * float(gy.get(p, 0.0))
        if q == 0:
            continue
        if r.target == steam_node:
            e = 1.0
        elif r.request.startswith(STEAM_TAG):
            node_rel = rel(r.target).removeprefix('service.')
            a = STEAM_HEATED_BY_PRODUCT.get((node_rel, p), STEAM_HEATED.get(node_rel))
            if a is None:
                continue
            k, _ = tx.unit_factor(a, r.target)
            e = tx.sec_by_carrier(a).get('steam', 0.0) / k
        else:
            continue
        out[p] = out.get(p, 0.0) + q * e
    return out


CLASS_CARRIERS = {'gas': {'natural-gas'}, 'biomass': {'biomass', 'biomass-solid'},
                  'coke': {'coke', 'coal', 'petroleum-coke'}, 'electricity': {'electricity'}}


def _stock_archetype(node_t: str, stock: dict, cls: str, year: int) -> str | None:
    """The archetype holding a carrier class's stock at a node in a year: the
    preferred one if available that year, else any archetype at the node whose
    largest energy carrier is in the class and that is available; None if none."""
    pref = stock.get(cls)
    if pref and tx.first_year(pref) <= year:
        return pref
    for a in tx.archetypes_at(node_t):
        sec = tx.sec_by_carrier(a)
        if sec and max(sec, key=sec.get) in CLASS_CARRIERS[cls] and tx.first_year(a) <= year:
            return a
    return None


def base_year_shares(node_template: str, region: str) -> dict[str, float]:
    r = rel(node_template).removeprefix('service.')
    if r in DATA_TARGET_NODES:
        shares = target_shares(r, region, 2000)
        if shares:
            return shares
    shares = {a: v for (b, a), v in judged_base_shares().items() if b == node_template}
    if not shares:
        archs = tx.archetypes_at(node_template)
        shares = {archs[0]: 1.0} if archs else {}
    return shares


# ── model-file rows ─────────────────────────────────────────────────────────

def _rename(df: pl.DataFrame, mapping: dict[str, str], cols=('Branch', 'Target')) -> pl.DataFrame:
    """Rename exact branch names, longest first."""
    out = df
    for col in cols:
        if col not in out.columns:
            continue
        out = out.with_columns(pl.col(col).replace(mapping))
    return out


def rename_map(region: str) -> dict[str, str]:
    m = st.rename_map(region)
    return m


LAST_DATA_YEAR = 2024
RESIDUAL_SMOOTH = 3          # centred mean (years) for the residual fuel mix (IA21)
RESIDUAL_HELD = range(2020, 2025)
MODEL_YEARS = range(2000, 2101)


def residual_mix(region: str, year: int) -> dict[str, float]:
    """The residual fuel mix in one year (IA21, Brad 2026-12-04: annual): a centred
    RESIDUAL_SMOOTH-year mean of the province's mix through the last data year, then
    the mean of RESIDUAL_HELD."""
    if year > LAST_DATA_YEAR:
        return fuel_mix(region, RESIDUAL_HELD)
    half = RESIDUAL_SMOOTH // 2
    years = [y for y in range(year - half, year + half + 1) if 2000 <= y <= LAST_DATA_YEAR]
    return fuel_mix(region, years)


def product_request_rows(region: str, log: list | None = None) -> list[dict]:
    """Each product's service requests, scaled by year to the RESD level, plus its leftover
    fuels by year (IA34, sector/light_industrial_level.py)."""
    from CIMS.data_processing.sector import light_industrial_level as lv
    log = log if log is not None else []
    s = service_shares()
    s = s[s['region'] == region]
    ks, lefts, notes = lv.level(region)
    log += notes
    g = lv.gdp(region)
    gyears = sorted(g['year'].unique())
    split = lv.fuel_split(region)
    out = []
    # service requests x k(year); several record rows can share a target
    by_target: dict[tuple, list] = {}
    for r in s.itertuples():
        if r.value == 0 or r.target == 'residual-fuel':
            continue
        b = st.branch(r.branch, region)
        prod = r.branch.rsplit('.', 1)[-1]
        key = (b, prod, st.branch(r.target, region), r.unit.split(' per ')[0])
        by_target.setdefault(key, [0.0, []])
        by_target[key][0] += r.value
        by_target[key][1].append(f'{r.source} ({r.grade})')
    for (b, prod, target, unit), (q, sources) in by_target.items():
        src = '; '.join(dict.fromkeys(sources)) + '; x the year\'s RESD level factor (IA34)'
        for y, k in ks.items():
            out.append(st.row(b, region, SECTOR, 'service_request', q * k, service=prod, target=target,
                              unit=unit, year=y, source=src))
    # leftover fuels, per million dollars of each product's GDP
    prods = sorted({r.branch.rsplit('.', 1)[-1] for r in s.itertuples()})
    for y, left in lefts.items():
        gy = g[g['year'] == (y if y in gyears else max(gyears))].set_index('product')['gdp']
        gtot = float(gy.sum())
        if gtot <= 0:
            continue
        for prod in prods:
            gsh = float(gy.get(prod, 0.0)) / gtot
            if gsh <= 0:
                continue
            by_node: dict[str, float] = {}
            for fuel, q in left.items():
                sh = split.get(fuel, split['_gdp']).get(prod, 0.0)
                if q <= 0 or sh <= 0:
                    continue
                node = fuel_node(fuel, region)
                by_node[node] = by_node.get(node, 0.0) + q * sh / gsh
            for node, q in by_node.items():
                out.append(st.row(f'{head(region)}.product.{prod}', region, SECTOR, 'service_request', q,
                                  service=prod, target=node, unit='GJ', year=y,
                                  source='leftover: StatCan RESD by fuel less the scaled services, split by the '
                                         "products' share of each fuel (IA34; RESD as a 3-yr centred mean, 2020-24 mean after 2024)"))
    return out


def steam_rows(region: str) -> list[dict]:
    """Steam technologies from techdb_steam, renamed onto the new steam node."""
    from CIMS.data_processing.model import fuel_blend as fb
    rows = techdb_steam.build_steam_rows(DISPLAY, region)
    m = {f'CIMS.CAN.{region}.Light Industrial.Steam': f'{head(region)}.service.steam',
         **fb.rename_map(region)}
    for r in rows:
        r['Branch'] = m.get(r['Branch'], r['Branch'])
        r['Target'] = m.get(r['Target'], r['Target'])
        r['Service'] = 'steam'
        r['Sector'] = SECTOR
    return rows


def tech_rows(region: str, log: list) -> list[dict]:
    out = []
    for n in st.nodes(NAME):
        if n['competition'] != 'Tech Compete':
            continue
        r = rel(n['branch'])
        if r == 'service.steam':
            continue
        out += tx.tech_rows(n['branch'], region, SECTOR, head(region),
                            market_share_2000=base_year_shares(n['branch'], region), log=log)
    return out


def market_share_target_rows(regions, years=range(2000, 2025)) -> pl.DataFrame:
    """estimated_market_share_total rows at the data-target nodes (D8; IA44). RESD has no end
    uses, so these shares are derived, not observed: the split between electric and fuel
    technologies is MECS's electricity share x the provincial fuel mix (US proxy), and the
    split within a fuel class is the vintage judgement (IA43). So they are written as
    estimates, beside the assumed competitions', and fitted by
    estimated_market_share_calibration.py; the targets folder keeps only data."""
    rows = []
    for region in regions:
        for r in sorted(DATA_TARGET_NODES):
            node_t = f'{HEAD_T}.service.{r}'
            archs = tx.archetypes_at(node_t)
            for year in years:
                shares = target_shares(r, region, year)
                if not shares:
                    continue
                for a in archs:
                    if tx.first_year(a) > year:
                        continue
                    vin = bool(_vintage_of(node_t, a))
                    rows.append(st.row(st.branch(node_t, region), region, SECTOR,
                                       'estimated_market_share_total', shares.get(a, 0.0),
                                       service=r.rsplit('.', 1)[-1], technology=a, unit='%', year=year,
                                       source='Estimate: MECS 2018 process-heating electricity share (US proxy) x '
                                              'StatCan RESD provincial fuel mix (5-yr mean), D8'
                                              + ('; split within the fuel class by light-industrial-vintage.csv '
                                                 '(judgement, IA43)' if vin else '')))
    return pl.DataFrame(rows, schema={c: pl.Utf8 for c in st.OUTPUT_COLS})


# ── estimated shares at the assumed competitions (option 2b) ────────────────

ESTIMATED_FILE = paths.CONFIG / 'activity-share' / 'light-industrial-estimated-share.csv'


def estimated_share_rows(regions, years=range(2000, 2025)) -> pl.DataFrame:
    """estimated_market_share_total at the assumed competitions: the judged anchors in
    light-industrial-estimated-share.csv, linear between them, the same in every region.
    estimated_market_share_calibration.py fits the FICs to them."""
    d = pd.read_csv(ESTIMATED_FILE, encoding='utf-8-sig')
    anchors = sorted(int(c) for c in d.columns if c.isdigit())
    rows = []
    for node_t, g in d.groupby('node', sort=False):
        for year in years:
            vals = {}
            for r in g.itertuples(index=False):
                pts = [(y, float(getattr(r, f'_{anchors.index(y) + 2}'))) for y in anchors]
                if year <= pts[0][0]:
                    v = pts[0][1]
                elif year >= pts[-1][0]:
                    v = pts[-1][1]
                else:
                    (y0, v0), (y1, v1) = next((a, b) for a, b in zip(pts, pts[1:]) if a[0] <= year <= b[0])
                    v = v0 + (v1 - v0) * (year - y0) / (y1 - y0)
                vals[r.archetype] = v
            tot = sum(vals.values())
            for region in regions:
                for a, v in vals.items():
                    rows.append(st.row(st.branch(node_t, region), region, SECTOR, 'estimated_market_share_total',
                                       v / tot if tot else 0.0, service=node_t.rsplit('.', 1)[-1], technology=a,
                                       unit='%', year=year,
                                       source='Estimate: config/activity-share/light-industrial-estimated-share.csv (judgement)'))
    return pl.DataFrame(rows, schema={c: pl.Utf8 for c in st.OUTPUT_COLS})
