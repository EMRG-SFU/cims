"""
Mining production by region, product, and route, 2000-2100 (Phase 3a mining plan, M4)
====================================================================================

OUTPUT
------
``processed/activity/mining.csv``, long, with columns

    Region | Product | Route | Unit | Source | Year | Value

Product is a mining product node (``<sector>.mining.product.metal``) and Route one of its
Tech Compete route nodes (``<sector>.mining.product.metal.open-pit``). Value is in the
route's unit (t ore, t K2O, t U, t aggregate, t iron ore concentrate, t product).

INPUTS
------
1. StatCan Table 16-10-0022-01, "Production of metallic, non-metallic, aggregates, clay
   and refractory minerals in quantities, annual", as StatCan's full-table CSV:
   ``extracted/gov-can/statcan/activity/16100022.csv`` (2019-2025; see its .md).
   Before 2019: NRCan Table G01, quantities shipped by province, 2000-2018
   (``extracted/gov-can/nrcan/mineral-production/``), mapped by the same file under
   NRCan's commodity names. Without it, the placeholder's path (``16100022_placeholder.csv``,
   not data) scaled to each series' 2019 value; without either table, the placeholder alone.
2. ``config/activity-share/mining-activity-product.csv``: mineral -> product node, with
   a factor in the route's unit per StatCan unit (ore per unit of metal, ore per carat),
   by region where a row names one and from the ``all`` row otherwise. Factor 0 drops a
   mineral (by-products: their ore is counted under the primary metal). Rows with an
   ore group (21222 gold; 21223 copper, nickel, zinc; 212392 diamonds) have their judged
   factors rescaled each year so the national ore matches NRCan's CMQS ore milled (ore
   removed for diamonds; ``extracted/ceedc/naics-2025/mining-ore_national_kt.csv``) to
   2017, and the 2013-17 mean after.
3. ``config/activity-share/mining-route-split.csv``: each product's split among its
   routes by region (open pit and underground; conventional and solution), linear
   between the anchor years and held outside them. Single-route products take 1. One
   multiplier per product on the odds of underground (all provinces, all years) holds
   the national underground share of metal and diamond ore in 2005 to NRCan's Table 31
   (``extracted/gov-can/nrcan/minerals-yearbook/``).

READING THE STATCAN TABLE
-------------------------
The product dimension is the column named Mineral, Minerals, Commodity, Product, or
Products (else the first column that isn't a standard StatCan column). Rows are kept
where a column with "Production" or "Variable" in its name, or any other dimension
column, says "Quantity produced". ``SCALAR_FACTOR`` (units, thousands, millions) is
applied. Confidential (x), unavailable (..), and blank cells are filled: a province's
blank takes the Canada total less the provinces that report, split among the blank
provinces by their own nearest reported values (by the placeholder's judged value
for a province that never reports); where Canada is blank too, each blank
province holds its own nearest reported value (linear between reported years).

PROJECTION
----------
After the last data year, each region and product grows at its CAGR over the "Heavy
Industry" window of ``config/assumption/activity-cagr-projections.csv``, with that row's
dampeners (as the legacy mining activity), and the route split holds at its last anchor.
"""
from __future__ import annotations

import csv
from functools import lru_cache

import pandas as pd
import polars as pl

from CIMS.data_processing.common import paths
from CIMS.data_processing.utils.data_extensions import (
    compute_cagr, extend_cagr_periods, extend_constant, load_cagr_assumptions,
)

TABLE = paths.EXTRACTED / 'gov-can' / 'statcan' / 'activity' / '16100022.csv'
PLACEHOLDER = TABLE.with_name('16100022_placeholder.csv')
NRCAN = paths.EXTRACTED / 'gov-can' / 'nrcan' / 'mineral-production' / 'nrcan_mineral-production_2000-2018.csv'
ORE_FILE = paths.EXTRACTED / 'ceedc' / 'naics-2025' / 'mining-ore_national_kt.csv'
# ore-group -> the CMQS measure that sets the ore factors' level (M4)
ORE_MEASURE = {'21222': 'ore milled', '21223': 'ore milled', '212392': 'ore removed'}
ORE_HOLD = range(2013, 2018)
# diamond ore processed by mine and year (company and NWT government reports; Brad 2026-12-10)
DIAMOND_ORE_FILE = paths.CONFIG / 'activity-share' / 'mining-diamond-ore.csv'
DIAMOND = '<sector>.mining.product.diamond'
MINE_TYPE_FILE = paths.EXTRACTED / 'gov-can' / 'nrcan' / 'minerals-yearbook' / 'nrcan_cmy-2006_ore-by-mine-type_2005.csv'
# product -> the NAICS whose national underground share (2005) the route split is held to
# diamond ore's split comes from the mine data (M31), so only metal ore is held to Table 31
UG_TARGET = {'<sector>.mining.product.metal': ['21222', '21223']}
UG_ODDS: dict[str, float] = {}
PRODUCT_FILE = paths.CONFIG / 'activity-share' / 'mining-activity-product.csv'
SPLIT_FILE = paths.CONFIG / 'activity-share' / 'mining-route-split.csv'
OUTPUT = paths.PROCESSED / 'activity' / 'mining.csv'
ASSUMPTIONS_FILE = paths.ASSUMPTIONS / 'activity-cagr-projections.csv'
CAGR_START, CAGR_END, CAGR_PERIODS = load_cagr_assumptions('Heavy Industry', ASSUMPTIONS_FILE)
EXTEND_TO = 2100
FIRST_YEAR = 2000

H = '<sector>.mining'
# products and their routes (hierarchy-node.csv); one route: the whole product
ROUTES = {
    f'{H}.product.iron-ore': ['open-pit'],
    f'{H}.product.metal': ['open-pit', 'underground'],
    f'{H}.product.potash': ['conventional', 'solution'],
    f'{H}.product.uranium': ['underground'],
    f'{H}.product.diamond': ['open-pit', 'underground'],
    f'{H}.product.aggregate': ['open-pit'],
    f'{H}.product.other-non-metallic': ['simplified-extraction'],
}
UNIT = {f'{H}.product.iron-ore': 't iron ore concentrate', f'{H}.product.metal': 't ore', f'{H}.product.potash': 't K2O',
        f'{H}.product.uranium': 't U', f'{H}.product.diamond': 't ore', f'{H}.product.aggregate': 't aggregate',
        f'{H}.product.other-non-metallic': 't product'}
REGION = {'Newfoundland and Labrador': 'NL', 'Prince Edward Island': 'PE', 'Nova Scotia': 'NS', 'New Brunswick': 'NB',
          'Quebec': 'QC', 'Ontario': 'ON', 'Manitoba': 'MB', 'Saskatchewan': 'SK', 'Alberta': 'AB',
          'British Columbia': 'BC', 'Yukon': 'YT', 'Northwest Territories': 'NT', 'Nunavut': 'NU'}
STANDARD = {'REF_DATE', 'GEO', 'DGUID', 'UOM', 'UOM_ID', 'SCALAR_FACTOR', 'SCALAR_ID', 'VECTOR', 'COORDINATE',
            'VALUE', 'STATUS', 'SYMBOL', 'TERMINATED', 'DECIMALS', 'placeholder-basis'}
SCALE = {'units': 1.0, 'tens': 10.0, 'hundreds': 100.0, 'thousands': 1e3, 'millions': 1e6, 'billions': 1e9}


def _read(path) -> list[dict]:
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def source_file():
    """The StatCan table if Brad has added it, else the placeholder (and a flag)."""
    return (TABLE, False) if TABLE.exists() else (PLACEHOLDER, True)


def read_statcan(path, prior: pd.DataFrame | None = None) -> pd.DataFrame:
    """Quantity produced by region, mineral, and year (the table's own units, scaled),
    with confidential and unavailable cells filled (see the module docstring)."""
    d = pd.read_csv(path, dtype=str, encoding='utf-8-sig', keep_default_na=False)
    names = {c.lower(): c for c in d.columns}
    prod = next((names[k] for k in ('mineral', 'minerals', 'commodity', 'product', 'products') if k in names), None)
    if prod is None:
        prod = next(c for c in d.columns if c not in STANDARD)
    for c in d.columns:
        if c in STANDARD or c == prod:
            continue
        if 'production' in c.lower() or 'variable' in c.lower() or d[c].str.lower().eq('quantity produced').any():
            d = d[d[c].str.lower().str.startswith('quantity produced')]
    d = d[d['GEO'].isin(list(REGION) + ['Canada'])]
    v = pd.to_numeric(d['VALUE'], errors='coerce')
    if 'STATUS' in d:
        v = v.where(~d['STATUS'].isin(['x', '..', '...', 'F']))
    scale = d['SCALAR_FACTOR'].str.strip().str.lower().map(SCALE).fillna(1.0) if 'SCALAR_FACTOR' in d else 1.0
    out = pd.DataFrame({'Region': d['GEO'].map(lambda g: REGION.get(g, 'CA')), 'mineral': d[prod].str.strip(),
                        'Year': d['REF_DATE'].str[:4].astype(int), 'value': v * scale})
    out = out.groupby(['Region', 'mineral', 'Year'], as_index=False)['value'].sum(min_count=1)
    return fill_suppressed(out, prior)


def read_nrcan(path, prior: pd.DataFrame | None = None) -> pd.DataFrame:
    """NRCan Table G01 quantities shipped by region, commodity, and year, confidential cells filled."""
    d = pd.read_csv(path, dtype=str, encoding='utf-8-sig', keep_default_na=False)
    d = d[(d['value-type'] == 'Quantity shipped') & d['region'].isin(list(REGION) + ['Canada'])]
    out = pd.DataFrame({'Region': d['region'].map(lambda g: REGION.get(g, 'CA')), 'mineral': d['commodity'],
                        'Year': d['year'].astype(int), 'value': pd.to_numeric(d['value'], errors='coerce')})
    out = out.groupby(['Region', 'mineral', 'Year'], as_index=False)['value'].sum(min_count=1)
    return fill_suppressed(out, prior)


def _own_estimate(s: pd.Series) -> pd.Series:
    """A province's series with its blanks filled from its own reported years."""
    if s.notna().sum() == 0:
        return s.fillna(0.0)
    return s.interpolate(limit_area='inside').ffill().bfill()


def fill_suppressed(d: pd.DataFrame, prior: pd.DataFrame | None = None) -> pd.DataFrame:
    """Fill blank province cells (see the module docstring); adds a 'filled' flag. Drops Canada.
    Where no blank province has ever reported, the split uses ``prior`` (the placeholder's
    judged values for that mineral and year), else an equal split."""
    out = []
    pri = {}
    if prior is not None and len(prior):
        for (m, r), g in prior.groupby(['mineral', 'Region']):
            pri[(m, r)] = g.set_index('Year')['value'].sort_index()
    for m, g in d.groupby('mineral'):
        w = g.pivot_table(index='Year', columns='Region', values='value', aggfunc='first', dropna=False)
        provs = [c for c in w.columns if c != 'CA']
        if not provs:
            continue
        pw = w[provs]
        est = pw.apply(_own_estimate)
        filled = pw.copy()
        for y in pw.index:
            blank = [p for p in provs if pd.isna(pw.at[y, p])]
            if not blank:
                continue
            ca = w.at[y, 'CA'] if 'CA' in w.columns else float('nan')
            if pd.notna(ca):
                room = max(float(ca) - float(pw.loc[y, [p for p in provs if p not in blank]].sum()), 0.0)
                # a province's own nearest reported value; the placeholder's judged value
                # where it never reports
                def _prior(b):
                    if (m, b) not in pri:
                        return 0.0
                    ser = pri[(m, b)]
                    return float(ser.iloc[(ser.index.to_series() - y).abs().argmin()])
                wts = pd.Series({b: (max(float(est.at[y, b]), 0.0) if pw[b].notna().any() else _prior(b))
                                 for b in blank})
                wts = wts / wts.sum() if wts.sum() > 0 else pd.Series(1.0 / len(blank), index=blank)
                for p in blank:
                    filled.at[y, p] = room * wts[p]
            else:
                for p in blank:
                    filled.at[y, p] = est.at[y, p]
        flag = pw.isna()
        for p in provs:
            for y in pw.index:
                out.append((p, m, int(y), float(filled.at[y, p]), bool(flag.at[y, p])))
    return pd.DataFrame(out, columns=['Region', 'mineral', 'Year', 'value', 'filled'])


@lru_cache(maxsize=1)
def product_map() -> dict[tuple[str, str], tuple[str, float, str, str]]:
    """(mineral, region or 'all') -> (product node, factor, basis, ore group)."""
    return {(r['mineral'], r['region']): (r['product'], float(r['factor'] or 0), r['basis'], r.get('ore-group', ''))
            for r in _read(PRODUCT_FILE)}


def _lookup(mineral: str, region: str):
    m = product_map()
    return m.get((mineral, region)) or m.get((mineral, 'all'))


@lru_cache(maxsize=1)
def _splits() -> pd.DataFrame:
    return pd.read_csv(SPLIT_FILE, encoding='utf-8-sig', dtype=str)


@lru_cache(maxsize=1)
def _diamond_ug() -> dict:
    """Underground share of diamond ore by province and year, weighted by each mine's ore
    processed (mining-diamond-ore.csv, column underground-share)."""
    if not DIAMOND_ORE_FILE.exists():
        return {}
    m = pd.read_csv(DIAMOND_ORE_FILE)
    if 'underground-share' not in m.columns:
        return {}
    m = m.assign(ug=m['ore-processed-kt'] * m['underground-share'])
    g = m.groupby(['region', 'year'])[['ug', 'ore-processed-kt']].sum()
    return {k: (float(r['ug']) / float(r['ore-processed-kt']) if r['ore-processed-kt'] > 0 else None)
            for k, r in g.iterrows()}


def _diamond_underground(region: str, year: int) -> float | None:
    """The mine data's underground share for the year; after the file's last year, its last
    value with ore; None where the province has no mine data (the route split file applies)."""
    d = {k: v for k, v in _diamond_ug().items() if k[0] == region and v is not None}
    if not d:
        return None
    if (region, year) in d:
        return d[(region, year)]
    ys = sorted(y for _, y in d)
    return d[(region, ys[-1])] if year > ys[-1] else d[(region, ys[0])]


def route_share(region: str, product: str, route: str, year: int) -> float:
    """A route's share of its product (mining-route-split.csv), linear between anchors."""
    if len(ROUTES[product]) == 1:
        return 1.0
    if product == DIAMOND and route in ('open-pit', 'underground'):
        u = _diamond_underground(region, year)
        if u is not None:
            return u if route == 'underground' else 1.0 - u
    d = _splits()
    d = d[(d['region'] == region) & (d['product'] == product) & (d['route'] == f'{product}.{route}')]
    if d.empty:
        # no split recorded: all on the first route
        return 1.0 if route == ROUTES[product][0] else 0.0
    anchors = sorted(int(c) for c in d.columns if c.isdigit())
    y = min(max(year, anchors[0]), anchors[-1])
    lo = max(a for a in anchors if a <= y)
    hi = min(a for a in anchors if a >= y)
    vl, vh = float(d.iloc[0][str(lo)]), float(d.iloc[0][str(hi)])
    v = vl if hi == lo else vl + (vh - vl) * (y - lo) / (hi - lo)
    m = UG_ODDS.get(product)
    if m is not None and route in ('open-pit', 'underground'):
        u = 1.0 - v if route == 'open-pit' else v
        u = (m * u) / (m * u + (1.0 - u)) if 0.0 < u < 1.0 else u
        v = 1.0 - u if route == 'open-pit' else u
    return v


def _to_products(raw: pd.DataFrame, unmapped: set) -> pd.DataFrame:
    rows = []
    for r in raw.itertuples():
        hit = _lookup(r.mineral, r.Region)
        if hit is None:
            unmapped.add(r.mineral)
            continue
        product, factor, _, group = hit
        if not product or factor == 0:
            continue
        rows.append((r.Region, product, group, r.Year, r.value * factor, getattr(r, 'filled', False)))
    d = pd.DataFrame(rows, columns=['Region', 'Product', 'group', 'Year', 'Value', 'filled'])
    return d.groupby(['Region', 'Product', 'group', 'Year'], as_index=False).agg(Value=('Value', 'sum'), filled=('filled', 'any'))


def ore_scale(prod: pd.DataFrame) -> dict[tuple[str, int], float]:
    """(ore group, year) -> factor on the judged ore factors, so the national ore from them
    matches NRCan's CMQS ore milled (gold; copper, nickel, and zinc) or removed (diamonds),
    to 2017; the 2013-17 mean after, and the first year's before."""
    if not ORE_FILE.exists():
        return {}
    ore = pd.read_csv(ORE_FILE, dtype={'naics': str})
    out = {}
    for g, measure in ORE_MEASURE.items():
        o = ore[(ore['naics'] == g) & (ore['measure'] == measure)].set_index('year')['value'] * 1000.0
        est = prod[prod['group'] == g].groupby('Year')['Value'].sum()
        k = {int(y): float(o[y]) / float(est[y]) for y in o.index if y in est.index and est[y] > 0}
        if not k:
            continue
        held = [k[y] for y in ORE_HOLD if y in k] or [k[max(k)]]
        for y in set(prod['Year']):
            y = int(y)
            out[(g, y)] = k.get(y, k[min(k)] if y < min(k) else sum(held) / len(held))
    return out


def diamond_ore(prod: pd.DataFrame) -> pd.DataFrame:
    """Diamond activity is ore processed by mine (config/activity-share/mining-diamond-ore.csv),
    summed by province, for the years the file covers. Later years take the carats path
    times each province's last-year ratio of mine ore to the carats path. The carats x
    judged factor x CMQS ore-removed path ran 25-70% above the mines' ore processed in the NT
    from 2006 (Brad 2026-12-10)."""
    if not DIAMOND_ORE_FILE.exists():
        return prod
    m = pd.read_csv(DIAMOND_ORE_FILE)
    ore = m.groupby(['region', 'year'])['ore-processed-kt'].sum() * 1000.0
    last = int(m['year'].max())
    d = prod[prod['Product'] == DIAMOND]
    rest = prod[prod['Product'] != DIAMOND]
    rows = []
    for region in sorted(set(d['Region']) | set(m['region'])):
        path = d[d['Region'] == region].set_index('Year')['Value']
        base = float(path.get(last, 0.0))
        k = float(ore.get((region, last), 0.0)) / base if base > 0 else 0.0
        for y in sorted(set(path.index) | set(range(FIRST_YEAR, last + 1))):
            v = float(ore.get((region, y), 0.0)) if y <= last else float(path.get(y, 0.0)) * k
            if v > 0 or y <= last:   # zeros too, so a closed mine's series is not extended
                rows.append({'Region': region, 'Product': DIAMOND, 'Year': y, 'Value': v, 'filled': False})
    print(f'  diamond ore from {DIAMOND_ORE_FILE.name} to {last}: '
          + ', '.join(f"{r} {ore.xs(r, level='region').get(2019, 0) / 1e6:.2f}" for r in sorted(m['region'].unique())) + ' Mt in 2019')
    return pd.concat([rest, pd.DataFrame(rows)], ignore_index=True)


def calibrate_route_splits(prod: pd.DataFrame, year: int = 2005) -> None:
    """M4: one multiplier per product on the odds of underground, in every province, so
    the national underground share in 2005 matches NRCan's Table 31 (Canadian Minerals
    Yearbook, 2006): metal ore against gold plus copper-nickel-zinc ore, diamond ore
    against diamond mines. The judged provincial splits keep their shape over time."""
    UG_ODDS.clear()
    if not MINE_TYPE_FILE.exists():
        return
    t = pd.read_csv(MINE_TYPE_FILE, dtype={'naics': str})
    for product, codes in UG_TARGET.items():
        x = t[t['naics'].isin(codes)]
        target = float(x['underground-ore_kt'].sum()) / float(x['total-ore_kt'].sum())
        q = prod[(prod['Product'] == product) & (prod['Year'] == year)].set_index('Region')['Value']
        if q.sum() <= 0:
            continue

        def share(m):
            UG_ODDS[product] = m
            ug = sum(v * route_share(r, product, 'underground', year) for r, v in q.items())
            return ug / q.sum()
        lo, hi = 1e-4, 1e4
        for _ in range(80):
            mid = (lo * hi) ** 0.5
            lo, hi = (mid, hi) if share(mid) < target else (lo, mid)
        UG_ODDS[product] = (lo * hi) ** 0.5
        UG_ODDS.pop(product)
        before = share(1.0)
        UG_ODDS[product] = (lo * hi) ** 0.5
        print(f'  underground share of {product.rsplit(".", 1)[-1]} ore, {year}: {before:.2f} judged -> {target:.2f} '
              f'(NRCan Table 31; odds x {UG_ODDS[product]:.3g})')


def main() -> pl.DataFrame:
    real = TABLE.exists()
    unmapped: set = set()
    ph_raw = read_statcan(PLACEHOLDER) if PLACEHOLDER.exists() else None
    if real:
        prod = _to_products(read_statcan(TABLE, ph_raw), unmapped)
        print(f'Mining activity from {TABLE.name}', end='')
        if NRCAN.exists():
            first_sc = int(prod['Year'].min())
            nr = _to_products(read_nrcan(NRCAN), unmapped)
            nr = nr[nr['Year'] < first_sc]
            prod = pd.concat([nr, prod], ignore_index=True)
            print(f' and, before {first_sc}, {NRCAN.name}')
        else:
            print(f'; years before its first from {PLACEHOLDER.name} (a scaled path, not data)')
        ph = _to_products(ph_raw, set()) if ph_raw is not None else prod.iloc[0:0]
    else:
        print(f'Mining activity from {PLACEHOLDER.name}  (PLACEHOLDER: not data, see its .md)')
        prod = _to_products(ph_raw, unmapped)
        ph = prod.iloc[0:0]
    unmapped = {m for m in unmapped if 'dollars' not in m}
    if unmapped:
        print(f'  minerals with no row in {PRODUCT_FILE.name} (left out): {", ".join(sorted(unmapped))}')
    k = ore_scale(prod)
    if k:
        prod['Value'] = [v * k.get((g, int(y)), 1.0) for v, g, y in zip(prod['Value'], prod['group'], prod['Year'])]
        for g in ORE_MEASURE:
            ks = [k[(g, y)] for y in (2000, 2010, 2017, 2019) if (g, y) in k]
            print(f'  ore factors x CMQS level, {g}: ' + ', '.join(f'{x:.2f}' for x in ks) + ' (2000, 2010, 2017, 2019+)')
    prod = prod.groupby(['Region', 'Product', 'Year'], as_index=False).agg(Value=('Value', 'sum'), filled=('filled', 'any'))
    prod = diamond_ore(prod)
    calibrate_route_splits(prod)
    first = 2019 if (real and NRCAN.exists()) else int(prod['Year'].min())
    nrcan = real and NRCAN.exists()
    src_real = (f'StatCan 16-10-0022-01 ({TABLE.name})' if real else f'PLACEHOLDER for StatCan 16-10-0022-01 ({PLACEHOLDER.name})') \
        + (f'; before {first}, NRCan Table G01 shipments ({NRCAN.name})' if nrcan else '') \
        + ' x config/activity-share/mining-activity-product.csv' + ('; ore factors at the NRCan CMQS level' if k else '')
    out = []
    keys = set(map(tuple, prod[['Region', 'Product']].values)) | set(map(tuple, ph[['Region', 'Product']].values))
    for region, product in sorted(keys):
        g = prod[(prod['Region'] == region) & (prod['Product'] == product)].set_index('Year')
        s = g['Value'].sort_index() if len(g) else pd.Series(dtype=float)
        filled = set(g.index[g['filled']]) if len(g) else set()
        note = {}
        if real and not nrcan:
            p = ph[(ph['Region'] == region) & (ph['Product'] == product)].set_index('Year')['Value'].sort_index()
            base_real = float(s.get(first, 0.0)) if len(s) else 0.0
            base_ph = float(p.get(first, 0.0)) if len(p) else 0.0
            back = {}
            for y in range(FIRST_YEAR, first):
                if base_real > 0 and base_ph > 0:
                    back[y] = base_real * float(p.get(y, 0.0)) / base_ph
                    note[y] = f'before {first}: placeholder path scaled to the real {first} value'
                elif base_real > 0:
                    back[y] = base_real
                    note[y] = f'before {first}: held at the real {first} value (no placeholder path)'
                else:
                    back[y] = float(p.get(y, 0.0))
                    note[y] = f'before {first}: placeholder value (none in the real table from {first})'
            s = pd.concat([pd.Series(back, dtype=float), s]).sort_index()
        s = s[s.index >= FIRST_YEAR]
        if s.empty or s.max() <= 0:
            continue
        s = s.reindex(range(FIRST_YEAR, int(s.index.max()) + 1)).interpolate(limit_area='inside').fillna(0.0)
        last = int(s.index.max())
        base = float(s.get(CAGR_END, s.iloc[-1]))
        if base > 0 and s.get(CAGR_START, 0) > 0:
            proj = extend_cagr_periods(base, compute_cagr(s, CAGR_START, CAGR_END), CAGR_PERIODS, anchor_year=last)
            how = f'after {last}: Heavy Industry CAGR {CAGR_START}-{CAGR_END}, dampened'
        else:
            proj = extend_constant(s, end_year=EXTEND_TO)
            how = f'after {last}: held'
        proj = proj[proj.index > last]
        full = pd.concat([s, proj])
        for y, v in full.items():
            y = int(y)
            if y > EXTEND_TO:
                continue
            why = note.get(y) or (how if y > last else ('confidential or unavailable cell filled from the Canada total'
                                                         if y in filled else ''))
            for route in ROUTES[product]:
                share = route_share(region, product, route, y)
                out.append({'Region': region, 'Product': product, 'Route': f'{product}.{route}', 'Unit': UNIT[product],
                            'Source': src_real + ('; route split config/activity-share/mining-route-split.csv'
                                                  if len(ROUTES[product]) > 1 else '') + (f'; {why}' if why else ''),
                            'Year': y, 'Value': float(v) * share})
    df = pl.DataFrame(out).sort(['Region', 'Route', 'Year'])
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    df.write_csv(OUTPUT)
    print(f'  {df.height:,} rows -> {OUTPUT}')
    return df


if __name__ == '__main__':
    main()
