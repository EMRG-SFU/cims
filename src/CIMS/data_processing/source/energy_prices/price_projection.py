"""
Extend the 2000-HIST_END prices (price_history.py) to 2100 and write the model-input files.

Projections come straight from CER Energy Futures files in extracted/gov-can/cer (benchmark prices for crude and gas,
end-use prices for electricity), applied to the historical level fuel by fuel with the method table METHODS below.
Production cost (PC) and the end-use price of each sector group are projected separately; the multiplier is
end-use / PC in every year. 2051-2100 is held at 2050.

Methods (pc = production cost, end = group end-use price):
    cer_nit       PC = CER NIT (Current Measures), converted as in the historical build
    crude         PC = anchor PC x CER WTI(y) / WTI(anchor)
    brent         PC = anchor PC x CER Brent(y) / Brent(anchor)
    cer_elec      CER end-use electricity price (province, sector) path, rescaled onto the anchor
    additive      end = projected PC + mean real adder (end - PC) over the anchor years
    pcratio       end = projected PC x mean (end / PC) over the anchor years
    follow:X      projected value of fuel X (same region / group) x mean ratio over the anchor years
    flat          mean over the anchor years
Anchor: 'last' (k from the last historical year, HIST_END, alone) or '3yr' (mean of the last 3 historical years,
for fuels with an unusual last year).

Runs price_history.main() first. Outputs (processed/energy-prices; read through energy_prices.load):
    energy-prices.csv               production cost by fuel (region or 'generic'), 2000-2100, 2025_CAD/GJ
    energy-price-multipliers.csv    end-use price / production cost by region x fuel x CIMS sector, 2000-2100;
                                    the end-use price includes the four taxes
    tax-federal-fuel.csv            federal fuel tax (excise), 2025_CAD/GJ, same rows as the multipliers
    tax-provincial-fuel.csv         provincial road fuel tax + city transit tax
    tax-federal-sales.csv           GST (and the federal part of HST)
    tax-provincial-sales.csv        provincial part of HST, QST, PST/RST
Taxes after HIST_END: per-litre fuel taxes held at their HIST_END real value, sales taxes at their HIST_END share of
the end-use price; 2051-2100 held at 2050 like the prices.
"""
import numpy as np
import pandas as pd

from CIMS.data_processing.source.energy_prices import price_history
from CIMS.data_processing.source.energy_prices.price_history import (
    OUT, CER_DIR, PROV, C, PY, PC_, HIST_END, UNIT, convert_series)
from CIMS.data_processing.utils.extractors.cer import find_cer_file
from CIMS.data_processing.common import paths

CER_PROCESSED = paths.PROCESSED / 'gov-can/cer'   # cer_source_files output: carbon removed, 2000-2004 back-cast

SCENARIO = 'Current Measures'
PROJ_END, CER_END = 2100, 2050
ANCHORS = {'last': [HIST_END], '3yr': [HIST_END - 2, HIST_END - 1, HIST_END]}

M = lambda pc, end, anchor='last': {'pc': pc, 'end': end, 'anchor': anchor}
METHODS = {
    # gas family: CER NIT; end-use = NIT + adder over the last 3 years
    'Natural Gas': M('cer_nit', 'additive', '3yr'),
    'Natural Gas Feedstock': M('cer_nit', 'additive', '3yr'),
    'Renewable Natural Gas': M('follow:Natural Gas', 'follow:Natural Gas', '3yr'),
    'Ethane': M('cer_nit', 'additive', '3yr'),
    # refinery fuel gas and black liquor: base-year gas price moved with gasoline (price_history.py)
    'Refinery Fuel Gas': M('follow:Gasoline', 'pcratio'),
    'Black Liquor': M('follow:Gasoline', 'pcratio'),
    # refined products: CER Brent path, end-use margins held (jet keeps its 1.08 ratio)
    'Gasoline': M('brent', 'additive'),
    'Diesel': M('brent', 'additive'),
    'Kerosene': M('follow:Diesel', 'follow:Diesel'),
    'Light Fuel Oil': M('brent', 'additive'),
    'Heavy Fuel Oil': M('brent', 'additive'),
    'Jet Fuel': M('brent', 'pcratio'),
    # non-energy liquids: CER Brent path, distribution margin held
    'Asphalt': M('brent', 'additive'),
    'Lubricants': M('brent', 'additive'),
    'Naphtha Specialties': M('brent', 'additive'),
    'Petrochemical Feedstock': M('brent', 'additive'),
    'Other Non-Energy Products': M('brent', 'additive'),
    # NGLs: crude (WTI) path, margins held
    'Propane': M('crude', 'additive'),
    'Butane': M('crude', 'additive'),
    'LPG': M('crude', 'additive'),
    # electricity (exogenous): CER end-use electricity prices by province and sector
    'Electricity': M('cer_elec', 'cer_elec'),
    # biofuels (exogenous): CER-based fossil projection x AFDC premium (last 3 years); 'flat' = old CIMS method
    'Ethanol': M('follow:Gasoline', 'follow:Gasoline', '3yr'),
    'Renewable Gasoline': M('follow:Gasoline', 'follow:Gasoline', '3yr'),
    'Biodiesel': M('follow:Diesel', 'follow:Diesel', '3yr'),
    'Renewable Diesel': M('follow:Diesel', 'follow:Diesel', '3yr'),
    'SAF': M('follow:Jet Fuel', 'follow:Jet Fuel', '3yr'),
    # held flat (as in the old projection)
    'Hydrogen': M('flat', 'flat'),
    'Thermal Coal': M('flat', 'flat'),
    'Metallurgical Coal': M('flat', 'flat'),
    'Coke': M('flat', 'flat'),
    'Petroleum Coke': M('flat', 'flat'),
    'Uranium': M('flat', 'flat'),
    'Solid Biomass': M('flat', 'flat'),
    # waste: thermal coal proxy
    'Waste': M('follow:Thermal Coal', 'follow:Thermal Coal'),
}
DEFAULT = M('flat', 'flat')
ELEC_SECTOR = {'Residential': 'Residential', 'Commercial': 'Commercial', 'Industrial': 'Industrial',
               'Transportation Passenger': 'Commercial', 'Transportation Freight': 'Commercial',
               'Electricity': 'Industrial'}
PROJ = list(range(HIST_END + 1, PROJ_END + 1))


def method(e):
    return METHODS.get(e, DEFAULT)


def cer_paths():
    b = pd.read_csv(find_cer_file(CER_DIR, 'benchmark-prices'))       # latest CER release
    b = b[b.Scenario == SCENARIO]
    nit = b[b.Variable.str.startswith('Nova')].set_index('Year').Value
    nit = convert_series(nit, 'USD', PY, PC_, from_year=2025) / C['mmbtu_to_gj']   # CER EF2026 benchmarks are 2025 US$
    wti = b[b.Variable.str.startswith('West Texas')].set_index('Year').Value
    brent = b[b.Variable.str.startswith('Brent')].set_index('Year').Value
    p = pd.read_csv(find_cer_file(CER_PROCESSED, 'end-use-prices'))
    p = p[(p.Scenario == SCENARIO) & (p.Fuel == 'Electricity')]
    p = p.assign(region=p.Area.map(PROV))
    elec = {(r, s): g.set_index('Year')['Sum of Price'].sort_index() for (r, s), g in p.groupby(['region', 'Sector'])}
    return nit, wti, brent, elec


def extend(s):
    """Series indexed by year -> 2000-2100, flat after its last value (2050)."""
    s = s.dropna()
    out = s.reindex(range(2000, PROJ_END + 1))
    return out.ffill()


def kratio(new, old, yrs):
    r = (new.reindex(yrs) / old.reindex(yrs)).replace([np.inf, -np.inf], np.nan).dropna()
    return r.mean() if len(r) else np.nan


PER_UNIT_TAXES = ['Federal fuel tax', 'Provincial fuel tax']
SALES_TAXES = ['Federal sales tax', 'Provincial sales tax']


TAX_FILES = {'Federal fuel tax': 'tax-federal-fuel.csv', 'Provincial fuel tax': 'tax-provincial-fuel.csv',
             'Federal sales tax': 'tax-federal-sales.csv', 'Provincial sales tax': 'tax-provincial-sales.csv'}


def project_taxes(groups, end_out):
    """Group-level taxes 2000-2100: history, then per-litre taxes held at their HIST_END real value and sales taxes
    at their HIST_END share of the projected end-use price (to 2050), then held flat like the prices."""
    last = groups[groups.Year == HIST_END].set_index(['Energy', 'Region', 'Group'])
    out = {}
    for (e, r, g), h in groups.groupby(['Energy', 'Region', 'Group']):
        h = h.set_index('Year')
        a, end = last.loc[(e, r, g)], end_out[(e, r, g)]
        for c in PER_UNIT_TAXES + SALES_TAXES:
            s = h[c].reindex(range(2000, PROJ_END + 1))
            if c in PER_UNIT_TAXES:
                s.loc[HIST_END + 1:] = a[c]
            else:
                share = a[c] / a['End-use price'] if a['End-use price'] else 0.0
                s.loc[HIST_END + 1:] = share * end.loc[HIST_END + 1:]
            out[(e, r, g, c)] = s
    return out


def main():
    t = price_history.main()
    new_pc, new_m, hist = t['prices'], t['multipliers'], t['groups']
    OUT.mkdir(parents=True, exist_ok=True)
    nit, wti, brent, elec = cer_paths()

    npc = {k: g.set_index('Year').Price for k, g in new_pc.groupby(['Energy', 'Region'])}

    def pc_key(e, r, table):
        return (e, r) if (e, r) in table else (e, 'generic')

    hist_end = {k: g.set_index('Year')['End-use price'] for k, g in hist.groupby(['Energy', 'Region', 'Group'])}
    hist_pcg = {k: g.set_index('Year')['Production cost'] for k, g in hist.groupby(['Energy', 'Region', 'Group'])}

    # ---- production cost projections (keyed like energy_prices: region or 'generic') ----
    pc_out, pc_lab = {}, {}

    def project_pc(e, rk):
        if (e, rk) in pc_out:
            return pc_out[(e, rk)]
        m = method(e)
        yrs = ANCHORS[m['anchor']]
        h = npc[(e, rk)]
        a = h.reindex(yrs).mean()
        kind = m['pc']
        if kind == 'cer_nit':
            # level from the years where the history is the CER NIT itself (2025 uses the actual Alberta gas price)
            p, lab = nit * kratio(h, nit, [y for y in yrs if y < 2025]), 'CER NIT'
        elif kind == 'crude':
            p, lab = a * wti / wti.reindex(yrs).mean(), 'anchor x CER WTI path'
        elif kind == 'brent':
            p, lab = a * brent / brent.reindex(yrs).mean(), 'anchor x CER Brent path'
        elif kind == 'cer_elec':
            r = rk if rk != 'generic' else 'ON'
            c = elec[(r, 'Industrial')]
            p, lab = a * c / c.reindex(yrs).mean(), 'anchor x CER industrial electricity path'
        elif kind.startswith('follow:'):
            x = kind.split(':', 1)[1]
            xk = pc_key(x, rk, npc)
            px = project_pc(x, xk[1])
            p, lab = px * kratio(h, npc[xk], yrs), f'{x} projection x ratio'
        else:
            p, lab = pd.Series(a, index=PROJ), 'flat'
        s = h.reindex(range(2000, HIST_END + 1)).combine_first(p.reindex(range(HIST_END + 1, CER_END + 1)))
        pc_out[(e, rk)], pc_lab[(e, rk)] = extend(s), f"{lab} (anchor {m['anchor']})"
        return pc_out[(e, rk)]

    for (e, rk) in npc:
        project_pc(e, rk)

    # ---- group end-use projections ----
    end_out, end_lab = {}, {}

    def project_end(e, r, g):
        if (e, r, g) in end_out:
            return end_out[(e, r, g)]
        m = method(e)
        yrs = ANCHORS[m['anchor']]
        h = hist_end[(e, r, g)]
        a = h.reindex(yrs).mean()
        kind = m['end']
        pcp = pc_out[pc_key(e, r, pc_out)]
        if kind == 'additive':
            adder = (h - hist_pcg[(e, r, g)]).reindex(yrs).mean()
            p, lab = pcp + adder, 'projected PC + adder'
            if (p.reindex(PROJ).dropna() <= 0).any():       # a negative margin would push the price to <= 0
                ratio = (h / hist_pcg[(e, r, g)]).reindex(yrs).mean()
                p, lab = pcp * ratio, 'projected PC x end/PC ratio (adder would go <= 0)'
        elif kind == 'pcratio':
            ratio = (h / hist_pcg[(e, r, g)]).reindex(yrs).mean()
            p, lab = pcp * ratio, 'projected PC x end/PC ratio'
        elif kind == 'cer_elec':
            c = elec.get((r, ELEC_SECTOR[g]))
            p, lab = (a * c / c.reindex(yrs).mean(), f'anchor x CER {ELEC_SECTOR[g].lower()} electricity path') \
                if c is not None else (pd.Series(a, index=PROJ), 'flat')
        elif kind.startswith('follow:'):
            x = kind.split(':', 1)[1]
            gx = g
            # power generation: fuels priced at the industrial price (no thermal-plant series) follow X's
            # industrial path, not X's noisy thermal-plant cost
            if g == 'Electricity' and (e, r, 'Industrial') in hist_end and \
                    np.allclose(h.loc[:HIST_END], hist_end[(e, r, 'Industrial')].loc[:HIST_END], equal_nan=True):
                gx = 'Industrial'
            px = project_end(x, r, gx)
            p, lab = px * kratio(h, hist_end[(x, r, gx)], yrs), f'{x} projection x ratio' + \
                (' (industrial path)' if gx != g else '')
        else:
            p, lab = pd.Series(a, index=PROJ), 'flat'
        s = h.reindex(range(2000, HIST_END + 1)).combine_first(p.reindex(range(HIST_END + 1, CER_END + 1)))
        end_out[(e, r, g)], end_lab[(e, r, g)] = extend(s), f"{lab} (anchor {m['anchor']})"
        return end_out[(e, r, g)]

    for (e, r, g) in hist_end:
        project_end(e, r, g)

    # ---- model-input files ----
    rows = []
    for (e, rk), s in pc_out.items():
        src = new_pc[(new_pc.Energy == e) & (new_pc.Region == rk)].set_index('Year').Source
        unit = new_pc[(new_pc.Energy == e)].Unit.iloc[0]
        for y, v in s.items():
            rows.append((rk, e, unit, src.get(y, f'Projection: {pc_lab[(e, rk)]}'), y, v))
    prices = pd.DataFrame(rows, columns=['Region', 'Energy', 'Unit', 'Source', 'Year', 'Price'])
    prices.to_csv(OUT / 'energy-prices.csv', index=False)

    nm = new_m[new_m.Year == HIST_END]
    proj_m = []
    for (e, r, g), sec in nm.groupby(['Energy', 'Region', 'Group']).Sector:
        pcs = pc_out[pc_key(e, r, pc_out)]
        mult = (end_out[(e, r, g)] / pcs).reindex(PROJ)
        lab = f'Projection: {end_lab[(e, r, g)]}'
        for s_ in sec:
            proj_m.append(pd.DataFrame({'Region': r, 'Energy': e, 'Sector': s_, 'Group': g, 'Unit': 'ratio',
                                        'Source': lab, 'Year': PROJ, 'Multiplier': mult.values}))
    m_all = pd.concat([new_m.assign(Unit='ratio')] + proj_m).sort_values(['Region', 'Energy', 'Sector', 'Year'])
    m_all[['Region', 'Energy', 'Sector', 'Unit', 'Source', 'Year', 'Multiplier']].to_csv(
        OUT / 'energy-price-multipliers.csv', index=False)

    # ---- the four taxes, same rows as the multipliers (every CIMS sector takes its group's tax) ----
    taxes = project_taxes(hist, end_out)
    keys = m_all[['Region', 'Energy', 'Sector', 'Group', 'Year']].reset_index(drop=True)
    for c, fname in TAX_FILES.items():
        v = [taxes[(e, r, g, c)][y] for e, r, g, y in zip(keys.Energy, keys.Region, keys.Group, keys.Year)]
        keys[['Region', 'Energy', 'Sector']].assign(Unit=UNIT, Source=c, Year=keys.Year, Value=v).to_csv(
            OUT / fname, index=False)
    print('wrote', OUT)


if __name__ == '__main__':
    main()
