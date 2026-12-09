"""Give light industry's provincial service ratios each province's own fuel structure
(Brad 2026-12-09, IA47).

The provincial ratio files keep each sub-industry's Canada intensity and service split
and scale a province's total to its CEUD Other Manufacturing total by one factor for all
fuels. So every province gets Canada's fuel structure: BC's services used 18.3 PJ of
electricity against RESD's 13.2 in 2019 and too little gas, and the single k fell below 1
in most years in BC, the Atlantic provinces, and Saskatchewan. This rescales the ratios by
fuel group, province by province, against StatCan RESD on the all-fuels-in basis (IA36),
2018-22 means, at 2020 shares, before any k:

  1. Wood products' heat services (drying, forming-pressing, process heating, HVAC heating,
     steam, steam-heated drying; not the cogeneration kiln rows, IA37, sized from the
     generation fuel directly) are scaled so wood products' heat energy equals the
     province's wood-products wood waste (biomass-demand.csv: the province's 25-10-0031
     total, with Canada's wood-products part from CEEDC allocated by wood-weighted
     sub-industry output, IA48) over the province's NAICS 321 wood share of heat fuels
     (Canada's from CEEDC GJ_offsite, all fuels in, 2018-22, split by sub-industry mix,
     IA48). CEEDC's provincial sheets do not break out NAICS 321, so this is the only
     provincial handle on wood products' heat.
  2. The other heat services (all products but wood products' heat, off-road transport
     included) are scaled to the province's fuels left after wood products' heat and the
     residual's fuels:          f_t = fuels left / their fuel use
  3. The electric services (machine drive, lighting, cooling, refrigeration) are scaled to
     the province's electricity left after the heat services' electricity and the
     residual's:                f_e = electricity left / their electricity use

The residual (energy no service represents) and the cogeneration rows keep their values.
Territories are left alone: their RESD is too small and noisy (IA34 uses national k x a
markup there). Factors are clipped to 0.3-3 and logged. Every changed row's note says so.

Rewrites config/activity-share/light-industrial-service-share.csv in place; does nothing if
the rows already say IA47.

    PYTHONPATH=src python tools/provincial_fuel_level.py
"""
from __future__ import annotations

import sys

import pandas as pd

from CIMS.data_processing.common import paths

SHARE = paths.CONFIG / 'activity-share' / 'light-industrial-service-share.csv'
CEEDC = paths.EXTRACTED / 'ceedc' / 'naics-2025' / 'manufacturing_energy-and-generation.csv'
HEAD = '<sector>.light-industrial.service.'
ELEC_NODES = ('machine-drive', 'lighting', 'hvac.cooling', 'refrigeration')
WOOD = 'wood-products'
COGEN = 'process heat from steam: drying (cogeneration)'
YEARS = range(2018, 2023)
SHARE_YEAR = 2020
HEAT_FUELS = ('Wood', 'NG', 'HFO', 'Propane', 'Steam', 'Coal', 'Petcoke')
CLIP = (0.3, 3.0)
TAG = 'IA47'


def _wood_heat_share() -> float:
    c = pd.read_csv(CEEDC, dtype={'naics': str})
    c = c[(c['sheet'] == 'GJ_offsite') & (c['naics'] == '321') & c['year'].isin(YEARS)]
    heat = c[c['fuel'].isin(HEAT_FUELS)].groupby('fuel')['value'].sum()
    return float(heat.get('Wood', 0.0) / heat.sum())


def _provincial_wood_share(national: float) -> dict[str, float]:
    """IA48: each province's NAICS 321 wood share of heat fuels, from its sub-industry mix
    (36-10-0488 output, 2016-19 mean, before the 2020-22 price spike) and the judged wood
    share and heat per dollar of each sub-industry, scaled so Canada's equals `national`."""
    from CIMS.data_processing.source.stats_can import biomass_demand as bd
    w = pd.read_csv(paths.CONFIG / 'activity-share' / 'wood-products-subindustry.csv')
    o = pd.read_csv(paths.EXTRACTED / 'gov-can' / 'statcan' / 'activity' / '36100488.csv',
                    usecols=['REF_DATE', 'GEO', 'Industry', 'VALUE'])
    o = o[o['Industry'].isin(w['industry']) & o['REF_DATE'].between(*bd.HOLD_YEARS)]
    o = o.groupby(['GEO', 'Industry'])['VALUE'].mean().unstack()
    heat = o.mul(w.set_index('industry')['heat_per_output'])
    wood = heat.mul(w.set_index('industry')['wood_share'])
    s = wood.sum(axis=1) / heat.sum(axis=1)
    c = national / s['Canada']
    return {bd.SAWMILL_GEO[g]: c * v for g, v in s.items() if g in bd.SAWMILL_GEO}


def _wood_waste() -> dict[str, float]:
    from CIMS.data_processing.source.stats_can.biomass_demand import load_biomass_demand
    b = load_biomass_demand()
    b = b[(b['cims_sector'] == 'Light Industrial') & (b['cims_fuel'] == 'Solid Biomass') & b['year'].isin(YEARS)]
    return (b.groupby('region')['tj'].sum() * 1000 / len(YEARS)).to_dict()      # GJ


def _clip(f: float) -> float:
    return min(max(f, CLIP[0]), CLIP[1])


def main() -> int:
    from CIMS.data_processing.sector import light_industrial_hierarchy as h
    from CIMS.data_processing.sector import light_industrial_level as lv
    d = pd.read_csv(SHARE, encoding='utf-8-sig', dtype=str)
    if d['note'].fillna('').str.contains(TAG).any():
        print(f'{SHARE.name}: already rescaled ({TAG}); nothing to do')
        return 0
    d['value_f'] = pd.to_numeric(d['value'])
    d['node'] = d['target'].str.removeprefix(HEAD)
    d['product'] = d['branch'].str.rsplit('.', n=1).str[-1]
    is_res = d['target'] == 'residual-fuel'
    is_elec = d['node'].isin(ELEC_NODES)
    is_cogen = d['request'] == COGEN
    is_wood_heat = (d['product'] == WOOD) & ~is_res & ~is_elec & ~is_cogen & (d['node'] != 'off-road-transport')
    is_other_heat = ~is_res & ~is_elec & ~is_cogen & ~is_wood_heat
    w_nat = _wood_heat_share()
    w_prov = _provincial_wood_share(w_nat)
    wood = _wood_waste()
    print(f'NAICS 321 wood share of heat fuels (CEEDC, all fuels in, 2018-22): {w_nat:.3f}; by province (IA48): '
          + ', '.join(f'{r} {v:.3f}' for r, v in w_prov.items()))
    factors = {}
    for region in lv.PROVINCES:
        x = d[d['region'] == region]
        gdp = h.product_gdp(region)
        e = {}   # group -> (electricity, fuel) GJ
        for i, r in x.iterrows():
            q = r['value_f'] * gdp.get(r['product'], 0.0)
            if q == 0 or is_res[i]:
                continue
            el = fu = 0.0
            for f, v in lv.node_energy(r['target'], region, SHARE_YEAR):
                if f == 'Electricity':
                    el += q * v
                else:
                    fu += q * v
            g = 'elec' if is_elec[i] else 'cogen' if is_cogen[i] else 'wood' if is_wood_heat[i] else 'heat'
            a = e.setdefault(g, [0.0, 0.0])
            a[0] += el
            a[1] += fu
        # targets: RESD all-in, 2018-22 mean, less the residual (at the RESD mix)
        ys = lv._years(region)
        tgt = pd.concat([ys[y][0] for y in YEARS if y in ys], axis=1).mean(axis=1)
        res = sum(r['value_f'] * gdp.get(r['product'], 0.0) for i, r in x.iterrows() if is_res[i])
        T = float(tgt.sum())
        T_e = float(tgt.get('Electricity', 0.0)) * (1 - res / T)
        T_f = (T - float(tgt.get('Electricity', 0.0))) * (1 - res / T)
        ce, cf = e.get('cogen', [0.0, 0.0])
        we, wf = e.get('wood', [0.0, 0.0])
        he, hf = e.get('heat', [0.0, 0.0])
        ee, _ = e.get('elec', [0.0, 0.0])
        # 1. wood products' heat to the province's wood waste
        w_share = w_prov.get(region, w_nat)
        w_tgt = wood.get(region, 0.0) / w_share if w_share > 0 else 0.0
        f_w = _clip((w_tgt - ce - cf) / (we + wf)) if (we + wf) > 0 and w_tgt > 0 else 1.0
        # 2. other heat to the fuels left; 3. electric services to the electricity left
        f_t = _clip((T_f - cf - f_w * wf) / hf) if hf > 0 else 1.0
        f_e = _clip((T_e - ce - f_w * we - f_t * he) / ee) if ee > 0 else 1.0
        factors[region] = (f_w, f_t, f_e)
        for i in x.index:
            f, why = (f_w, 'wood products heat to 25-10-0031 wood waste') if is_wood_heat[i] else \
                (f_t, "heat services to the province's fuels") if is_other_heat[i] else \
                (f_e, "electric services to the province's electricity") if is_elec[i] else (None, '')
            if f is None:
                continue
            d.at[i, 'value_f'] *= f
            d.at[i, 'note'] = ((d.at[i, 'note'] if isinstance(d.at[i, 'note'], str) else '')
                               + f'; x {f:.3f}: {why} (RESD all-in 2018-22, {TAG})').lstrip('; ')
        print(f'  {region}: wood heat x {f_w:.3f}, other heat x {f_t:.3f}, electric x {f_e:.3f}')
    changed = d['note'].fillna('').str.contains(TAG)
    d.loc[changed, 'value'] = d.loc[changed, 'value_f'].map(lambda v: f'{v:.6g}')
    d.drop(columns=['value_f', 'node', 'product']).to_csv(SHARE, index=False, encoding='utf-8-sig', lineterminator='\n')
    print(f'{SHARE.name}: {int(changed.sum())} rows rescaled ({TAG})')
    return 0


if __name__ == '__main__':
    sys.exit(main())
