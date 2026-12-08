"""Restate wood products' service ratios for all of NAICS 321: sawmills plus panel and
engineered-wood mills (Brad 2026-12-08, IA38).

The ratio files took wood products from CEUD Table 28, which is sawmills (NAICS 3211)
only: its energy equals CEEDC's 3211. The model applies those ratios to the GDP of all of
NAICS 321 (StatCan 36-10-0711), so the panel mills (321216 particle board and fibreboard;
321211-321217 veneer, plywood, OSB, and engineered wood) were counted at sawmill
intensities. This rescales each group of wood products' requests from sawmills' energy
per dollar to NAICS 321's (CEEDC NAICS 2025, sheet GJ, Canada, 2018-22 means), by the
fuels that group uses:

    electric services (machine drive, lighting, cooling, refrigeration)   electricity
    off-road transport                                                   middle distillates
    heat (drying, forming-pressing, process heating, HVAC heating)       wood, gas, oil,
                                                                         propane, steam
    energy not represented by a service                                  all fuels

    factor = (NAICS 321 GJ / NAICS 321 GDP) / (NAICS 3211 GJ / CEUD Table 28 GDP)

and re-splits the process heat between drying, forming-pressing, and process heating by
each subsector's share of the heat fuels: sawmills keep their split (drying 80%,
forming-pressing 15%, process heating 5%); panel and engineered-wood mills take a judged
65% / 30% / 5% (veneer, strand, and fibre dryers, and hot presses). Drying keeps its split
between direct-fired and steam-delivered heat (IA33). The cogeneration rows (IA37) are
sized directly and left alone.

Rewrites config/activity-share/light-industrial-service-share.csv in place; does nothing
if the rows already say NAICS 321.

    PYTHONPATH=src python tools/wood_products_naics_321.py
"""
from __future__ import annotations

import sys

import pandas as pd

from CIMS.data_processing.common import paths

SHARE = paths.CONFIG / 'activity-share' / 'light-industrial-service-share.csv'
CEEDC = paths.EXTRACTED / 'ceedc' / 'naics-2025' / 'manufacturing_energy-and-generation.csv'
HEAD = '<sector>.light-industrial'
WOOD = f'{HEAD}.product.wood-products'
T28_GDP = 4557.8          # CEUD Table 28 GDP, 2018-22 mean (M 2017 CAD), the ratio files' basis
YEARS = range(2018, 2023)
SAWMILL_SPLIT = {'drying': 0.80, 'forming-pressing': 0.15, 'process-heating': 0.05}
PANEL_SPLIT = {'drying': 0.65, 'forming-pressing': 0.30, 'process-heating': 0.05}
HEAT_FUELS = ('Wood', 'NG', 'HFO', 'Propane', 'Steam', 'Coal', 'Petcoke')
GROUPS = {   # node suffix -> fuel group
    'machine-drive': 'elec', 'lighting': 'elec', 'hvac.cooling': 'elec', 'refrigeration': 'elec',
    'off-road-transport': 'mobile', 'hvac.heating': 'heat', 'heat.drying': 'heat',
    'heat.forming-pressing': 'heat', 'heat.process-heating': 'heat', 'residual-fuel': 'all',
}
COGEN = 'process heat from steam: drying (cogeneration)'
TAG = 'NAICS 321'


def _energy() -> dict[str, dict[str, float]]:
    c = pd.read_csv(CEEDC, dtype={'naics': str})
    c = c[(c['sheet'] == 'GJ') & c['year'].isin(YEARS)]
    e = c.groupby(['naics', 'fuel'])['value'].sum() / len(YEARS)
    out = {}
    for n in ('321', '3211'):
        x = e.loc[n]
        out[n] = {'elec': x.get('Elec', 0.0), 'mobile': x.get('MD', 0.0),
                  'heat': sum(x.get(f, 0.0) for f in HEAT_FUELS), 'all': x.sum()}
    return out


def main() -> int:
    from CIMS.data_processing.sector import light_industrial_level as lv
    d = pd.read_csv(SHARE, encoding='utf-8-sig', dtype=str)
    w = d['branch'] == WOOD
    if d.loc[w, 'note'].fillna('').str.contains(TAG).any():
        print(f'{SHARE.name}: wood products already restated for {TAG}; nothing to do')
        return 0
    gdp321 = 0.0
    for r in lv.PROVINCES + lv.TERRITORIES:
        g = lv.gdp(r)
        gdp321 += g[(g['product'] == 'wood-products') & g['year'].isin(YEARS)]['gdp'].sum() / len(YEARS)
    e = _energy()
    f = {k: (e['321'][k] / gdp321) / (e['3211'][k] / T28_GDP) for k in e['321']}
    saw = e['3211']['heat'] / e['321']['heat']
    split = {k: saw * SAWMILL_SPLIT[k] + (1 - saw) * PANEL_SPLIT[k] for k in SAWMILL_SPLIT}
    print('factors', {k: round(v, 3) for k, v in f.items()}, 'heat split', {k: round(v, 3) for k, v in split.items()})

    d['value_f'] = pd.to_numeric(d['value'])
    node = d['target'].str.removeprefix(f'{HEAD}.service.')
    for i in d.index[w & (d['request'] != COGEN)]:
        grp = GROUPS.get(node[i])
        if grp is None:
            continue
        d.at[i, 'value_f'] *= f[grp]
        d.at[i, 'note'] = ((d.at[i, 'note'] if isinstance(d.at[i, 'note'], str) else '')
                           + f'; x {f[grp]:.3f} for {TAG} (CEEDC {grp} GJ per dollar, 321 / 3211; IA38)').lstrip('; ')
    # re-split process heat among drying, forming-pressing, and process heating, by region
    heat = w & node.str.startswith('heat.') & (d['request'] != COGEN)
    for region, idx in d[heat].groupby('region').groups.items():
        x = d.loc[idx]
        tot = x['value_f'].sum()
        sub = node[idx].str.removeprefix('heat.')
        for k, share in split.items():
            rows = [i for i in idx if sub[i] == k]
            cur = d.loc[rows, 'value_f'].sum()
            if not rows or cur <= 0:
                continue
            d.loc[rows, 'value_f'] *= share * tot / cur
            for i in rows:
                d.at[i, 'note'] = d.at[i, 'note'] + (f'; process heat re-split for {TAG}: {k} {share:.1%} '
                                                     f'(sawmills {SAWMILL_SPLIT[k]:.0%}, panel mills {PANEL_SPLIT[k]:.0%}, '
                                                     f'by heat fuel {saw:.0%} / {1 - saw:.0%})')
    d.loc[w & (d['request'] != COGEN), 'value'] = d.loc[w & (d['request'] != COGEN), 'value_f'].map(lambda v: f'{v:.6g}')
    d.drop(columns='value_f').to_csv(SHARE, index=False, encoding='utf-8-sig', lineterminator='\n')
    print(f'{SHARE.name}: wood products restated for {TAG}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
