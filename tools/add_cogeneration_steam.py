"""Add the steam that light industry's on-site generation makes to the products' requests
(Brad 2026-12-08, IA37).

With the all-fuels-in basis (IA36), the fuel each product burns to generate electricity
on site goes onto the steam node as CHP fuel (utils/mecs_steam_calibration.py). The ratio
files size the products' services from CEUD, which leaves that fuel and the heat it
recovers out, so nothing requested that steam. This adds it:

    steam (GJ per M CAD) = generation fuel / the CHP's fuel per GJ of steam
                           / the product's GDP                     (2018-22 means)

    generation fuel   source/ceedc/onsite_generation.py (CEEDC Elec_GJ, by province)
    CHP               techdb_steam: Steam Turbine CHP - Solid Biomass for wood,
                      Gas Turbine CHP - Natural Gas for gas, the light-fuel-oil boiler
                      for oil

Only for products outside the MECS steam-share proxy (utils/mecs_steam_calibration.py,
MECS_UNCOVERED): light industry's wood products. For the others (food and beverage) the
ratio files' steam already counts steam from CHP (MECS steam used by all end uses), and
the MECS steam share already counts their CHP fuel.

    wood products     drying at lumber kilns (sawmill cogeneration heats the kilns):
                      'process heat from steam: drying (cogeneration)' at heat.drying,
                      GJ of heat = steam / kiln_lumber-steam's steam per GJ of heat

Rewrites config/activity-share/light-industrial-service-share.csv in place; replaces any
rows it wrote before.

    PYTHONPATH=src python tools/add_cogeneration_steam.py
"""
from __future__ import annotations

import sys

import pandas as pd

from CIMS.data_processing.common import paths
from CIMS.data_processing.utils import techdb_export as tx

SHARE = paths.CONFIG / 'activity-share' / 'light-industrial-service-share.csv'
HEAD = '<sector>.light-industrial'
STEAM = f'{HEAD}.service.steam'
DRYING = f'{HEAD}.service.heat.drying'
KILN = 'kiln_lumber-steam'
CHP = {'Solid Biomass': ('steam-turbine_back-pressure', 'biomass'),
       'Natural Gas': ('combustion-turbine_chp', 'natural-gas'),
       'Light Fuel Oil': ('boiler_fuel-fired', 'light-fuel-oil')}
WOOD_REQ = 'process heat from steam: drying (cogeneration)'
STEAM_REQ = 'steam from cogeneration'
YEARS = range(2018, 2023)


def main() -> int:
    from CIMS.data_processing.source.ceedc import onsite_generation as og
    from CIMS.data_processing.sector import light_industrial_hierarchy as h
    from CIMS.data_processing.utils import techdb_steam as ts
    d = pd.read_csv(SHARE, encoding='utf-8-sig', dtype=str)
    d = d[~d['request'].isin([WOOD_REQ, STEAM_REQ])]
    g = og.load('Light Industrial')
    from CIMS.data_processing.utils.mecs_steam_calibration import MECS_UNCOVERED
    g = g[g['Year'].isin(YEARS) & g['product'].isin(MECS_UNCOVERED['.Light Industrial'])].groupby(['Region', 'product', 'Variable'])['fuel_gj'].sum() / len(YEARS)
    fuel_per_steam = {f: ts.tech_spec(a, k)['fuel'] for f, (a, k) in CHP.items()}
    kiln_steam_per_heat = tx.sec_by_carrier(KILN)['steam'] / tx.unit_factor(KILN, DRYING)[0]
    rows = []
    for (region, product), x in g.groupby(level=[0, 1]):
        gdp = h.product_gdp(region).get(product, 0.0)
        if gdp <= 0:
            continue
        steam = sum(v / fuel_per_steam[f] for (_, _, f), v in x.items() if v > 0)
        if steam <= 0:
            continue
        fuels = ', '.join(f'{f} {v / 1e6:.2f} PJ' for (_, _, f), v in x.items() if v > 0)
        src = (f'on-site generation fuel ({fuels}; CEEDC Elec_GJ, 2018-22 mean, by province) / CHP fuel per GJ '
               f'steam (' + ', '.join(f'{f} {fuel_per_steam[f]:.2f}' for (_, _, f), v in x.items() if v > 0)
               + f') / {product} GDP ({gdp:,.0f} M 2017 CAD)')
        branch = f'{HEAD}.product.{product}'
        if product == 'wood-products':
            rows.append({'region': region, 'branch': branch, 'request': WOOD_REQ, 'target': DRYING,
                         'value': f'{steam / kiln_steam_per_heat / gdp:.6g}',
                         'unit': 'GJ process heat per million 2017 CAD GDP', 'grade': 'estimated',
                         'source': src + f' / {KILN} steam per GJ heat ({kiln_steam_per_heat:.3f})',
                         'note': 'sawmill cogeneration heat to lumber kilns; tools/add_cogeneration_steam.py (IA37)'})
        else:
            rows.append({'region': region, 'branch': branch, 'request': STEAM_REQ, 'target': STEAM,
                         'value': f'{steam / gdp:.6g}', 'unit': 'GJ steam per million 2017 CAD GDP',
                         'grade': 'estimated', 'source': src,
                         'note': 'food and beverage CHP steam; tools/add_cogeneration_steam.py (IA37)'})
    new = pd.DataFrame(rows, columns=d.columns).fillna('')
    parts = []          # each new row goes after its product's existing rows
    for key, grp in d.groupby(['region', 'branch'], sort=False):
        parts += [grp, new[(new['region'] == key[0]) & (new['branch'] == key[1])]]
    out = pd.concat(parts, ignore_index=True)[d.columns]
    out.to_csv(SHARE, index=False, encoding='utf-8-sig', lineterminator='\n')
    print(f'{SHARE.name}: {len(rows)} cogeneration steam rows written')
    return 0


if __name__ == '__main__':
    sys.exit(main())
