"""Move the steam light-industrial products use for process heating out of their steam
requests and into the demand of the drying and process-heating nodes (Brad 2026-12-04).

The ratio files count every use of steam in each product's steam request and leave it out
of the heat sub-nodes, so a steam-heated technology at a heat node (lumber kiln, steam-heated
heat exchanger) would request that steam a second time, and could hold no stock in 2000.
This moves the process-heating part of each product's steam:

    steam moved (GJ steam per M CAD) = steam request x MECS 2018 steam to process heating /
                                       all steam the product's MECS sector uses
    heat added (GJ process heat)     = steam moved / the node's steam-heated archetype's steam
                                       per GJ of heat (techdb: heat-exchanger_steam-heated at
                                       process-heating, dryer_indirect-steam at drying)

Wood products request no steam in the ratio files (CEUD leaves steam and waste fuels out),
but the sector's steam fuel target burns BIOMASS_STEAM_SHARE of the wood waste in boilers
(utils/mecs_steam_calibration.py: BC 50%, AB 0%, other provinces 100%). So for wood, that
share of the wood waste's part of the drying heat becomes steam-delivered drying, served by
lumber kilns (kiln_lumber-steam):

    heat moved (GJ process heat) = drying request x solid biomass / wood products' heating fuels
                                   x BIOMASS_STEAM_SHARE

and the plain drying request shrinks by the same amount (Brad 2026-12-04, IA33).

The heat goes to drying and process-heating in proportion to the product's own requests to
those two nodes (all to process-heating if it requests neither). The new rows are marked
``process heat from steam: <node>``, so the build can give the steam-heated archetypes their
share. Rewrites config/activity-share/light-industrial-service-share.csv in place; does
nothing if the rows are already there.

    PYTHONPATH=src python tools/move_process_steam_to_heat.py
"""
from __future__ import annotations

import sys

import pandas as pd

from CIMS.data_processing.common import paths
from CIMS.data_processing.utils import techdb_export as tx

SHARE = paths.CONFIG / 'activity-share' / 'light-industrial-service-share.csv'
MECS = paths.EXTRACTED / 'gov-usa/eia/mecs/2018/doe_2021_mecs-2018-energy-footprint.csv'
HEAD = '<sector>.light-industrial'
STEAM = f'{HEAD}.service.steam'
NODES = {f'{HEAD}.service.heat.process-heating': 'heat-exchanger_steam-heated',
         f'{HEAD}.service.heat.drying': 'dryer_indirect-steam'}
DRYING = f'{HEAD}.service.heat.drying'
WOOD = 'wood-products'
WOOD_KILN = 'kiln_lumber-steam'
WOOD_FUELS = ('Solid Biomass', 'Natural Gas', 'LPG', 'Heavy Fuel Oil', 'Light Fuel Oil')
ENERGY = paths.CONFIG / 'activity-share' / 'light-industrial-product-energy.csv'
MECS_SECTOR = {
    'food-tobacco-and-beverage': 'food_beverage', 'leather-and-textiles': 'textiles',
    'rubber-and-plastics': 'plastics_rubber', 'furniture-printing-and-machinery': 'machinery',
    'transportation-equipment': 'transportation_equipment',
    'electronics-and-other': 'computers_electronics_electrical', 'wood-products': 'forest_products',
}
TAG = 'process heat from steam: '


def _wood_rows(region, branch, g, en, s_bio) -> list[dict]:
    rows = g.drop(columns='value_f').to_dict('records')
    e = en[en['region'] == region].set_index('fuel')['value']
    fuels = e.reindex(list(WOOD_FUELS)).fillna(0.0)
    f_bio = float(fuels['Solid Biomass'] / fuels.sum()) if fuels.sum() > 0 else 0.0
    dry = g.loc[g['target'] == DRYING, 'value_f'].sum()
    moved = dry * f_bio * s_bio
    if moved <= 0:
        return rows
    for r in rows:
        if r['target'] == DRYING and not r['request'].startswith(TAG):
            r['value'] = f'{float(r["value"]) * (1 - f_bio * s_bio):.6g}'
            r['note'] = (r['note'] or '') + (f'; less {f_bio * s_bio:.0%} steam-delivered (wood waste '
                                             f'{f_bio:.0%} of heating fuels x {s_bio:.0%} burned in boilers)')
    rows.append({'region': region, 'branch': branch, 'request': f'{TAG}drying', 'target': DRYING,
                 'value': f'{moved:.6g}', 'unit': 'GJ process heat per million 2017 CAD GDP',
                 'grade': 'judgement',
                 'source': f'drying request x solid biomass share of heating fuels ({f_bio:.0%}, '
                           f'light-industrial-product-energy.csv) x BIOMASS_STEAM_SHARE ({s_bio:.0%}, '
                           f'utils/mecs_steam_calibration.py)',
                 'note': f'lumber kilns ({WOOD_KILN}); tools/move_process_steam_to_heat.py (IA33)'})
    return rows


def main() -> int:
    d = pd.read_csv(SHARE, encoding='utf-8-sig', dtype=str)
    if d['request'].str.startswith(TAG).any():
        print(f'{SHARE.name}: already moved; nothing to do')
        return 0
    d['value_f'] = pd.to_numeric(d['value'])
    m = pd.read_csv(MECS)
    st = m[(m['flow'] == 'input') & (m['type'] == 'steam')]
    ph = st[st['end_use'] == 'process_heating'].groupby('name')['value'].sum()
    share = (ph / st.groupby('name')['value'].sum()).fillna(0.0)
    steam_per_heat = {n: tx.sec_by_carrier(a)['steam'] / tx.unit_factor(a, n)[0] for n, a in NODES.items()}
    from CIMS.data_processing.utils.mecs_steam_calibration import _bio_steam_share
    en = pd.read_csv(ENERGY, encoding='utf-8-sig')
    en = en[en['product'] == WOOD]
    out = []
    for (region, branch), g in d.groupby(['region', 'branch'], sort=False):
        prod = branch.rsplit('.', 1)[-1]
        if prod == WOOD:
            out += _wood_rows(region, branch, g, en, _bio_steam_share('.Light Industrial', region))
            continue
        f = float(share.get(MECS_SECTOR[prod], 0.0))
        steam = g[g['target'] == STEAM]
        rows = g.drop(columns='value_f').to_dict('records')
        if steam.empty or f <= 0 or steam['value_f'].iloc[0] <= 0:
            out += rows
            continue
        moved = steam['value_f'].iloc[0] * f
        direct = {n: g.loc[g['target'] == n, 'value_f'].sum() for n in NODES}
        tot = sum(direct.values())
        split = {n: v / tot for n, v in direct.items()} if tot > 0 else \
            {f'{HEAD}.service.heat.process-heating': 1.0}
        for r in rows:
            if r['target'] == STEAM:
                r['value'] = f'{float(r["value"]) - moved:.6g}'
                r['note'] = (r['note'] or '') + f'; less {f:.0%} for process heating, moved to the heat nodes (MECS 2018)'
        for n, w in split.items():
            if w <= 0:
                continue
            node_rel = n.rsplit('.', 1)[-1]
            out.append({'region': region, 'branch': branch, 'request': f'{TAG}{node_rel}', 'target': n,
                        'value': f'{moved * w / steam_per_heat[n]:.6g}', 'unit': 'GJ process heat per million 2017 CAD GDP',
                        'grade': 'sourced (US proxy)',
                        'source': f'steam request x MECS 2018 {MECS_SECTOR[prod]} steam to process heating ({f:.0%}) '
                                  f'/ {NODES[n]} steam per GJ heat ({steam_per_heat[n]:.3f})',
                        'note': f'split between drying and process heating by the product\'s own requests ({w:.0%}); '
                                f'tools/move_process_steam_to_heat.py'})
        out += [r for r in rows]
    cols = [c for c in d.columns if c != 'value_f']
    o = pd.DataFrame(out)[cols]
    o.to_csv(SHARE, index=False, encoding='utf-8-sig', lineterminator='\n')
    print(f'{SHARE.name}: {int(o["request"].str.startswith(TAG).sum())} steam-to-heat rows added')
    return 0


if __name__ == '__main__':
    sys.exit(main())
