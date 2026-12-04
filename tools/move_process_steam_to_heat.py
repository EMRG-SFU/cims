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
                                       process-heating, kiln_lumber-steam at drying)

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
         f'{HEAD}.service.heat.drying': 'kiln_lumber-steam'}
MECS_SECTOR = {
    'food-tobacco-and-beverage': 'food_beverage', 'leather-and-textiles': 'textiles',
    'rubber-and-plastics': 'plastics_rubber', 'furniture-printing-and-machinery': 'machinery',
    'transportation-equipment': 'transportation_equipment',
    'electronics-and-other': 'computers_electronics_electrical', 'wood-products': 'forest_products',
}
TAG = 'process heat from steam: '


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
    out = []
    for (region, branch), g in d.groupby(['region', 'branch'], sort=False):
        prod = branch.rsplit('.', 1)[-1]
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
