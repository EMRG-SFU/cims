"""Reality check of mining activity against the mine list (config/activity-share/mining-project.csv).

For each province, product, and year 2000-2024: production in data/processed/activity/mining.csv
against the mines on the list that were operating that year (start <= year <= end, or no end).
Writes results/comparison/mining_project-check.csv and prints the mismatches:
  - production but no listed mine (a gap in the list, or production the model should not have);
  - a listed mine but no production (a gap in the activity data, often a suppressed cell).
Aggregate is left out (thousands of pits). Run: python tools/mining_project_check.py
"""
from __future__ import annotations

import pandas as pd

from CIMS.data_processing.common import paths

LIST = paths.CONFIG / 'activity-share' / 'mining-project.csv'
ACTIVITY = paths.PROCESSED / 'activity' / 'mining.csv'
OUT = paths.ROOT / 'results' / 'comparison' / 'mining_project-check.csv' if hasattr(paths, 'ROOT') else None
YEARS = range(2000, 2025)


def _year(v) -> int | None:
    v = str(v).strip()
    return int(v[:4]) if v[:4].isdigit() else None


def main() -> pd.DataFrame:
    m = pd.read_csv(LIST, dtype=str).fillna('')
    a = pd.read_csv(ACTIVITY, encoding='utf-8-sig')
    a['product'] = a['Product'].str.rsplit('.', n=1).str[-1]
    prod = a[a['Year'].isin(YEARS)].groupby(['Region', 'product', 'Year'])['Value'].sum()
    rows = []
    keys = set((r, p) for r, p, _ in prod.index) | set(zip(m['province'], m['cims-product']))
    for region, product in sorted(keys):
        if product == 'aggregate':
            continue
        mines = m[(m['province'] == region) & (m['cims-product'] == product)]
        for y in YEARS:
            on = [r['mine'] for _, r in mines.iterrows()
                  if (_year(r['start']) or 0) <= y and (_year(r['end']) is None or y <= _year(r['end']))
                  and r['status-2025'] != 'construction']
            q = float(prod.get((region, product, y), 0.0))
            rows.append({'region': region, 'product': product, 'year': y, 'production': q,
                         'listed-mines': len(on), 'mines': '; '.join(on),
                         'flag': ('production, no listed mine' if q > 0 and not on else
                                  'listed mine, no production' if q <= 0 and on else '')})
    d = pd.DataFrame(rows)
    out = paths.PROCESSED.parent.parent / 'results' / 'comparison' / 'mining_project-check.csv'
    d.to_csv(out, index=False)
    f = d[d['flag'] != '']
    for (r, p, flag), g in f.groupby(['region', 'product', 'flag']):
        ys = g['year'].tolist()
        print(f'{r} {p}: {flag}, {ys[0]}-{ys[-1]} ({len(ys)} years)' + (f"; {g['mines'].iloc[0]}" if g['mines'].iloc[0] else ''))
    print(f'Wrote {out}')
    return d


if __name__ == '__main__':
    main()
