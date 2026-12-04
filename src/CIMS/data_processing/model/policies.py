"""
Policy files for the run: the hand-made policy files, with branch names translated
for sectors built from the hierarchy (D3 in the Phase 3a decision log).

Reads   data/model/policy/<policy>/<policy>_<region>.csv   (hand-made; never changed)
Writes  data/model/policy-built/<policy>/<policy>_<region>.csv  (complete copies)

For each sector on ``structure-source = hierarchy``, rows naming the sector's old
nodes are renamed through config/activity-share/node-crosswalk.csv (rule ``same``).
A row naming an old node the crosswalk does not map stops the build, with the list.
Sectors on ``fixed-data`` are copied unchanged, so switching back needs only a
rebuild. ``scenarios/Reference.py`` loads policy-built/ in place of policy/.
"""
from __future__ import annotations

import shutil
import sys

import polars as pl

from CIMS.data_processing.common import paths
from CIMS.data_processing.model import structure as st


def main() -> int:
    src, dst = paths.POLICIES, paths.POLICIES_BUILT
    if not src.is_dir():
        print(f'No hand-made policy folder at {src}')
        return 1
    if dst.exists():
        shutil.rmtree(dst)
    unmapped, renamed = [], 0
    for f in sorted(src.rglob('*.csv')):
        out = dst / f.relative_to(src)
        out.parent.mkdir(parents=True, exist_ok=True)
        d = pl.read_csv(f, infer_schema_length=0)
        mask = st.retired_row_mask(d)
        if d.filter(mask).is_empty():
            shutil.copy2(f, out)
            continue
        mapping = {}
        for region in d['Region'].drop_nulls().unique().to_list():
            mapping |= st.rename_map(region)
        hit = d.filter(mask)
        missing = sorted(set(hit['Branch']) - set(mapping))
        unmapped += [f'{f.relative_to(src)}: {b}' for b in missing]
        renamed += hit.height
        d = d.with_columns(
            pl.when(mask).then(pl.col('Branch').replace(mapping).str.split('.').list.get(3))
            .otherwise(pl.col('Sector')).alias('Sector'),
            pl.col('Branch').replace(mapping))
        if 'Target' in d.columns:
            d = d.with_columns(pl.col('Target').replace(mapping))
        with open(out, 'w', encoding='utf-8', newline='') as fh:
            fh.write(d.write_csv())
    if unmapped:
        print('Policy rows name old nodes that node-crosswalk.csv does not map:')
        for u in unmapped:
            print('  ' + u)
        return 1
    print(f'Policies written to {dst} ({renamed:,} rows renamed for hierarchy sectors)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
