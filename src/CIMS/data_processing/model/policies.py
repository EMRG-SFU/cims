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


def _per_kt_to_per_t(d, mask):
    """A renamed row priced per kt on a node now counted in t (coal mining) is restated per t."""
    if 'Unit' not in d.columns or 'Value' not in d.columns:
        return d
    cand = d.filter(pl.col('Unit').fill_null('').str.ends_with('/kt'))
    if cand.is_empty():
        return d
    per_t = [b for b in cand['Branch'].unique().to_list()
             if (st.node_of(b) or {}).get('service-unit', '').startswith('t ')]
    hit = pl.col('Unit').fill_null('').str.ends_with('/kt') & pl.col('Branch').is_in(per_t)
    return d.with_columns(
        pl.when(hit).then((pl.col('Value').cast(pl.Float64, strict=False) / 1000).cast(pl.Utf8))
        .otherwise(pl.col('Value')).alias('Value'),
        pl.when(hit).then(pl.col('Unit').str.replace(r'/kt$', '/t')).otherwise(pl.col('Unit')).alias('Unit'))


def main() -> int:
    src, dst = paths.POLICIES, paths.POLICIES_BUILT
    if not src.is_dir():
        print(f'No hand-made policy folder at {src}')
        return 1
    if dst.exists():
        shutil.rmtree(dst)
    unmapped, renamed, copied = [], 0, 0
    for f in sorted(src.rglob('*.csv')):
        out = dst / f.relative_to(src)
        out.parent.mkdir(parents=True, exist_ok=True)
        d = pl.read_csv(f, infer_schema_length=0)
        n0 = d.height
        d = st.copy_shared_blend_rows(d)       # IA26: rows on Fuel Blends.Diesel_Industrial also go to fuel-blend.industrial.diesel
        copied += d.height - n0
        mask = st.retired_row_mask(d)
        if d.filter(mask).is_empty() and d.height == n0:
            shutil.copy2(f, out)
            continue
        if d.filter(mask).is_empty():
            with open(out, 'w', encoding='utf-8', newline='') as fh:
                fh.write(d.write_csv())
            continue
        mapping = {}
        for region in d['Region'].drop_nulls().unique().to_list():
            mapping |= st.rename_map(region)
        hit = d.filter(mask)
        missing = sorted(set(hit['Branch']) - set(mapping))
        unmapped += [f'{f.relative_to(src)}: {b}' for b in missing]
        renamed += hit.height
        d = d.with_columns(
            pl.when(mask).then(pl.col('Branch').replace(mapping).map_elements(st.sector_of, return_dtype=pl.Utf8))
            .otherwise(pl.col('Sector')).alias('Sector'),
            pl.col('Branch').replace(mapping))
        if 'Target' in d.columns:
            d = d.with_columns(pl.col('Target').replace(mapping))
        d = _per_kt_to_per_t(d, mask)
        with open(out, 'w', encoding='utf-8', newline='') as fh:
            fh.write(d.write_csv())
    if unmapped:
        print('Policy rows name old nodes that node-crosswalk.csv does not map:')
        for u in unmapped:
            print('  ' + u)
        return 1
    print(f'Policies written to {dst} ({renamed:,} rows renamed for hierarchy sectors; {copied:,} copied to regional blend nodes)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
