"""
Policy files for the run: the policy records, with branch names translated for
sectors built from the hierarchy (D3 in the Phase 3a decision log).

Reads   data/processed/policy/<policy>/<policy>_<region>.csv  (utils/flatten_policies.py,
        from the records in data/extracted/policy/; never changed here)
Writes  data/model/policy/<policy>/<policy>_<region>.csv      (complete copies; the run loads these)

The policy records moved from data/model/policy/ (hand-made) to data/extracted/policy/
on 2026-12-09, and the run's copy from data/model/policy-built/ to data/model/policy/.
They stay hand-made records (legacy long files) until policies are built from policy
inputs. migrate_old_folder() moves a hand-made data/model/policy/ left from before.

For each sector on ``structure-source = hierarchy``, rows naming the sector's old
nodes are renamed through config/activity-share/node-crosswalk.csv (rule ``same``).
A row naming an old node the crosswalk does not map stops the build, with the list.
Sectors on ``fixed-data`` are copied unchanged, so switching back needs only a
rebuild. ``scenarios/Reference.py`` loads model/policy/ (paths.POLICIES).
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


BUILT_MARKER = '.built-by-policies'   # in model/policy/: written by main(), so a hand-made folder is never deleted


def migrate_old_folder() -> int:
    """Before 2026-12-09 data/model/policy/ held the hand-made policy records. If it is
    still there (no BUILT_MARKER) and data/extracted/policy/ is not, move it there. If both
    are there, stop rather than delete either. Returns 0 to go on, 1 to stop."""
    old, new = paths.POLICIES, paths.POLICY_SOURCES
    if not old.is_dir() or (old / BUILT_MARKER).exists():
        return 0
    if not new.exists():
        new.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(old), str(new))
        print(f'Moved the hand-made policy records from {old} to {new} (layout change, 2026-12-09)')
        stale = paths.MODEL / 'policy-built'
        if stale.is_dir():
            print(f'  {stale} is no longer used; you can delete it')
        return 0
    print(f'{old} looks hand-made (no {BUILT_MARKER}) and {new} exists too. The policy records now live in '
          f'{new}; move anything you need from {old} there, delete {old}, and rerun.')
    return 1


_BUILT: set | None = None


def _built_branches() -> set:
    """Every branch the sector model inputs define (data/model/sector/*/*.csv), read once."""
    global _BUILT
    if _BUILT is None:
        _BUILT = set()
        for f in sorted((paths.MODEL / 'sector').rglob('*.csv')):
            try:
                b = pl.read_csv(f, columns=['Branch'], infer_schema_length=0)
            except Exception:
                continue
            _BUILT |= set(b['Branch'].drop_nulls().unique().to_list())
    return _BUILT


def main() -> int:
    src, dst = paths.POLICY_FLAT, paths.POLICIES
    if not src.is_dir():
        print(f'No flattened policy folder at {src}: put the policy records in {paths.POLICY_SOURCES} '
              f'and run sector/policy_model_inputs.py')
        return 1
    if dst.exists():
        if not (dst / BUILT_MARKER).exists():
            print(f'{dst} was not written by this build (no {BUILT_MARKER}); run migrate_old_folder() first')
            return 1
        shutil.rmtree(dst)
    unmapped, renamed, copied, dropped, dropped_nodes = [], 0, 0, 0, set()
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
        d = d.with_columns(mask.alias('_renamed'))
        d = d.with_columns(
            pl.when(mask).then(pl.col('Branch').replace(mapping).map_elements(st.sector_of, return_dtype=pl.Utf8))
            .otherwise(pl.col('Sector')).alias('Sector'),
            pl.col('Branch').replace(mapping))
        # A renamed row on a node the region's sector files don't build (MB and NB have no
        # open-pit metal route) is dropped, as for FIC and limit rows (mining plan M38).
        gone = d.filter(pl.col('_renamed') & ~pl.col('Branch').is_in(_built_branches()))
        if gone.height:
            dropped += gone.height
            dropped_nodes |= set(gone['Branch'].unique().to_list())
            d = d.filter(~(pl.col('_renamed') & ~pl.col('Branch').is_in(_built_branches())))
        d = d.drop('_renamed')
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
    (dst / BUILT_MARKER).write_text('Written by CIMS.data_processing.model.policies; rebuilt on every run. '
                                    'Edit the records in data/extracted/policy/.\n', encoding='utf-8')
    print(f'Policies written to {dst} ({renamed:,} rows renamed for hierarchy sectors; {copied:,} copied to regional blend nodes)')
    if dropped:
        print(f'  {dropped:,} renamed rows dropped on nodes no sector file builds in that region: '
              + ', '.join(sorted(dropped_nodes)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
