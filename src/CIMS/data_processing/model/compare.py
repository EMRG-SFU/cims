"""
Comparison report for a sector switched to the hierarchy (Phase 3a step 15j).

    python -m CIMS.data_processing.model.compare light-industrial "Light Industrial" \\
        <old results_general.csv> <new results_general.csv> [--years 2000,2024]

Writes results/comparison/<sector>_hierarchy-vs-fixed-data.csv with, by region and
year:
  energy     the sector's final energy by fuel: the sector head's quantity_requested
             rows, which CIMS aggregates from every node below it (blend nodes count
             through the fuels they buy), in GJ
  emissions  emissions_total_cumul_net at the sector head, by gas
  activity   the region's service_request to the sector head
each with the old run (fixed-data, old branch names), the new run (hierarchy), and
the calibration target at the sector head (data/model/calibration/target/<sector>/),
plus new / target. Placeholder technologies (``legacy_*``) in the new run are listed
as kind ``placeholder``.
"""
from __future__ import annotations

import sys

import polars as pl

from CIMS.data_processing.common import paths


def _load(path) -> pl.DataFrame:
    return pl.read_csv(path, infer_schema_length=0).with_columns(
        pl.col('value').cast(pl.Float64, strict=False))


def _fuel(target: str) -> str:
    """A fuel's name, whatever node supplies it: 'CIMS.CAN.ON.Electricity' -> 'Electricity'."""
    name = target.rsplit('.', 1)[-1]
    return {'Diesel_Industrial': 'Diesel', 'methane': 'Natural Gas', 'pipeline-gas': 'Natural Gas',
            'diesel': 'Diesel', 'gasoline': 'Gasoline'}.get(name, name)   # regional blend nodes (IA26)


def _energy(d: pl.DataFrame, prefix_of) -> pl.DataFrame:
    # CIMS records each node's quantities with everything below it aggregated in, so only
    # the sector head's quantity_requested rows (by fuel, without the 'Total' context) are
    # the sector's energy; summing every node counts the same fuel at each level.
    q = d.filter((pl.col('parameter') == 'quantity_requested') & pl.col('context').is_null())
    q = q.with_columns(pl.col('node').map_elements(prefix_of, return_dtype=pl.Utf8).alias('head'))
    q = q.filter(pl.col('head').is_not_null() & (pl.col('node') == pl.col('head'))
                 & ~pl.col('target').fill_null('').str.starts_with(pl.col('head')))
    return (q.with_columns(pl.col('target').map_elements(_fuel, return_dtype=pl.Utf8).alias('item'))
            .group_by('region', 'year', 'item').agg(pl.col('value').sum()))


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    years = ['2000', '2024']
    if '--years' in sys.argv:
        years = sys.argv[sys.argv.index('--years') + 1].split(',')
        args = [a for a in args if a != ','.join(years)]
    if len(args) != 4:
        print(__doc__)
        return 2
    name, display, old_path, new_path = args
    old, new = _load(old_path), _load(new_path)

    def head_of(display_or_name):
        def f(node):
            parts = (node or '').split('.')
            if len(parts) >= 4 and parts[0] == 'CIMS' and parts[3] == display_or_name:
                return '.'.join(parts[:4])
            return None
        return f

    frames = []
    for label, d, key in (('old', old, display), ('new', new, name)):
        e = _energy(d, head_of(key)).with_columns(pl.lit('energy').alias('kind'))
        em = (d.filter((pl.col('parameter') == 'emissions_total_cumul_net')
                       & pl.col('node').map_elements(lambda n, k=key: head_of(k)(n) == n, return_dtype=pl.Boolean))
              .group_by('region', 'year', pl.col('context').alias('item')).agg(pl.col('value').sum())
              .with_columns(pl.lit('emissions').alias('kind')))
        act = (d.filter((pl.col('parameter') == 'service_request')
                        & pl.col('target').fill_null('').map_elements(lambda t, k=key: head_of(k)(t) == t,
                                                                      return_dtype=pl.Boolean))
               .group_by('region', 'year').agg(pl.col('value').sum())
               .with_columns(pl.lit('activity').alias('kind'), pl.lit('').alias('item')))
        frames.append(pl.concat([e, em.select(e.columns), act.select(e.columns)])
                      .rename({'value': label}))
    out = frames[0].join(frames[1], on=['kind', 'region', 'year', 'item'], how='full', coalesce=True)

    tgt_rows = []
    for f in sorted((paths.CALIBRATION_TARGETS / name).glob('*.csv')):
        t = pl.read_csv(f, infer_schema_length=0)
        t = t.filter((pl.col('Branch').str.count_matches(r'\.') == 3)
                     & pl.col('Parameter').is_in(['calibration_quantity_requested']))
        tgt_rows.append(t.select(pl.col('Region').alias('region'), pl.col('Year').alias('year'),
                                 pl.col('Target').map_elements(_fuel, return_dtype=pl.Utf8).alias('item'),
                                 pl.col('Value').cast(pl.Float64, strict=False).alias('target'))
                        .with_columns(pl.lit('energy').alias('kind')))
    if tgt_rows:
        tg = pl.concat(tgt_rows).group_by('kind', 'region', 'year', 'item').agg(pl.col('target').sum())
        out = out.join(tg, on=['kind', 'region', 'year', 'item'], how='left')
    else:
        out = out.with_columns(pl.lit(None, dtype=pl.Float64).alias('target'))
    out = out.filter(pl.col('year').is_in(years)).with_columns(
        (pl.col('new') / pl.col('target')).alias('new-over-target')).sort('kind', 'region', 'year', 'item')

    ph = (new.filter(pl.col('technology').fill_null('').str.starts_with('legacy_'))
          .select('region', 'node', 'technology').unique())
    if ph.height:
        out = pl.concat([out, ph.select(pl.lit('placeholder').alias('kind'), 'region', pl.lit('').alias('year'),
                                        (pl.col('node') + ' | ' + pl.col('technology')).alias('item'))],
                        how='diagonal_relaxed')
    dest = paths.RESULTS / 'comparison' / f'{name}_hierarchy-vs-fixed-data.csv'
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.write_csv(dest)
    print(f'Wrote {out.height:,} rows -> {dest}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
