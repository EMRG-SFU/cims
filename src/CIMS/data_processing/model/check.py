"""
Checks for a sector built from the hierarchy (Phase 3a step 15i; moves into phase 6's
``--check``).

    python -m CIMS.data_processing.model.check light-industrial [--known <model folder>]

--known adds the branches another build's model folder defines (for example a
worktree where the other sectors are built), for runs where this worktree builds
only some sectors.

On the sector's model files (data/model/sector/<sector>/) and its records:
  1. every branch's structural parent is defined (or is the region node)
  2. every service_request target is defined in the sector, or is a node another
     model file defines (fuels, regions, other sectors)
  3. every Tech Compete node has technologies, and its 2000 market_share_total
     sums to 1 (0.999-1.001)
  4. the product mix sums to 1 by region and year (sectors in PRODUCT_MIX, whose product
     node splits activity among products; coal mining's product node requests a chain)
  5. every node in hierarchy-node.csv for the sector appears in each region's file
  6. every judgement row in industrial-base-year-share.csv names a document to find
  7. the regional blend nodes (data/model/sector/fuel-blend/) exist for every blend
     node the sector requests, and nothing would make their quantities collect at the
     region: no supply or aggregation parameters on or toward them, and the containers
     request nothing (IA26, model/fuel_blend.py)
Prints each failure and exits 1 if any.
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict

import polars as pl

from CIMS.data_processing.common import paths
from CIMS.data_processing.model import structure as st


KNOWN_DIRS: list = []
PRODUCT_MIX = {'light-industrial'}


def _defined_elsewhere() -> set[str]:
    """Branches every other model file defines (the build's other outputs)."""
    out: set[str] = set()
    files = list(paths.MODEL.rglob('*.csv'))
    for d in KNOWN_DIRS:
        files += list(d.rglob('*.csv'))
    for f in files:
        try:
            parts = f.relative_to(paths.MODEL).parts   # not the repo's own location (e.g. C:\calibration\cims)
        except ValueError:
            parts = f.parts
        if 'calibration' in parts or 'policy' in parts:
            continue
        try:
            out |= set(pl.read_csv(f, columns=['Branch'], infer_schema_length=0)['Branch'].drop_nulls())
        except Exception:
            continue
    return out


def check(sector_name: str) -> list[str]:
    fails: list[str] = []
    folder = paths.MODEL_SECTOR / sector_name
    files = sorted(folder.glob(f'{sector_name}_*.csv'))
    if not files:
        return [f'no model files in {folder}']
    known = _defined_elsewhere()
    node_templates = {n['branch'] for n in st.nodes(sector_name)}
    for f in files:
        d = pl.read_csv(f, infer_schema_length=0).fill_null('')
        region = d.filter(pl.col('Branch').str.count_matches(r'\.') >= 3)['Region'][0]
        branches = set(d['Branch'])
        region_node = f'CIMS.CAN.{region}'
        for b in sorted(branches):
            parent = b.rsplit('.', 1)[0]
            if b != region_node and parent not in branches and parent not in known and parent != region_node:
                fails.append(f'{f.name}: {b}: parent {parent} not defined')
        req = d.filter(pl.col('Parameter') == 'service_request')
        for t in sorted(set(req['Target']) - branches - known):
            fails.append(f'{f.name}: service_request target {t} not defined')
        comp = d.filter(pl.col('Parameter') == 'competition')
        for b in comp.filter(pl.col('Value') == 'Tech Compete')['Branch']:
            ms = d.filter((pl.col('Branch') == b) & (pl.col('Parameter') == 'market_share_total')
                          & (pl.col('Year').is_in(['2000', ''])))
            techs = set(d.filter((pl.col('Branch') == b) & (pl.col('Technology') != ''))['Technology'])
            if not techs:
                fails.append(f'{f.name}: {b}: Tech Compete with no technologies')
                continue
            if ms.height:
                total = sum(float(v) for v in ms['Value'] if v != '')
                if not 0.999 <= total <= 1.001:
                    fails.append(f'{f.name}: {b}: 2000 market_share_total sums to {total:.4f}')
        mix = req.filter((pl.col('Branch') == f'{region_node}.{sector_name}.product')
                         & pl.lit(sector_name in PRODUCT_MIX))
        # a target with one blank-year row holds that value in every year (collapse_constant_years);
        # otherwise a year's value holds until the next given year
        series = defaultdict(dict)
        for t, y, v in zip(mix['Target'], mix['Year'], mix['Value']):
            series[t][y] = float(v)
        years = sorted({y for s_ in series.values() for y in s_ if y != ''}) or ['']
        by_year = {}
        for y in years:
            tot = 0.0
            for s_ in series.values():
                given = sorted(int(k) for k in s_ if k != '' and (y == '' or int(k) <= int(y)))
                tot += s_[str(given[-1])] if given else s_.get('', 0.0)
            by_year[y] = tot
        for y, v in sorted(by_year.items()):
            if sector_name in PRODUCT_MIX and not 0.999 <= v <= 1.001:
                fails.append(f'{f.name}: product mix sums to {v:.4f} in {y or "(all years)"}')
        for t in sorted(node_templates):
            n = next(x for x in st.nodes(sector_name) if x['branch'] == t)
            if n['regions'] == 'all' and st.branch(t, region) not in branches:
                fails.append(f'{f.name}: node {st.branch(t, region)} missing')
        from CIMS.data_processing.model import fuel_blend as fb
        blend_targets = {t for t in req['Target'] if fb.is_blend(t)}
        bf = paths.MODEL_SECTOR / 'fuel-blend' / f'fuel-blend_{region.lower()}.csv'
        if blend_targets:
            if not bf.exists():
                fails.append(f'{f.name}: requests blend nodes but {bf.name} is missing')
            else:
                bd = pl.read_csv(bf, infer_schema_length=0)
                for t in sorted(blend_targets - set(bd['Branch'])):
                    fails.append(f'{f.name}: blend node {t} not in {bf.name}')
                fails += [f'{bf.name}: {m}' for m in fb.aggregation_problems(bd)]
        fails += [f'{f.name}: {m}' for m in fb.aggregation_problems(d.with_columns(
            pl.col('Target').replace('', None)))]
    base = paths.CONFIG / 'model-parameter' / 'industrial-base-year-share.csv'
    with open(base, encoding='utf-8-sig', newline='') as fh:
        for r in csv.DictReader(fh):
            if r['sector'] == sector_name and r['grade'] == 'judgement' and not r['source-to-find'].strip():
                fails.append(f'{base.name}: {r["branch"]} {r["archetype"]}: judgement row names no document to find')
    return fails


def main() -> int:
    from pathlib import Path
    args = sys.argv[1:]
    while '--known' in args:
        i = args.index('--known')
        KNOWN_DIRS.append(Path(args[i + 1]))
        del args[i:i + 2]
    sectors = args or ['light-industrial']
    bad = 0
    for s in sectors:
        fails = check(s)
        print(f'{s}: {"ok" if not fails else f"{len(fails)} failures"}')
        for x in fails[:200]:
            print('  ' + x)
        bad += bool(fails)
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
