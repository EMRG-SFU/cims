"""
Judged estimated market shares from data/config/activity-share/<sector>-estimated-share.csv.

Where no data gives a node's technology mix, the mix is a judgement recorded in
the config file: one row per node, technology and region, with shares in anchor
years (any year columns) and `grade` / `basis` columns saying where each
judgement came from. Each row is interpolated between its anchors with a
monotone cubic (PCHIP), which keeps S-shaped adoption curves without
overshooting, and held flat before the first and after the last anchor.

At most one technology per node and region is the remainder: grade
'remainder' and no anchors; it takes 1 - the others each year, so the mix
always sums to 1. Without a remainder the shares are normalised to sum to 1.

The same file feeds both uses, so they always agree:
  - processed data / model inputs that back out a service request from an
    energy target at the mix (`shares`), and
  - the calibration build, which writes the yearly mix as
    estimated_market_share_total for the FIC fit (`estimated_share_rows`).
Anyone changing the shares must rebuild both.

The node column is the branch below the region, e.g. 'Commercial.Buildings.Lighting'
-> CIMS.CAN.<region>.Commercial.Buildings.Lighting.
"""
from __future__ import annotations

from functools import lru_cache

import pandas as pd
import polars as pl
from scipy.interpolate import PchipInterpolator

from CIMS.data_processing.common import paths
from CIMS.data_processing.utils.calibration_helpers import OUTPUT_COLS

CONFIG_DIR = paths.CONFIG / 'activity-share'
REMAINDER = 'remainder'


def config_file(sector: str):
    """data/config/activity-share/<sector>-estimated-share.csv (sector as in the folder names, e.g. 'commercial')."""
    return CONFIG_DIR / f'{sector}-estimated-share.csv'


@lru_cache(maxsize=None)
def _curves(sector: str) -> dict[tuple[str, str], tuple[dict[str, tuple[list[int], object]], str | None]]:
    """{(region, node): ({technology: (anchor years, interpolator)}, remainder technology or None)}."""
    d = pd.read_csv(config_file(sector), encoding='utf-8-sig', dtype={'region': str})
    years = [c for c in d.columns if c.isdigit()]
    out: dict = {}
    for row in d.to_dict('records'):
        key = (row['region'], row['node'])
        curves, rem = out.setdefault(key, ({}, None))
        tech = row['technology']
        if tech in curves or tech == rem:
            raise ValueError(f'{config_file(sector).name}: {key} {tech} listed twice')
        if str(row.get('grade', '')).strip() == REMAINDER:
            if rem is not None:
                raise ValueError(f'{config_file(sector).name}: {key} has two remainder technologies')
            out[key] = (curves, tech)
            continue
        pts = [(int(y), float(row[y])) for y in years if pd.notna(row[y])]
        if not pts:
            raise ValueError(f'{config_file(sector).name}: {key} {tech} has no anchors')
        xs, vs = zip(*pts)
        curves[tech] = (list(xs), PchipInterpolator(xs, vs) if len(xs) > 1 else None, vs[0])
    return out


def _value(curve, year: int) -> float:
    xs, interp, v0 = curve
    if interp is None:
        return float(v0)
    return float(interp(min(max(year, xs[0]), xs[-1])))


def shares(sector: str, region: str, node: str, year: int) -> dict[str, float]:
    """The node's technology mix in `year` for `region` ({technology: share}, sums to 1)."""
    key = (region, node)
    if key not in _curves(sector):
        raise KeyError(f'{config_file(sector).name}: no rows for node {node!r} in {region}')
    curves, rem = _curves(sector)[key]
    vals = {t: max(_value(c, year), 0.0) for t, c in curves.items()}
    if rem is not None:
        r = 1.0 - sum(vals.values())
        if r < -1e-9:
            raise ValueError(f'{config_file(sector).name}: {key} shares exceed 1 in {year} ({1 - r:.4f})')
        vals[rem] = max(r, 0.0)
    else:
        tot = sum(vals.values())
        vals = {t: v / tot for t, v in vals.items()} if tot else vals
    return vals


def nodes(sector: str) -> list[tuple[str, str]]:
    """Every (region, node) in the sector's config file."""
    return list(_curves(sector))


def estimated_share_rows(sector: str, sector_name: str, years) -> pl.DataFrame:
    """estimated_market_share_total rows for every node and region in the config file
    (the model's long format; Sector = `sector_name`, e.g. 'Commercial')."""
    source = f'Estimate: config/activity-share/{config_file(sector).name} (judgement)'
    rows = []
    for region, node in nodes(sector):
        branch = f'CIMS.CAN.{region}.{node}'
        service = node.rsplit('.', 1)[-1]
        for year in years:
            for tech, v in shares(sector, region, node, year).items():
                rows.append({'Branch': branch, 'Type': 'Service', 'Region': region, 'Sector': sector_name,
                             'Service': service, 'Technology': tech,
                             'Parameter': 'estimated_market_share_total', 'Context': '', 'Sub_Context': '',
                             'Target': '', 'Source': source, 'Unit': '%', 'Year': str(year), 'Value': str(v)})
    return pl.DataFrame(rows, schema={c: pl.Utf8 for c in OUTPUT_COLS})
