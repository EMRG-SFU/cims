"""
Regional blend nodes by fuel market (IA26, plan step 15m).

Each region gets ``CIMS.CAN.<R>.fuel-blend.<market>.<fuel>`` for the fuel markets of the
sectors built from the hierarchy (``fuel-market`` in config/mapping/sector.csv), and those
sectors' technologies request them. The nodes come from
config/model-structure/fuel-blend-node.csv; a node's technologies and parameters are those
of an old blend node in the legacy fixed data (``source-branch``), renamed.

Aggregation. CIMS adds a region's quantities from its structural children and passes a
supply node's indirect quantities to its structural parent
(``aggregation/quantity_aggregation.py``). So the blend nodes are demand-side service nodes
like the old ``Fuel Blends.*``: not supply, no aggregation parameters, and containers that
request nothing. Each requesting sector then takes its share of a blend's fuels and
emissions in proportion to what it buys, and nothing collects at the region.
``aggregation_problems`` checks this; ``model/check.py`` runs it.

The Sector column is blank, as on the old ``Fuel Blends`` rows, so a run limited to some
sectors still loads the blends its sectors request.

Writes data/model/sector/fuel-blend/fuel-blend_<region>.csv (header only for a region
when no sector on the hierarchy uses a market).

    python -m CIMS.data_processing.model.fuel_blend
"""
from __future__ import annotations

import csv
import sys
from functools import lru_cache

import polars as pl

from CIMS.data_processing.common import paths
from CIMS.data_processing.model import structure as st

NODE_FILE = paths.CONFIG / 'model-structure' / 'fuel-blend-node.csv'
OUTPUT_DIR = paths.MODEL_SECTOR / 'fuel-blend'
ROOT = 'fuel-blend'
COLS = ['Branch', 'Type', 'Region', 'Sector', 'Service', 'Technology', 'Parameter', 'Context',
        'Sub_Context', 'Target', 'Source', 'Unit', 'Year', 'Value']
# parameters that would send a blend node's quantities to the region, not the requesters
AGGREGATION_PARAMS = {'is_supply', 'aggregate_weight', 'aggregate_structural', 'quantity_aggregate'}


@lru_cache(maxsize=1)
def regions() -> list[str]:
    """Regions with a legacy fuels file (the regions the old Fuel Blends nodes cover)."""
    return sorted(p.stem.rsplit('_', 1)[-1].upper() for p in (paths.FIXED_DATA / 'fuels').glob('fuels_*.csv')
                  if p.stem != 'fuels_cims')


@lru_cache(maxsize=None)
def _read_cached(path) -> tuple[dict, ...]:
    with open(path, encoding='utf-8-sig', newline='') as f:
        return tuple(csv.DictReader(f))


def _read(path) -> tuple[dict, ...]:
    return _read_cached(str(path))


def market(sector: str) -> str:
    """The fuel market of a sector (display name, e.g. 'Light Industrial')."""
    for r in _read(st.SECTOR_FILE):
        if r['CIMS'] == sector:
            return r.get('fuel-market') or 'industrial'
    raise KeyError(f'{st.SECTOR_FILE.name}: no row for {sector!r}')


def market_of_head(head: str) -> str:
    """The fuel market of the sector a head branch names (``CIMS.CAN.ON.light-industrial``)."""
    slug = head.split('.')[3]
    for r in _read(st.SECTOR_FILE):
        if r['CIMS'].lower().replace(' ', '-') == slug:
            return r.get('fuel-market') or 'industrial'
    raise KeyError(f'{st.SECTOR_FILE.name}: no sector for {head!r}')


def active_markets() -> set[str]:
    """Markets of the sectors on structure-source = hierarchy."""
    return {r.get('fuel-market') or 'industrial' for r in _read(st.SECTOR_FILE)
            if (r.get('structure-source') or '') == st.HIERARCHY}


def node(region: str, mkt: str, fuel: str) -> str:
    return f'CIMS.CAN.{region}.{ROOT}.{mkt}.{fuel}'


def is_blend(branch: str) -> bool:
    parts = branch.split('.')
    return len(parts) > 3 and parts[3] == ROOT


@lru_cache(maxsize=1)
def records() -> tuple[dict, ...]:
    return tuple(_read(NODE_FILE))


def _built(rec: dict, markets: set[str]) -> bool:
    parts = rec['branch'].split('.')
    return len(parts) == 1 and bool(markets) or len(parts) > 1 and parts[1] in markets


def rename_map(region: str) -> dict[str, str]:
    """Old blend branch -> regional blend node, for the markets built now."""
    m = active_markets()
    return {f'CIMS.CAN.{region}.{r["source-branch"]}': f'CIMS.CAN.{region}.{r["branch"]}'
            for r in records() if r['source-branch'] and _built(r, m)}


@lru_cache(maxsize=None)
def _fixed(folder: str) -> pl.DataFrame:
    from CIMS.data_processing.utils.flatten_fixed_data import read_fixed_data_folder
    return read_fixed_data_folder(paths.FIXED_DATA / folder)


def region_rows(region: str) -> pl.DataFrame:
    markets = active_markets()
    out = []
    for rec in records():
        if not _built(rec, markets):
            continue
        b = f'CIMS.CAN.{region}.{rec["branch"]}'
        name = rec['branch'].rsplit('.', 1)[-1]
        src = f'{NODE_FILE.name}' + (f': old {rec["source-branch"]} (fixed data)' if rec['source-branch'] else '')
        out.append(pl.DataFrame([st.row(b, region, '', 'competition', rec['competition'], service=name, source=src),
                                 st.row(b, region, '', 'service_provide', service=name, unit=rec['service-unit'],
                                        source=src)], schema={c: pl.Utf8 for c in COLS}))
        if rec['source-branch']:
            old = f'CIMS.CAN.{region}.{rec["source-branch"]}'
            f = _fixed(rec['source-fixed-data'])
            f = f.filter((pl.col('Branch') == old) & ~pl.col('Parameter').is_in(['competition', 'service_provide']))
            if f.is_empty():
                raise ValueError(f'{NODE_FILE.name}: no fixed-data rows for {old}')
            f = f.with_columns(pl.lit(b).alias('Branch'), pl.lit(name).alias('Service'), pl.lit(None, pl.Utf8).alias('Sector'))
            out.append(f.select(COLS).cast(pl.Utf8))
    if not out:
        return pl.DataFrame(schema={c: pl.Utf8 for c in COLS})
    return pl.concat(out, how='vertical_relaxed')


def aggregation_problems(df: pl.DataFrame) -> list[str]:
    """Rows that would make blend quantities collect at the region (empty if none)."""
    blend = pl.col('Branch').map_elements(is_blend, return_dtype=pl.Boolean)
    bad = df.filter(pl.col('Parameter').is_in(list(AGGREGATION_PARAMS))
                    & (blend | pl.col('Target').fill_null('').map_elements(is_blend, return_dtype=pl.Boolean)))
    msgs = [f'{r["Branch"]}: {r["Parameter"]} {r["Target"] or ""}'.strip() for r in bad.iter_rows(named=True)]
    containers = {f'CIMS.CAN.{r}.{ROOT}' for r in regions()} | \
        {f'CIMS.CAN.{r}.{ROOT}.{m}' for r in regions() for m in ('industrial', 'buildings', 'transportation', 'agriculture')}
    req = df.filter(pl.col('Branch').is_in(list(containers)) & (pl.col('Parameter') == 'service_request'))
    msgs += [f'{r["Branch"]}: a blend container requests {r["Target"]}' for r in req.iter_rows(named=True)]
    return msgs


def main() -> int:
    from CIMS.data_processing.utils.currency import write_model_csv
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    total = 0
    for region in regions():
        d = region_rows(region)
        probs = aggregation_problems(d)
        if probs:
            print('Blend nodes would aggregate to the region:\n  ' + '\n  '.join(probs))
            return 1
        write_model_csv(d, OUTPUT_DIR / f'fuel-blend_{region.lower()}.csv')
        total += d.height
    print(f'Fuel blends ({", ".join(sorted(active_markets())) or "no market"}): {total:,} rows -> {OUTPUT_DIR}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
