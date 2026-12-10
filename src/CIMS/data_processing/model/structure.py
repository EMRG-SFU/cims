"""
Structure builder: model-file rows for a sector built from the hierarchy records.

Phase 3a (step 15e) pulls this forward from steps 29 and 48, for the industrial
sectors that ``config/mapping/sector.csv`` sets to ``structure-source = hierarchy``.
Assembly reads a sector's structure only through this module.

Records read
------------
config/mapping/sector.csv                     structure-source per sector (IA11)
config/model-structure/hierarchy-node.csv     each node's type, competition, service unit
config/model-parameter/industrial-default.csv heterogeneity and discount rate by node
config/activity-share/node-crosswalk.csv      old model branch -> new node (IA9 names)

Branch names
------------
Records name nodes as ``<sector>.<sector-name>....`` (the technology database's
form). In the model files ``<sector>`` becomes the region root ``CIMS.CAN.<R>``
(IA9: the region root and the fuel nodes keep their names). The Sector column cannot keep
the display name ("Light Industrial"): the model's
validator requires the Sector to appear in the branch path (revising D5 in the Phase 3a
decision log), so hierarchy-built rows carry the hierarchy name (``light-industrial``).
"""
from __future__ import annotations

import csv
from functools import lru_cache

from CIMS.data_processing.common import paths

OUTPUT_COLS = [
    'Branch', 'Type', 'Region', 'Sector', 'Service', 'Technology',
    'Parameter', 'Context', 'Sub_Context', 'Target', 'Source', 'Unit',
    'Year', 'Value',
]

SECTOR_FILE = paths.CONFIG / 'mapping' / 'sector.csv'
NODE_FILE = paths.CONFIG / 'model-structure' / 'hierarchy-node.csv'
DEFAULT_FILE = paths.CONFIG / 'model-parameter' / 'industrial-default.csv'
CROSSWALK_FILE = paths.CONFIG / 'activity-share' / 'node-crosswalk.csv'

HIERARCHY = 'hierarchy'
FIXED_DATA = 'fixed-data'


def _read(path) -> list[dict]:
    with open(path, encoding='utf-8-sig', newline='') as fh:
        return list(csv.DictReader(fh))


@lru_cache(maxsize=None)
def structure_source(sector: str) -> str:
    """``hierarchy`` or ``fixed-data`` for a sector's display name (config/mapping/sector.csv)."""
    for r in _read(SECTOR_FILE):
        if r['CIMS'] == sector:
            value = (r.get('structure-source') or FIXED_DATA).strip()
            if value not in (HIERARCHY, FIXED_DATA):
                raise ValueError(f'{SECTOR_FILE.name}: {sector} has structure-source {value!r}')
            return value
    raise KeyError(f'{SECTOR_FILE.name}: no row for {sector!r}')


def on_hierarchy(sector: str) -> bool:
    return structure_source(sector) == HIERARCHY


def branch(template: str, region: str) -> str:
    """``<sector>.light-industrial.product`` -> ``CIMS.CAN.ON.light-industrial.product``."""
    return template.replace('<sector>', f'CIMS.CAN.{region}', 1)


def head_template(sector_name: str) -> str:
    """The sector head's record name, e.g. ``<sector>.light-industrial``."""
    return f'<sector>.{sector_name}'


@lru_cache(maxsize=None)
def nodes(sector_name: str) -> tuple[dict, ...]:
    """The sector's nodes from hierarchy-node.csv, parents before children."""
    rows = [r for r in _read(NODE_FILE) if r['sector'] == sector_name]
    if not rows:
        raise KeyError(f'{NODE_FILE.name}: no nodes for {sector_name!r}')
    return tuple(sorted(rows, key=lambda r: (r['branch'].count('.'), r['branch'])))


@lru_cache(maxsize=None)
def defaults() -> dict[str, dict]:
    return {r['branch']: r for r in _read(DEFAULT_FILE)}


@lru_cache(maxsize=None)
def crosswalk() -> tuple[dict, ...]:
    return tuple(_read(CROSSWALK_FILE))


def rename_map(region: str, rule: tuple[str, ...] = ('same',)) -> dict[str, str]:
    """Old branch -> new branch for one region, for crosswalk rows with these rules."""
    return {f'CIMS.CAN.{region}.{r["old-branch"]}': f'CIMS.CAN.{region}.{r["new-branch"]}'
            for r in crosswalk() if r['rule'] in rule}


def row(branch_name, region, sector, parameter, value=None, *, type_='Service', service='',
        technology='', context='', sub_context='', target='', source='', unit='', year='') -> dict:
    """One model-file row, all strings."""
    return {
        'Branch': branch_name, 'Type': type_, 'Region': region, 'Sector': sector,
        'Service': service, 'Technology': technology, 'Parameter': parameter,
        'Context': context, 'Sub_Context': sub_context, 'Target': target,
        'Source': source, 'Unit': unit, 'Year': '' if year is None else str(year),
        'Value': '' if value is None else str(value),
    }


# Fuels a residual request leaves unburned (no combustion emissions to count)
RESIDUAL_NOT_BURNED = {'Electricity', 'Lubricants', 'Asphalt'}
RESIDUAL_CURRENCY = '2025_CAD'


def residual_combustion_rows(request_rows: list[dict], head_branch: str, region: str, sector: str) -> list[dict]:
    """Route residual fuel requested straight from CIMS.Generic Fuels through a combustion node
    (IA55, C15, Brad 2026-12-10).

    CIMS counts combustion emissions at a technology, from the fuels it requests; a Fixed
    Ratio product node has none, so fuel it requests from a generic fuel node (no
    technologies) emits nothing. The regional blend nodes (natural gas, diesel, gasoline) have
    technologies, so residual requests to them already count. For every other burned fuel this
    retargets the request rows in place to <head>.service.residual.<fuel>, a Tech Compete node
    with one technology (Combustion - <fuel>, no cost, one-year life) that requests 1 GJ of the
    fuel, and returns the rows for those nodes and their Fixed Ratio parent."""
    fuels: dict[str, tuple[str, str]] = {}
    for r in request_rows:
        if r['Parameter'] != 'service_request' or not r['Target'].startswith('CIMS.Generic Fuels.'):
            continue
        f = r['Target'].rsplit('.', 1)[-1]
        if f in RESIDUAL_NOT_BURNED:
            continue
        node = f'{head_branch}.service.residual.{f.lower().replace(" ", "-")}'
        fuels[node] = (f, r['Target'])
        r['Target'] = node
    if not fuels:
        return []
    src = 'residual fuel burned at its own node, so its combustion emissions count (IA55, C15)'
    parent = f'{head_branch}.service.residual'
    out = [row(parent, region, sector, 'competition', 'Fixed Ratio', service='residual', source=src),
           row(parent, region, sector, 'service_provide', None, service='residual', unit='GJ', source=src)]
    for node, (f, target) in sorted(fuels.items()):
        svc = node.rsplit('.', 1)[-1]
        tech = f'Combustion - {f}'
        n = dict(service=svc, source=src)
        t = dict(n, technology=tech)
        out += [row(node, region, sector, 'competition', 'Tech Compete', **n),
                row(node, region, sector, 'service_provide', None, unit='GJ', **n),
                row(node, region, sector, 'heterogeneity', 10, **n),
                row(node, region, sector, 'discount_rate_financial', 0.1, unit='%', **n),
                row(node, region, sector, 'technology', None, service=svc, technology=tech),
                row(node, region, sector, 'available', 2000, unit='Year', **t),
                row(node, region, sector, 'unavailable', 2101, unit='Year', **t),
                row(node, region, sector, 'lifetime', 1, unit='Years', **t),
                row(node, region, sector, 'market_share_total', 1.0, unit='%', year=2000, **t),
                row(node, region, sector, 'output', 1, unit='node unit', **t),
                row(node, region, sector, 'fcc', 0, unit=RESIDUAL_CURRENCY, **t),
                row(node, region, sector, 'fom', 0, unit=RESIDUAL_CURRENCY, **t),
                row(node, region, sector, 'service_request', 1, target=target, unit='GJ', **t)]
    return out


def node_rows(sector_name: str, sector: str, region: str) -> list[dict]:
    """competition, service_provide, heterogeneity, and discount rate rows for every node.

    The sector head is Type ``Sector``; every other node is Type ``Service``, with
    the node's last name as Service.
    """
    out = []
    for n in nodes(sector_name):
        if 'all' not in n['regions'].split(';') and region not in n['regions'].split(';'):
            continue
        b = branch(n['branch'], region)
        is_head = n['node-type'] == 'Sector'
        kw = dict(type_='Sector' if is_head else 'Service',
                  service='' if is_head else n['branch'].rsplit('.', 1)[-1])
        out.append(row(b, region, sector, 'competition', n['competition'], **kw))
        out.append(row(b, region, sector, 'service_provide', None, **kw))
        d = defaults().get(n['branch'])
        if n['competition'] == 'Tech Compete':
            if d is None:
                raise KeyError(f'{DEFAULT_FILE.name}: no heterogeneity or discount rate for {n["branch"]}')
            src = f'industrial-default.csv: {d["rationale"]}'
            out.append(row(b, region, sector, 'heterogeneity', d['heterogeneity'], source=src, **kw))
            out.append(row(b, region, sector, 'discount_rate_financial', d['discount_rate_financial'],
                           source=src, **kw))
    return out


def node_of(branch_name: str) -> dict | None:
    """The hierarchy-node.csv row for a model branch (any region), or None."""
    parts = branch_name.split('.')
    if len(parts) < 4 or parts[:2] != ['CIMS', 'CAN']:
        return None
    template = '<sector>.' + '.'.join(parts[3:])
    for sector_rows in (_read(NODE_FILE),):
        for r in sector_rows:
            if r['branch'] == template:
                return r
    return None


def retired_row_mask(df):
    """polars expression: rows naming nodes of a sector now on the hierarchy (old names)."""
    import polars as pl
    sectors = [r['CIMS'] for r in _read(SECTOR_FILE) if (r.get('structure-source') or '') == HIERARCHY]
    mask = pl.lit(False)
    for s in sectors:
        mask = mask | pl.col('Branch').str.contains(r'^CIMS\.CAN\.[^.]+\.' + s.replace(' ', r'\ ') + r'(\.|$)')
    return mask


def sector_of(new_branch: str) -> str | None:
    """The Sector column for a renamed branch: the fourth name (``light-industrial``), or
    blank for a regional blend node (``fuel-blend``, IA26), as on the old Fuel Blends rows."""
    parts = new_branch.split('.')
    if len(parts) < 4 or parts[3] == 'fuel-blend':
        return None
    return parts[3]


def copy_shared_blend_rows(df):
    """Copy rows on an old shared blend node (``Fuel Blends.Diesel_Industrial``) to the
    regional blend node that takes its place (IA26). The old node stays for the sectors
    still on fixed data, so its rows stay too."""
    import polars as pl
    from CIMS.data_processing.model import fuel_blend as fb
    if df.is_empty() or 'Region' not in df.columns:
        return df
    m = {}
    for region in df['Region'].drop_nulls().unique().to_list():
        m |= fb.rename_map(region)
    shared = {o: n for o, n in m.items() if o.split('.')[3] not in
              {r['CIMS'] for r in _read(SECTOR_FILE) if (r.get('structure-source') or '') == HIERARCHY}}
    hit = df.filter(pl.col('Branch').is_in(list(shared)))
    if hit.is_empty():
        return df
    cp = hit.with_columns(pl.col('Branch').replace(shared))
    if 'Sector' in cp.columns:
        cp = cp.with_columns(pl.lit(None, pl.Utf8).alias('Sector'))
    return pl.concat([df, cp], how='vertical_relaxed')


def drop_retired_rows(df, label: str = ''):
    """Drop rows (FIC, market-share limits, DCC, DIC) naming a hierarchy sector's old nodes.

    D6 in the Phase 3a decision log. Rows on a crosswalk node marked
    ``keeps-technologies`` (the old Methane Blend) are renamed to the new node instead.
    Dropped rows are appended to results/logs/retired-rows.csv. A sector on
    ``fixed-data`` loses nothing, so switching back restores every row.
    """
    import polars as pl
    if df.is_empty() or 'Branch' not in df.columns:
        return df
    df = df.with_columns(pl.col('Branch').cast(pl.Utf8))
    keep_map = {}
    on = {r['CIMS'] for r in _read(SECTOR_FILE) if (r.get('structure-source') or '') == HIERARCHY}
    regions = df['Region'].drop_nulls().unique().to_list() if 'Region' in df.columns else []
    for region in regions:
        for r in crosswalk():
            if r.get('keeps-technologies') == 'yes' and r['old-branch'].split('.')[0] in on:
                keep_map[f'CIMS.CAN.{region}.{r["old-branch"]}'] = f'CIMS.CAN.{region}.{r["new-branch"]}'
    renamed = pl.col('Branch').is_in(list(keep_map))
    df = df.with_columns(
        pl.when(renamed).then(pl.col('Branch').replace(keep_map).map_elements(sector_of, return_dtype=pl.Utf8))
        .otherwise(pl.col('Sector')).alias('Sector') if 'Sector' in df.columns else pl.col('Branch'),
        pl.col('Branch').replace(keep_map))
    df = copy_shared_blend_rows(df)
    mask = retired_row_mask(df)
    dropped = df.filter(mask)
    if dropped.height:
        paths.LOGS.mkdir(parents=True, exist_ok=True)
        log = paths.LOGS / 'retired-rows.csv'
        out = dropped.select([c for c in OUTPUT_COLS if c in dropped.columns]).cast(pl.Utf8) \
            .with_columns(pl.lit(label).alias('file'))
        if log.exists():
            out = pl.concat([pl.read_csv(log, infer_schema_length=0), out], how='diagonal_relaxed')
        out.unique().write_csv(log)
        print(f'  Retired rows dropped ({label}): {dropped.height:,} (→ {log.name})')
    return df.filter(~mask)
