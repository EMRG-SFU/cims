"""
Technology exporter: model-file technology rows for one competition, from a
technology database release (brad-griffin/technology-database).

Phase 3a step 15f, following the technology database's design.md section 10
(the CIMS YAML layer). Steam keeps its own module (``techdb_steam.py``), whose
fuel variants, CHP, and historical shares are steam-specific; this module writes
every other competition in a hierarchy-built sector.

The release is a folder of the database's output tables (``paths.TECHDB_OUTPUT``,
filled by the fetch stage). Nothing here reads the database's records. Its nodes are
the database's services; config/techdb-adapter/service_cims-node.csv maps them to
CIMS nodes (one to one at the repo split, 2026-12-22). ``_tables`` translates every
node in the release to its CIMS node as it loads, and stops on one with no mapping;
``check_mapping`` lists every gap in both directions.

Per archetype at the node (``cims-hierarchy_technology.csv``), per unit of the
node's service:

    output          annual-output, in the node's unit
    fcc, fom        capex x annual-output, opex-fixed x annual-output (2025 CAD;
                    the cost of one unit, so the same whatever the service unit)
    lifetime        lifetime
    service_request one per energy carrier (specific-energy-consumption by carrier,
                    through config/techdb-adapter/carrier-map.csv); the
                    archetype's requests to its own sector's nodes
                    (archetype-service-request.csv: machine drive and others);
                    opex-variable to CIMS.Generic Fuels.VOM
    emissions       emissions-process by gas (CO2, CH4, N2O), Sub_Context Process.
                    Combustion emissions stay on the fuel nodes, as in the steam export.
    available       1930 for TRL 9, 2025 for TRL 7-8, 2030 below (the lower end of
                    a range counts); unavailable: year-unavailable, else 2101

Service units
-------------
Where the database restates an archetype at a node (``archetype-service-unit.csv``:
a number, a conversion factor, or process heat, ruling E2), the archetype's
per-product-unit values are divided by that factor k and its annual output is
multiplied by k. The database works k out and says how; a pair with no row is 1,
the archetype's product unit being the node's unit.

New technologies get no DCC, DIC, market-share-limit, or FIC rows; FICs start at
zero until fitted (plan step 15f).

Fuel variants
-------------
Where config/model-parameter/fuel-variant.csv lists an archetype at a node with
fuels, the archetype becomes one CIMS technology per fuel, named
``<archetype>_<carrier>`` (``dryer_fluid-bed-coal_natural-gas``): each requests all
of the archetype's fuel (its non-electricity carriers) as that one carrier, with
the same costs, output, and electricity. ``technologies_at`` lists them; the
archetype's own name is not exported there.
"""
from __future__ import annotations

import csv
import re
from functools import lru_cache

import pandas as pd

from CIMS.data_processing.common import paths
from CIMS.data_processing.model.structure import branch, row

TECHDB = paths.TECHDB_OUTPUT
CARRIER_FILE = paths.TECHDB_ADAPTER / 'carrier-map.csv'
NODE_MAP_FILE = paths.TECHDB_ADAPTER / 'service_cims-node.csv'
CIMS_HIERARCHY_FILE = paths.CONFIG / 'model-structure' / 'cims-hierarchy.csv'
VOM = 'CIMS.Generic Fuels.VOM'
CURRENCY = '2025_CAD'
GASES = {'co2': 'CO2', 'ch4': 'CH4', 'n2o': 'N2O'}
SKIP_SEC_TARGETS = {'', 'fuel'}


def _read_csv(path) -> pd.DataFrame:
    return pd.read_csv(path, encoding='utf-8-sig', dtype=str, keep_default_na=False)


@lru_cache(maxsize=1)
def _tables():
    """The release's tables, with every database service translated to its CIMS node."""
    p, sr, arch, hier, units = _release_tables()
    names = set(hier['branch']) | set(units['branch']) | set(sr['node']) | set(sr['at-node'])
    to = {s: _to_cims(s) for s in names - {''}}
    missing = sorted(s for s, c in to.items() if c is None)
    if missing:
        raise KeyError(f'service_cims-node.csv: {len(missing)} database service(s) with no CIMS node, '
                       f'e.g. {missing[:3]} (check_mapping() lists all)')
    to[''] = ''
    hier, units, sr = hier.copy(), units.copy(), sr.copy()
    hier['branch'] = hier['branch'].map(to)
    units['branch'] = units['branch'].map(to)
    sr['node'] = sr['node'].map(to)
    sr['at-node'] = sr['at-node'].map(to)
    return p, sr, arch, hier, units


def _matches(pattern: str, node: str) -> bool:
    """`*` is exactly one segment, as in the database's hierarchy."""
    p, n = pattern.split('.'), node.split('.')
    return len(p) == len(n) and all(x == '*' or x == y for x, y in zip(p, n))


def _to_cims(service: str) -> str | None:
    """The CIMS node (or node pattern) for a database service or service pattern; None if unmapped.

    A pattern (``<root>.transmission.co2-pipeline-and-storage.*.compression``) maps when
    every service it matches maps to itself; it then stays a pattern. Patterns over
    services that map elsewhere are not supported yet."""
    to_cims = _node_map()[1]
    if '*' not in service:
        return to_cims.get(service)
    hits = [s for s in to_cims if _matches(service, s)]
    if not hits or any(to_cims[s] is None for s in hits):
        return None
    if all(to_cims[s] == s for s in hits):
        return service
    raise ValueError(f'service_cims-node.csv: {service} matches services that map to other '
                     'CIMS nodes; translating such patterns is not supported yet')


@lru_cache(maxsize=1)
def _release_tables():
    """The release's tables as the database writes them (database service names)."""
    p = _read_csv(TECHDB / 'archetype-parameter.csv')
    p['central_f'] = pd.to_numeric(p['central'], errors='coerce')
    sr = _read_csv(TECHDB / 'archetype-service-request.csv')
    sr['quantity_f'] = pd.to_numeric(sr['quantity'], errors='coerce')
    arch = _read_csv(TECHDB / 'archetype.csv').set_index('archetype')
    hier = _read_csv(TECHDB / 'cims-hierarchy_technology.csv')
    units = _read_csv(TECHDB / 'archetype-service-unit.csv')
    return p, sr, arch, hier, units


# ── the node map: database services <-> CIMS nodes ────────────────────────────

@lru_cache(maxsize=1)
def _node_map() -> tuple[dict[str, list[str]], dict[str, str]]:
    """(CIMS node -> database services, database service -> CIMS node)."""
    to_services: dict[str, list[str]] = {}
    to_cims: dict[str, str] = {}
    with open(NODE_MAP_FILE, encoding='utf-8-sig', newline='') as fh:
        for r in csv.DictReader(fh):
            if r['share'] not in ('', '1'):
                raise ValueError(f'service_cims-node.csv: share {r["share"]} on {r["service"]}; '
                                 'shares other than 1 are not supported yet')
            to_services.setdefault(r['cims-node'], []).append(r['service'])
            if r['service'] in to_cims and to_cims[r['service']] != r['cims-node']:
                raise ValueError(f'service_cims-node.csv: {r["service"]} maps to two CIMS nodes')
            to_cims[r['service']] = r['cims-node']
    return to_services, to_cims


def services_for(node_template: str) -> list[str]:
    """The database services that feed a CIMS node."""
    return _node_map()[0].get(node_template, [])


def cims_node(service: str) -> str:
    """The CIMS node a database service maps to."""
    try:
        return _node_map()[1][service]
    except KeyError:
        raise KeyError(f'service_cims-node.csv: no CIMS node for database service {service!r}') from None


def check_mapping() -> list[str]:
    """Problems with the node map against the release and the CIMS hierarchy (empty: none).

    Every CIMS node needs a service, every database service a CIMS node, and both ends
    of every service request must be mapped."""
    to_services, to_cims = _node_map()
    problems = []
    with open(CIMS_HIERARCHY_FILE, encoding='utf-8-sig', newline='') as fh:
        cims_nodes = [r['branch'] for r in csv.DictReader(fh)]
    db_services = list(_read_csv(TECHDB / 'cims-hierarchy.csv')['branch'])
    problems += [f'CIMS node with no database service: {n}' for n in cims_nodes if n not in to_services]
    problems += [f'database service with no CIMS node: {s}' for s in db_services if s not in to_cims]
    problems += [f'mapping names a CIMS node not in the CIMS hierarchy: {n}'
                 for n in to_services if n not in set(cims_nodes)]
    sr = _release_tables()[1]
    for col in ('node', 'at-node'):
        for s in sorted(set(sr[col]) - {''}):
            if _to_cims(s) is None:
                problems.append(f'service request {col} with no CIMS node: {s}')
    return problems


@lru_cache(maxsize=1)
def carrier_map() -> list[dict]:
    with open(CARRIER_FILE, encoding='utf-8-sig', newline='') as fh:
        return list(csv.DictReader(fh))


def carrier_target(carrier: str, archetype: str, region: str, head: str) -> str | None:
    """Model node for a carrier (None: not tracked). An archetype row wins over the general one."""
    rows = [r for r in carrier_map() if r['carrier'] == carrier]
    if not rows:
        raise KeyError(f'carrier-map.csv: no row for carrier {carrier!r} (used by {archetype})')
    hit = next((r for r in rows if r['archetype'] == archetype), None) \
        or next((r for r in rows if not r['archetype']), None)
    if hit is None:
        raise KeyError(f'carrier-map.csv: no general row for carrier {carrier!r}')
    if hit['target'] == 'none':
        return None
    tgt = hit['target'].replace('{R}', region).replace('{H}', head)
    if '{M}' in tgt:                       # the sector's fuel market (IA26)
        from CIMS.data_processing.model import fuel_blend as fb
        tgt = tgt.replace('{M}', fb.market_of_head(head))
    return tgt


def archetypes_at(node_template: str) -> list[str]:
    hier = _tables()[3]
    return sorted(set(hier.loc[(hier['branch'] == node_template) & (hier['technology'] != ''), 'technology']))


@lru_cache(maxsize=1)
def _param_index() -> dict[tuple[str, str, str], float]:
    """(archetype, parameter, target) -> central value of the first matching row."""
    p = _tables()[0]
    idx = {}
    for key, v in zip(zip(p['archetype'], p['parameter'], p['target']), p['central_f']):
        idx.setdefault(key, v)
    return idx


def param(archetype: str, parameter: str, target: str = '') -> float | None:
    v = _param_index().get((archetype, parameter, target))
    if v is None or pd.isna(v):
        return None
    return float(v)


@lru_cache(maxsize=1)
def _service_requests_by_archetype() -> dict[str, pd.DataFrame]:
    sr = _tables()[1]
    return {a: g for a, g in sr.groupby('archetype', sort=False)}


def service_requests_of(archetype: str) -> pd.DataFrame:
    """archetype-service-request.csv rows for one archetype, in file order."""
    g = _service_requests_by_archetype().get(archetype)
    return g if g is not None else _tables()[1].iloc[0:0]


VARIANT_FILE = paths.CONFIG / 'model-parameter' / 'fuel-variant.csv'
NON_FUEL = {'electricity', 'steam', 'hot-water', 'water', 'oxygen'}


@lru_cache(maxsize=1)
def _variants() -> dict[tuple[str, str], list[str]]:
    out: dict[tuple[str, str], list[str]] = {}
    if VARIANT_FILE.exists():
        with open(VARIANT_FILE, encoding='utf-8-sig', newline='') as fh:
            for r in csv.DictReader(fh):
                out.setdefault((r['node'], r['archetype']), []).append(r['carrier'])
    return out


def technologies_at(node_template: str) -> list[tuple[str, str, str | None]]:
    """(CIMS technology name, archetype, variant carrier or None) at a node."""
    out = []
    for a in archetypes_at(node_template):
        carriers = _variants().get((node_template, a))
        if carriers:
            out += [(f'{a}_{c}', a, c) for c in carriers]
        else:
            out.append((a, a, None))
    return out


def base_archetype(technology: str, node_template: str) -> tuple[str, str | None]:
    """(archetype, variant carrier) for a CIMS technology name at a node."""
    for name, a, c in technologies_at(node_template):
        if name == technology:
            return a, c
    return technology, None


def sec_for(archetype: str, carrier: str | None = None) -> dict[str, float]:
    """sec_by_carrier, with all fuel moved to one carrier for a fuel variant."""
    sec = sec_by_carrier(archetype)
    if carrier is None:
        return sec
    out = {c: q for c, q in sec.items() if c in NON_FUEL}
    fuel = sum(q for c, q in sec.items() if c not in NON_FUEL)
    if fuel:
        out[carrier] = out.get(carrier, 0.0) + fuel
    return out


def sec_by_carrier(archetype: str) -> dict[str, float]:
    """specific-energy-consumption by named carrier, per product unit."""
    return dict(_sec_by_carrier(archetype))


@lru_cache(maxsize=None)
def _sec_by_carrier(archetype: str) -> tuple[tuple[str, float], ...]:
    p = _tables()[0]
    rows = p[(p['archetype'] == archetype) & (p['parameter'] == 'specific-energy-consumption')
             & ~p['target'].isin(SKIP_SEC_TARGETS)]
    return tuple((t, float(v)) for t, v in zip(rows['target'], rows['central_f']) if pd.notna(v) and v != 0)


@lru_cache(maxsize=1)
def _units() -> dict[tuple[str, str], tuple[str, str]]:
    """(CIMS node, archetype) -> (factor text, how), from archetype-service-unit.csv."""
    units = _tables()[4]
    return {(b, a): (f, h) for b, a, f, h in zip(units['branch'], units['archetype'], units['factor'], units['how'])}


@lru_cache(maxsize=None)
def unit_factor(archetype: str, node_template: str) -> tuple[float, str]:
    """Node units per product unit, and how it was found (1.0 when no restatement)."""
    hit = _units().get((node_template, archetype))
    if hit is None:
        return 1.0, ''
    f, how = hit
    if f == '':
        raise ValueError(f'{archetype}: {how} at {node_template}')
    return float(f), how


@lru_cache(maxsize=None)
def first_year(archetype: str) -> int:
    trl = str(_tables()[2].loc[archetype, 'trl'])
    nums = [int(x) for x in re.findall(r'\d+', trl)]
    low = min(nums) if nums else 9
    return 1930 if low >= 9 else 2025 if low >= 7 else 2030


def tech_rows(node_template: str, region: str, sector: str, head: str,
              market_share_2000: dict[str, float] | None = None,
              log: list | None = None) -> list[dict]:
    """All technology rows for one competition and region.

    head is the sector head's model branch (``CIMS.CAN.ON.light-industrial``), used in
    carrier-map targets. market_share_2000: archetype -> 2000 share (others 0).
    log collects (archetype, issue) notes for the review list.
    """
    p, sr, arch, _, _ = _tables()
    log = log if log is not None else []
    node = branch(node_template, region)
    sector_prefix = node_template.split('.', 2)
    sector_prefix = '.'.join(sector_prefix[:2]) + '.'       # <sector>.light-industrial.
    service = node_template.rsplit('.', 1)[-1]
    out = []
    for tech, a, variant in technologies_at(node_template):
        k, how = unit_factor(a, node_template)
        src = f'Technology database: {a}' + (f'; {how}' if how else '') \
            + (f'; fuel variant: all fuel as {variant} (fuel-variant.csv)' if variant else '')
        r = lambda *args, tech=tech, **kw: out.append(row(node, region, sector, *args, service=service,
                                                          technology=tech, **kw))
        output = param(a, 'annual-output')
        capex = param(a, 'capex')
        lifetime = param(a, 'lifetime')
        if output is None or capex is None or lifetime is None:
            log.append((a, f'missing annual-output, capex, or lifetime at {node_template}; skipped'))
            continue
        r('technology', None)
        r('available', first_year(a), unit='Year', source=src)
        unavail = param(a, 'year-unavailable')
        r('unavailable', int(unavail) if unavail else 2101, unit='Year', source=src)
        r('lifetime', lifetime, unit='Years', source=src)
        share = (market_share_2000 or {}).get(tech, 0.0)
        r('market_share_total', share, unit='%', year=2000,
          source='config/model-parameter/industrial-base-year-share.csv')
        r('output', output * k, unit='node unit', source=src)
        r('fcc', capex * output, unit=CURRENCY, source=src)
        fom = param(a, 'opex-fixed')
        if fom:
            r('fom', fom * output, unit=CURRENCY, source=src)
        # energy carriers
        for carrier, q in sorted(sec_for(a, variant).items()):
            tgt = carrier_target(carrier, a, region, head)
            if tgt is None:
                continue
            if tgt == node:
                log.append((a, f'requests its own node through {carrier}; dropped'))
                continue
            r('service_request', q / k, unit='GJ', target=tgt, source=f'{src}; specific-energy-consumption[{carrier}]')
        # requests to the sector's own nodes (machine drive and others)
        reqs = service_requests_of(a)
        reqs = reqs[reqs['node'].str.startswith(sector_prefix)
                    & ((reqs['at-node'] == '') | (reqs['at-node'] == node_template))]
        for _, q in reqs.iterrows():
            if pd.isna(q['quantity_f']) or q['quantity_f'] == 0:
                continue
            r('service_request', q['quantity_f'] / k, unit=q['unit'].split(' per ')[0],
              target=branch(q['node'], region),
              source=f'{src}; archetype-service-request ({q["request"]}, {q["grade"]})')
        vom = param(a, 'opex-variable')
        if vom:
            r('service_request', vom / k, unit=CURRENCY, target=VOM, source=src)
        for gas, label in GASES.items():
            e = param(a, 'emissions-process', gas)
            if e:
                r('emissions', e / k, context=label, sub_context='Process', unit=f't{label}',
                  source=f'{src}; emissions-process[{gas}]')
    return out
