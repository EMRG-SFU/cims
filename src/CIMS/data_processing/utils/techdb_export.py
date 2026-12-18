"""
Technology exporter: model-file technology rows for one competition, from the
technology database build.

Phase 3a step 15f, following the technology database's design.md section 10
(the CIMS YAML layer). Steam keeps its own module (``techdb_steam.py``), whose
fuel variants, CHP, and historical shares are steam-specific; this module writes
every other competition in a hierarchy-built sector.

Per archetype at the node (``cims-hierarchy_technology.csv``), per unit of the
node's service:

    output          annual-output, in the node's unit
    fcc, fom        capex x annual-output, opex-fixed x annual-output (2025 CAD;
                    the cost of one unit, so the same whatever the service unit)
    lifetime        lifetime
    service_request one per energy carrier (specific-energy-consumption by carrier,
                    through config/technology-database/carrier-map.csv); the
                    archetype's requests to its own sector's nodes
                    (archetype-service-request.csv: machine drive and others);
                    opex-variable to CIMS.Generic Fuels.VOM
    emissions       emissions-process by gas (CO2, CH4, N2O), Sub_Context Process.
                    Combustion emissions stay on the fuel nodes, as in the steam export.
    available       1930 for TRL 9, 2025 for TRL 7-8, 2030 below (the lower end of
                    a range counts); unavailable: year-unavailable, else 2101

Service units
-------------
Where ``records/archetype-service.csv`` restates an archetype at the node with
``factor = process-heat`` (ruling E2: light-industrial heat sub-nodes per GJ of
process heat), the archetype's per-product-unit values are divided by
k = specific-energy-consumption x efficiency (GJ of process heat per product
unit; the efficiency from the archetype, else from
records/reference/process-heat-efficiency.csv, following ``factor-from``), and its
annual output is multiplied by k. Otherwise the archetype's product unit must be
the node's unit, as the database guarantees.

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
RECORDS = paths.TECHDB_RECORDS
CARRIER_FILE = RECORDS / 'carrier-map.csv'
VOM = 'CIMS.Generic Fuels.VOM'
CURRENCY = '2025_CAD'
GASES = {'co2': 'CO2', 'ch4': 'CH4', 'n2o': 'N2O'}
SKIP_SEC_TARGETS = {'', 'fuel'}


def _read_csv(path) -> pd.DataFrame:
    return pd.read_csv(path, encoding='utf-8-sig', dtype=str, keep_default_na=False)


@lru_cache(maxsize=1)
def _tables():
    p = _read_csv(TECHDB / 'archetype-parameter.csv')
    p['central_f'] = pd.to_numeric(p['central'], errors='coerce')
    sr = _read_csv(TECHDB / 'archetype-service-request.csv')
    sr['quantity_f'] = pd.to_numeric(sr['quantity'], errors='coerce')
    arch = _read_csv(TECHDB / 'archetype.csv').set_index('archetype')
    hier = _read_csv(TECHDB / 'cims-hierarchy_technology.csv')
    svc = _read_csv(RECORDS / 'archetype-service.csv')
    phe = _read_csv(RECORDS / 'reference' / 'process-heat-efficiency.csv').set_index('archetype')
    return p, sr, arch, hier, svc, phe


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
    _, _, _, hier, _, _ = _tables()
    return sorted(hier.loc[(hier['branch'] == node_template) & (hier['technology'] != ''), 'technology'])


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


def _phe_efficiency(archetype: str, depth: int = 0) -> tuple[str, float | None]:
    """(archetype whose values give the factor, its judged efficiency %)."""
    phe = _tables()[5]
    if archetype in phe.index:
        r = phe.loc[archetype]
        if r['factor-from'] and depth < 3:
            return _phe_efficiency(r['factor-from'], depth + 1)
        eff = pd.to_numeric(r['efficiency'], errors='coerce')
        return archetype, (None if pd.isna(eff) else float(eff))
    return archetype, None


@lru_cache(maxsize=None)
def unit_factor(archetype: str, node_template: str) -> tuple[float, str]:
    """Node units per product unit, and how it was found (1.0 when no restatement)."""
    svc = _tables()[4]
    rows = svc[svc['archetype'] == archetype]
    o = rows[rows['branch'] == node_template]
    if o.empty:     # a pattern row: `*` is exactly one segment, as in the hierarchy (pipeline/hierarchy.py)
        want = node_template.split('.')
        o = rows[rows['branch'].map(lambda b: len(b.split('.')) == len(want) and
                                    all(p == '*' or p == s for p, s in zip(b.split('.'), want)))]
    if o.empty or o['factor'].iloc[0] == '':
        return 1.0, ''
    f = o['factor'].iloc[0]
    if f != 'process-heat':
        try:
            return float(f), f'archetype-service.csv factor {f}'
        except ValueError:      # a conversion-factor.csv id or expression (e.g. cf-useful-per-shaft_*)
            from CIMS.data_processing.technology_database.pipeline.bands import factor_value
            return factor_value(f), f'archetype-service.csv factor {f} ({factor_value(f):.4g})'
    host, judged = _phe_efficiency(archetype)
    sec = param(host, 'specific-energy-consumption')
    eff = param(host, 'efficiency') or judged
    if not sec or not eff:
        raise ValueError(f'{archetype}: no process-heat factor (SEC {sec}, efficiency {eff}) at {node_template}')
    k = sec * eff / 100
    return k, f'process heat per {_tables()[2].loc[archetype, "product-unit"]}: SEC {sec:.4g} x efficiency {eff:.4g}% (from {host})'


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
    p, sr, arch, _, _, _ = _tables()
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
