"""Seed the Phase 3a light-industrial records in data/config/ (run once; the records are then hand-edited).

Reads the technology database's hierarchy and build output, and the light-industrial
service-ratio files that the database project wrote for CIMS
(tech_data/cims/model-changes/, Brad 2026-12-03). Writes:

  config/model-structure/hierarchy-node.csv           node type, competition, service unit
  config/activity-share/light-industrial-service-share.csv   each product's requests, by region
  config/activity-share/node-crosswalk.csv            old model branch -> new hierarchy node
  config/model-parameter/industrial-default.csv       heterogeneity and discount rate by node
  config/display-name.csv                             display spellings of the new nodes

  config/activity-share/light-industrial-product-energy.csv  each product's energy intensity by region,
                                                      and its CEUD fuel shares (national), for the
                                                      product-level calibration targets

Usage:
    python tools/seed_light_industrial_records.py <tech_data/cims/model-changes folder> [<light-industrial-ceud csv>]

The CEUD file is tech_data/reviews/light-industrial-ceud_2026-12-03.csv (CEUD detailed
tables 17-65, 2018-22, with fuel shares by sub-industry).

Records already present are not overwritten unless --force is given.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / 'data' / 'config'
TECHDB_OUT = REPO / 'data' / 'processed' / 'technology-database'

SECTOR = 'light-industrial'
PROVINCE_CODE = {
    'Newfoundland and Labrador': 'NL', 'Prince Edward Island': 'PE', 'Nova Scotia': 'NS',
    'New Brunswick': 'NB', 'Quebec': 'QC', 'Ontario': 'ON', 'Manitoba': 'MB',
    'Saskatchewan': 'SK', 'Alberta': 'AB', 'British Columbia': 'BC', 'Yukon': 'YT',
    'Northwest Territories': 'NT', 'Nunavut': 'NU',
}

# Service units of the light-industrial nodes (hierarchy-annotation.csv service-unit,
# and the ratio files' units). The model's service unit for a node.
SERVICE_UNIT = {
    '': 'million 2017 CAD GDP',
    'product': 'million 2017 CAD GDP',
    'product.*': 'million 2017 CAD GDP',
    'service.heat.*': 'GJ process heat',
    'service.steam': 'GJ steam',
    'service.machine-drive': 'GJ useful output',
    'service.hvac.heating': 'GJ heat',
    'service.hvac.cooling': 'GJ cooling',
    'service.refrigeration': 'GJ cooling',
    'service.lighting': 'Mlm-h',
    'service.off-road-transport': 'GJ mobile work',
    'service.fuel-blend.pipeline-gas': 'GJ',
}

# heterogeneity, discount_rate_financial: seeded from the old fixed_data node each
# new node replaces (light_industrial_*.csv; the same in every region).
DEFAULTS = [
    ('service.heat.*', 10, 0.4, 'old Light Industrial.Heat.Direct (fixed_data)'),
    ('service.steam', 10, 0.4, 'old Light Industrial.Steam (fixed_data)'),
    ('service.machine-drive', 10, 0.5, 'old Light Industrial.Motive Power (fixed_data)'),
    ('service.hvac.*', 10, 0.5, 'old Light Industrial.HVAC.Ventilation AC (fixed_data)'),
    ('service.lighting', 10, 0.5, 'old Light Industrial.Lighting (fixed_data)'),
    ('service.refrigeration', 10, 0.5, 'judgement: no old node; as HVAC'),
    ('service.off-road-transport', 10, 0.5, 'judgement: no old node; as Motive Power'),
    ('service.fuel-blend.pipeline-gas', 15, 0.1, 'old Light Industrial.Methane Blend (fixed_data)'),
]

CROSSWALK = [
    # old branch below CIMS.CAN.<R>, new branch below CIMS.CAN.<R>, rule, note
    ('Light Industrial', 'light-industrial', 'same', 'sector head'),
    ('Light Industrial.Manufacturing', 'light-industrial.product', 'same', 'product mix'),
    ('Light Industrial.Manufacturing.Food Tobacco and Beverage', 'light-industrial.product.food-tobacco-and-beverage', 'same', ''),
    ('Light Industrial.Manufacturing.Rubber and Plastics', 'light-industrial.product.rubber-and-plastics', 'same', ''),
    ('Light Industrial.Manufacturing.Leather and Textiles', 'light-industrial.product.leather-and-textiles', 'same', ''),
    ('Light Industrial.Manufacturing.Wood Products', 'light-industrial.product.wood-products', 'same', ''),
    ('Light Industrial.Manufacturing.Furniture Printing and Machinery', 'light-industrial.product.furniture-printing-and-machinery', 'same', ''),
    ('Light Industrial.Manufacturing.Transportation Equipment', 'light-industrial.product.transportation-equipment', 'same', ''),
    ('Light Industrial.Manufacturing.Electronics and Other', 'light-industrial.product.electronics-and-other', 'same', ''),
    ('Light Industrial.Steam', 'light-industrial.service.steam', 'same', ''),
    ('Light Industrial.Motive Power', 'light-industrial.service.machine-drive', 'same', 'motors; process archetypes also request machine drive'),
    ('Light Industrial.Methane Blend', 'light-industrial.service.fuel-blend.pipeline-gas', 'same', 'D1 (decision log): the old blend technologies carry over'),
    ('Light Industrial.Feedstock', 'light-industrial.feedstock', 'same', 'D4 (decision log): a node outside the hierarchy'),
    ('Light Industrial.Heat', 'light-industrial.service.heat', 'split', 'old direct and indirect heat go to the six heat sub-nodes by each product\'s heat split'),
    ('Light Industrial.Heat.Direct', 'light-industrial.service.heat', 'split', 'as Heat'),
    ('Light Industrial.Heat.Indirect', 'light-industrial.service.heat', 'split', 'as Heat'),
    ('Light Industrial.Water Heating', 'light-industrial.service.heat.process-heating', 'judgement', 'hot water for washing and cleaning; cleaning merged into process heating (Brad 2026-12-03)'),
    ('Light Industrial.HVAC', 'light-industrial.service.hvac', 'same', ''),
    ('Light Industrial.HVAC.Ventilation AC', 'light-industrial.service.hvac', 'split', 'old HVAC systems carry both heating and cooling'),
    ('Light Industrial.Lighting', 'light-industrial.service.lighting', 'same', ''),
]


def read(path: Path) -> list[dict]:
    with path.open(encoding='utf-8-sig', newline='') as fh:
        return list(csv.DictReader(fh))


def write(path: Path, cols: list[str], rows: list[dict], force: bool) -> None:
    if path.exists() and not force:
        print(f'  kept (exists): {path.relative_to(REPO)}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as fh:
        w = csv.DictWriter(fh, cols, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    print(f'  wrote {len(rows):>4} rows: {path.relative_to(REPO)}')


def match(rel: str, pattern: str) -> bool:
    return rel == pattern or (pattern.endswith('.*') and rel.startswith(pattern[:-1]))


def lookup(rel: str, table):
    for pattern, *rest in table:
        if match(rel, pattern):
            return rest
    return None


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    force = '--force' in sys.argv
    if len(args) not in (1, 2):
        print(__doc__)
        return 2
    ratios_dir = Path(args[0])
    national = read(ratios_dir / 'light-industrial-service-ratios_2026-12-03.csv')
    provincial = read(ratios_dir / 'light-industrial-service-ratios-provincial_2026-12-03.csv')

    # ── hierarchy-node.csv ──────────────────────────────────────────────────
    hier = read(TECHDB_OUT / 'cims-hierarchy_technology.csv')
    branches = sorted({r['branch'] for r in hier if r['branch'].startswith(f'<sector>.{SECTOR}')})
    has_tech = {r['branch'] for r in hier if r['technology']}
    nodes = []
    for b in branches:
        rel = b.removeprefix(f'<sector>.{SECTOR}').lstrip('.')
        if rel == 'service.fuel-blend.diesel':
            continue                                   # D2: diesel goes to the regional blend node
        if rel == '':
            node_type, competition = 'Sector', 'Sector'
        elif b in has_tech or rel == 'service.fuel-blend.pipeline-gas':
            node_type, competition = 'Service', 'Tech Compete'
        else:
            node_type, competition = 'Service', 'Fixed Ratio'
        unit = (lookup(rel, [(k, v) for k, v in SERVICE_UNIT.items()]) or [''])[0]
        nodes.append({'branch': b, 'sector': SECTOR, 'node-type': node_type,
                      'competition': competition, 'service-unit': unit, 'regions': 'all',
                      'source': 'technology database hierarchy' if rel != 'feedstock' else ''})
    nodes.append({'branch': f'<sector>.{SECTOR}.feedstock', 'sector': SECTOR, 'node-type': 'Service',
                  'competition': 'Fixed Ratio', 'service-unit': 'million 2017 CAD GDP', 'regions': 'all',
                  'source': 'build-added node, not in the hierarchy (D4 in the decision log)'})
    write(CONFIG / 'model-structure' / 'hierarchy-node.csv',
          ['branch', 'sector', 'node-type', 'competition', 'service-unit', 'regions', 'source'], nodes, force)

    # ── light-industrial-service-share.csv ──────────────────────────────────
    not_req = {r['product']: float(r['not-requested-share-of-energy']) for r in national}
    rows = []
    src = 'tech_data/cims/model-changes/light-industrial-service-ratios-provincial_2026-12-03.csv'
    residual_done = set()
    for r in provincial:
        region = PROVINCE_CODE[r['province']]
        rows.append({'region': region, 'branch': r['product'], 'request': r['request'],
                     'target': r['node'], 'value': r['quantity-per-m2017cad'], 'unit': r['unit'],
                     'grade': 'sourced (US proxy)', 'source': src,
                     'note': f"scaled to CEUD {r['ceud-region']} Other Manufacturing x{r['scale-to-ceud']}"})
        key = (region, r['product'])
        if key not in residual_done:
            residual_done.add(key)
            gdp = float(r['gdp-m2017cad_2018-22'])
            if gdp <= 0:
                continue                               # no such industry in the region
            intensity = float(r['energy-pj_2018-22']) * 1e6 / gdp * float(r['scale-to-ceud'])
            rows.append({'region': region, 'branch': r['product'], 'request': 'energy not represented by a service',
                         'target': 'residual-fuel', 'value': f'{not_req[r["product"]] * intensity:.6g}',
                         'unit': 'GJ per million 2017 CAD GDP', 'grade': 'sourced (US proxy)',
                         'source': 'light-industrial-service-ratios_2026-12-03.csv not-requested-share-of-energy x provincial intensity',
                         'note': 'fuels at the province\'s CER light-industrial fuel mix (D7 in the decision log)'})
    write(CONFIG / 'activity-share' / 'light-industrial-service-share.csv',
          ['region', 'branch', 'request', 'target', 'value', 'unit', 'grade', 'source', 'note'], rows, force)

    # ── node-crosswalk.csv ──────────────────────────────────────────────────
    write(CONFIG / 'activity-share' / 'node-crosswalk.csv',
          ['old-branch', 'new-branch', 'rule', 'keeps-technologies', 'note'],
          [dict(zip(['old-branch', 'new-branch', 'rule', 'note'], c),
                **{'keeps-technologies': 'yes' if c[0] == 'Light Industrial.Methane Blend' else ''})
           for c in CROSSWALK], force)

    # ── industrial-default.csv ──────────────────────────────────────────────
    drows = []
    for n in nodes:
        if n['competition'] != 'Tech Compete':
            continue
        rel = n['branch'].removeprefix(f'<sector>.{SECTOR}.')
        het, dr, why = lookup(rel, DEFAULTS)
        drows.append({'branch': n['branch'], 'heterogeneity': het, 'discount_rate_financial': dr, 'rationale': why})
    write(CONFIG / 'model-parameter' / 'industrial-default.csv',
          ['branch', 'heterogeneity', 'discount_rate_financial', 'rationale'], drows, force)

    # ── light-industrial-product-energy.csv ─────────────────────────────────
    if len(args) == 2:
        ceud = read(Path(args[1]))
        fuel_cols = {'electricity': 'Electricity', 'natural': 'Natural Gas', 'diesel': 'Diesel',
                     'heavy': 'Heavy Fuel Oil', 'still': 'Refinery Fuel Gas', 'lpg': 'LPG',
                     'coal': 'Thermal Coal', 'coke': 'Coke', 'wood': 'Solid Biomass'}
        remap = {'DECIDE: furniture-printing-and-machinery (wood products)': 'wood-products',
                 'DECIDE: furniture-printing-and-machinery (converted paper)': 'furniture-printing-and-machinery',
                 'DECIDE: rubber-and-plastics (resin and synthetic rubber)': 'rubber-and-plastics',
                 'DECIDE: electronics-and-other (fabricated metal)': 'furniture-printing-and-machinery'}
        energy: dict[str, dict[str, float]] = {}
        for r in ceud:
            prod = remap.get(r['proposed-cims-product'], r['proposed-cims-product'])
            if prod.startswith('DECIDE') or not prod:
                prod = 'electronics-and-other'                 # n.e.c. (Brad 2026-12-03)
            e = sum(float(r[f'energy-pj_{y}'] or 0) for y in range(2018, 2023)) / 5
            for col, fuel in fuel_cols.items():
                energy.setdefault(prod, {})
                energy[prod][fuel] = energy[prod].get(fuel, 0.0) + e * float(r[f'share-2018-22_{col}'] or 0)
        erows = []
        for r in provincial:
            region = PROVINCE_CODE[r['province']]
            prod = r['product'].rsplit('.', 1)[-1]
            gdp = float(r['gdp-m2017cad_2018-22'])
            if (region, prod) in {(x['region'], x['product']) for x in erows} or gdp <= 0:
                continue
            intensity = float(r['energy-pj_2018-22']) * 1e6 / gdp * float(r['scale-to-ceud'])
            tot = sum(energy[prod].values())
            for fuel, e in sorted(energy[prod].items()):
                if e > 0:
                    erows.append({'region': region, 'product': prod, 'fuel': fuel,
                                  'value': f'{intensity * e / tot:.6g}', 'unit': 'GJ per million 2017 CAD GDP',
                                  'source': 'CEUD 2018-22 (tech_data reviews/light-industrial-ceud_2026-12-03.csv): '
                                            'provincial intensity x the product\'s national fuel shares, '
                                            'without CEUD "other" (steam and waste fuels)'})
        write(CONFIG / 'activity-share' / 'light-industrial-product-energy.csv',
              ['region', 'product', 'fuel', 'value', 'unit', 'source'], erows, force)

    # ── display-name.csv ────────────────────────────────────────────────────
    def display(seg: str) -> str:
        return ' '.join(w.capitalize() if w not in ('and', 'of') else w for w in seg.replace('-', ' ').split())
    disp = [{'branch': n['branch'], 'display-name': '.'.join(display(s) for s in n['branch'].split('.')[1:])}
            for n in nodes]
    write(CONFIG / 'display-name.csv', ['branch', 'display-name'], disp, force)
    return 0


if __name__ == '__main__':
    sys.exit(main())
