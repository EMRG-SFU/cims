"""Seed the coal-mining records for the hierarchy build (phase 3a, coal mining plan; Brad 2026-12-04).

Appends coal-mining rows to the config records (skips a file that already has them):
    model-structure/hierarchy-node.csv     nodes and the regions each serves (C1: detailed
                                           chain in AB, BC, SK; simplified in NB and NS)
    model-parameter/industrial-default.csv heterogeneity and discount rate per competition
    model-parameter/industrial-base-year-share.csv  2000 stock shares (judgement, or derived)
    activity-share/node-crosswalk.csv      old branch -> new branch
    activity-share/coal-mining-chain.csv   the chain's fixed ratios (legacy fixed data)
    display-name.csv

    PYTHONPATH=src python tools/seed_coal_mining_records.py
"""
import csv
import sys

from CIMS.data_processing.common import paths

C = paths.CONFIG
S = 'coal-mining'
H = f'<sector>.{S}'
DET, SIMP, MET, ALL = 'AB;BC;SK', 'NB;NS', 'AB;BC', 'all'
SRC = 'technology database hierarchy'

NODES = [  # branch suffix, node-type, competition, unit, regions
    ('', 'Sector', 'Sector', 't coal', ALL),
    ('.product', 'Service', 'Fixed Ratio', 't coal', ALL),
    ('.product.raw-product', 'Service', 'Fixed Ratio', 't coal', DET),
    ('.product.raw-product.extraction', 'Service', 'Tech Compete', 't coal', DET),
    ('.product.raw-product.mine-methane', 'Service', 'Tech Compete', 't CH4', DET),
    ('.product.size-reduced-product', 'Service', 'Fixed Ratio', 't coal', DET),
    ('.product.size-reduced-product.crushing', 'Service', 'Tech Compete', 't coal', DET),
    ('.product.coal-preparation', 'Service', 'Fixed Ratio', 't coal', MET),
    ('.product.coal-preparation.washing', 'Service', 'Tech Compete', 't coal', MET),
    ('.product.coal-preparation.drying', 'Service', 'Tech Compete', 't coal', MET),
    ('.product.coal-preparation.tailings-disposal', 'Service', 'Tech Compete', 't coal', MET),
    ('.product.simplified-extraction', 'Service', 'Tech Compete', 't coal', SIMP),
    ('.service', 'Service', 'Fixed Ratio', '', ALL),
    ('.service.mine-haulage', 'Service', 'Tech Compete', 't rock moved', DET),
    ('.service.off-road-transport', 'Service', 'Tech Compete', 'GJ mobile work', DET),
    ('.service.machine-drive', 'Service', 'Fixed Ratio', '', ALL),
    ('.service.machine-drive.compressed-air', 'Service', 'Tech Compete', 'GJ useful output', ALL),
    ('.service.machine-drive.fans-and-blowers', 'Service', 'Tech Compete', 'GJ useful output', ALL),
    ('.service.machine-drive.materials-handling', 'Service', 'Tech Compete', 'GJ shaft work', ALL),
    ('.service.machine-drive.materials-processing', 'Service', 'Tech Compete', 'GJ shaft work', ALL),
    ('.service.machine-drive.pumps', 'Service', 'Tech Compete', 'GJ useful output', ALL),
    ('.service.hvac', 'Service', 'Fixed Ratio', '', ALL),
    ('.service.hvac.cooling', 'Service', 'Tech Compete', 'GJ cooling', ALL),
    ('.service.hvac.heating', 'Service', 'Tech Compete', 'GJ heat', ALL),
    ('.service.lighting', 'Service', 'Tech Compete', 'Mlm-h', ALL),
]

DEFAULTS = [  # suffix, heterogeneity, discount rate, rationale
    ('.product.raw-product.extraction', 10, 0.25, 'old Coal Mining.Coal.Raw Product.Extraction (fixed_data)'),
    ('.product.raw-product.mine-methane', 10, 0.25, 'judgement: no old node; as Extraction'),
    ('.product.size-reduced-product.crushing', 10, 0.25, 'old Coal Mining.Coal.Size Reduced Product.Primary Crushing (fixed_data)'),
    ('.product.coal-preparation.washing', 10, 0.25, 'old Coal Mining.Coal.Metallurgical Finishing.Washing (fixed_data)'),
    ('.product.coal-preparation.drying', 10, 0.25, 'old Coal Mining.Coal.Metallurgical Finishing.Cleaning (fixed_data)'),
    ('.product.coal-preparation.tailings-disposal', 10, 0.25, 'old Coal Mining.Coal.Metallurgical Finishing.Tailings Disposal (fixed_data)'),
    ('.product.simplified-extraction', 10, 0.25, 'old Coal Mining.Coal.Extraction (fixed_data, NB and NS)'),
    ('.service.mine-haulage', 10, 0.25, 'old Coal Mining.Coal.Raw Product.Transportation (fixed_data)'),
    ('.service.off-road-transport', 10, 0.25, 'judgement: no old node; as Transportation'),
    ('.service.machine-drive.compressed-air', 10, 0.5, 'old Coal Mining.Compression (fixed_data)'),
    ('.service.machine-drive.fans-and-blowers', 10, 0.5, 'old Coal Mining.Ventilation (fixed_data)'),
    ('.service.machine-drive.materials-handling', 10, 0.5, 'old Coal Mining.Conveyance (fixed_data)'),
    ('.service.machine-drive.materials-processing', 10, 0.5, 'old Coal Mining.Machine Drive (fixed_data)'),
    ('.service.machine-drive.pumps', 10, 0.5, 'old Coal Mining.Pumping (fixed_data)'),
    ('.service.hvac.cooling', 10, 0.5, 'old Coal Mining.HVAC.Space Cooling (fixed_data)'),
    ('.service.hvac.heating', 10, 0.5, 'old Coal Mining.HVAC.Space Heating (fixed_data)'),
    ('.service.lighting', 10, 0.5, 'old Coal Mining.Lighting (fixed_data)'),
]

DOC_MINES = 'Canadian coal mines by type around 2000 (NRCan Canadian Minerals Yearbook, coal chapter; BC and AB mine lists)'
BASE = [  # suffix, region, archetype, value, grade, source-to-find, note
    ('.product.raw-product.extraction', 'BC', 'mine_open-pit-coal-excavation', 0.98, 'judgement', DOC_MINES, 'Quinsam the only underground mine (about 0.5 Mt of 26 Mt)'),
    ('.product.raw-product.extraction', 'BC', 'mine_underground-coal-cutting', 0.02, 'judgement', 'as above', ''),
    ('.product.raw-product.extraction', 'AB', 'mine_open-pit-coal-excavation', 0.95, 'judgement', DOC_MINES, 'Grande Cache underground (about 1.5 Mt of 31 Mt)'),
    ('.product.raw-product.extraction', 'AB', 'mine_underground-coal-cutting', 0.05, 'judgement', 'as above', ''),
    ('.product.raw-product.extraction', 'SK', 'mine_open-pit-coal-excavation', 1.0, 'judgement', DOC_MINES, 'lignite strip mines (Estevan, Poplar River)'),
    ('.product.simplified-extraction', 'NB', 'mine_open-pit-coal', 1.0, 'judgement', DOC_MINES, 'Minto strip mining'),
    ('.product.simplified-extraction', 'NS', 'mine_underground-coal', 1.0, 'judgement', DOC_MINES, 'Phalen and Prince collieries'),
    ('.product.raw-product.mine-methane', 'all', 'no-abatement_coal-mine-methane', 1.0, 'judgement', 'NIR coal-mine methane recovery (none reported for Canada around 2000)', 'C3: base year all no abatement'),
    ('.product.size-reduced-product.crushing', 'all', 'crusher_mining', 1.0, 'judgement', 'Coal preparation plant equipment (crushers and screens; ore sorting is not used for coal)', ''),
    ('.product.coal-preparation.washing', 'all', 'separator_gravity-magnetic', 1.0, 'judgement', 'the only archetype', ''),
    ('.product.coal-preparation.drying', 'all', 'dryer_rotary-direct-fired', 1.0, 'judgement', 'BC and AB thermal dryers by fuel (old Cleaning shares: coal- and gas-fired dryers)', 'the old coal-fired dryers have no archetype; coal dryers burn gas here'),
    ('.product.coal-preparation.tailings-disposal', 'all', 'separator_thickening-filtration', 1.0, 'judgement', 'Coal tailings practice around 2000 (thickeners and ponds; dry stacking later)', ''),
    ('.service.mine-haulage', 'all', 'haul-truck_diesel', 1.0, 'derived', '', "the build splits haulage between diesel trucks (open pit) and hoists (underground) by each region's extraction shares; this row is the fallback"),
    ('.service.off-road-transport', 'all', 'mobile-equipment_diesel', 1.0, 'judgement', 'Mine support fleet by fuel (CEUD has no coal-mining split)', ''),
    ('.service.machine-drive.compressed-air', 'all', 'compressor_air-system', 1.0, 'judgement', 'Industrial compressed-air system stock around 2000', ''),
    ('.service.machine-drive.fans-and-blowers', 'all', 'fan_system', 1.0, 'judgement', 'Mine ventilation fan stock around 2000 (old Ventilation: mostly low-efficiency fans)', ''),
    ('.service.machine-drive.materials-handling', 'all', 'motor_induction-standard', 0.85, 'judgement', 'old Conveyance and Machine Drive shares (85% standard motors)', ''),
    ('.service.machine-drive.materials-handling', 'all', 'motor_premium-efficiency', 0.15, 'judgement', 'as above', ''),
    ('.service.machine-drive.materials-processing', 'all', 'motor_induction-standard', 0.85, 'judgement', 'as above', ''),
    ('.service.machine-drive.materials-processing', 'all', 'motor_premium-efficiency', 0.15, 'judgement', 'as above', ''),
    ('.service.machine-drive.pumps', 'all', 'pump_system', 1.0, 'judgement', 'old Pumping shares (85% low-efficiency pumps)', ''),
    ('.service.hvac.cooling', 'all', 'chiller_hvac', 1.0, 'judgement', 'old Space Cooling (all electric)', ''),
    ('.service.hvac.heating', 'all', 'resistance-heater_hvac', 0.8, 'judgement', 'old Space Heating shares (about 80% electric, 20% gas in BC and AB)', ''),
    ('.service.hvac.heating', 'all', 'hvac-heater_fuel-fired', 0.2, 'judgement', 'as above', ''),
    ('.service.lighting', 'all', 'lighting_fluorescent-t12', 0.4, 'judgement', 'old Lighting shares (56% base, 35% more efficient, 9% most efficient)', ''),
    ('.service.lighting', 'all', 'lighting_hid', 0.4, 'judgement', 'as above', ''),
    ('.service.lighting', 'all', 'lighting_fluorescent-t8', 0.2, 'judgement', 'as above', ''),
]

XWALK = [  # old (after the sector), new suffix (after coal-mining; '' = head), rule, keeps, note
    ('', '', 'same', '', 'sector head'),
    ('.Coal', '.product', 'same', '', 'product node'),
    ('.Coal.Raw Product', '.product.raw-product', 'same', '', ''),
    ('.Coal.Raw Product.Extraction', '.product.raw-product.extraction', 'same', '', ''),
    ('.Coal.Raw Product.Transportation', '.service.mine-haulage', 'same', '', 'haulage is requested by the extraction archetypes'),
    ('.Coal.Raw Product.Mine Ventilation', '.service.machine-drive.fans-and-blowers', 'same', '', 'ventilation goes to fans and blowers (Brad 2026-11-29)'),
    ('.Coal.Size Reduced Product', '.product.size-reduced-product', 'same', '', ''),
    ('.Coal.Size Reduced Product.Primary Crushing', '.product.size-reduced-product.crushing', 'same', '', ''),
    ('.Coal.Size Reduced Product.Primary Milling', '.product.size-reduced-product.crushing', 'judgement', '', 'milling removed from the hierarchy (Brad 2026-12-03)'),
    ('.Coal.Size Reduced Product.Secondary Milling', '.product.size-reduced-product.crushing', 'judgement', '', 'as Primary Milling'),
    ('.Coal.Metallurgical Finishing', '.product.coal-preparation', 'same', '', ''),
    ('.Coal.Metallurgical Finishing.Washing', '.product.coal-preparation.washing', 'same', '', ''),
    ('.Coal.Metallurgical Finishing.Cleaning', '.product.coal-preparation.drying', 'same', '', 'the old Cleaning technologies are thermal dryers'),
    ('.Coal.Metallurgical Finishing.Tailings Disposal', '.product.coal-preparation.tailings-disposal', 'same', '', ''),
    ('.Coal.Extraction', '.product.simplified-extraction', 'same', '', 'NB and NS'),
    ('.Coal.Production', '.product.simplified-extraction', 'judgement', '', 'NB and NS: the whole mines carry production'),
    ('.HVAC', '.service.hvac', 'same', '', ''),
    ('.HVAC.Space Heating', '.service.hvac.heating', 'same', '', ''),
    ('.HVAC.Space Cooling', '.service.hvac.cooling', 'same', '', ''),
    ('.Lighting', '.service.lighting', 'same', '', ''),
    ('.Compression', '.service.machine-drive.compressed-air', 'same', '', ''),
    ('.Compression.Small', '.service.machine-drive.compressed-air', 'same', '', ''),
    ('.Compression.Large', '.service.machine-drive.compressed-air', 'same', '', ''),
    ('.Ventilation', '.service.machine-drive.fans-and-blowers', 'same', '', ''),
    ('.Conveyance', '.service.machine-drive.materials-handling', 'same', '', ''),
    ('.Pumping', '.service.machine-drive.pumps', 'same', '', ''),
    ('.Pumping.General', '.service.machine-drive.pumps', 'same', '', ''),
    ('.Pumping.General.Small', '.service.machine-drive.pumps', 'same', '', ''),
    ('.Pumping.General.Large', '.service.machine-drive.pumps', 'same', '', ''),
    ('.Pumping.Slurry Stock', '.service.machine-drive.pumps', 'same', '', ''),
    ('.Pumping.Slurry Stock.Small', '.service.machine-drive.pumps', 'same', '', ''),
    ('.Pumping.Slurry Stock.Large', '.service.machine-drive.pumps', 'same', '', ''),
    ('.Pumping.Precision', '.service.machine-drive.pumps', 'same', '', ''),
    ('.Pumping.Precision.Small', '.service.machine-drive.pumps', 'same', '', ''),
    ('.Pumping.Precision.Large', '.service.machine-drive.pumps', 'same', '', ''),
    ('.Direct Drive', '.service.machine-drive.materials-processing', 'same', '', ''),
    ('.Machine Drive', '.service.machine-drive.materials-processing', 'same', '', ''),
] + [(f'.Machine Drive.Size {i}', '.service.machine-drive.materials-processing', 'same', '', '') for i in range(1, 7)] + [
    ('.Methane Blend', 'fuel-blend.industrial.pipeline-gas', 'same', '',
     'IA26: the regional industrial pipeline-gas node (its technologies come from the old Light Industrial Methane Blend)'),
    ('.Feedstock', '.product', 'split', '', 'feedstock (lubricants) is requested by the product node per tonne'),
]

# the chain's fixed ratios, from the legacy fixed data (t per t; kt per kt there, the same ratio)
CHAIN = [  # region, from suffix, to suffix, value, grade, note
    *[(r, '.product', '.product.raw-product', 1, 'structure', 'every tonne is mined') for r in ('AB', 'BC', 'SK')],
    *[(r, '.product', '.product.size-reduced-product', 1, 'structure', 'every tonne is crushed') for r in ('AB', 'BC', 'SK')],
    *[(r, '.product', '.product.simplified-extraction', 1, 'structure', 'simplified chain (C1)') for r in ('NB', 'NS')],
    ('AB', '.product.raw-product', '.product.raw-product.extraction', 1.12921654, 'legacy', 'old Raw Product -> Extraction: run-of-mine per marketable tonne'),
    ('BC', '.product.raw-product', '.product.raw-product.extraction', 1.452392603, 'legacy', 'as AB'),
    ('SK', '.product.raw-product', '.product.raw-product.extraction', 1.0, 'legacy', 'as AB (lignite is not washed)'),
    ('AB', '.product.size-reduced-product', '.product.size-reduced-product.crushing', 1.086583485, 'legacy', 'old Size Reduced Product -> Primary Crushing'),
    ('BC', '.product.size-reduced-product', '.product.size-reduced-product.crushing', 1.51200215, 'legacy', 'as AB'),
    ('SK', '.product.size-reduced-product', '.product.size-reduced-product.crushing', 1.0, 'legacy', 'as AB'),
    *[(r, '.product.coal-preparation', '.product.coal-preparation.washing', 0.988515239, 'legacy', 'old Metallurgical Finishing -> Washing') for r in ('AB', 'BC')],
    *[(r, '.product.coal-preparation', '.product.coal-preparation.drying', 0.988515239, 'legacy', 'old Metallurgical Finishing -> Cleaning (thermal drying)') for r in ('AB', 'BC')],
    *[(r, '.product.coal-preparation', '.product.coal-preparation.tailings-disposal', 0.480612598, 'legacy', 'old Metallurgical Finishing -> Tailings Disposal') for r in ('AB', 'BC')],
]


def _has(path, needle):
    with open(path, encoding='utf-8-sig') as f:
        return needle in f.read()


def _append(path, rows):
    raw = open(path, 'rb').read()
    with open(path, 'a', encoding='utf-8', newline='') as f:
        if raw and not raw.endswith(b'\n'):
            f.write('\n')
        csv.writer(f, lineterminator='\n').writerows(rows)
    print(f'{path.name}: {len(rows)} rows')


def main() -> int:
    p = C / 'model-structure' / 'hierarchy-node.csv'
    if not _has(p, f'{H},'):
        _append(p, [[H + s, S, t, c, u, r, SRC] for s, t, c, u, r in NODES])
    p = C / 'model-parameter' / 'industrial-default.csv'
    if not _has(p, f'{H}.'):
        _append(p, [[H + s, h, d, why] for s, h, d, why in DEFAULTS])
    p = C / 'model-parameter' / 'industrial-base-year-share.csv'
    if not _has(p, f'{S},{H}.'):
        _append(p, [[S, H + s, r, a, v, g, doc, note] for s, r, a, v, g, doc, note in BASE])
    p = C / 'activity-share' / 'node-crosswalk.csv'
    if not _has(p, 'Coal Mining,'):
        _append(p, [[f'Coal Mining{o}', (n if n.startswith('fuel-blend') else f'{S}{n}'), rule, keep, note]
                    for o, n, rule, keep, note in XWALK])
    p = C / 'activity-share' / 'coal-mining-chain.csv'
    if not p.exists():
        with open(p, 'w', encoding='utf-8-sig', newline='') as f:
            w = csv.writer(f, lineterminator='\n')
            w.writerow(['region', 'branch', 'target', 'value', 'unit', 'grade', 'source', 'note'])
            for r, a, b, v, g, note in CHAIN:
                w.writerow([r, H + a, H + b, v, 't per t', g,
                            'legacy fixed data (extracted/legacy/fixed-data/coal_mining)' if g == 'legacy' else 'hierarchy',
                            note])
        print(f'{p.name}: {len(CHAIN)} rows')
    p = C / 'display-name.csv'
    if not _has(p, f'{H},'):
        _append(p, [[H + s, 'Coal Mining' + ''.join('.' + w.replace('-', ' ').title() for w in s.split('.')[1:])]
                    for s, *_ in NODES])
    return 0


if __name__ == '__main__':
    sys.exit(main())
