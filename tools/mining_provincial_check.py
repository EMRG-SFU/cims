"""Mining provincial check (Phase 3a mining plan, M7).

Writes results/comparison/mining_provincial-check.csv and mining_product-check.csv:

* provincial: by province, year (2000-2024), and fuel, the mining energy the build assigns
  (CEEDC national split, M5) against what CEEDC's provincial NAICS 21 total leaves after
  the oil and gas extraction energy (CER demand files: Petroleum Crude production nodes and
  Natural Gas production) and coal mining (the coal-mining build's CEEDC split). The
  residual is only indicative: NAICS 21 also holds support activities (213) and CER's oil
  and gas nodes are not NAICS 211. It informs; it changes no target.
* product: by province, product, and year, the archetypes' bottom-up energy at the
  activity against the M5 target, so the gaps the residual fills (or cannot) show.
* statcan (mining_statcan-check.csv): by province, year (2019-2024), NAICS group, and fuel,
  the build's split against StatCan 16-10-0030 (energy purchased by mining industries, by
  province), converted to GJ with CER's approximate energy contents
  (config/conversion/energy-conversion.csv; coke 28.83 GJ/t and petroleum coke 37.6 GJ/t
  are not in that table). Purchased energy leaves out self-generated electricity.
* nrcan (mining_nrcan-check.csv): the same for 2000-2018, against NRCan's energy consumed by
  metal mines (2122) and non-metal mines (2123, aggregates included) by province
  (extracted/ceedc/naics-2025/mining_nrcan-energy_prov_1990-2018.csv), at the same energy
  contents.

    python tools/mining_provincial_check.py
"""
from __future__ import annotations

import pandas as pd

from CIMS.data_processing.common import paths
from CIMS.data_processing.sector import mining_hierarchy as h

OUT = paths.RESULTS / 'comparison'
YEARS = range(2000, 2025)   # from the CIMS base year (was 2005)
PROV = {'Newfoundland and Labrador': 'NL', 'Prince Edward Island': 'PE', 'Nova Scotia': 'NS', 'New Brunswick': 'NB',
        'Quebec': 'QC', 'Ontario': 'ON', 'Manitoba': 'MB', 'Saskatchewan': 'SK', 'Alberta': 'AB',
        'British Columbia': 'BC', 'Yukon': 'YT', 'Northwest Territories': 'NT', 'Nunavut': 'NU'}


def _fuel(v: str) -> str:
    return 'Diesel' if v in h.DIESEL_FUELS else 'Gasoline' if v in h.GASOLINE_FUELS else v


def main() -> None:
    import CIMS.data_processing.source.cer.cer_resd_demand as cer
    from CIMS.data_processing.sector import coal_mining_hierarchy as coal
    OUT.mkdir(parents=True, exist_ok=True)

    prov = pd.read_csv(h.CEEDC_PROV_FILE)
    prov = prov[prov['region'].isin(PROV) & prov['year'].isin(YEARS) & prov['fuel'].isin(h.CEEDC_FUEL)]
    prov = prov.assign(Region=prov['region'].map(PROV), fuel=prov['fuel'].map(h.CEEDC_FUEL))
    prov = prov.groupby(['Region', 'year', 'fuel'])['value'].sum().rename('ceedc_naics21')

    d = cer.main()
    d = d.to_pandas() if hasattr(d, 'to_pandas') else d
    og = d[(d['Node'].str.startswith('.Petroleum Crude.Production') | d['Node'].str.startswith('.Natural Gas.')
            | (d['Node'] == '.Natural Gas')) & d['Year'].isin(YEARS)].copy()
    og['fuel'] = og['Variable'].map(_fuel)
    og = og.groupby(['Region', 'Year', 'fuel'])['Value'].sum().rename('oil_and_gas_cer')
    og.index = og.index.set_names(['Region', 'year', 'fuel'])

    c = coal.cer_fuels()
    c = c[c['Year'].isin(YEARS)].groupby(['Region', 'Year', 'fuel'])['Value'].sum().rename('coal_mining_build')
    c.index = c.index.set_names(['Region', 'year', 'fuel'])

    m = h.split_energy()
    m = m[m['Year'].isin(YEARS)].groupby(['Region', 'Year', 'fuel'])['Value'].sum().rename('mining_build')
    m.index = m.index.set_names(['Region', 'year', 'fuel'])

    t = pd.concat([prov, og, c, m], axis=1).fillna(0.0).reset_index()
    t['mining_implied'] = t['ceedc_naics21'] - t['oil_and_gas_cer'] - t['coal_mining_build']
    t['gap'] = t['mining_build'] - t['mining_implied']
    t.to_csv(OUT / 'mining_provincial-check.csv', index=False, encoding='utf-8-sig', lineterminator='\n')

    rows = []
    for r in h.regions():
        for p in h.present_products(r):
            tg = h.product_targets(r, p)
            prod = h.product_series(r, p)
            for y in YEARS:
                q = float(prod.get(y, 0.0))
                if q <= 0:
                    continue
                bu = h.product_energy_bu(r, p, y)
                for f in sorted(set(bu) | set(tg.get(y, {})) - {'Electricity_offgrid'}):
                    rows.append({'Region': r, 'product': p, 'year': y, 'fuel': f, 'activity': q,
                                 'archetypes_GJ': bu.get(f, 0.0) * q, 'target_GJ': tg.get(y, {}).get(f, 0.0)})
    pd.DataFrame(rows).to_csv(OUT / 'mining_product-check.csv', index=False, encoding='utf-8-sig', lineterminator='\n')
    statcan_check()
    nrcan_check()
    print(f'Wrote {OUT / "mining_provincial-check.csv"}, mining_product-check.csv, mining_statcan-check.csv, and mining_nrcan-check.csv')


STATCAN_FILE = paths.EXTRACTED / 'gov-can' / 'statcan' / 'mining-energy' / '16100030.csv'
# GJ per unit purchased (CER approximate energy contents; litres = m3 / 1000)
GJ_PER = {'Diesel fuel, quantity purchased (litres)': ('Diesel', 38.68 / 1000),
          'Gasoline - motor, quantity purchased (litres)': ('Gasoline', 34.66 / 1000),
          'Gasoline - aviation, quantity purchased (litres)': ('Gasoline', 33.52 / 1000),
          'Heavy Fuel Oil, quantity purchased (litres)': ('Heavy Fuel Oil', 41.73 / 1000),
          'Light Fuel Oil, quantity purchased (litres)': ('Light Fuel Oil', 38.68 / 1000),
          'Kerosene, quantity purchased (litres)': ('Kerosene', 37.68 / 1000),
          'Propane, quantity purchased (litres)': ('LPG', 25.53 / 1000),
          'Butane, quantity purchased (litres)': ('LPG', 28.62 / 1000),
          'Natural gas, quantity purchased (cubic metres)': ('Natural Gas', 0.0373),
          'Electricity, quantity purchased (kilowatt-hour)': ('Electricity', 0.0036),
          'Coal, quantity purchased (tonnes)': ('Thermal Coal', 27.6),
          'Coke, quantity purchased (tonnes)': ('Coke', 28.83),
          'Petroleum coke, quantity purchased (tonnes)': ('Petroleum Coke', 37.6),
          'Steam, quantity purchased (gigajoules)': ('Steam', 1.0)}
NAICS_GROUP = {'Metal ore mining [2122]': 'metal ore (2122)',
               'Non-metallic mineral mining (excluding aggregates, clay and refractory mineral mining and quarrying) [2123]': 'non-metallic (2123 less aggregates)',
               'Aggregates, clay and refractory mineral mining and quarrying (excluding non-metallic mineral mining) [2123]': 'aggregates (21231, 21232)'}
PRODUCT_GROUP = {'iron-ore': 'metal ore (2122)', 'metal': 'metal ore (2122)', 'uranium': 'metal ore (2122)',
                 'potash': 'non-metallic (2123 less aggregates)', 'diamond': 'non-metallic (2123 less aggregates)',
                 'other-non-metallic': 'non-metallic (2123 less aggregates)', 'aggregate': 'aggregates (21231, 21232)'}


def statcan_check() -> None:
    d = pd.read_csv(STATCAN_FILE, dtype=str, keep_default_na=False)
    d = d[d['Energy types'].isin(GJ_PER) & d['GEO'].isin(PROV)]
    d['value'] = pd.to_numeric(d['VALUE'], errors='coerce')
    d['suppressed'] = d['STATUS'].isin(['x', '..', 'F'])
    d['fuel'] = d['Energy types'].map(lambda e: GJ_PER[e][0])
    d['GJ'] = d['value'] * d['Energy types'].map(lambda e: GJ_PER[e][1])
    d['group'] = d['North American Industry Classification System (NAICS)'].map(NAICS_GROUP)
    d['Region'] = d['GEO'].map(PROV)
    d['year'] = d['REF_DATE'].astype(int)
    s = d.groupby(['Region', 'year', 'group', 'fuel']).agg(statcan_GJ=('GJ', 'sum'), cells_suppressed=('suppressed', 'sum'))
    m = h.split_energy()
    m = m[m['Year'].between(2019, 2024)].assign(group=lambda x: x['product'].map(PRODUCT_GROUP))
    m = m.rename(columns={'Year': 'year'}).groupby(['Region', 'year', 'group', 'fuel'])['Value'].sum().rename('build_GJ')
    t = pd.concat([s, m], axis=1).fillna({'statcan_GJ': 0.0, 'build_GJ': 0.0, 'cells_suppressed': 0}).reset_index()
    t.to_csv(OUT / 'mining_statcan-check.csv', index=False, encoding='utf-8-sig', lineterminator='\n')



NRCAN_FILE = paths.EXTRACTED / 'ceedc' / 'naics-2025' / 'mining_nrcan-energy_prov_1990-2018.csv'
# fuel -> (CIMS fuel, GJ per native unit)
NRCAN_GJ = {'Elec': ('Electricity', 3.6), 'Diesel': ('Diesel', 38.68), 'Gasoline': ('Gasoline', 34.66),
            'HFO': ('Heavy Fuel Oil', 41.73), 'MD': ('Light Fuel Oil', 38.68), 'NG': ('Natural Gas', 37.3),
            'Propane': ('LPG', 25.53), 'Coal': ('Thermal Coal', 27.6)}
GHGRP_FILE = paths.EXTRACTED / 'gov-can' / 'eccc' / 'ghgrp' / 'ghgrp_mining-facilities_2004-2024.csv'
HFO_T_CO2E_PER_GJ = 3.12 / 41.73   # t CO2 per kL over GJ per kL (about 0.075)
NRCAN_GROUP = {'iron-ore': '2122', 'metal': '2122', 'uranium': '2122',
               'potash': '2123', 'diamond': '2123', 'other-non-metallic': '2123', 'aggregate': '2123'}


def nrcan_check() -> None:
    d = pd.read_csv(NRCAN_FILE, dtype={'naics': str})
    d = d[d['region'].isin(PROV) & d['year'].between(2000, 2018) & d['fuel'].isin(NRCAN_GJ)]
    d = d.assign(Region=d['region'].map(PROV), fuel_c=d['fuel'].map(lambda f: NRCAN_GJ[f][0]),
                 GJ=d['value'] * d['fuel'].map(lambda f: NRCAN_GJ[f][1]), suppressed=d['status'].eq('x'))
    s = d.groupby(['Region', 'year', 'naics', 'fuel_c']).agg(nrcan_GJ=('GJ', 'sum'), cells_suppressed=('suppressed', 'sum'))
    s.index = s.index.set_names(['Region', 'year', 'naics', 'fuel'])
    # NRCan's provincial tables carry no coke, most of a pellet plant's fuel. Add CEEDC's
    # national iron ore coke and coal to NL, where StatCan 16-10-0030 puts all of it from 2019
    # (IOC; Brad 2026-12-10), as an adjusted target.
    c = h.ceedc_national()
    c = c[(c['naics'] == '21221') & c['fuel'].isin(['Coke', 'Coal']) & c['year'].between(2000, 2018)]
    c = c.groupby('year')['value'].sum()
    for y, v in c.items():
        key = ('NL', int(y), '2122', 'Thermal Coal')
        s.loc[key, 'nrcan_GJ'] = (s['nrcan_GJ'].get(key, 0.0) if key in s.index else 0.0) + float(v)
        s.loc[key, 'cells_suppressed'] = s['cells_suppressed'].get(key, 0) if key in s.index else 0
    # Plants where they physically are (Brad 2026-12-10): NRCan files Wabush's Pointe-Noire
    # pellet plant (Sept-Iles, QC) with the company in NL. Its HFO is NL's HFO less what the
    # Scully mine's own GHGRP CO2e implies (boilers and concentrate dryers), moved to QC, to
    # mid-2013, when the plant was idled. Before GHGRP (2000-2004), Scully's 2005 value.
    g = pd.read_csv(GHGRP_FILE)
    sc = g[g['facility'].str.contains('Scully', na=False)].set_index('year')['total_t-co2e']
    for y in range(2000, 2014):
        nl = ('NL', y, '2122', 'Heavy Fuel Oil')
        if nl not in s.index:
            continue
        scully = float(sc.get(y, sc.get(2005, 0.0))) / HFO_T_CO2E_PER_GJ
        moved = max(0.0, float(s.loc[nl, 'nrcan_GJ']) - scully)
        s.loc[nl, 'nrcan_GJ'] -= moved
        qc = ('QC', y, '2122', 'Heavy Fuel Oil')
        s.loc[qc, 'nrcan_GJ'] = (float(s.loc[qc, 'nrcan_GJ']) if qc in s.index else 0.0) + moved
        if qc not in s.index or pd.isna(s.loc[qc, 'cells_suppressed']):
            s.loc[qc, 'cells_suppressed'] = 0
    m = h.split_energy()
    m = m[m['Year'].between(2000, 2018)].assign(naics=lambda x: x['product'].map(NRCAN_GROUP))
    m = m.rename(columns={'Year': 'year'})
    m['fuel'] = m['fuel'].replace({'Coke': 'Thermal Coal'})
    m = m.groupby(['Region', 'year', 'naics', 'fuel'])['Value'].sum().rename('build_GJ')
    t = pd.concat([s, m], axis=1).fillna({'nrcan_GJ': 0.0, 'build_GJ': 0.0, 'cells_suppressed': 0}).reset_index()
    t.to_csv(OUT / 'mining_nrcan-check.csv', index=False, encoding='utf-8-sig', lineterminator='\n')


if __name__ == '__main__':
    main()
