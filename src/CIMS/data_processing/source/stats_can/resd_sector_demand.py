"""
Sector energy and feedstock demand from public StatCan tables, in place of the CER
demand files (data/extracted/gov-can/cer/demand-data-update/), for the sectors that
config/mapping/sector.csv sets to ``energy-source = resd``.

Energy (load_resd_demand)
    StatCan RESD (Table 25-10-0029), with suppressed cells filled by CEEDC:
    extracted/gov-can/statcan/resd/RESD_filled_2000-2024.xlsx (sheet Data, GJ), by
    province, RESD industry, and fuel. Biomass comes from StatCan 25-10-0031
    (biomass_demand.replace_cer_biomass), as for the CER files. Purchased steam is
    left out (CIMS has no purchased-steam fuel; Saskatchewan's goes to ethanol plants,
    Brad 2026-12-03).

Feedstock (load_resd_feedstock)
    StatCan Table 25-10-0027, Supply and demand of refined petroleum products for
    non-energy use (megalitres): each province's Manufacturing use of asphalt and of
    lubricating oils and greases, converted to GJ with config/conversion/energy-conversion.csv.
    The sector's part of Manufacturing is its industries' share of the province's
    manufacturing purchases of that product in the supply and use tables (36-10-0478,
    use at purchaser prices; extracted/gov-can/statcan/supply-use/), by year where the
    table has the year, else its nearest year.

Both return the cer_resd_demand shape (Region | Node | Variable | Unit | Source |
Year | Value, GJ), so cer_resd_demand swaps them in for the CER rows of those
sectors and every caller (calibration targets, the steam stage, the hierarchy build)
reads them unchanged. Every end use sits on the sector node: RESD has no end uses,
so nodes such as Light Industrial.Motive Power get no rows.
"""
from __future__ import annotations

import csv
import re
from functools import lru_cache

import pandas as pd

from CIMS.data_processing.common import paths

RESD_FILLED = paths.EXTRACTED / 'gov-can/statcan/resd/RESD_filled_2000-2024.xlsx'
NON_ENERGY = paths.EXTRACTED / 'gov-can/statcan/resd/25100027.csv'
SUT_FILE = paths.EXTRACTED / 'gov-can/statcan/supply-use/36100478_use_asphalt-lubricants.csv'
CONVERSIONS = paths.CONFIG / 'conversion/energy-conversion.csv'
SECTOR_FILE = paths.CONFIG / 'mapping' / 'sector.csv'

SOURCE_ENERGY = 'StatCan RESD 25-10-0029 (CEEDC filled)'
SOURCE_FEED = 'StatCan 25-10-0027 manufacturing x supply and use 36-10-0478 share'

# CIMS sector -> (cer_resd_demand node, RESD industry name in RESD_filled)
SECTOR_RESD = {
    'Light Industrial': ('.Light Industrial', 'All other manufacturing'),
}

# RESD_filled fuel column -> the CIMS fuel names cer_resd_demand uses
FUEL = {
    'Coal': 'Thermal Coal', 'Coke': 'Coke', 'Diesel': 'Diesel', 'Elec': 'Electricity',
    'Gasoline': 'Gasoline', 'HFO': 'Heavy Fuel Oil', 'MD': 'Light Fuel Oil',
    'NG': 'Natural Gas', 'Petcoke': 'Petroleum Coke', 'Propane': 'LPG',
    'RFG': 'Refinery Fuel Gas', 'Waste': 'Waste', 'Wood': 'Solid Biomass',
}

# 25-10-0027 fuel type -> (CIMS fuel, energy-conversion.csv name, supply and use product codes)
FEEDSTOCK = {
    'Asphalt': ('Asphalt', 'Asphalt', ('MPG3241A1',)),
    'Lubricating oils and greases': ('Lubricants', 'Lubricants', ('MPG3241A8', 'MPG324116')),
}

PROVINCE = {'Newfoundland and Labrador': 'NL', 'Prince Edward Island': 'PE', 'Nova Scotia': 'NS',
            'New Brunswick': 'NB', 'Quebec': 'QC', 'Ontario': 'ON', 'Manitoba': 'MB',
            'Saskatchewan': 'SK', 'Alberta': 'AB', 'British Columbia': 'BC', 'Yukon': 'YT',
            'Northwest Territories': 'NT', 'Nunavut': 'NU'}


@lru_cache(maxsize=None)
def energy_source(sector: str) -> str:
    """``cer`` or ``resd`` for a CIMS sector (config/mapping/sector.csv, default cer)."""
    with open(SECTOR_FILE, encoding='utf-8-sig', newline='') as fh:
        for r in csv.DictReader(fh):
            if r['CIMS'] == sector:
                return (r.get('energy-source') or 'cer').strip()
    return 'cer'


def resd_sectors() -> dict[str, tuple[str, str]]:
    """The sectors set to energy-source = resd, with their node and RESD industry."""
    out = {}
    for sector, v in SECTOR_RESD.items():
        if energy_source(sector) == 'resd':
            out[sector] = v
    with open(SECTOR_FILE, encoding='utf-8-sig', newline='') as fh:
        for r in csv.DictReader(fh):
            if (r.get('energy-source') or 'cer').strip() == 'resd' and r['CIMS'] not in SECTOR_RESD:
                raise KeyError(f'{SECTOR_FILE.name}: {r["CIMS"]} is set to resd, but '
                               f'resd_sector_demand.SECTOR_RESD has no RESD industry for it')
    return out


@lru_cache(maxsize=1)
def _resd_filled() -> pd.DataFrame:
    d = pd.read_excel(RESD_FILLED, sheet_name='Data', skiprows=[1])
    d = d[d['Region'].isin(PROVINCE)]
    return d


def load_resd_demand() -> pd.DataFrame:
    """Energy for every energy-source = resd sector, cer_resd_demand shape, GJ."""
    from CIMS.data_processing.source.stats_can.biomass_demand import replace_cer_biomass
    sectors = resd_sectors()
    if not sectors:
        return pd.DataFrame(columns=['Region', 'Node', 'Variable', 'Unit', 'Source', 'Year', 'Value'])
    d = _resd_filled()
    rows = []
    for sector, (node, industry) in sectors.items():
        x = d[d['Name'] == industry]
        if x.empty:
            raise KeyError(f'{RESD_FILLED.name}: no rows for {industry!r}')
        for col, fuel in FUEL.items():
            if col not in x.columns:
                continue
            v = pd.to_numeric(x[col], errors='coerce').fillna(0.0)
            rows.append(pd.DataFrame({'Region': x['Region'].map(PROVINCE), 'Node': node, 'Variable': fuel,
                                      'Unit': 'GJ', 'Source': SOURCE_ENERGY,
                                      'Year': x['Year'].astype(int), 'Value': v}))
    out = pd.concat(rows, ignore_index=True)
    return replace_cer_biomass(out)


@lru_cache(maxsize=1)
def _gj_per_m3() -> dict[str, float]:
    out = {}
    with open(CONVERSIONS, encoding='utf-8-sig', newline='') as fh:
        for r in csv.DictReader(fh):
            if r['Group'] == 'approximate energy content' and 'Cubic metres' in r['Unit']:
                out[r['Energy']] = float(re.match(r'[\d.]+', r['Equivalent to']).group())
    return out


@lru_cache(maxsize=1)
def _sut() -> pd.DataFrame:
    """Manufacturing purchases ($ thousand) by year, geography, product code, and NAICS."""
    d = pd.read_csv(SUT_FILE, dtype=str)
    d['VALUE'] = pd.to_numeric(d['VALUE'], errors='coerce').fillna(0.0)
    d['code'] = d['Product'].str.extract(r'\[(\w+)\]')[0]
    d['naics'] = d['Industry'].str.extract(r'\[BS(\w+)\]')[0]
    d = d[d['naics'].fillna('').str.match(r'3[123]')]
    d['year'] = d['REF_DATE'].astype(int)
    return d


def sector_share(industry_of, geo: str, codes, year: int) -> tuple[float, str]:
    """The sector's share of a province's manufacturing purchases of a product.

    industry_of maps a NAICS code (IOIC digits) to True when the industry is in the
    sector. Uses the year, else the nearest year the table has; Canada where the
    province's manufacturers buy none.
    """
    d = _sut()
    d = d[d['code'].isin(codes)]
    years = sorted(d['year'].unique())
    y = min(years, key=lambda v: abs(v - year))
    for g in (geo, 'Canada'):
        x = d[(d['GEO'] == g) & (d['year'] == y)]
        tot = x['VALUE'].sum()
        if tot > 0:
            mine = x[x['naics'].map(industry_of)]['VALUE'].sum()
            return mine / tot, f'{g} {y}'
    return 0.0, 'no purchases'


def load_resd_feedstock() -> pd.DataFrame:
    """Feedstock for every energy-source = resd sector, cer_resd_demand shape, GJ."""
    sectors = resd_sectors()
    cols = ['Region', 'Node', 'Variable', 'Unit', 'Source', 'Year', 'Value']
    if not sectors:
        return pd.DataFrame(columns=cols)
    from CIMS.data_processing.sector.light_industrial_hierarchy import ioic_product
    industry_of = {'Light Industrial': lambda n: bool(n) and ioic_product(n) is not None}
    ne = pd.read_csv(NON_ENERGY, dtype=str)
    ne = ne[(ne['Supply and demand characteristics'] == 'Manufacturing') & ne['GEO'].isin(PROVINCE)
            & ne['Fuel type'].isin(FEEDSTOCK)]
    ne['ml'] = pd.to_numeric(ne['VALUE'], errors='coerce').fillna(0.0)
    ne['year'] = ne['REF_DATE'].astype(int)
    ne = ne[ne['year'] >= 2000]
    gj = _gj_per_m3()
    rows = []
    for sector, (node, _) in sectors.items():
        if sector not in industry_of:
            raise KeyError(f'resd_sector_demand: no supply and use industries for {sector}')
        for r in ne.itertuples():
            fuel, conv, codes = FEEDSTOCK[r._4]
            share, how = sector_share(industry_of[sector], r.GEO, codes, r.year)
            rows.append({'Region': PROVINCE[r.GEO], 'Node': node, 'Variable': fuel, 'Unit': 'GJ',
                         'Source': f'{SOURCE_FEED} ({how})', 'Year': r.year,
                         'Value': r.ml * 1000.0 * gj[conv] * share})
    return pd.DataFrame(rows, columns=cols)
