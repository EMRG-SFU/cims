"""
On-site electricity generation by sector, province, and year: the fuel burned and the
electricity made (Brad 2026-12-08, IA36).

Sector energy targets are on an all-fuels-in basis: every fuel that comes into the
sector, including fuel burned to make electricity on site, with the transformation to
electricity modelled (CHP at the steam node). StatCan RESD final demand leaves the
generation fuel out (it is a transformation flow, 'transformed to electricity by
industry') and counts the self-generated electricity as electricity use. So the
target adds the generation fuel and takes the self-generated electricity off.

Source: CEEDC NAICS 2025 calc workbook, sheets Elec_GJ (fuel burned to generate, GJ)
and Elec_Gen (electricity generated, MWh), Canada only:
    extracted/ceedc/naics-2025/manufacturing_energy-and-generation.csv
CEEDC estimates from its internal working file: check against a published CEEDC table
before sharing outside the team.

Canada is split among provinces by year:
    wood (sawmills)       each province's share of the sector's wood waste
                          (StatCan 25-10-0031, stats_can/biomass_demand.py)
    gas and oil (food,    each province's share of the product's GDP
    beverage)             (StatCan 36-10-0711, source/activity/light_industrial.py)
Years outside CEEDC's range take the nearest year's Canada amount.

Light industry's generation (2000-24 mean): sawmills 42.9 PJ of wood for 1.35 TWh; food
8.9 PJ of gas for 1.03 TWh; beverage 0.8 PJ of gas for 0.09 TWh.

    load(sector) -> DataFrame Region | Year | Variable | product | fuel_gj | elec_gj
"""
from __future__ import annotations

from functools import lru_cache

import pandas as pd

from CIMS.data_processing.common import paths

CEEDC_FILE = paths.EXTRACTED / 'ceedc' / 'naics-2025' / 'manufacturing_energy-and-generation.csv'
GJ_PER_MWH = 3.6
SOURCE = 'CEEDC NAICS 2025 Elec_GJ / Elec_Gen (Canada), split by province (IA36)'

# CIMS sector -> {NAICS: (product, how to split by province)}
SECTOR_NAICS = {
    'Light Industrial': {
        '321': ('wood-products', 'wood'),
        '311': ('food-tobacco-and-beverage', 'gdp'),
        '312': ('food-tobacco-and-beverage', 'gdp'),
    },
}
FUEL = {'Wood': 'Solid Biomass', 'NG': 'Natural Gas', 'LFO': 'Light Fuel Oil', 'HFO': 'Heavy Fuel Oil',
        'Propane': 'LPG', 'Diesel': 'Diesel', 'Coal': 'Thermal Coal', 'Petcoke': 'Petroleum Coke'}


@lru_cache(maxsize=1)
def _ceedc() -> pd.DataFrame:
    d = pd.read_csv(CEEDC_FILE, dtype={'naics': str})
    return d[d['sheet'].isin(['Elec_GJ', 'Elec_Gen'])]


def canada(sector: str) -> pd.DataFrame:
    """Year | naics | Variable | fuel_gj | elec_gj for the sector's generating NAICS, Canada."""
    codes = SECTOR_NAICS.get(sector, {})
    d = _ceedc()
    d = d[d['naics'].isin(codes)]
    d = d.assign(Variable=d['fuel'].map(FUEL))
    miss = sorted(set(d.loc[d['Variable'].isna(), 'fuel']))
    if miss:
        raise KeyError(f'{CEEDC_FILE.name}: no CIMS fuel for {miss}')
    fuel = d[d['sheet'] == 'Elec_GJ'].groupby(['year', 'naics', 'Variable'])['value'].sum().rename('fuel_gj')
    elec = (d[d['sheet'] == 'Elec_Gen'].groupby(['year', 'naics', 'Variable'])['value'].sum() * GJ_PER_MWH).rename('elec_gj')
    out = pd.concat([fuel, elec], axis=1).fillna(0.0).reset_index().rename(columns={'year': 'Year'})
    return out


@lru_cache(maxsize=None)
def _wood_shares(sector: str) -> pd.DataFrame:
    from CIMS.data_processing.source.stats_can.biomass_demand import load_biomass_demand
    b = load_biomass_demand()
    b = b[(b['cims_sector'] == sector) & (b['cims_fuel'] == 'Solid Biomass')]
    g = b.groupby(['year', 'region'])['tj'].sum()
    return (g / g.groupby('year').transform('sum')).rename('share').reset_index() \
        .rename(columns={'year': 'Year', 'region': 'Region'})


@lru_cache(maxsize=None)
def _gdp_shares(product: str) -> pd.DataFrame:
    from CIMS.data_processing.sector import light_industrial_level as lv
    rows = []
    for r in lv.PROVINCES + lv.TERRITORIES:
        g = lv.gdp(r)
        g = g[g['product'] == product]
        rows += [(int(y), r, float(v)) for y, v in zip(g['year'], g['gdp'])]
    d = pd.DataFrame(rows, columns=['Year', 'Region', 'gdp'])
    d['share'] = d['gdp'] / d.groupby('Year')['gdp'].transform('sum')
    return d[['Year', 'Region', 'share']]


@lru_cache(maxsize=None)
def load(sector: str) -> pd.DataFrame:
    """Region | Year | Variable | product | fuel_gj | elec_gj: generation fuel and the
    electricity it made, by province. Empty for sectors with no entry in SECTOR_NAICS."""
    cols = ['Region', 'Year', 'Variable', 'product', 'fuel_gj', 'elec_gj']
    can = canada(sector)
    if can.empty:
        return pd.DataFrame(columns=cols)
    parts = []
    for naics, (product, how) in SECTOR_NAICS[sector].items():
        c = can[can['naics'] == naics]
        if c.empty:
            continue
        sh = _wood_shares(sector) if how == 'wood' else _gdp_shares(product)
        years = sorted(sh['Year'].unique())
        cy = sorted(c['Year'].unique())
        for y in years:
            yc = min(cy, key=lambda v: (abs(v - y), -v))       # CEEDC's nearest year
            cc = c[c['Year'] == yc]
            s = sh[sh['Year'] == y]
            m = cc.assign(key=1).merge(s.assign(key=1), on='key').drop(columns='key')
            m['fuel_gj'] *= m['share']
            m['elec_gj'] *= m['share']
            m['Year'] = y
            m['product'] = product
            parts.append(m[cols])
    out = pd.concat(parts, ignore_index=True)
    return out.groupby(['Region', 'Year', 'Variable', 'product'], as_index=False)[['fuel_gj', 'elec_gj']].sum()


def by_region_year(sector: str, products: set | None = None) -> dict[tuple[str, int], dict[str, float]]:
    """{(region, year): {fuel: generation fuel GJ, 'Electricity': self-generated GJ}},
    for all the sector's generating products or only those named."""
    d = load(sector)
    if products is not None:
        d = d[d['product'].isin(products)]
    out: dict[tuple[str, int], dict[str, float]] = {}
    for r in d.itertuples():
        x = out.setdefault((r.Region, int(r.Year)), {})
        x[r.Variable] = x.get(r.Variable, 0.0) + r.fuel_gj
        x['Electricity'] = x.get('Electricity', 0.0) + r.elec_gj
    return out
