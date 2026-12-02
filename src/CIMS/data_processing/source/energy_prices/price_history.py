"""
Energy prices 2000-HIST_END from public sources: the history half of the energy price build (price_projection.py
calls it and writes the model-input files). Method: "CIMS Fuel Price Methodology" doc.

    end-use price(region, sector, year) = production cost(year) x multiplier(region, sector, year)
    end-use price = production cost + delivery and margins + federal fuel tax + provincial fuel tax
                    + federal sales tax + provincial sales tax

Prices carry no carbon charge and no subsidies: both are policies (data/model/policy). Observed prices
that include them have them taken out.

Inputs:  data/extracted/, by publisher (paths below); the rows to price come from config/mapping:
         every fuel in energy.csv for every region x sector in sector-region.csv, and a production cost per fuel
         ('generic', or by region for REGIONAL_PC).
main() writes nothing: it returns the 2000-HIST_END tables to price_projection.py, which writes the outputs.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from CIMS.data_processing.common import paths
from CIMS.data_processing.utils.controls_conversions import (ENERGY_MAP_FILE, SECTOR_MAP_FILE, SECTOR_REGION_MAP_FILE,
                                                             load_energy_conversions)
from CIMS.data_processing.utils.currency import convert_series

STATCAN = paths.EXTRACTED / 'gov-can/statcan/energy-prices'
CIMT = paths.EXTRACTED / 'gov-can/statcan/cimt'
NRCAN_RACK = paths.EXTRACTED / 'gov-can/nrcan/rack-prices/rack-price_monthly.csv'
CER_DIR = paths.EXTRACTED / 'gov-can/cer'
EIA = paths.EXTRACTED / 'gov-usa/eia/energy-prices'
AFDC = paths.EXTRACTED / 'gov-usa/doe/alternative-fuels-data-center'
ONTARIO = paths.EXTRACTED / 'gov-on/energy/fuel-prices/fueltypesall.csv'
HQ = paths.EXTRACTED / 'gov-qc/hydro-quebec/electricity-price-comparison/average-price_excl-tax_cents-per-kwh.csv'
QEC = paths.EXTRACTED / 'gov-nu/qec/iqaluit-rate.csv'
ROAD_TAX = paths.EXTRACTED / 'ctf/gas-tax-honesty/road-fuel-tax-rate.csv'
OUT = paths.PROCESSED / 'energy-prices'

# Fuels with a production cost by region; every other fuel has one national ('generic') production cost.
REGIONAL_PC = ['Biodiesel', 'Electricity', 'Ethanol', 'Hydrogen', 'Renewable Diesel', 'Renewable Gasoline']

HIST_END = 2025                   # last historical year; price_projection.py takes over after it
YEARS = list(range(2000, HIST_END + 1))
PY, PC_ = 2025, 'CAD'
UNIT = f'{PY}_{PC_}/GJ'
REGIONS = ['BC', 'AB', 'SK', 'MB', 'ON', 'QC', 'NB', 'NS', 'PE', 'NL', 'YT', 'NT', 'NU']
PROV = {'British Columbia': 'BC', 'Alberta': 'AB', 'Saskatchewan': 'SK', 'Manitoba': 'MB',
        'Ontario': 'ON', 'Quebec': 'QC', 'New Brunswick': 'NB', 'Nova Scotia': 'NS',
        'Prince Edward Island': 'PE', 'Newfoundland and Labrador': 'NL', 'Yukon': 'YT',
        'Northwest Territories': 'NT', 'Nunavut': 'NU'}

C = load_energy_conversions()
GJ_M3 = {'gasoline': C['motor gasoline'], 'diesel': C['diesel'], 'lfo': C['diesel'],
         'jet': C['jet fuel (jet a-1)'], 'propane': C['propane'], 'hfo': C['heavy fuel oil']}
GAL_M3 = 3.7854e-3
GJ_PER_T = {'bituminous': C['bituminous'], 'subbituminous': C['subbituminous'],
            'lignite': C['lignite'], 'wood': 18.0, 'petcoke': 32.5}
NG_GJ_PER_KM3 = C['natural gas'] * 1000          # GJ per thousand m3
U_GJ_PER_KG = 648.0                               # CANDU natural U, ~7.5 MWd(th)/kgU

# Hydrogen: one assumed production cost (literature, "high-ish"), constant real 2024 USD.
H2_USD_PER_KG, H2_GJ_PER_KG = 5.0, 0.1418
SAF_JET_MULT = 2.5          # SAF price = 2.5 x jet fuel (assumption)         # HHV, consistent with CIMS 0.012 GJ/m3
H2_MULT = {'Industrial': 1.0, 'Electricity': 1.0, 'Transportation': 1.25,
           'Residential': 1.30, 'Commercial': 1.30}

# StatCan CIMT trade: HS10 import prefixes, HS8 export prefixes, quantity unit, GJ per unit.
# Pre-2002 HS10 codes differ for the 2710 oils, so those series start in 2002 and are back-cast.
CIMT_FUELS = {
    'Thermal Coal':              (['270112009'], [], 'TNE', C['bituminous']),
    'Metallurgical Coal':        (['2701120011', '2701120012'], [], 'TNE', C['bituminous']),
    'Coke':                      (['27040000'], ['27040000'], 'TNE', C['coke']),
    'Petroleum Coke':            (['271311'], ['271311'], 'TNE', GJ_PER_T['petcoke']),
    'Asphalt':                   (['271320'], ['271320'], 'KGM', C['asphalt'] / 1030),
    'Heavy Fuel Oil':            (['2710199933', '2710199934', '2710199191', '2710199192'], [], 'LTR',
                                  C['heavy fuel oil'] / 1000),
    'Lubricants':                (['2710192030'], [], 'LTR', C['lubes and greases'] / 1000),
    'Naphtha Specialties':       (['2710119039', '2710129039'], [], 'LTR', C['naphtha specialties'] / 1000),
    'Petrochemical Feedstock':   (['2710119091', '2710129091', '2710199991', '2710199994'], [], 'LTR',
                                  C['petrochemical feedstock'] / 1000),
    'Other Non-Energy Products': (['2710199999'], [], 'LTR', C['other products'] / 1000),
    'Wood pellets':              ([], ['440131'], 'KGM', GJ_PER_T['wood'] / 1000),
    'Wood chips':                ([], ['440121', '440122'], 'TNE', 10.0),     # green chips ~10 GJ/t
}
CIMT_MIN_NATIONAL = 20e6     # C$/yr of trade before a national unit value is used
CIMT_MIN_PROVINCE = (2e6, 0.05)   # C$/yr and share of national quantity for a provincial value

# Emission factors (t CO2e / GJ), implied by the federal fuel charge rates per unit.
EF = {'gasoline': 2.21e-3 / (C['motor gasoline'] / 1000),
      'diesel': 2.682e-3 / (C['diesel'] / 1000),
      'lfo': 2.682e-3 / (C['diesel'] / 1000)}

# Consumer carbon price, nominal C$/t, calendar-year average of the rates in force. Used ONLY to take the carbon
# charge out of observed retail prices: carbon pricing is a policy (model/policy/reference/ref_carbon_tax),
# so the prices built here carry no carbon.
# Approximate history (federal backstop schedule from April 2019; provincial systems
# as noted). Quebec/Ontario cap-and-trade = approximate allowance prices.
# Consumer carbon charges (federal fuel charge, BC and NWT carbon taxes) ended 1 Apr 2025: 2025 = Jan-Mar at $80.
_FED = {2019: 15.0, 2020: 27.5, 2021: 37.5, 2022: 47.5, 2023: 61.25, 2024: 76.25, 2025: 20.0}
CARBON = {r: {y: 0.0 for y in YEARS} for r in REGIONS}
CARBON['BC'].update({2008: 5.0, 2009: 12.5, 2010: 17.5, 2011: 22.5, 2012: 27.5, 2013: 30, 2014: 30,
                     2015: 30, 2016: 30, 2017: 30, 2018: 33.75, 2019: 38.75, 2020: 40,
                     2021: 43.75, 2022: 48.75, 2023: 61.25, 2024: 76.25, 2025: 20.0})
for r in ['ON', 'MB', 'SK', 'NB']:
    CARBON[r].update(_FED)
CARBON['ON'].update({2017: 17.5, 2018: 9.0})
CARBON['AB'].update({2017: 20.0, 2018: 30.0, 2019: 12.5, 2020: 27.5, **{y: _FED[y] for y in range(2021, 2026)}})
for r in ['YT', 'NU']:
    CARBON[r].update({2019: 10.0, **{y: _FED[y] for y in range(2020, 2026)}})
CARBON['NT'].update({2019: 6.7, 2020: 25.0, 2021: 35.0, 2022: 45.0, 2023: 57.5, 2024: 72.5, 2025: 20.0})
CARBON['NL'].update({2019: 20.0, 2020: 30.0, 2021: 40.0, 2022: 50.0, 2023: 58.0, 2024: 76.25, 2025: 20.0})
CARBON['PE'].update({2019: 15.0, 2020: 27.5, 2021: 37.5, 2022: 47.5, 2023: 61.25, 2024: 76.25, 2025: 20.0})
CARBON['NS'].update({2019: 20.0, 2020: 22.0, 2021: 25.0, 2022: 28.0, 2023: 46.5, 2024: 76.25, 2025: 20.0})
CARBON['QC'].update({2015: 16.0, 2016: 17.0, 2017: 19.0, 2018: 20.0, 2019: 22.0, 2020: 22.5,
                     2021: 28.0, 2022: 37.0, 2023: 40.0, 2024: 45.0,
                     2025: 38.5})        # 2025: CTF 2025 report, 8.5 c/L gasoline
# Federal pause on heating oil from Nov 2023 (provinces under the federal charge) until the charge ended Apr 2025.
LFO_CARBON_ZERO_2024 = {'ON', 'MB', 'SK', 'AB', 'NB', 'NS', 'PE', 'NL', 'YT', 'NU'}

# Road fuel taxes, cents/L. Federal excise unchanged since 1995 (heating oil exempt). Provincial fuel tax and
# city transit taxes by tax area and year: extracted/ctf/gas-tax-honesty/road-fuel-tax-rate.csv (CTF Gas Tax Honesty
# reports; see its source column). Heating oil carries no fuel tax.
EXCISE_CPL = {'gasoline': 10.0, 'diesel': 4.0, 'lfo': 0.0}
# Retail cities -> provincial price: weighted by 2021 Census CMA/CA population (sales proxy).
CITY_POP = {'Vancouver': 2_642_825, 'Victoria': 397_237, 'Calgary': 1_481_806, 'Edmonton': 1_418_118,
            'Regina': 249_217, 'Saskatoon': 317_480, 'Toronto': 6_202_225, 'Ottawa': 1_135_014,
            'Thunder Bay': 123_258, 'Montreal': 4_291_732, 'Quebec': 839_311}
# Tax areas with their own rates and their share of provincial population (2021 Census; rest of province = 1 - sum).
TAX_AREA_SHARE = {'BC': {'Vancouver': 2_642_825 / 5_000_879, 'Victoria': 397_237 / 5_000_879},
                  'QC': {'Montreal': 4_291_732 / 8_501_833}}
# Refinery fuel gas and black liquor: natural gas production cost in this year, moved with the gasoline
# production cost (ratio to this year) in other years.
RFG_BASE_YEAR = 2015
# Alberta gas price, nominal C$/GJ, AESO Annual Market Stats 2025: 1.61 (2025) / 1.30 (2024)
AB_GAS_2025_2024 = 1.61 / 1.30


def recoverable_sales_tax(r, y):
    """GST/HST rate (fraction) that businesses recover on fuel purchases, calendar-year average."""
    gst = _gst(y)
    if r in ('NS', 'NB', 'NL'):
        base = 0.15 if y <= 2005 else 0.145 if y == 2006 else 0.14 if y == 2007 else 0.13
        if r == 'NS' and y == 2010:
            return 0.14
        if r == 'NS' and y >= 2011:
            return 0.15
        if r in ('NB', 'NL') and y == 2016:
            return 0.14
        if r in ('NB', 'NL') and y >= 2017:
            return 0.15
        return base
    if r == 'ON':
        return 0.09 if y == 2010 else 0.13 if y >= 2011 else gst
    if r == 'BC':
        return {2010: 0.085, 2011: 0.12, 2012: 0.12, 2013: 0.0675}.get(y, gst)
    if r == 'PE':
        return {2013: 0.1175, 2014: 0.14, 2015: 0.14, 2016: 0.1425}.get(y, 0.15 if y >= 2017 else gst)
    return gst


def _gst(y):
    return 0.07 if y <= 2005 else 0.065 if y == 2006 else 0.06 if y == 2007 else 0.05


HOME_ENERGY = {'lfo', 'elec', 'ng', 'propane', 'biomass'}


def household_sales_tax(r, y, fuel, rebates=False):
    """Sales tax rate (fraction of the pre-tax price) a household pays on `fuel`
    ('gasoline', 'diesel', 'lfo', 'elec', 'ng', 'propane', 'biomass' or 'other').
    GST/HST everywhere; Quebec adds QST (7.5% / 8.5% / 9.5% on the GST-inclusive price to 2012,
    9.975% on the pre-tax price from 2013). PST/RST in BC, SK and MB on electricity and gas: provincial_energy_tax.
    rebates=False (prices): the full rate, with no point-of-sale rebate (rebates are subsidies: policies, not
    prices). rebates=True: the rate actually paid, used only to take the tax out of observed retail prices. Rebates of the provincial part of HST on home energy: NS (Your Energy Rebate, all
    home energy, from 2007), NL (Residential Energy Rebate, electricity and heating fuels, from 2012), BC (all
    home energy in the HST years 2010-2013), PE (heating oil, HST years 2013+) and ON (8% rebate on residential
    electricity from 2017)."""
    gst = _gst(y)
    if r == 'QC':
        if y >= 2013:
            return gst + 0.09975
        qst = 0.095 if y == 2012 else 0.085 if y == 2011 else 0.075
        return (1 + gst) * (1 + qst) - 1
    if rebates and home_energy_rebate(r, y, fuel):
        return gst
    return recoverable_sales_tax(r, y)


def home_energy_rebate(r, y, fuel):
    """True where a household gets the provincial part of HST back at the point of sale on `fuel`."""
    if fuel in HOME_ENERGY and ((r == 'NS' and y >= 2007) or (r == 'NL' and y >= 2012)
                                or (r == 'BC' and 2010 <= y <= 2013)):
        return True
    # ON: the 8% rebate ran Jan 2017 - Oct 2019, then was folded into the Ontario Electricity Rebate (a bill
    # credit, assumed outside the Hydro-Quebec base-rate prices); from 2020 the full HST applies
    return (fuel == 'lfo' and r == 'PE') or (fuel == 'elec' and r == 'ON' and 2017 <= y <= 2019)


def _blend(*parts):
    """Calendar-year average of (rate, days) pieces."""
    return sum(r * d for r, d in parts) / sum(d for _, d in parts)


# General provincial sales tax rates where PST/RST is not part of an HST and not recoverable by businesses.
# SK: 7% to 27 Oct 2006, 5% from 28 Oct 2006, 6% from 23 Mar 2017 (Saskatchewan Finance notices; 2017-18 budget
# backgrounder "Tax changes since 2007"). MB: RST 7%, 8% from 1 Jul 2013, 7% from 1 Jul 2019.
_SK_PST = {y: 0.07 if y <= 2005 else _blend((0.07, 300), (0.05, 65)) if y == 2006 else 0.05 if y <= 2016 else
           _blend((0.05, 81), (0.06, 284)) if y == 2017 else 0.06 for y in range(2000, 2026)}
_MB_RST = {y: 0.07 if y <= 2012 else 0.075 if y in (2013, 2019) else 0.08 if y <= 2018 else 0.07
           for y in range(2000, 2026)}
MB_REDUCED = 0.014        # RST on mixed-use home energy (>= 80% heating) and on electricity for manufacturing/mining


def _bc_business_pst(y, fuel):
    """BC PST (or Social Service Tax before July 2010) on business electricity or natural gas: 7%; none in the HST
    period (Jul 2010-Mar 2013, recoverable); electricity 3.5% from 1 Jan 2018 and exempt from 1 Apr 2019."""
    if y <= 2009:
        return 0.07
    if y in (2010, 2013):
        return 0.07 * (0.5 if y == 2010 else 0.75)
    if y in (2011, 2012):
        return 0.0
    if fuel == 'elec':
        return 0.07 if y <= 2017 else 0.035 if y == 2018 else 0.035 * 0.25 if y == 2019 else 0.0
    return 0.07


def provincial_energy_tax(r, y, fuel, group):
    """Non-recoverable provincial sales tax on electricity ('elec') or natural gas ('ng'), fraction of the pre-tax
    price, on top of what household_sales_tax already covers. group: 'Residential', 'Commercial' or 'Industrial'.
      SK: natural gas exempt for all users; residential electricity exempt; commercial electricity at the PST rate;
          industrial electricity taken as exempt (manufacturing/processing exemption; UNCONFIRMED for other industry).
      MB (Bulletin RST 030): residential electricity at the general rate (the 1,000 kWh profile is not heating-only);
          residential gas 1.4% (heating plus water heating, >= 80% heating); commercial electricity and gas and
          industrial gas at the general rate; industrial electricity 1.4% (manufacturing and mining).
      BC: residential energy exempt; business electricity and gas per _bc_business_pst (gas before 2010 UNCONFIRMED).
      QC: businesses keep the QST they cannot recover (large-business restriction, phased out 2018-2020), as for oil.
    """
    if r == 'SK':
        return _SK_PST[y] if fuel == 'elec' and group == 'Commercial' else 0.0
    if r == 'MB':
        if fuel == 'ng' and group == 'Residential':
            return MB_REDUCED
        if fuel == 'elec' and group == 'Industrial':
            return MB_REDUCED
        return _MB_RST[y]
    if r == 'BC':
        return 0.0 if group == 'Residential' else _bc_business_pst(y, fuel)
    if r == 'QC' and group != 'Residential':
        return (household_sales_tax(r, y, fuel) - _gst(y)) * (1 - qst_recovered_share(y))
    return 0.0


def qst_recovered_share(y):
    """Share of QST that businesses recover on fuel. Large businesses could not claim QST input tax
    refunds on road-vehicle fuel and energy until the 2018-2020 phase-out (25% / 50% / 75%, full from 2021);
    applied to all business groups because large users dominate fuel demand."""
    return 0.0 if y <= 2017 else {2018: 0.25, 2019: 0.5, 2020: 0.75}.get(y, 1.0)


def to_2025(nominal: pd.Series, currency: str) -> pd.Series:
    """Nominal values indexed by year -> 2025 CAD."""
    s = nominal.dropna()
    s = s[(s.index >= 2000) & (s.index <= HIST_END)]
    return convert_series(s, from_currency=currency, to_year=PY, to_currency=PC_, from_year=None)


def fill_years(s: pd.Series) -> pd.Series:
    """Reindex to 2000-HIST_END: interpolate inside, hold first/last value flat outside."""
    s = s.reindex(sorted(set(s.index) | set(YEARS))).interpolate(limit_area='inside')
    return s.reindex(YEARS).bfill().ffill()


def eia(series_id: str) -> pd.Series:
    d = pd.read_excel(EIA / f'eia_{series_id}.xls', sheet_name='Data 1', skiprows=2)
    d.columns = ['date', 'v']
    return pd.Series(d.v.values, index=pd.to_datetime(d.date).dt.year).astype(float)


def per_gal_to_gj(s, fuel):
    return s / (GAL_M3 * GJ_M3[fuel])


def statcan(table):
    return pd.read_csv(STATCAN / f'{table}.csv', low_memory=False, encoding='utf-8-sig')


def backcast(s: pd.Series, ref: pd.Series, n: int = 3) -> pd.Series:
    """Fill years before s starts (after it ends) with ref x the mean s/ref ratio of s's first (last)
    n years (both 2025 CAD)."""
    s = s.dropna()
    first, last = s.index.min(), s.index.max()
    ref = ref.reindex(YEARS)
    k0 = (s.loc[first:first + n - 1] / ref.loc[first:first + n - 1]).mean()
    k1 = (s.loc[last - n + 1:last] / ref.loc[last - n + 1:last]).mean()
    out = s.reindex(YEARS)
    out.loc[out.index < first] = ref.loc[:first - 1] * k0
    out.loc[out.index > last] = ref.loc[last + 1:] * k1
    return fill_years(out.dropna())


def cimt():
    """StatCan CIMT unit values, nominal CAD/GJ: {(fuel, 'CA' | region): Series}.
    National = imports and exports pooled; provincial = imports cleared in that province, used only
    where the province has enough trade (CIMT_MIN_PROVINCE)."""
    import glob
    d = pd.concat([pd.read_csv(f, dtype={'hs': str}) for f in glob.glob(str(CIMT / 'cimt_*.csv'))])
    out = {}
    for fuel, (imp, exp, unit, gj) in CIMT_FUELS.items():
        m = (((d.flow == 'imp') & d.hs.str.startswith(tuple(imp))) if imp else False) | \
            (((d.flow == 'exp') & d.hs.str.startswith(tuple(exp))) if exp else False)
        s = d[m & (d.unit == unit)]
        nat = s.groupby('year')[['value_cad', 'quantity']].sum()
        nat = nat[nat.value_cad >= CIMT_MIN_NATIONAL]
        out[(fuel, 'CA')] = nat.value_cad / nat.quantity / gj
        pr = s[s.flow == 'imp'].groupby(['province', 'year'])[['value_cad', 'quantity']].sum()
        nat_q = s[s.flow == 'imp'].groupby('year').quantity.sum()
        for (p, y), row in pr.iterrows():
            if p in REGIONS and row.value_cad >= CIMT_MIN_PROVINCE[0] and \
                    row.quantity >= CIMT_MIN_PROVINCE[1] * nat_q[y] and y in out[(fuel, 'CA')].index:
                v = row.value_cad / row.quantity / gj
                ca = out[(fuel, 'CA')][y]
                out.setdefault((fuel, p), {})[y] = float(np.clip(v, 0.5 * ca, 2.0 * ca))
    return {k: (pd.Series(v) if isinstance(v, dict) else v).sort_index() for k, v in out.items()}


def cer_ngl():
    """CER NGL exports (1990+): annual value / volume, nominal CAD/GJ, {(product, 'CA' | origin region): Series}."""
    import unicodedata
    d = pd.read_csv(CER_DIR / 'natural-gas-liquids-exports-monthly.csv', encoding='latin-1')
    d = d[(d['Mode of Transportation'] == 'Total') & (d['Destination / PADD'] == 'Total')]
    d['origin'] = d.Origin.map(lambda x: unicodedata.normalize('NFKD', x).encode('ascii', 'ignore').decode())
    out, vol = {}, {}
    for (prod, org), g in d.groupby(['Product', 'origin']):
        a = g.groupby('Year')[['Volume (m3)', 'Value (CN$)']].sum()
        gj_m3 = C['propane'] if prod == 'Propane' else C['butane']
        r = 'CA' if org == 'Total' else PROV.get(org)
        if r is not None and len(a):
            out[(prod, r)] = a['Value (CN$)'] / a['Volume (m3)'] / gj_m3
            vol[(prod, r)] = a['Volume (m3)']
    # a province's own price only where it has >= 5% of national volume and is within 0.5-2x national
    for (prod, r), s in list(out.items()):
        if r == 'CA':
            continue
        nat, nv = out[(prod, 'CA')].reindex(s.index), vol[(prod, 'CA')].reindex(s.index)
        ok = (vol[(prod, r)] >= 0.05 * nv) & (s >= 0.5 * nat) & (s <= 2 * nat)
        out[(prod, r)] = s[ok]
    return out


def eia_weekly_annual(series_id: str) -> pd.Series:
    d = pd.read_excel(EIA / f'eia_{series_id}.xls', sheet_name='Data 1', skiprows=2)
    d.columns = ['date', 'v']
    return d.groupby(pd.to_datetime(d.date).dt.year).v.mean().astype(float)


def afdc_ratios():
    """Biofuel premiums per GJ over the fossil fuel they replace, from AFDC US retail prices.
    Ethanol: E85 / gasoline. Biodiesel: B99/B100 / diesel (2005+). Renewable diesel: California RD /
    California diesel (2017+, quarterly report text). Years before a series starts hold its first-3-year mean."""
    a = pd.read_excel(AFDC / '10326_retail_fuel_prices_1-23-26.xlsx',
                      sheet_name='Average Retail Fuel Prices', skiprows=2)
    a['Year'] = pd.to_datetime(a['Report Date'], errors='coerce', format='mixed').dt.year
    a = a.dropna(subset=['Year']).groupby('Year')[['Gasoline', 'E85', 'Diesel', 'B99/B100']].mean()
    a.index = a.index.astype(int)
    e85_gj = 0.74 * C['ethanol'] + 0.26 * C['motor gasoline']             # ~74% ethanol by volume
    eth = (a.E85 / e85_gj) / (a.Gasoline / C['motor gasoline'])
    bd = ((a['B99/B100'] / C['biodiesel']) / (a.Diesel / C['diesel'])).dropna()
    # California RD and diesel, quarterly, $/diesel-gallon-equivalent -> ratio is already per GJ
    rd = pd.read_excel(AFDC / '10969_renewable_diesel_prices_2-3-26.xlsx',
                       sheet_name='Average Renewable Diesel Prices', skiprows=2, usecols=[1, 2, 3])
    rd.columns = ['date', 'rd', 'diesel']
    rd = rd[pd.to_numeric(rd.rd, errors='coerce').notna()]
    rd = rd.groupby(pd.to_datetime(rd.date).dt.year)[['rd', 'diesel']].mean()
    rdr = rd.rd / rd.diesel

    def hold(s):
        s = s[(s.index >= 2000) & (s.index <= HIST_END)]
        out = s.reindex(YEARS)
        out.loc[out.index < s.index.min()] = s.iloc[:3].mean()
        return out.interpolate().ffill()
    return {'Ethanol': hold(eth), 'Biodiesel': hold(bd), 'Renewable Diesel': hold(rdr)}


# ============================================================================
# PRODUCTION COSTS (generic unless noted), 2025 CAD/GJ
# ============================================================================

# Retail series (StatCan 18-10-0001) that move a rack product when NRCan months are missing.
RACK_RETAIL = {'regular_gasoline': 'Regular unleaded gasoline at self service filling stations',
               'diesel': 'Diesel fuel at self service filling stations', 'furnace_oil': 'Household heating fuel'}
RACK_TAIL_SALES_TAX = 0.12      # approximate national sales tax inside the retail price (divided out of the change)
RACK_ESTIMATED = {}             # product -> months estimated (filled by rack_monthly)


def rack_monthly():
    """NRCan monthly rack prices by location, 2000-HIST_END. Months missing at the end of HIST_END (NRCan's site was
    down when 2025 was updated: data to July 2025) are estimated for every location as its last published month plus
    the change since then in the mean StatCan 18-10-0001 city retail price, with sales tax divided out (no fuel or
    carbon tax changed over those months). Re-download and drop the estimate when NRCan is back."""
    d = pd.read_csv(NRCAN_RACK)
    d = d[d.month.str[:4].astype(int).between(2000, HIST_END)]
    want = [f'{HIST_END}-{m:02d}' for m in range(1, 13)]
    have = set(d.month)
    missing = [m for m in want if m not in have]
    if not missing:
        return d
    last = max(m for m in want if m in have)
    rt = statcan('18100001')
    rt = rt[rt.REF_DATE.isin([last] + missing)]
    rows = []
    for prod, typ in RACK_RETAIL.items():
        cm = rt[rt['Type of fuel'] == typ].groupby('REF_DATE').VALUE.mean()
        base = d[(d['product'] == prod) & (d.month == last)]
        for m in missing:
            shift = (cm[m] - cm[last]) / (1 + RACK_TAIL_SALES_TAX)
            rows.append(base.assign(month=m, cents_per_litre=base.cents_per_litre + shift))
        RACK_ESTIMATED[prod] = missing
    return pd.concat([d] + rows, ignore_index=True)


def nrcan_rack():
    """NRCan monthly average wholesale (rack) prices, Canada average -> {product: annual nominal cents/L}."""
    d = rack_monthly()
    d = d[d.location == 'Canada']
    d['year'] = d.month.str[:4].astype(int)
    return {p: g.groupby('year').cents_per_litre.mean() for p, g in d.groupby('product')}


def production_costs():
    pc, src = {}, {}

    # Natural gas: CER NIT (constant 2025 USD/MMBtu) 2005-2024; 2000-2004 = Henry Hub x mean NIT/HH 2005-2007
    b = pd.read_csv(CER_DIR / 'benchmark-prices-2026.csv')
    b = b[b.Scenario == 'Current Measures']
    nit = b[b.Variable.str.startswith('Nova')].set_index('Year').Value
    nit = convert_series(nit, 'USD', PY, PC_, from_year=2025) / C['mmbtu_to_gj']   # CER EF2026 benchmarks are 2025 US$
    hh = to_2025(eia('RNGWHHD'), 'USD') / C['mmbtu_to_gj']
    ratio = (nit.loc[2005:2007] / hh.loc[2005:2007]).mean()
    # 2025: the EF2026 value (US$2.50) is a forecast; actual Alberta gas averaged C$1.61/GJ in 2025 against C$1.30 in
    # 2024 (AESO Annual Market Stats 2025), so 2025 = 2024 NIT x 1.61/1.30 (nominal change, UNCONFIRMED vs final NIT)
    nit.loc[2025] = nit.loc[2024] * AB_GAS_2025_2024
    ng = pd.concat([hh.loc[2000:2004] * ratio, nit.loc[2005:HIST_END]])
    pc['Natural Gas'] = ng
    src['Natural Gas'] = f'CER NIT 2005-2024; 2025 = 2024 x AESO Alberta gas price change; Henry Hub x {ratio:.2f} for 2000-2004'
    for f in ['Natural Gas Feedstock', 'Ethane']:
        pc[f] = ng
        src[f] = 'Natural gas production cost'
    pc['Renewable Natural Gas'] = ng * 1.5
    src['Renewable Natural Gas'] = '1.5 x natural gas (assumption, unchanged)'

    # Oil products: EIA spot, nominal USD/gal
    pc['Gasoline'] = to_2025(per_gal_to_gj(eia('EER_EPMRU_PF4_Y35NY_DPG'), 'gasoline'), 'USD')
    src['Gasoline'] = 'EIA NY Harbor conventional regular gasoline spot'
    ho = per_gal_to_gj(eia('EER_EPD2F_PF4_Y35NY_DPG'), 'lfo')
    ulsd = per_gal_to_gj(eia('EER_EPD2DXL0_PF4_Y35NY_DPG'), 'diesel')
    k = (ulsd.loc[2006:2008] / ho.loc[2006:2008]).mean()
    diesel = pd.concat([ho.loc[:2005] * k, ulsd.loc[2006:]])
    pc['Diesel'] = to_2025(diesel, 'USD')
    src['Diesel'] = f'EIA NY Harbor ULSD spot 2006+; No.2 heating oil x {k:.3f} before'
    pc['Kerosene'] = pc['Diesel']
    src['Kerosene'] = 'Diesel production cost'
    pc['Light Fuel Oil'] = to_2025(ho, 'USD')
    src['Light Fuel Oil'] = 'EIA NY Harbor No.2 heating oil spot'
    # Canadian wholesale (rack) prices replace the EIA spot series where NRCan has data (2001+, Canada average,
    # annual mean of the months published); other years = EIA series x mean ratio of the nearest 3 years.
    rack = nrcan_rack()
    for f, prod, key in [('Gasoline', 'regular_gasoline', 'gasoline'), ('Diesel', 'diesel', 'diesel'),
                         ('Light Fuel Oil', 'furnace_oil', 'lfo')]:
        s = to_2025(rack[prod] / 100 / (GJ_M3[key] / 1000), 'CAD')
        pc[f] = backcast(s, fill_years(pc[f]))
        src[f] = f'NRCan wholesale (rack) {prod.replace("_", " ")} price, Canada average ' \
                 f'({int(s.index.min())}-{int(s.index.max())}; other years = EIA spot x ratio)' +                  (f'; {RACK_ESTIMATED[prod][0]} to {RACK_ESTIMATED[prod][-1]} estimated from StatCan retail '
                  f'(NRCan site down)' if RACK_ESTIMATED.get(prod) else '')
    pc['Kerosene'] = pc['Diesel']
    # Refinery fuel gas and black liquor: natural gas cost in RFG_BASE_YEAR x gasoline cost(y) / gasoline cost(base)
    gas = fill_years(pc['Gasoline'])
    for f in ['Refinery Fuel Gas', 'Black Liquor']:
        pc[f] = ng[RFG_BASE_YEAR] * gas / gas[RFG_BASE_YEAR]
        src[f] = (f'Natural gas production cost {RFG_BASE_YEAR} ({ng[RFG_BASE_YEAR]:.2f} $/GJ) x gasoline '
                  f'production cost / its {RFG_BASE_YEAR} value')
    pc['Jet Fuel'] = to_2025(per_gal_to_gj(eia('EER_EPJK_PF4_RGC_DPG'), 'jet'), 'USD')
    src['Jet Fuel'] = 'EIA US Gulf Coast kerosene-type jet fuel spot'
    resid = per_gal_to_gj(eia('EMA_EPPR_PWG_NUS_DPG'), 'hfo')
    wti = eia('RWTC')
    rr = (resid.loc[2017:2021] / wti.loc[2017:2021]).mean()
    resid = pd.concat([resid.loc[:2021], wti.loc[2022:HIST_END] * rr])
    pc['Heavy Fuel Oil'] = to_2025(resid, 'USD')
    src['Heavy Fuel Oil'] = 'EIA US residual fuel oil wholesale/resale by refiners; 2022+ = WTI x 2017-21 ratio'
    # Propane, LPG, butane: CER export price (value / volume), Canada total
    ngl = cer_ngl()
    for f, prod in [('Propane', 'Propane'), ('LPG', 'Propane'), ('Butane', 'Butane')]:
        pc[f] = to_2025(ngl[(prod, 'CA')], 'CAD')
        src[f] = f'CER {prod.lower()} export price (value / volume), Canada'

    # Thermal plant fuel costs (StatCan 25-10-0017/18 for 2005-2019, 25-10-0084 for 2020-2024)
    th = thermal_costs()
    coal = th[(th.fuel == 'coal') & th.region.isin(['AB', 'SK'])].groupby('year')[['cost', 'gj']].sum()
    pc['Thermal Coal'] = to_2025(coal.cost / coal.gj, 'CAD')
    src['Thermal Coal'] = 'StatCan thermal plant delivered coal cost, AB+SK'
    pc['Waste'] = pc['Thermal Coal']
    src['Waste'] = 'Thermal coal production cost (proxy)'
    for fuel, name in [('wood', 'Solid Biomass'), ('uranium', 'Uranium')]:
        n = th[th.fuel == fuel].groupby('year')[['cost', 'gj']].sum()
        pc[name] = to_2025(n.cost / n.gj, 'CAD')
        src[name] = f'StatCan thermal plant {fuel} cost, Canada'

    # Industrial and non-energy products: StatCan CIMT trade unit values, Canada
    tr = cimt()
    tr25 = {k: fill_years(to_2025(v, 'CAD')) if len(v) else v for k, v in tr.items()}
    for f in ['Metallurgical Coal', 'Coke', 'Petroleum Coke', 'Asphalt']:
        pc[f] = tr25[(f, 'CA')]
        src[f] = 'StatCan CIMT trade unit value (value / quantity), Canada'
    # Heavy fuel oil: Canadian trade unit value (the end-use source) also sets the production cost;
    # years outside the trade series = EIA US residual x ratio
    s = to_2025(tr[('Heavy Fuel Oil', 'CA')], 'CAD')
    pc['Heavy Fuel Oil'] = backcast(s, fill_years(pc['Heavy Fuel Oil']))
    src['Heavy Fuel Oil'] = (f'StatCan CIMT trade unit value, Canada ({int(s.index.min())}-{int(s.index.max())}; '
                             f'other years = EIA US residual x ratio)')
    ref = {'Lubricants': 'Diesel', 'Naphtha Specialties': 'Gasoline', 'Petrochemical Feedstock': 'Gasoline',
           'Other Non-Energy Products': 'Diesel'}
    for f, r in ref.items():
        s = to_2025(tr[(f, 'CA')], 'CAD')
        if f == 'Petrochemical Feedstock':                       # noisy series: 3-year centred median
            s = s.rolling(3, center=True, min_periods=1).median()
        if f == 'Other Non-Energy Products':                     # product mix of HS 2710.19.99.99 shifts from 2022
            s = s.loc[:2021]
        pc[f] = backcast(s, fill_years(pc[r]))
        src[f] = (f'StatCan CIMT import unit value, Canada ({int(s.index.min())}-{int(s.index.max())}; '
                  f'other years = {r.lower()} x ratio)')

    # Hydrogen: assumed production cost, constant real
    h2 = pd.Series(H2_USD_PER_KG / H2_GJ_PER_KG, index=YEARS)
    pc['Hydrogen'] = convert_series(h2, 'USD', PY, PC_, from_year=2024)
    src['Hydrogen'] = f'Assumed US${H2_USD_PER_KG:.0f}/kg (2024 USD), literature high-ish production cost'

    # Biofuels: fossil production cost x AFDC per-GJ premium
    prem = afdc_ratios()
    for f, base, k in [('Ethanol', 'Gasoline', 'Ethanol'), ('Biodiesel', 'Diesel', 'Biodiesel'),
                       ('Renewable Diesel', 'Diesel', 'Renewable Diesel'),
                       ('Renewable Gasoline', 'Gasoline', 'Renewable Diesel')]:
        pc[f] = fill_years(pc[base]) * prem[k]
        src[f] = f'{base} x AFDC {k.lower()} premium'
    # SAF: assumed multiple of jet fuel (the AFDC renewable-diesel premium is ~1.0, far below SAF prices)
    pc['SAF'] = fill_years(pc['Jet Fuel']) * SAF_JET_MULT
    src['SAF'] = f'Jet fuel x {SAF_JET_MULT} (assumption)'

    out = {k: fill_years(v) for k, v in pc.items()}
    return out, src, th, tr, ngl, prem


def thermal_costs():
    """Province x fuel x year: cost (nominal $) and energy (GJ) at thermal power plants."""
    old_c, old_q = statcan('25100018'), statcan('25100017')
    cc, qc = 'Cost of fuel for electric power generation', 'Fuel consumed for electric power generation'
    old_c = old_c.rename(columns={cc: 'f'})
    old_q = old_q.rename(columns={qc: 'f'})
    new = statcan('25100084')
    new = new[new['North American Industry Classification System (NAICS)'] == 'Total all classes of electricity']
    new_c = new[new['Fuel type'].str.endswith(', cost of fuel')].copy()
    new_c['f'] = new_c['Fuel type'].str.replace(', cost of fuel', '', regex=False)
    new_q = new[new['Fuel type'].str.endswith(', fuel consumed')].copy()
    new_q['f'] = new_q['Fuel type'].str.replace(', fuel consumed', '', regex=False)

    def scale(d):
        m = d.SCALAR_FACTOR.map({'units': 1, 'thousands': 1e3}).fillna(1)
        return d.VALUE * m

    rows = []
    groups = {'coal': {'Canadian bituminous coal': 'bituminous', 'Imported bituminous coal': 'bituminous',
                       'Canadian subbituminous coal': 'subbituminous', 'Imported subbituminous coal': 'subbituminous',
                       'Lignite': 'lignite'},
              'petcoke': {'Petroleum coke': 'petcoke'}, 'wood': {'Wood': 'wood'},
              'hfo': {'Canadian heavy fuel oil': 'hfo', 'Imported heavy fuel oil': 'hfo'},
              'lfo': {'Light fuel oil': 'lfo'}, 'diesel': {'Diesel': 'diesel'},
              'ng': {'Natural gas': 'ng'}, 'uranium': {'Uranium': 'uranium'}}
    for cdf, qdf, yrs in [(old_c, old_q, range(2005, 2020)), (new_c, new_q, range(2020, HIST_END + 1))]:
        cdf = cdf.assign(v=scale(cdf), year=cdf.REF_DATE.astype(int))
        qdf = qdf.assign(v=scale(qdf), year=qdf.REF_DATE.astype(int))
        for g, parts in groups.items():
            for f, kind in parts.items():
                c = cdf[(cdf.f == f) & cdf.year.isin(yrs)].groupby(['GEO', 'year']).v.sum()
                q = qdf[(qdf.f == f) & qdf.year.isin(yrs)].groupby(['GEO', 'year']).v.sum()
                j = pd.concat([c.rename('cost'), q.rename('qty')], axis=1).dropna()
                j = j[(j.cost > 0) & (j.qty > 0)]
                if kind in GJ_PER_T:
                    gj = j.qty * GJ_PER_T[kind]
                elif kind in GJ_M3:
                    gj = j.qty * GJ_M3[kind]                     # kilolitres = m3
                elif kind == 'ng':
                    gj = j.qty / 1e3 * NG_GJ_PER_KM3             # m3 -> thousand m3
                else:
                    gj = j.qty * U_GJ_PER_KG
                for (geo, y), cost in j.cost.items():
                    if geo in PROV:
                        rows.append(dict(region=PROV[geo], year=y, fuel=g, cost=cost, gj=gj[(geo, y)]))
    return pd.DataFrame(rows).groupby(['region', 'year', 'fuel'], as_index=False)[['cost', 'gj']].sum()


def electricity_indexes():
    """(region, group) -> annual nominal price index, 2000-2024: residential = CPI electricity (18-10-0004),
    commercial / industrial = electric power selling price index under / over 5,000 kW (18-10-0204)."""
    cpi = pd.read_csv(STATCAN / 'cpi-electricity_province.csv')
    cpi['year'] = cpi.month.str[:4].astype(int)
    cpi = cpi.groupby(['region', 'year']).cpi_electricity_2002_100.mean()
    ep = statcan('18100204')
    ep['year'] = ep.REF_DATE.str[:4].astype(int)
    ep = ep[ep.GEO.isin(PROV)].assign(region=lambda d: d.GEO.map(PROV))
    ep = ep.groupby(['region', 'Index', 'year']).VALUE.mean()
    out = {}
    for r in cpi.index.get_level_values(0).unique():
        out[(r, 'Residential')] = cpi.loc[r]
        under = ep.loc[(r, 'Electric power selling price under 5000kw')]
        over_k = (r, 'Electric power selling price over 5000kw')
        over = ep.loc[over_k] if over_k in ep.index.droplevel(2) else under      # PE: no over-5 MW series
        out[(r, 'Commercial')], out[(r, 'Industrial')] = under, over
    return out


# Alberta 2023, all sectors (hardcoded assumption, user 2026-12-02): the Hydro-Quebec April-1 price uses the
# March 2023 pool price (175 $/MWh, about 1.3x the 2023 annual average), which roughly doubles the 2023 commercial
# and industrial price; residential also spikes. Set to the 2022 real price + 5%. Industrial is also the production
# cost; transportation uses commercial. Residential: applied to the pre-tax price, sales tax on top as usual.
AB_2023_OVERRIDE = {'Residential': 1.05, 'Commercial': 1.05, 'Industrial': 1.05}


def electricity():
    """Regional production cost and end-use prices by sector group (nominal $/GJ -> 2025 CAD).
    Hydro-Quebec April-1 comparison 2008-2025 (excl. taxes); before the first HQ year each province's
    price moves with its electricity price index (CPI electricity for residential, StatCan electric power
    selling price index under/over 5 MW for commercial/industrial)."""
    hq = pd.read_csv(HQ)
    hq = hq.groupby(['region', 'year'])[['res_1000kWh', 'med_1000kW_400MWh', 'large_5000kW_3060MWh']].mean()
    hq = hq / 100 * 277.778                                       # c/kWh -> $/GJ
    idx = electricity_indexes()
    pc, prices = {}, {}
    for r in hq.index.get_level_values(0).unique():
        d = hq.loc[r].loc[:HIST_END]
        p = {}
        for g, col in [('Residential', 'res_1000kWh'), ('Commercial', 'med_1000kW_400MWh'),
                       ('Industrial', 'large_5000kW_3060MWh')]:
            s = d[col].reindex(YEARS)                             # nominal, excl. taxes
            y0 = s.first_valid_index()
            ix = idx[(r, g)]
            s.loc[:y0 - 1] = s[y0] * ix.reindex(YEARS).loc[:y0 - 1] / ix[y0]
            s = s.interpolate(limit_area='inside')
            if g == 'Residential':
                s = pd.Series({y: v * (1 + household_sales_tax(r, y, 'elec')) for y, v in s.items()})
            p[g] = fill_years(to_2025(s, 'CAD'))
            if r == 'AB' and g in AB_2023_OVERRIDE:
                p[g][2023] = p[g][2022] * AB_2023_OVERRIDE[g]
        # production cost = large-power (5 MW) price in every province, Alberta included (it was the AESO
        # pool price, an energy-only wholesale price, against a delivered large-power price elsewhere)
        pc[r] = p['Industrial']
        prices[r] = p
    for r, p in territories_electricity().items():
        prices[r] = p
        pc[r] = p['Industrial']
    return pc, prices


# Territories (not in the Hydro-Quebec comparison). Nominal c/kWh, excluding taxes, at the Hydro-Quebec
# comparison sizes: residential 1,000 kWh/month; commercial 40 kW, 10,000 kWh (the provinces now use the 1,000 kW,
# 400 MWh profile; the territorial anchors stay at the small-power schedules); industrial 5 MW, 3,060 MWh.
# Yukon and NWT: one anchor year (2019 rates) moved through time with the city CPI electricity index.
TERR_ANCHOR = {
    # Yukon (YECL/YEC rate schedules 1160, 2160, 39; base rates effective 2011-2019, riders excluded)
    'YT': {'year': 2019, 'Residential': (14.65 + 1000 * 12.14 / 100) / 1000 * 100,
           'Commercial': (40 * 7.39 + (2000 * 10.00 + 8000 * 12.88) / 100) / 10000 * 100,
           'Industrial': (5000 * 15.94 + 3_060_000 * 8.08 / 100) / 3_060_000 * 100},
    # NWT: Northland Utilities (Yellowknife) 23.72 c/kWh + $18/month (CER residential bill report, ~2019);
    # commercial and industrial at the NTPC Snare-zone ratios to residential (general service non-government
    # 38.84 and industrial primary 24.96 vs residential non-government 39.68, Feb 2026 schedule)
    'NT': {'year': 2019, 'Residential': 23.72 + 18 / 1000 * 100,
           'Commercial_ratio': 38.84 / 39.68, 'Industrial_ratio': 24.96 / 39.68},
}
# Nunavut residential: the full Iqaluit domestic rate + $18/month. The Nunavut Electricity Subsidy Program is a
# subsidy (a policy), so it is not in the price.
NU_CUSTOMER_CHARGE = 18.0
def territories_electricity():
    cpi = pd.read_csv(STATCAN / 'cpi-electricity_whitehorse-yellowknife.csv')
    cpi['year'] = cpi.month.str[:4].astype(int)
    cpi = cpi.groupby(['region', 'year']).cpi_electricity_2002_100.mean()
    out = {}
    for r, a in TERR_ANCHOR.items():
        idx = cpi.loc[r]
        res = a['Residential'] * idx / idx[a['year']]                      # nominal c/kWh
        com = res * a['Commercial_ratio'] if 'Commercial_ratio' in a else a['Commercial'] * idx / idx[a['year']]
        ind = res * a['Industrial_ratio'] if 'Industrial_ratio' in a else a['Industrial'] * idx / idx[a['year']]
        res = pd.Series({y: v * (1 + household_sales_tax(r, y, 'elec')) for y, v in res.items()})
        out[r] = {k: fill_years(to_2025(s / 100 * 277.778, 'CAD'))
                  for k, s in [('Residential', res), ('Commercial', com), ('Industrial', ind)]}
    # Nunavut: Iqaluit non-government rates by effective date -> calendar-year averages; before 2014 the
    # 2014 real level is held flat
    q = pd.read_csv(QEC, parse_dates=['effective'])
    months = pd.date_range('2014-01-01', f'{HIST_END}-12-01', freq='MS')
    m = q.set_index('effective').reindex(months.union(q.effective)).ffill().bfill().reindex(months)
    dom = m.domestic_nongov_cents_kwh.groupby(m.index.year).mean()
    com = m.commercial_nongov_cents_kwh.groupby(m.index.year).mean()
    # residential = full rate (no Nunavut Electricity Subsidy Program) + customer charge, plus GST
    res = dom + NU_CUSTOMER_CHARGE / 1000 * 100
    res = pd.Series({y: v * (1 + household_sales_tax('NU', y, 'elec')) for y, v in res.items()})
    out['NU'] = {k: fill_years(to_2025(s / 100 * 277.778, 'CAD'))
                 for k, s in [('Residential', res), ('Commercial', com), ('Industrial', com)]}
    return out


# ============================================================================
# END-USE PRICES BY REGION x SECTOR GROUP (2025 CAD/GJ)
# ============================================================================

def _fuel_tax_table():
    d = pd.read_csv(ROAD_TAX)
    return {(r.region, r.area, r.fuel, r.year): (r.provincial_fuel_tax_cpl, r.transit_tax_cpl) for r in d.itertuples()}


FUEL_TAX = _fuel_tax_table()


def tax_area(r, city=None):
    if r not in TAX_AREA_SHARE:
        return 'all'
    return city if city in TAX_AREA_SHARE[r] else 'rest'


def road_taxes(fuel, r, y, area=None):
    """(federal excise, provincial fuel tax, transit tax), nominal cents/L. With no area: province average,
    weighted by the population of each tax area (Vancouver, Victoria, Montreal, rest of province)."""
    if fuel == 'lfo':
        return 0.0, 0.0, 0.0
    if area is not None:
        ft, tt = FUEL_TAX[(r, area, fuel, y)]
        return EXCISE_CPL[fuel], ft, tt
    shares = TAX_AREA_SHARE.get(r)
    if shares is None:
        return road_taxes(fuel, r, y, 'all')
    w = {**shares, 'rest': 1 - sum(shares.values())}
    ft = sum(s * FUEL_TAX[(r, a, fuel, y)][0] for a, s in w.items())
    tt = sum(s * FUEL_TAX[(r, a, fuel, y)][1] for a, s in w.items())
    return EXCISE_CPL[fuel], ft, tt


def carbon_cpl(fuel, r, y):
    """Consumer carbon charge, nominal cents/L."""
    if fuel == 'lfo' and y >= 2024 and r in LFO_CARBON_ZERO_2024:
        return 0.0
    return CARBON[r][y] * EF[fuel] * (GJ_M3[fuel] / 1000) * 100


def _city(geo):
    c = geo.split(',')[0]
    for pre, name in [('Montr', 'Montreal'), ('Qu', 'Quebec'), ('Ottawa', 'Ottawa'), ('Charlottetown', 'Charlottetown')]:
        if c.startswith(pre):
            return name
    return c


def retail_pretax():
    """StatCan 18-10-0001 city retail prices (all taxes in) less each city's taxes = pre-tax price (wholesale +
    distribution and retail margin), nominal cents/L. Province = cities weighted by population (CITY_POP; a city
    missing in a year drops out of that year's weights). Returns {(fuel, region): Series by year}."""
    d = statcan('18100001')
    d['year'] = d.REF_DATE.str[:4].astype(int)
    d['region'] = d.GEO.str.split(', ').str[-1].map(lambda x: PROV.get(x, 'ON' if 'Ontario' in x else None))
    d = d[d.year.between(2000, HIST_END) & d.region.notna()]
    d['city'] = d.GEO.map(_city)
    pick = {'gasoline': ['Regular unleaded gasoline at self service filling stations',
                         'Regular unleaded gasoline at full service filling stations'],
            'diesel': ['Diesel fuel at self service filling stations', 'Diesel fuel at full service filling stations'],
            'lfo': ['Household heating fuel']}
    out = {}
    for fuel, types in pick.items():
        a = d[d['Type of fuel'].isin(types)].groupby(['region', 'city', 'year', 'Type of fuel']).VALUE.mean().unstack()
        s = a[types[0]]
        if len(types) > 1:
            s = s.fillna(a[types[1]])
        rows = []
        for (r, c, y), v in s.dropna().items():
            ex, ft, tt = road_taxes(fuel, r, y, tax_area(r, c))
            t = household_sales_tax(r, y, fuel, rebates=True)        # the rate in the observed price
            rows.append((r, y, v / (1 + t) - ex - ft - tt - carbon_cpl(fuel, r, y), CITY_POP.get(c, 1.0)))
        p = pd.DataFrame(rows, columns=['region', 'year', 'p0', 'w'])
        p['pw'] = p.p0 * p.w
        g = p.groupby(['region', 'year'])[['pw', 'w']].sum()
        for r, gr in (g.pw / g.w).groupby(level=0):
            out[(fuel, r)] = gr.droplevel(0)
    return out


OIL_COMP = ['pretax', 'excise', 'fuel_tax', 'transit', 'gst', 'prov_sales']
# four tax buckets: per-litre fuel taxes and sales taxes, each federal and provincial (transit tax goes with
# the provincial fuel tax); the detail stays in tax_rates.csv
TAX_COLS = ['Federal fuel tax', 'Provincial fuel tax', 'Federal sales tax', 'Provincial sales tax']


def oil_components(fuel, r, p0):
    """Build the household and business price of `fuel` in region r from the pre-tax price p0 (nominal cents/L)
    and r's taxes (no carbon charge). Sales tax is charged on the price including excise, fuel and transit taxes.
    Businesses recover GST/HST; in Quebec they keep the unrecovered QST (qst_recovered_share). Households pay the
    full sales tax rate (point-of-sale rebates are subsidies, so not in the price). Returns {'household' |
    'business': {component: 2025 CAD/GJ Series, 'total': end-use price}}."""
    hh, bus = {k: {} for k in OIL_COMP}, {k: {} for k in OIL_COMP}
    for y, p in p0.items():
        ex, ft, tt = road_taxes(fuel, r, y)
        base = p + ex + ft + tt
        t, g = household_sales_tax(r, y, fuel), _gst(y)
        kept = (t - g) * (1 - qst_recovered_share(y)) if r == 'QC' else 0.0
        for k, v in dict(pretax=p, excise=ex, fuel_tax=ft, transit=tt, gst=g * base, prov_sales=(t - g) * base).items():
            hh[k][y] = v
        for k, v in dict(pretax=p, excise=ex, fuel_tax=ft, transit=tt, gst=0.0, prov_sales=kept * base).items():
            bus[k][y] = v
    out = {}
    for kind, d in [('household', hh), ('business', bus)]:
        o = {k: fill_years(to_2025(pd.Series(v) / 100 / (GJ_M3[fuel] / 1000), 'CAD')) for k, v in d.items()}
        o['total'] = sum(o[k] for k in OIL_COMP)
        out[kind] = o
    return out


def natural_gas_enduse():
    d = statcan('25100059')
    d['year'] = d.REF_DATE.str[:4].astype(int)
    d = d[d.year.between(2016, HIST_END) & d.Statistics.isin(['Gigajoules', 'Canadian dollars'])]
    a = d.groupby(['GEO', 'Distribution', 'Statistics', 'year']).VALUE.sum().unstack('Statistics')
    a = (a['Canadian dollars'] / a['Gigajoules']).dropna()
    grp = {'Deliveries to residential consumers': 'Residential',
           'Deliveries to commercial and institutional consumers': 'Commercial',
           'Deliveries to industrial consumers': 'Industrial'}
    a.index = a.index.set_levels(a.index.levels[1].map(grp), level=1)
    # 2000-2015: StatCan 25-10-0033 (ex CANSIM 129-0003) monthly sales unit price (cents/m3), weighted by
    # monthly volume (Sales before 2007, utility + direct sales after). Same customer classes as 25-10-0059.
    o = statcan('25100033')
    o['year'] = o.REF_DATE.str[:4].astype(int)
    o = o[o.year.between(2000, 2015) & o.Sector.isin(list(grp.values()))]
    w = o.pivot_table(index=['GEO', 'Sector', 'REF_DATE', 'year'], columns='Estimates', values='VALUE', aggfunc='sum')
    w['vol'] = w['Sales'].fillna(w['Utilities sales'].fillna(0) + w['Direct sales'].fillna(0))
    w = w[(w.vol > 0) & (w['Sales unit price'] > 0)]
    w['pv'] = w['Sales unit price'] * w.vol
    g = w.groupby(['GEO', 'Sector', 'year'])[['pv', 'vol']].sum()
    old = g.pv / g.vol / 100 / C['natural gas']           # $/m3 -> $/GJ
    a = pd.concat([old, a]).sort_index()
    out = {}
    for (geo, gg), s in a.groupby(level=[0, 1]):
        if geo not in PROV:
            continue
        r = PROV[geo]
        s = s.droplevel([0, 1])
        if gg == 'Residential':
            s = pd.Series({y: v * (1 + household_sales_tax(r, y, 'ng')) for y, v in s.items()})
        out[(r, gg)] = to_2025(s, 'CAD')
    return out


def ontario_auto_propane():
    d = pd.read_csv(ONTARIO, encoding='latin-1')
    d = d[d['Fuel Type'].str.contains('Propane', case=False, na=False)]
    col = [c for c in d.columns if c.startswith('Ontario Average')][0]
    d = d[d[col] > 0]
    d['year'] = pd.to_datetime(d.Date).dt.year
    cpl = d[d.year.between(2000, HIST_END)].groupby('year')[col].mean()
    gj = cpl / 100 / (C['propane'] / 1000)
    return fill_years(to_2025(gj, 'CAD'))


# ============================================================================
# ASSEMBLY
# ============================================================================

def main():
    # Rows the model needs: production cost by fuel ('generic', or by region for electricity, hydrogen and
    # biofuels) and a multiplier for every fuel in every region x CIMS sector (config/mapping).
    years = pd.DataFrame({'Year': YEARS})
    fuels = pd.read_csv(ENERGY_MAP_FILE, encoding='utf-8-sig')['CIMS'].dropna().drop_duplicates()
    sr = pd.read_csv(SECTOR_REGION_MAP_FILE)
    sr = sr.assign(Region=sr.Regions.str.split(';')).explode('Region')[['Region', 'Sector']]
    cm = sr.merge(fuels.rename('Energy').to_frame(), how='cross')[['Region', 'Energy', 'Sector']].merge(years, how='cross')
    regions = sorted(sr.Region.unique())
    pc_rows = [(e, r) for e in fuels for r in (regions if e in REGIONAL_PC else ['generic'])]
    npc = pd.DataFrame(pc_rows, columns=['Energy', 'Region']).merge(years, how='cross').assign(
        Unit=UNIT, Source='', Price=np.nan)
    smap = pd.read_csv(SECTOR_MAP_FILE).set_index('CIMS')['CER (Grouped)'].to_dict()

    pc_gen, pc_src, th, tr, ngl, prem = production_costs()
    e_pc, e_price = electricity()
    p0 = retail_pretax()
    # Alberta has no StatCan heating-oil series: Saskatchewan pre-tax price (nearest market)
    # with Alberta's taxes. Nunavut has no StatCan retail series: nearest northern markets, pre-tax gasoline and diesel =
    # Yukon (Whitehorse), light fuel oil = NWT (Yellowknife), with Nunavut's taxes.
    for fuel, r, ref in [('gasoline', 'NU', 'YT'), ('diesel', 'NU', 'YT'), ('lfo', 'NU', 'NT'), ('lfo', 'AB', 'SK')]:
        p0.setdefault((fuel, r), p0[(fuel, ref)])
    oil = {k: oil_components(k[0], k[1], s) for k, s in p0.items()}
    ngp = natural_gas_enduse()
    on_prop = ontario_auto_propane()

    # Propane: CER export price by province of origin (national where a province does not export),
    # plus margins: buildings = EIA US residential propane (ex tax) minus Mont Belvieu spot;
    # transportation = Ontario auto-propane survey minus the CER Ontario price.
    prop_reg = {}
    for (p, r), s in ngl.items():
        if p == 'Propane' and r != 'CA' and len(s) >= 15:      # missing years: national x mean ratio
            s25 = to_2025(s, 'CAD')
            k = (s25 / pc_gen['Propane'].reindex(s25.index)).mean()
            prop_reg[r] = s25.reindex(YEARS).fillna(pc_gen['Propane'] * k)
    res_us = to_2025(per_gal_to_gj(eia_weekly_annual('W_EPLLPA_PRS_NUS_DPG'), 'propane'), 'USD')
    mb = to_2025(per_gal_to_gj(eia('EER_EPLLPA_PF4_Y44MB_DPG'), 'propane'), 'USD')
    prop_bldg_adder = fill_years(res_us - mb.reindex(res_us.index))
    prop_on = prop_reg.get('ON', pc_gen['Propane'])
    prop_tr_adder = on_prop - prop_on
    # freight (business) recovers HST: Ontario pump price ex HST
    on_prop_fr = pd.Series({y: v / (1 + recoverable_sales_tax('ON', y)) for y, v in on_prop.items()})
    prop_tr_adder_fr = on_prop_fr - prop_on

    # Trade-priced fuels: national series (2025 CAD, full years) and provincial import series
    def nat_trade(e):
        if e in pc_gen and pc_src.get(e, '').startswith('StatCan CIMT'):
            return pc_gen[e]
        s = to_2025(tr[(e, 'CA')], 'CAD')
        if e == 'Heavy Fuel Oil':
            return backcast(s, pc_gen['Heavy Fuel Oil'])
        return fill_years(s)
    trade_nat = {e: nat_trade(e) for e in ['Thermal Coal', 'Metallurgical Coal', 'Coke', 'Petroleum Coke', 'Asphalt',
                                           'Heavy Fuel Oil', 'Lubricants', 'Naphtha Specialties',
                                           'Petrochemical Feedstock', 'Other Non-Energy Products']}
    trade_reg = {}
    for (e, r), s in tr.items():
        if r == 'CA' or e not in trade_nat or len(s) < 15 or \
                e in ('Other Non-Energy Products', 'Petrochemical Feedstock'):   # national only (noisy mix)
            continue
        s25 = to_2025(s, 'CAD')
        k = (s25 / trade_nat[e].reindex(s25.index)).mean()       # missing years: national x mean ratio
        trade_reg[(e, r)] = s25.reindex(YEARS).fillna(trade_nat[e] * k)
    pellets = backcast(to_2025(tr[('Wood pellets', 'CA')], 'CAD'), fill_years(to_2025(tr[('Wood chips', 'CA')], 'CAD')))

    # Liquid non-energy products bought by buildings and transportation: trade value + a distribution margin.
    # Margin = heating oil (light distillate, no road-fuel excise) business price ex GST/HST and carbon minus the
    # heating-oil production cost; median real margin 2000-2024 per province (the yearly series is noisy and
    # partly an exchange-rate artefact). AB = SK, NU = NT (no StatCan heating-oil series).
    lfo_m = {r: (o['business']['total'] - pc_gen['Light Fuel Oil']).median() for (f, r), o in oil.items() if f == 'lfo'}
    lfo_m.setdefault('AB', lfo_m['SK'])
    lfo_m.setdefault('NU', lfo_m['NT'])
    feed_margin = {r: lfo_m.get(r, float(np.median(list(lfo_m.values())))) for r in REGIONS}

    # ---- production cost table ----
    for e, s in pc_gen.items():
        m = (npc.Energy == e) & (npc.Region == 'generic')
        if not m.any():                   # fuels stored by region (hydrogen, biofuels): same value in every region
            m = npc.Energy == e
        if not m.any():
            continue
        npc.loc[m, 'Price'] = npc.loc[m, 'Year'].map(s).values
        npc.loc[m, 'Source'] = pc_src[e]
    for r, s in e_pc.items():
        m = (npc.Energy == 'Electricity') & (npc.Region == r)
        npc.loc[m, 'Price'] = npc.loc[m, 'Year'].map(s).values
        npc.loc[m, 'Source'] = ('Territorial industrial/commercial rate, excl. taxes' if r in ('YT', 'NT', 'NU') else
                                    'Hydro-Quebec large-power (5 MW) price, excl. taxes')
        if r == 'AB':
            npc.loc[m & (npc.Year == 2023), 'Source'] = 'Assumption: 2022 large-power price + 5% (March 2023 pool spike removed)'
    missing = npc[npc.Price.isna()]
    assert missing.empty, f'no production cost for: {sorted(set(missing.Energy))}'
    npc_lookup = {(row.Energy, row.Region, row.Year): row.Price for row in npc.itertuples()}

    def pc_of(table, e, r, y):
        return table.get((e, r, y), table.get((e, 'generic', y), np.nan))

    th_series = {}
    # drop near-zero unit costs (< 5% of the fuel's Canada-wide median that year), e.g. NB uranium in 2008
    # while Point Lepreau was offline for refurbishment; the gap is interpolated
    unit = th.cost / th.gj
    th = th[unit >= 0.05 * unit.groupby([th.fuel, th.year]).transform('median')]
    for (r, f), t in th.groupby(['region', 'fuel']):
        t = t.set_index('year')
        if len(t) >= 3 or f == 'ng':
            th_series[(r, f)] = fill_years(to_2025(t.cost / t.gj, 'CAD'))
    # Natural gas before 2016: hold the 2016 real ADDER (end-use minus commodity) flat.
    # Holding the 2016 multiplier flat was tried first: 2016 AECO was very low, so the
    # 2016 multipliers are large and gave e.g. BC residential ~$64/GJ in 2005.
    # The adder used for 2000-2015 is the 2016-2019 average, so one odd year (e.g. Manitoba
    # industrial 2016, $8/GJ, above its residential price) does not set the whole history.
    # Since adding 25-10-0033 (2000-2015) the held adder only fills years before a province's
    # series starts (NB before 2007, NS before ~2010, NT before 2016): mean of its first 3 years.
    ng_adder, ng_first = {}, {}
    for k, s in ngp.items():
        a = (s - pc_gen['Natural Gas'].reindex(s.index)).reindex(YEARS)
        first = a.first_valid_index()
        a.loc[:first - 1] = a.loc[first:first + 2].mean()
        ng_adder[k], ng_first[k] = a.interpolate().ffill(), first
    # Regions/groups with no gas utility in 25-10-0059. Industrial gas in NL (offshore platforms), NT
    # (Norman Wells) and YT (Kotaneelee) is field gas burned where it is produced: commodity price, no adder.
    # PE has no pipeline: New Brunswick prices. Groups with no CER demand take the nearest market
    # (NL: New Brunswick, YT: Inuvik/NWT, which is also trucked gas) so nothing keeps a current value.
    ng_src = {}
    # Alberta commercial and industrial: StatCan dollars leave out gas bought directly from retailers (volumes
    # reported, no dollars; Alberta does not report the direct-purchase split), so dollars/GJ fall below the
    # commodity price (e.g. industrial 2016-2019).
    # Industrial: the Saskatchewan margin over the commodity (SaskEnergy sells the gas itself).
    ng_adder[('AB', 'Industrial')], ng_first[('AB', 'Industrial')] = ng_adder[('SK', 'Industrial')], ng_first[('SK', 'Industrial')]
    ng_src[('AB', 'Industrial')] = 'Commodity + Saskatchewan margin (AB StatCan dollars exclude retailer-bought gas)'
    # Commercial: delivery + retail margin of 2.5 $/GJ in 2025 (ATCO/Apex delivery for ~1,200 GJ/yr, the
    # average AB commercial customer, plus a retailer fee; set by judgement), moved back to 2016 with the real
    # trend in Apex Utilities Rate 1 (Small General Service) charges at 1,200 GJ/yr (fixed $/day x 365 / 1200 +
    # variable $/GJ, yearly average of apexutilities.ca historical Rate 1 table, nominal), held flat before 2016.
    # The Saskatchewan margin was tried first: right level but jumps year to year (0.4 in 2022, 5.9 in 2015).
    apex_r1 = pd.Series({2016: 2.336, 2017: 2.468, 2018: 2.603, 2019: 2.648, 2020: 2.756, 2021: 2.927,
                         2022: 3.062, 2023: 3.181, 2024: 3.566})
    APEX_2025, AB_COM_MARGIN_2025 = 3.535, 2.5
    ng_adder[('AB', 'Commercial')] = fill_years(to_2025(apex_r1, 'CAD') / APEX_2025 * AB_COM_MARGIN_2025)
    ng_first[('AB', 'Commercial')] = 2016
    ng_src[('AB', 'Commercial')] = 'Commodity + Alberta delivery/retail margin (2.5 $/GJ in 2025, Apex Rate 1 trend)'
    zero = pd.Series(0.0, index=YEARS)
    for r in ('NL', 'NT', 'YT'):
        if (r, 'Industrial') not in ng_adder:
            ng_adder[(r, 'Industrial')] = zero
            ng_src[(r, 'Industrial')] = 'Field gas used where produced: commodity price (no distribution)'
    # Nunavut has no gas demand: same prices as YT and NT (industrial = commodity, other groups = Inuvik).
    ng_adder[('NU', 'Industrial')] = zero
    ng_src[('NU', 'Industrial')] = 'Commodity price, as YT/NT industrial (no Nunavut gas demand)'
    for r, ref, lab in [('PE', 'NB', 'New Brunswick'), ('NL', 'NB', 'New Brunswick'), ('YT', 'NT', 'NWT (Inuvik)'),
                        ('NU', 'NT', 'NWT (Inuvik)')]:
        for gg in ('Residential', 'Commercial', 'Industrial'):
            if (r, gg) not in ng_adder and (ref, gg) in ng_adder:
                ng_adder[(r, gg)] = ng_adder[(ref, gg)]
                ng_src[(r, gg)] = f'StatCan {lab} gas price (no local gas utility)'

    # ---- new end-use prices by sector GROUP: Residential, Commercial, Industrial (all industry),
    # Transportation (passenger + freight) and Electricity generation (the Electricity sector,
    # priced from thermal power plant fuel costs); every CIMS sector takes its group's price ----
    # Diesel at power plants takes the industrial price: thermal-plant diesel costs are small, noisy volumes
    # (e.g. ON 2024 ~$55/GJ, BC ~$29/GJ against ~$32-41/GJ industrial).
    THERMAL = {'Thermal Coal': 'coal', 'Heavy Fuel Oil': 'hfo', 'Light Fuel Oil': 'lfo',
               'Petroleum Coke': 'petcoke', 'Solid Biomass': 'wood', 'Uranium': 'uranium',
               'Natural Gas': 'ng', 'Natural Gas Feedstock': 'ng', 'Renewable Natural Gas': 'ng'}

    FEED_LIQ = ('Asphalt', 'Lubricants', 'Naphtha Specialties', 'Petrochemical Feedstock', 'Other Non-Energy Products')

    BIO = {'Ethanol': ('Gasoline', 'Ethanol'), 'Biodiesel': ('Diesel', 'Biodiesel'),
           'Renewable Diesel': ('Diesel', 'Renewable Diesel'), 'Renewable Gasoline': ('Gasoline', 'Renewable Diesel')}

    def new_price(e, r, g, y):
        """Return (price, source) or (None, None) when no new end-use price exists for group g.
        Transportation Passenger and Transportation Freight share the transportation rules; freight is
        business use, so it recovers GST/HST (and QST as businesses do) on pump-priced fuels."""
        if g.startswith('Transportation'):
            return _new_price(e, r, 'Transportation', y, freight=g.endswith('Freight'))
        return _new_price(e, r, g, y)

    def thermal_price(e, r, y):
        """Thermal power plant fuel cost, or None where there is no usable series (then the industrial price)."""
        if e not in THERMAL or (r, THERMAL[e]) not in th_series:
            return None
        p = th_series[(r, THERMAL[e])][y] * (1.5 if e == 'Renewable Natural Gas' else 1.0)
        # oil fuels at power plants are small volumes (start-up, peakers): implausible unit costs
        # (outside 0.5-2x production cost, e.g. NB/PE light fuel oil ~$3/GJ) use the industrial price
        if THERMAL[e] in ('lfo', 'hfo', 'diesel') and not (0.5 <= p / pc_of(npc_lookup, e, r, y) <= 2.0):
            return None
        return p

    def oil_kind(e, r, g, freight):
        """(oil components, multiplier) for a pump/heating-oil priced fuel, else (None, None)."""
        f = {'Gasoline': 'gasoline', 'Diesel': 'diesel', 'Kerosene': 'diesel', 'Light Fuel Oil': 'lfo'}.get(e)
        if f is None or (f, r) not in oil:
            return None, None
        o = oil[(f, r)]
        if f == 'lfo':
            return (o['household'], 1.0) if g == 'Residential' else (o['business'], 0.9 if g == 'Industrial' else 1.0)
        hh = g == 'Residential' or (g == 'Transportation' and not freight)   # household and passenger pump prices keep GST/HST
        return o['household' if hh else 'business'], 1.0

    def _new_price(e, r, g, y, freight=False):
        if e == 'Waste':                                   # proxy: thermal coal, same group
            p, s = _new_price('Thermal Coal', r, g, y, freight)
            return p, f'Thermal coal price (proxy): {s}'
        if g == 'Electricity':
            p = thermal_price(e, r, y)
            if p is not None:
                return p, f'StatCan thermal plant {THERMAL[e]} cost (2005+, flat before)'
            ip, isrc = new_price(e, r, 'Industrial', y)     # other fuels: the industrial price
            if e in THERMAL and (r, THERMAL[e]) in th_series:
                isrc += f' (thermal-plant {THERMAL[e]} cost outside 0.5-2x production cost)'
            return ip, isrc
        o, k = oil_kind(e, r, g, freight)
        if o is not None:
            if e == 'Light Fuel Oil':
                note = (' (Saskatchewan pre-tax price, AB taxes; AB has no series)' if r == 'AB' else
                        ' (NWT pre-tax price, NU taxes; Nunavut has no series)' if r == 'NU' else '')
                lab = ('StatCan 18-10-0001 household heating fuel' if g == 'Residential' else
                       'StatCan 18-10-0001 heating fuel, business (ex GST/HST)' + (' x 0.9' if k != 1 else ''))
            else:
                note = ' (Yukon pre-tax price, NU taxes; Nunavut has no series)' if r == 'NU' else ''
                lab = 'StatCan 18-10-0001 retail, cities weighted by population'
            return o['total'][y] * k, lab + ', carbon removed' + note
        if e == 'Jet Fuel':
            return pc_of(npc_lookup, e, r, y) * 1.08, 'Jet spot x 1.08 into-plane premium'
        if e in ('Natural Gas', 'Natural Gas Feedstock', 'Renewable Natural Gas'):
            gg = 'Commercial' if g == 'Transportation' else g
            if (r, gg) in ng_adder:
                if (r, gg) in ng_src:
                    src = ng_src[(r, gg)]
                elif y < ng_first[(r, gg)]:
                    src = f'StatCan 25-10-0033/0059 ({ng_first[(r, gg)]}-{ng_first[(r, gg)] + 2} mean adder held flat)'
                else:
                    src = 'StatCan 25-10-0059 dollars/GJ' if y >= 2016 else 'StatCan 25-10-0033 sales unit price'
                ng_price = pc_gen['Natural Gas'][y] + ng_adder[(r, gg)][y]
                if e == 'Renewable Natural Gas':
                    ng_price += pc_gen['Natural Gas'][y] * 0.5
                return ng_price, src
        if e == 'Electricity' and r in e_price:
            gg = 'Commercial' if g == 'Transportation' else g
            if r in ('YT', 'NT'):
                src = 'Territorial rate schedule (2019) x city CPI electricity index'
            elif r == 'NU':
                src = 'QEC Iqaluit rates (residential: full rate, no subsidy)' + (' (2014 value held flat)' if y < 2014 else '')
            else:
                src = ('Hydro-Quebec Apr-1 price comparison' if y >= 2008 else
                       'Hydro-Quebec 2008 x StatCan electricity price index (CPI electricity / power selling price)')
                if r == 'AB' and y == 2023 and gg in AB_2023_OVERRIDE:
                    src = f'Assumption: 2022 price x {AB_2023_OVERRIDE[gg]} (Hydro-Quebec March 2023 pool spike removed)'
            return e_price[r][gg][y], src
        if e in ('Propane', 'LPG'):
            base = prop_reg.get(r, pc_gen['Propane'])[y]
            if g == 'Transportation':
                if r == 'ON':
                    return (on_prop_fr if freight else on_prop)[y], 'Ontario fuel price survey, auto propane' +                         (' ex HST' if freight else '')
                return base + (prop_tr_adder_fr if freight else prop_tr_adder)[y],                     'CER export price + Ontario auto-propane margin' + (' (ex HST)' if freight else '')
            if g == 'Residential':
                return (base + prop_bldg_adder[y]) * (1 + household_sales_tax(r, y, 'propane')), \
                    'CER export price + EIA US residential propane margin, + GST/HST'
            if g == 'Commercial':
                return base + prop_bldg_adder[y], 'CER export price + EIA US residential propane margin'
            return base, 'CER propane export price (province of origin, else Canada)'
        if e == 'Butane':                              # same margins as propane, on the butane export price
            base = pc_gen['Butane'][y]
            if g == 'Transportation':
                return base + (prop_tr_adder_fr if freight else prop_tr_adder)[y],                     'CER butane export price + Ontario auto-propane margin' + (' (ex HST)' if freight else '')
            if g == 'Residential':
                return (base + prop_bldg_adder[y]) * (1 + household_sales_tax(r, y, 'propane')), \
                    'CER butane export price + EIA US residential propane margin, + GST/HST'
            if g == 'Commercial':
                return base + prop_bldg_adder[y], 'CER butane export price + EIA US residential propane margin'
            return base, 'CER butane export price, Canada'
        if e in ('Ethane', 'Refinery Fuel Gas', 'Black Liquor'):
            return pc_of(npc_lookup, e, r, y), 'Multiplier 1 (assumption; produced and used on site)'
        if e == 'SAF':
            p, _ = _new_price('Jet Fuel', r, g, y, freight)
            return p * SAF_JET_MULT, f'Jet fuel end-use price x {SAF_JET_MULT} (assumption)'
        if e in BIO:
            p, _ = _new_price(BIO[e][0], r, g, y, freight)
            if p is None:
                return None, None
            return p * prem[BIO[e][1]][y], f'{BIO[e][0]} end-use price x AFDC {BIO[e][1].lower()} premium'
        if e == 'Hydrogen':
            return pc_gen['Hydrogen'][y] * H2_MULT[g], f'Assumed US${H2_USD_PER_KG:.0f}/kg x {H2_MULT[g]:.2f}'
        if e == 'Thermal Coal':
            rr = 'AB' if r == 'BC' else r                       # BC: no coal plants, use Alberta
            if rr in ('AB', 'SK') and (rr, 'coal') in th_series:
                return th_series[(rr, 'coal')][y], f'StatCan thermal plant coal cost, {rr} (domestic coal)'
        if e in trade_nat:
            if (e, r) in trade_reg:
                p, src = trade_reg[(e, r)][y], 'StatCan CIMT import unit value, province'
            else:
                p, src = trade_nat[e][y], 'StatCan CIMT trade unit value, Canada'
            if e in FEED_LIQ and g in ('Residential', 'Commercial', 'Transportation'):
                p += feed_margin[r]
                src += ' + heating-oil distribution margin'
                if g == 'Residential':
                    p *= 1 + household_sales_tax(r, y, 'other')
                    src += ', + GST/HST'
            return p, src
        if e == 'Solid Biomass':
            if g in ('Residential', 'Commercial'):
                t = household_sales_tax(r, y, 'biomass') if g == 'Residential' else 0.0
                return pellets[y] * (1 + t), 'StatCan CIMT wood pellet export unit value (2012+; earlier = chip trend)'
            if (r, 'wood') in th_series:
                return th_series[(r, 'wood')][y], 'StatCan thermal plant wood cost, province'
            return pc_gen['Solid Biomass'][y], 'StatCan thermal plant wood cost, Canada'
        if e == 'Uranium':
            return pc_gen['Uranium'][y], 'StatCan thermal plant uranium cost, Canada'
        return None, None

    SALES_FUEL = {'Natural Gas': 'ng', 'Natural Gas Feedstock': 'ng', 'Renewable Natural Gas': 'ng',
                  'Electricity': 'elec', 'Propane': 'propane', 'LPG': 'propane', 'Butane': 'propane',
                  'Solid Biomass': 'biomass', **{f: 'other' for f in FEED_LIQ}}

    def split_sales(amount, r, y, fuel):
        """GST and provincial sales tax (provincial part of HST, or QST) inside an amount carrying the full rate."""
        t, g = household_sales_tax(r, y, fuel), _gst(y)
        pre = amount / (1 + t)
        return {'Federal sales tax': g * pre, 'Provincial sales tax': (t - g) * pre}

    def taxes_of(e, r, g, y, price):
        """Taxes inside the end-use price (2025 CAD/GJ), {component: value}."""
        freight = g == 'Transportation Freight'
        gg = 'Transportation' if g.startswith('Transportation') else g
        if e == 'Waste':
            return {}
        if gg == 'Electricity':
            if thermal_price(e, r, y) is not None:
                return {}
            return taxes_of(e, r, 'Industrial', y, price)
        o, k = oil_kind(e, r, gg, freight)
        if o is not None:
            t = {'Federal fuel tax': o['excise'][y], 'Provincial fuel tax': o['fuel_tax'][y] + o['transit'][y],
                 'Federal sales tax': o['gst'][y], 'Provincial sales tax': o['prov_sales'][y]}
            return {c: v * k for c, v in t.items()}
        if e in BIO:                       # fossil fuel taxes x the per-GJ premium (as the price)
            return {c: v * prem[BIO[e][1]][y] for c, v in taxes_of(BIO[e][0], r, g, y, None).items()}
        if e in SALES_FUEL:
            if e in ('Natural Gas', 'Natural Gas Feedstock', 'Renewable Natural Gas') and g == 'Residential':
                if (r, 'Residential') not in ng_adder:
                    return {}
                # the sales tax is on the natural gas part (RNG adds 0.5 x commodity, untaxed here)
                return split_sales(pc_gen['Natural Gas'][y] + ng_adder[(r, 'Residential')][y], r, y, 'ng')
            if g == 'Residential' or (e in ('Propane', 'LPG', 'Butane') and gg == 'Transportation' and not freight):
                # vehicle propane is not home energy: no home-energy rebate rule applies
                return split_sales(price, r, y, SALES_FUEL[e] if g == 'Residential' else 'other')
        return {}

    cm['Group'] = cm.Sector.map(smap).fillna('Industrial')
    cm.loc[cm.Sector == 'Electricity', 'Group'] = 'Electricity'
    tsec = cm.Sector.str.startswith('Transportation ')               # passenger and freight priced separately
    cm.loc[tsec, 'Group'] = cm.loc[tsec, 'Sector']
    grp = cm[['Region', 'Energy', 'Group', 'Year']].drop_duplicates().reset_index(drop=True)
    PST_FUEL = {'Electricity': 'elec', 'Natural Gas': 'ng', 'Renewable Natural Gas': 'ng'}

    def pst_amount(e, r, g, y, price):
        """Provincial sales tax not already in `price` (BC/SK/MB PST or RST, unrecovered QST on business energy),
        2025 CAD/GJ. The Electricity sector group takes the industrial rule where it pays the industrial price."""
        f = PST_FUEL.get(e)
        if f is None:
            return 0.0
        gg = 'Commercial' if g.startswith('Transportation') else g
        if gg == 'Electricity':
            if thermal_price(e, r, y) is not None:
                return 0.0
            gg = 'Industrial'
        rate = provincial_energy_tax(r, y, f, gg)
        if not rate:
            return 0.0
        if f == 'ng' and (r, gg) in ng_adder:          # gas part only (RNG premium untaxed, as for GST/HST)
            base = pc_gen['Natural Gas'][y] + ng_adder[(r, gg)][y]
        else:
            base = price / (1 + household_sales_tax(r, y, f)) if gg == 'Residential' else price
        return rate * base

    rows, crows = [], []
    for row in grp.itertuples(index=False):
        pc_n = pc_of(npc_lookup, row.Energy, row.Region, row.Year)
        p, s = new_price(row.Energy, row.Region, row.Group, row.Year)
        assert p is not None and np.isfinite(p), f'no end-use price: {row}'
        t = taxes_of(row.Energy, row.Region, row.Group, row.Year, p)
        pst = pst_amount(row.Energy, row.Region, row.Group, row.Year, p)
        if pst:
            p += pst
            t = {**t, 'Provincial sales tax': t.get('Provincial sales tax', 0.0) + pst}
            s += ' + provincial sales tax'
        rows.append((p, pc_n, p / pc_n if pc_n else np.nan, s))
        crows.append({'Region': row.Region, 'Energy': row.Energy, 'Group': row.Group, 'Year': row.Year,
                      **{c: t.get(c, 0.0) for c in TAX_COLS}, 'End-use price': p, 'Production cost': pc_n})
    groups = pd.DataFrame(crows)
    grp[['Price', 'PC', 'Multiplier', 'Source']] = pd.DataFrame(rows, index=grp.index)
    assert (groups[TAX_COLS].sum(axis=1) <= groups['End-use price'] + 1e-9).all(), 'taxes above the end-use price'

    # Model-input multipliers: every CIMS sector takes its group's multiplier.
    mult = cm[['Region', 'Energy', 'Sector', 'Group', 'Year']].merge(
        grp[['Region', 'Energy', 'Group', 'Year', 'Multiplier', 'Source']], on=['Region', 'Energy', 'Group', 'Year'])
    return {'prices': npc[['Region', 'Energy', 'Unit', 'Source', 'Year', 'Price']], 'multipliers': mult,
            'groups': groups}


if __name__ == '__main__':
    t = main()
    print({k: len(v) for k, v in t.items()})
