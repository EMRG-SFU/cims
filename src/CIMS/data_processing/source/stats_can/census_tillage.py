"""
Census of Agriculture tillage shares by province.

Source
------
Statistics Canada Table 32-10-0162-01, "Land inputs and tillage and seeding
practices, Census of Agriculture historical data" (raw CSV download), saved at
raw_data/stats_can/tillage/3210016201-eng.csv.
https://www150.statcan.gc.ca/t1/tbl1/en/tv.action?pid=3210016201

Each practice's share = its acres / 'Total land prepared for seeding' (as
StatCan recommends).  Census years (2001, 2006, 2011, 2016, 2021) are
interpolated linearly to annual values.

Used by
-------
agriculture_model_inputs.py   year-by-year scaling of tillage N2O factors
agriculture_calibration.py    calibration_market_share_total targets for FIC fitting
"""

import csv

import polars as pl

from CIMS.data_processing.utils.controls_conversions import BASE_PATH

CENSUS_TILLAGE_FILE = BASE_PATH / 'raw_data/stats_can/tillage/3210016201-eng.csv'
CENSUS_SOURCE = 'StatCan Table 32-10-0162-01'

# Census row label (start of) -> tillage tech in fixed data
CENSUS_TILLAGE_ROWS = {
    'Tillage incorporating most of the crop residue': 'Conventional Tillage',
    'Tillage retaining most of the crop residue':     'Minimal Tillage',
    'No-till seeding or zero-till seeding':           'Zero Tillage',
}
CENSUS_TOTAL_ROW = 'Total land prepared for seeding'
CENSUS_GEO = {
    'Canada': 'CAN', 'Newfoundland and Labrador': 'NL', 'Prince Edward Island': 'PE',
    'Nova Scotia': 'NS', 'New Brunswick': 'NB', 'Quebec': 'QC', 'Ontario': 'ON',
    'Manitoba': 'MB', 'Saskatchewan': 'SK', 'Alberta': 'AB', 'British Columbia': 'BC',
}
TILLAGE_TECHS = list(CENSUS_TILLAGE_ROWS.values())
TERRITORIES = ['NT', 'NU', 'YT']


def read_census_acres() -> pl.DataFrame:
    """Acres by Region, Census Year and practice (Technology, plus 'Total')."""
    if not CENSUS_TILLAGE_FILE.exists():
        raise FileNotFoundError(f'Census tillage file not found: {CENSUS_TILLAGE_FILE}')
    rows = list(csv.reader(CENSUS_TILLAGE_FILE.read_text(encoding='utf-8-sig').splitlines()))
    hdr = next(i for i, r in enumerate(rows) if len(r) > 1 and r[1] == 'Geography')
    geo, yrs = rows[hdr], rows[hdr + 1]
    cols, cur = [], None
    for i in range(2, len(yrs)):
        if i < len(geo) and geo[i]:
            cur = geo[i]
        if cur in CENSUS_GEO and yrs[i].isdigit():
            cols.append((i, CENSUS_GEO[cur], int(yrs[i])))

    acres, label = [], None
    wanted = {**CENSUS_TILLAGE_ROWS, CENSUS_TOTAL_ROW: 'Total'}
    for r in rows[hdr + 2:]:
        if not r:
            continue
        if r[0]:
            label = next((v for k, v in wanted.items() if r[0].startswith(k)), None)
        if label and len(r) > 1 and r[1] == 'Acres':
            acres += [{'Region': reg, 'Year': y, 'Technology': label,
                       'acres': float(r[i].replace(',', ''))} for i, reg, y in cols]
    a = pl.DataFrame(acres)
    found = set(a['Technology'].unique()) if not a.is_empty() else set()
    missing = set(wanted.values()) - found
    if missing:
        raise ValueError(f'Could not read {sorted(missing)} acres from {CENSUS_TILLAGE_FILE.name}')
    return a


def census_tillage_shares(year_start: int, year_end: int,
                          territories_as_canada: bool = True) -> pl.DataFrame:
    """Annual tillage shares: Region, Year, Technology, share.

    Linear between Census years; years before the first Census use the first,
    years after the last are held at the last.  With territories_as_canada,
    NT, NU and YT (no Census data) get Canada's shares.
    """
    a = read_census_acres()
    shares = (a.filter(pl.col('Technology') != 'Total')
               .join(a.filter(pl.col('Technology') == 'Total').select('Region', 'Year', total='acres'),
                     on=['Region', 'Year'])
               .with_columns(share=pl.col('acres') / pl.col('total')))

    years = pl.DataFrame({'Year': list(range(year_start, year_end + 1))})
    annual = []
    for (reg, tech), g in shares.group_by(['Region', 'Technology']):
        annual.append(
            years.join(g.select('Year', 'share'), on='Year', how='left')
            .with_columns(pl.col('share').interpolate())
            .with_columns(pl.col('share').fill_null(strategy='backward').fill_null(strategy='forward'))
            .with_columns(Region=pl.lit(reg), Technology=pl.lit(tech))
        )
    annual = pl.concat(annual).select('Region', 'Year', 'Technology', 'share')
    if territories_as_canada:
        can = annual.filter(pl.col('Region') == 'CAN')
        annual = pl.concat([annual] + [can.with_columns(Region=pl.lit(t)) for t in TERRITORIES])
    return annual.sort('Region', 'Year', 'Technology')


def last_census_year() -> int:
    return int(read_census_acres()['Year'].max())
