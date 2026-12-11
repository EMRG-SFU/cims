"""
Add NRCan's monthly wholesale (rack) price exports to the combined rack-price CSV.

NRCan publishes monthly average wholesale (rack) prices (cents/L) by city for regular gasoline, diesel and
furnace oil (https://www2.nrcan.gc.ca/eneene/sources/pripri/wholesale_bycity_e.cfm; not the retail page).
price_history.py uses only the Canada average, so a year is three Excel exports: one per fuel, Frequency
"Monthly Average", the year, location CANADA only. For example, diesel 2025:
    wholesale_bycity_e.cfm?priceYear=2025&productID=13&locationID=66&frequency=M
(productID 9 regular gasoline, 13 diesel, 15 furnace oil), then the page's Excel download link. Save them in
data/primary-sources/gov-can/nrcan/rack-prices/ under any name: the fuel and year are read from the export's
title, and any other kind of export (retail, daily, weekly) is refused. An export with more than 20 cities
stops at July.

Reads:  every .xlsx in data/primary-sources/gov-can/nrcan/rack-prices/
Adds to: data/extracted/gov-can/nrcan/rack-prices/rack-price_monthly.csv
        (product, location, month, cents_per_litre). Only prices for a product, city and month not already in the
        file (or there as 0, meaning no data) are added; the prices already there are left as they are, so only
        new years, or the missing months of the last one, need to be downloaded. --overwrite lets the exports
        replace prices already there.

    uv run python -m CIMS.data_processing.source.energy_prices.extract_nrcan_rack_prices

price_history.py estimates any months of the last year that are still missing from StatCan retail prices.
"""
import argparse
import re

import pandas as pd

from CIMS.data_processing.common import paths

IN_DIR = paths.PRIMARY_SOURCES / 'gov-can/nrcan/rack-prices'
OUT_FILE = paths.EXTRACTED / 'gov-can/nrcan/rack-prices/rack-price_monthly.csv'
PRODUCTS = {'regular gasoline': 'regular_gasoline', 'diesel': 'diesel', 'furnace oil': 'furnace_oil'}
TITLE = re.compile(r'Monthly Average Wholesale \(Rack\) Prices for (.+?)\s+in (\d{4})', re.I)
KEY = ['product', 'location', 'month']


def read(f) -> pd.DataFrame:
    """One export: a title, a header row of city names, then one row per month. Raises ValueError if the title
    isn't a monthly wholesale (rack) export for one of PRODUCTS."""
    x = pd.read_excel(f, header=None, engine='openpyxl')
    title = str(x.iloc[0, 0])
    m = TITLE.search(title)
    if not m or m.group(1).strip().lower() not in PRODUCTS:
        raise ValueError(f'not a monthly wholesale (rack) export for {", ".join(PRODUCTS)}: "{title}"')
    product, year = PRODUCTS[m.group(1).strip().lower()], m.group(2)
    d = x.iloc[2:].copy()
    d.columns = ['month'] + x.iloc[1].tolist()[1:]
    d['month'] = pd.to_datetime(d.month, errors='coerce')
    d = d[d.month.notna()]
    long = d.melt(id_vars='month', var_name='location', value_name='cents_per_litre')
    long['cents_per_litre'] = pd.to_numeric(long.cents_per_litre, errors='coerce')
    long = long[(long.cents_per_litre > 0) & long.location.notna()]     # zero means no data
    long['product'] = product
    long['month'] = long.month.dt.strftime('%Y-%m')
    wrong_year = long[long.month.str[:4] != year]
    if len(wrong_year):
        raise ValueError(f'months outside {year} in an export titled {year}: {sorted(wrong_year.month.unique())}')
    return long[KEY + ['cents_per_litre']]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--overwrite', action='store_true', help='let the exports replace prices already in the file')
    args = ap.parse_args()
    new = []
    for f in sorted(IN_DIR.glob('*.xlsx')):
        try:
            d = read(f)
        except ValueError as e:
            print(f'  skipped {f.name}: {e}')
            continue
        months = sorted(d.month.unique())
        print(f'  {f.name}: {d["product"].iat[0] if len(d) else ""} {len(d)} prices',
              f'({months[0]} to {months[-1]})' if months else '', flush=True)
        new.append(d)
    if not new:
        print(f'no exports in {IN_DIR}')
        return

    old = pd.read_csv(OUT_FILE) if OUT_FILE.exists() else pd.DataFrame(columns=KEY + ['cents_per_litre'])
    new = pd.concat(new).drop_duplicates(KEY, keep='last')
    has_price = old[old.cents_per_litre > 0]
    if args.overwrite:
        keep_old = old.merge(new[KEY], on=KEY, how='left', indicator=True)
    else:   # add only what the file lacks: no row, or a 0 (no data)
        new = new.merge(has_price[KEY], on=KEY, how='left', indicator=True)
        new = new[new._merge == 'left_only'].drop(columns='_merge')
        keep_old = old.merge(new[KEY], on=KEY, how='left', indicator=True)
    keep_old = keep_old[keep_old._merge == 'left_only'].drop(columns='_merge')
    print(f'{len(new)} prices to add or replace')
    if new.empty:
        return
    out = pd.concat([keep_old, new]).sort_values(KEY)
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_FILE, index=False)
    print(f'wrote {len(out)} prices ({len(out) - len(old):+d} rows) to {OUT_FILE}')


if __name__ == '__main__':
    main()
