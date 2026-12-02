"""
Add NRCan's monthly wholesale (rack) price exports to the combined rack-price CSV.

NRCan publishes average monthly rack prices (cents/L) by city for furnace oil, diesel and regular gasoline
(https://www2.nrcan.gc.ca/eneene/sources/pripri/wholesale_bycity_e.cfm). Export each product and year to Excel,
monthly, with at most 20 cities per export (with more, the export stops at July), and save the files in
data/primary-sources/gov-can/nrcan/rack-prices/ with a name starting with the product:
furnace_oil_<year>_<n>.xlsx, diesel_<year>_<n>.xlsx, regular_gasoline_<year>_<n>.xlsx.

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

import pandas as pd

from CIMS.data_processing.common import paths

IN_DIR = paths.PRIMARY_SOURCES / 'gov-can/nrcan/rack-prices'
OUT_FILE = paths.EXTRACTED / 'gov-can/nrcan/rack-prices/rack-price_monthly.csv'
PRODUCTS = ('furnace_oil', 'diesel', 'regular_gasoline')
KEY = ['product', 'location', 'month']


def read(f, product: str) -> pd.DataFrame:
    """One export: a header row of city names, then one row per month."""
    x = pd.read_excel(f, header=None, engine='openpyxl')
    d = x.iloc[2:].copy()
    d.columns = ['month'] + x.iloc[1].tolist()[1:]
    d = d[pd.to_datetime(d.month, errors='coerce').notna()]
    long = d.melt(id_vars='month', var_name='location', value_name='cents_per_litre')
    long['cents_per_litre'] = pd.to_numeric(long.cents_per_litre, errors='coerce')
    long = long[long.cents_per_litre > 0]     # zero means no data
    long['product'] = product
    long['month'] = pd.to_datetime(long.month).dt.strftime('%Y-%m')
    return long[KEY + ['cents_per_litre']]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--overwrite', action='store_true', help='let the exports replace prices already in the file')
    args = ap.parse_args()
    new = []
    for f in sorted(IN_DIR.glob('*.xlsx')):
        product = next((p for p in PRODUCTS if f.name.lower().startswith(p)), None)
        if product is None:
            print(f'  skipped {f.name} (name must start with one of {", ".join(PRODUCTS)})')
            continue
        d = read(f, product)
        months = sorted(d.month.unique())
        print(f'  {f.name}: {len(d)} prices', f'({months[0]} to {months[-1]})' if months else '', flush=True)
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
