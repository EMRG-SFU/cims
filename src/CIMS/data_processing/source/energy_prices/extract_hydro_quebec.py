"""
Transcribe Hydro-Québec's "Comparison of Electricity Prices" PDFs into one CSV.

Each yearly edition (rates in force on April 1) has a table of average prices excluding taxes, in ¢/kWh, for
12 Canadian cities at 7 consumption profiles. This script finds that table in every PDF and writes it as is.
Where an edition has only the monthly bills table, each bill is divided by the profile's kWh.

Reads:  data/primary-sources/gov-qc/hydro-quebec/electricity-price-comparison/hq<year>.pdf
Adds to: data/extracted/gov-qc/hydro-quebec/electricity-price-comparison/average-price_excl-tax_cents-per-kwh.csv
        (price_history.py reads it). Only years not already in the file are added; the rows already there are
        left as they are. --overwrite replaces the years it finds PDFs for.

To add a year: save the new edition as hq<year>.pdf (hydroquebec.com > Comparison of Electricity Prices),
run this script, and check that the new year prints 12 cities. If it prints NOT FOUND, the layout changed:
adjust the patterns below, or add the year's 12 rows by hand.

    uv sync --extra extraction       # once: installs pdfplumber
    uv run python -m CIMS.data_processing.source.energy_prices.extract_hydro_quebec
"""
import argparse
import re

import pandas as pd

from CIMS.data_processing.common import paths

PDF_DIR = paths.PRIMARY_SOURCES / 'gov-qc/hydro-quebec/electricity-price-comparison'
OUT_FILE = paths.EXTRACTED / 'gov-qc/hydro-quebec/electricity-price-comparison/average-price_excl-tax_cents-per-kwh.csv'

# The table's 7 columns: residential 1,000 kWh/month, then the business profiles (power demand, monthly use).
COLS = ['res_1000kWh', 'small_40kW_10MWh', 'med_500kW_100MWh', 'med_1000kW_400MWh', 'med_2500kW_1170MWh',
        'large_5000kW_3060MWh', 'large_50000kW_30600MWh']
KWH = [1000, 10000, 100000, 400000, 1170000, 3060000, 30600000]   # monthly kWh, to turn a bill into ¢/kWh
TABLES = {'avg': r'average prices on april 1', 'bill': r'monthly bills on april 1'}
MIN_CITIES = 11


def canadian_rows(text: str, year: int, page: int, kind: str) -> list[dict]:
    """The Canadian cities section of one page's table, as rows in ¢/kWh."""
    can = re.split(r'Canadian [Cc]ities', text)[1]
    can = re.split(r'[Aa]merican [Cc]ities', can)[0]
    rows = []
    for line in can.strip().split('\n'):
        m = re.match(r"(.+?)[,.] ([A-Z]{2})\d?\s+([\d.,\s]+)$", line.strip())
        if not m:
            continue
        v = [float(x.replace(',', '')) for x in m.group(3).split()]
        if len(v) != len(COLS):
            continue
        if kind == 'bill':
            v = [round(b / k * 100, 2) for b, k in zip(v, KWH)]
        city = m.group(1).replace('’', "'")
        rows.append(dict(year=year, city=city, region=m.group(2), page=page, source=kind, **dict(zip(COLS, v))))
    return rows


def extract(pdf) -> list[dict]:
    """The year's table: average prices if the edition has them, else monthly bills converted to ¢/kWh."""
    import pdfplumber   # optional dependency (uv sync --extra extraction)

    year = int(pdf.stem[2:])
    with pdfplumber.open(pdf) as p:
        pages = [(i + 1, pg.extract_text() or '') for i, pg in enumerate(p.pages)]
    for kind, pattern in TABLES.items():
        for page, text in pages:
            if re.search(pattern, text, re.I) and re.search(r'excluding taxes', text, re.I) and 'Canadian' in text:
                rows = canadian_rows(text, year, page, kind)
                if len(rows) >= MIN_CITIES:
                    return rows
    return []


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--overwrite', action='store_true', help='replace years already in the file')
    args = ap.parse_args()

    old = pd.read_csv(OUT_FILE, encoding='utf-8') if OUT_FILE.exists() else pd.DataFrame(columns=['year'])
    done = set(old.year.astype(int))
    pdfs = [p for p in sorted(PDF_DIR.glob('hq20*.pdf')) if args.overwrite or int(p.stem[2:]) not in done]
    if not pdfs:
        print(f'nothing to add: no hq<year>.pdf in {PDF_DIR} for a year not already in {OUT_FILE.name}')
        return
    new = []
    for pdf in pdfs:
        got = extract(pdf)
        print(pdf.stem[2:], f'{len(got)} cities ({got[0]["source"]})' if got else 'NOT FOUND (nothing added)')
        new += got
    if not new:
        return
    new = pd.DataFrame(new)
    out = pd.concat([old[~old.year.isin(new.year)], new]).sort_values(['year', 'region', 'city'])
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_FILE, index=False, encoding='utf-8')
    print(f'added {sorted(int(y) for y in new.year.unique())} to {OUT_FILE}')


if __name__ == '__main__':
    main()
