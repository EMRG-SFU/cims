"""
Keep the energy products from StatCan's Canadian International Merchandise Trade (CIMT) bulk files.

StatCan publishes one zip per year and flow (71-607-x, "CIMT-CICM_Imp_<year>.zip" for imports by 10-digit HS code,
"CIMT-CICM_Dom_Exp_<year>.zip" for domestic exports by 8-digit HS code), monthly by province and country. Download
them into data/primary-sources/gov-can/statcan/cimt/. This script keeps only the HS codes and units that
price_history.py prices (its CIMT_FUELS table) and sums each year by HS code x province x unit, which is what
price_history.py needs for unit values (CAD per unit).

Reads:  data/primary-sources/gov-can/statcan/cimt/CIMT-CICM_{Imp,Dom_Exp}_<year>.zip
Adds to: data/extracted/gov-can/statcan/cimt/cimt_energy-trade.csv
        (year, flow, hs, province, unit, value_cad, quantity; all years, imports and exports), only the years
        and flows not already in it; the rows already there are left as they are. --overwrite replaces the
        years and flows it has zips for.

The zips are several hundred MB each; they can be deleted once the year is added.

    uv run python -m CIMS.data_processing.source.energy_prices.extract_cimt
"""
import argparse
import csv
import io
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import pandas as pd

from CIMS.data_processing.common import paths
from CIMS.data_processing.source.energy_prices.price_history import CIMT_FUELS

IN_DIR = paths.PRIMARY_SOURCES / 'gov-can/statcan/cimt'
OUT_FILE = paths.EXTRACTED / 'gov-can/statcan/cimt/cimt_energy-trade.csv'
COLUMNS = ['year', 'flow', 'hs', 'province', 'unit', 'value_cad', 'quantity']
FLOWS = {'imp': 'imp', 'dom_exp': 'exp'}
# The HS codes kept: those price_history.CIMT_FUELS prices, by flow and quantity unit. A fuel added there
# needs every year extracted again (run with --overwrite and every year's zips).
KEEP = [(flow, tuple(codes), unit) for imp, exp, unit, _ in CIMT_FUELS.values()
        for flow, codes in (('imp', imp), ('exp', exp)) if codes]


def kept(flow: str, hs: str, unit: str) -> bool:
    return any(flow == f and hs.startswith(codes) and unit == u for f, codes, u in KEEP)


def full_year_file(zf: zipfile.ZipFile) -> str:
    """The detailed CSV (its header names HS10 or HS8), preferring the December file, which holds the year."""
    found = []
    for n in zf.namelist():
        if n.lower().endswith('.csv'):
            with zf.open(n) as f:
                head = f.readline().decode('utf-8-sig', 'replace')
            if 'HS10' in head or 'HS8' in head:
                found.append(n)
    if not found:
        raise ValueError(f'no HS10/HS8 file in {zf.filename}')
    december = [n for n in found if re.search(r'12N\.csv$', n, re.I)]
    return (december or found)[-1]


def summarize(zip_path: Path, year: int, flow: str) -> list[list]:
    agg = defaultdict(lambda: [0.0, 0.0])
    months = set()
    with zipfile.ZipFile(zip_path) as zf:
        name = full_year_file(zf)
        with zf.open(name) as f:
            rd = csv.reader(io.TextIOWrapper(f, encoding='utf-8-sig', errors='replace'))
            hdr = next(rd)
            cols = {h.split('/')[0].strip(): i for i, h in enumerate(hdr)}
            ihs = cols.get('HS10', cols.get('HS8'))
            ipr, iv, iq, iu = cols['Province'], cols['Value'], cols.get('Quantity'), cols.get('Unit of Measure')
            iym = cols.get('YearMonth')
            for row in rd:
                if iym is not None:
                    months.add(row[iym])
                hs, unit = row[ihs], row[iu] if iu is not None else ''
                if not kept(flow, hs, unit):
                    continue
                a = agg[(hs, row[ipr], unit)]
                a[0] += float(row[iv] or 0)
                if iq is not None and row[iq]:
                    a[1] += float(row[iq])
    if months and len(months) != 12:
        print(f'  warning: {name} has {len(months)} months, not 12')
    print(f'  {year} {flow}: {len(agg)} rows from {name}', flush=True)
    return [[year, flow, hs, pr, un, round(v), q] for (hs, pr, un), (v, q) in sorted(agg.items())]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--overwrite', action='store_true', help='replace years already in the file')
    args = ap.parse_args()
    zips = sorted(IN_DIR.glob('CIMT-CICM_*_*.zip'))
    if not zips:
        print(f'no CIMT zips in {IN_DIR}')
        return
    old = (pd.read_csv(OUT_FILE, dtype={'hs': str, 'province': str, 'unit': str}) if OUT_FILE.exists()
           else pd.DataFrame(columns=COLUMNS))
    done = set(zip(old.year.astype(int), old.flow))
    new = []
    for z in zips:
        m = re.fullmatch(r'CIMT-CICM_(Imp|Dom_Exp)_(\d{4})\.zip', z.name, re.I)
        if not m:
            print(f'  skipped {z.name} (expected CIMT-CICM_Imp_<year>.zip or CIMT-CICM_Dom_Exp_<year>.zip)')
            continue
        flow, year = FLOWS[m.group(1).lower()], int(m.group(2))
        if (year, flow) in done and not args.overwrite:
            print(f'  {year} {flow}: already in {OUT_FILE.name}, left as is')
            continue
        new.append(pd.DataFrame(summarize(z, year, flow), columns=COLUMNS))
    if not new:
        return
    new = pd.concat(new)
    replaced = set(zip(new.year, new.flow))
    keep = old[[(y, f) not in replaced for y, f in zip(old.year.astype(int), old.flow)]]
    out = pd.concat([keep, new]).sort_values(['year', 'flow', 'hs', 'province', 'unit'])
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_FILE, index=False)
    print(f'added {sorted(replaced)} to {OUT_FILE}')


if __name__ == '__main__':
    main()
