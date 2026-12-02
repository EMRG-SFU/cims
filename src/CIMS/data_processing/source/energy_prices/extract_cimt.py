"""
Keep the energy products from StatCan's Canadian International Merchandise Trade (CIMT) bulk files.

StatCan publishes one zip per year and flow (71-607-x, "CIMT-CICM_Imp_<year>.zip" for imports by 10-digit HS code,
"CIMT-CICM_Dom_Exp_<year>.zip" for domestic exports by 8-digit HS code), monthly by province and country. Download
them into data/primary-sources/gov-can/statcan/cimt/. This script keeps the energy HS codes (PREFIXES) and sums
each year by HS code x province x unit, which is what price_history.py needs for unit values (CAD per unit).

Reads:  data/primary-sources/gov-can/statcan/cimt/CIMT-CICM_{Imp,Dom_Exp}_<year>.zip
Writes: data/extracted/gov-can/statcan/cimt/cimt_imp_<year>.csv and cimt_exp_<year>.csv
        (year, flow, hs, province, unit, value_cad, quantity), only for years and flows not already written;
        existing files are left as they are. --overwrite rewrites the ones it has zips for.

The zips are several hundred MB each; they can be deleted once the year's CSVs are written.

    uv run python -m CIMS.data_processing.source.energy_prices.extract_cimt
"""
import argparse
import csv
import io
import re
import zipfile
from collections import defaultdict
from pathlib import Path

from CIMS.data_processing.common import paths

IN_DIR = paths.PRIMARY_SOURCES / 'gov-can/statcan/cimt'
OUT_DIR = paths.EXTRACTED / 'gov-can/statcan/cimt'
FLOWS = {'imp': 'imp', 'dom_exp': 'exp'}
# energy HS codes: chapter 27 (fuels, electricity), ethanol, hydrogen, uranium, ethylene/propylene,
# lubricating preparations, biodiesel, wood fuel and charcoal
PREFIXES = ('27', '2207', '2804', '2844', '2901', '2902', '3403', '3826', '4401', '4402')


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
                hs = row[ihs]
                if not hs.startswith(PREFIXES):
                    continue
                a = agg[(hs, row[ipr], row[iu] if iu is not None else '')]
                a[0] += float(row[iv] or 0)
                if iq is not None and row[iq]:
                    a[1] += float(row[iq])
    if months and len(months) != 12:
        print(f'  warning: {name} has {len(months)} months, not 12')
    print(f'  {year} {flow}: {len(agg)} rows from {name}', flush=True)
    return [[year, flow, hs, pr, un, round(v), q] for (hs, pr, un), (v, q) in sorted(agg.items())]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--overwrite', action='store_true', help='rewrite years already written')
    args = ap.parse_args()
    zips = sorted(IN_DIR.glob('CIMT-CICM_*_*.zip'))
    if not zips:
        print(f'no CIMT zips in {IN_DIR}')
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for z in zips:
        m = re.fullmatch(r'CIMT-CICM_(Imp|Dom_Exp)_(\d{4})\.zip', z.name, re.I)
        if not m:
            print(f'  skipped {z.name} (expected CIMT-CICM_Imp_<year>.zip or CIMT-CICM_Dom_Exp_<year>.zip)')
            continue
        flow, year = FLOWS[m.group(1).lower()], int(m.group(2))
        target = OUT_DIR / f'cimt_{flow}_{year}.csv'
        if target.exists() and not args.overwrite:
            print(f'  {year} {flow}: already in {OUT_DIR.name}/, left as is')
            continue
        rows = summarize(z, year, flow)
        with open(target, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['year', 'flow', 'hs', 'province', 'unit', 'value_cad', 'quantity'])
            w.writerows(rows)
    print('done:', OUT_DIR)


if __name__ == '__main__':
    main()
