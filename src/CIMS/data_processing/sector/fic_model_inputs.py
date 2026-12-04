"""
FIC Pipeline — Model Inputs

Flattens fixed incremental cost (FIC) data into CIMS-formatted CSVs
(one per region).

Sources
-------
Fixed structural parameters
    extracted/legacy/fixed-data/fic/fic_{region}.csv
    Flattened from wide (2000–2050 year columns) to long format.
    Each region has its own file; FIXED_TEMPLATE maps 1:1.

Output columns
--------------
Branch, Type, Region, Sector, Service, Technology, Parameter,
Context, Sub_Context, Target, Source, Unit, Year, Value
"""


import polars as pl

# ── path setup ─────────────────────────────────────────────────────────────────
from CIMS.data_processing.utils.flatten_fixed_data import read_fixed_data_file

from CIMS.data_processing.common import paths
from CIMS.data_processing.utils.currency import write_model_csv
from CIMS.data_processing.utils.collapse_constant_years import collapse_constant_years
from CIMS.data_processing.utils.techdb_steam import drop_replaced_steam_rows
from CIMS.data_processing.model.structure import drop_retired_rows

# ── configuration ──────────────────────────────────────────────────────────────
FIXED_INPUT_DIR = paths.FIXED_DATA / 'fic'
OUTPUT_DIR      = paths.MODEL_COST / 'fixed-intangible-cost'

OUTPUT_COLS = [
    'Branch', 'Type', 'Region', 'Sector', 'Service', 'Technology',
    'Parameter', 'Context', 'Sub_Context', 'Target', 'Source', 'Unit',
    'Year', 'Value',
]

FIXED_TEMPLATE: dict[str, str] = {
    'AB': 'AB', 'BC': 'BC', 'MB': 'MB', 'NB': 'NB', 'NL': 'NL',
    'NS': 'NS', 'NT': 'NT', 'NU': 'NU', 'ON': 'ON', 'PE': 'PE',
    'QC': 'QC', 'SK': 'SK', 'YT': 'YT',
}

# Commercial lighting is a single Commercial.Buildings.Lighting node now (commercial.py
# replaced the General Area / Service Lighting / High Bay split), but the FIC fixed data
# still has rows for the old sub-nodes. Loading them creates nodes with no competition
# type or technology declarations, which fails validate_files().
REMOVED_COMMERCIAL_LIGHTING = ('General Area', 'Service Lighting', 'High Bay')


def drop_removed_lighting_rows(df: pl.DataFrame) -> pl.DataFrame:
    """Drop FIC rows for the old Commercial.Buildings.Lighting sub-nodes."""
    pattern = r'\.Commercial\.Buildings\.Lighting\.(' + '|'.join(REMOVED_COMMERCIAL_LIGHTING) + r')$'
    return df.filter(~pl.col('Branch').str.contains(pattern))

# ── main ───────────────────────────────────────────────────────────────────────

def main() -> dict[str, pl.DataFrame]:
    """Flatten FIC fixed data and write one CSV per region."""
    print('=' * 60)
    print('FIC MODEL INPUTS')
    print('=' * 60)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results: dict[str, pl.DataFrame] = {}

    for region, template in sorted(FIXED_TEMPLATE.items()):
        fixed_path = FIXED_INPUT_DIR / f'fic_{template.lower()}.csv'
        if not fixed_path.exists():
            print(f'  ⚠  Skipping {region} — fixed data not found: {fixed_path.name}')
            continue

        try:
            print(f'\n{region}:')
            print('  Flattening fixed data...')
            output = drop_retired_rows(drop_replaced_steam_rows(read_fixed_data_file(fixed_path).select(OUTPUT_COLS)), 'fic')
            output = drop_removed_lighting_rows(output)

            out_path = OUTPUT_DIR / f'fixed-intangible-cost_{paths.region_file_code(region)}.csv'
            output = collapse_constant_years(output)
            write_model_csv(output, str(out_path))
            print(f'  Wrote {len(output):,} rows → {out_path.name}')
            results[region] = output

        except Exception as exc:
            print(f'  ERROR: {exc}')
            import traceback
            traceback.print_exc()

    print('\n' + '=' * 60)
    print('SUMMARY')
    print('=' * 60)
    print(f'Regions complete: {len(results)}/{len(FIXED_TEMPLATE)}')
    print(f'Output directory: {OUTPUT_DIR}')
    print('=' * 60)

    return results


if __name__ == '__main__':
    main()
