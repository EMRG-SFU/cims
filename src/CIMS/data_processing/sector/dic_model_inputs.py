"""
DIC Pipeline — Model Inputs

Flattens all DIC fixed-data CSVs from wide (2000–2050 year columns)
to long format and writes one output CSV per input file.

Sources
-------
Fixed DIC parameters
    extracted/legacy/fixed-data/dic/DIC_{region}.csv
    One file per Canadian province/territory.

Output columns
--------------
Branch, Type, Region, Sector, Service, Technology, Parameter,
Context, Sub_Context, Target, Source, Unit, Year, Value
"""

import tempfile
from pathlib import Path

import polars as pl

# ── path setup ────────────────────────────────────────────────────────────────
import CIMS.data_processing.utils.flatten_fixed_data as _flatten_mod

from CIMS.data_processing.common import paths
from CIMS.data_processing.utils.controls_conversions import DATA_START, PROJECTION_END, LAST_DATA_YEAR
from CIMS.data_processing.utils.currency import write_model_csv
from CIMS.data_processing.utils.techdb_steam import drop_replaced_steam_rows
from CIMS.data_processing.model.structure import drop_retired_rows

# ── configuration ─────────────────────────────────────────────────────────────
FIXED_INPUT_DIR = paths.FIXED_DATA / 'dic'
OUTPUT_DIR      = paths.MODEL_COST / 'declining-intangible-cost'


# Passenger air techs sit in a '.Aircraft' child of each air mode node
# (transportation_passenger_model_inputs._split_air_nodes); their DIC rows follow them.
_AIR_MODE_NODE = r'\.Transportation Passenger\.Mode\.(Intercity|International) Air$'


def _move_air_techs_to_aircraft(df: pl.DataFrame) -> pl.DataFrame:
    is_air_tech = pl.col('Branch').str.contains(_AIR_MODE_NODE) & (pl.col('Technology').fill_null('') != '')
    return df.with_columns(
        pl.when(is_air_tech).then(pl.col('Branch') + '.Aircraft').otherwise(pl.col('Branch')).alias('Branch'),
        pl.when(is_air_tech).then(pl.col('Service') + ' Aircraft').otherwise(pl.col('Service')).alias('Service'),
    )


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    """Flatten all DIC fixed CSVs and write outputs to model/cost/declining-intangible-cost."""
    print('=' * 60)
    print('DIC MODEL INPUTS')
    print('=' * 60)

    print('\nFlattening DIC fixed data...')
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        _flatten_mod.main(
            input_folder=FIXED_INPUT_DIR,
            output_folder=tmp_path,
            year_min=DATA_START,
            year_max=LAST_DATA_YEAR['cer'],
            target_start=DATA_START,
            target_end=PROJECTION_END,
            target_step=1,
        )
        output_files = sorted(tmp_path.rglob('*.csv'))
        total_rows = 0
        for f in output_files:
            dest = OUTPUT_DIR / f"declining-intangible-cost_{paths.region_file_code(f.stem.split('_', 1)[1])}.csv"   # the model file name (conventions §1)
            df = drop_retired_rows(_move_air_techs_to_aircraft(drop_replaced_steam_rows(pl.read_csv(f, infer_schema_length=0))), 'dic')
            total_rows += len(df)
            write_model_csv(df, dest)
            print(f'  Wrote {len(df):,} rows -> {dest.name}')

    print(f'\nDIC model inputs complete')
    print(f'   Total rows: {total_rows:,}')
    print(f'   Files:      {len(output_files)}')


if __name__ == '__main__':
    main()
