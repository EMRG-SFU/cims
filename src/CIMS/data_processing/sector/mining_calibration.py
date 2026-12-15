"""
Extract mining calibration data and save to CIMS-formatted CSV files.

Sources
-------
Emissions  (calibration_emissions_total from crosswalk; calibration_emissions_by_type from nir_to_cims)
    nir_crosswalk_tables_cims.py  → total tCO2e per mining CIMS branch
                                    5-year intervals (2000–2020);
                                    abbreviation regions (AB, BC, …)
    nir_to_cims.py                → per-gas kt per mining CIMS branch,
                                    annual resolution (2000–latest NIR year);
                                    summed to tCO2e using AR5 GWP100 factors;
                                    full province names mapped to abbreviations

Energy demand  (calibration_quantity_requested)
    cer_resd_demand.py            → energy demand in PJ by fuel and CIMS node;
                                    abbreviation regions

Output columns
--------------
Branch, Type, Region, Sector, Service, Technology, Parameter,
Context, Sub_Context, Target, Source, Unit, Year, Value
"""

from pathlib import Path

import polars as pl

# ── path setup ────────────────────────────────────────────────────────────────


import CIMS.data_processing.source.eccc.nir.nir_crosswalk_tables_cims as _crosswalk_mod
import CIMS.data_processing.source.eccc.nir.nir_to_cims as _nir_mod
import CIMS.data_processing.source.cer.cer_resd_demand as _cer_mod
from CIMS.data_processing.common import paths
from CIMS.data_processing.utils.controls_conversions import load_sector_regions, filter_excluded_branches
from CIMS.data_processing.utils.calibration_helpers import (
    OUTPUT_COLS,
    build_cer_energy,
    build_crosswalk_emissions,
    build_nir_emissions,
)
from CIMS.data_processing.utils.output_builder import write_per_region_csvs
from CIMS.data_processing.model import structure as _structure

# ── configuration ─────────────────────────────────────────────────────────────
OUTPUT_DIR = paths.CALIBRATION_TARGETS / 'mining'
ESTIMATED_DIR = paths.CALIBRATION_ESTIMATED / 'mining'

SECTOR_NAME = 'Mining'


# ── hierarchy (Phase 3a mining plan, 2026-12-09) ───────────────────────────────

def _to_hierarchy(output: pl.DataFrame) -> pl.DataFrame:
    """Rename the sector-head targets onto mining. Mining has no data share targets at its
    technology nodes (M12): the route splits are activity, and the derived and judged
    shares go to the estimated folder."""
    from CIMS.data_processing.sector import mining_hierarchy as h
    parts = []
    for region in output['Region'].unique().sort().to_list():
        m = _structure.rename_map(region)
        part = output.filter((pl.col('Region') == region) & (pl.col('Branch') == f'CIMS.CAN.{region}.Mining'))
        parts.append(part.with_columns(pl.col('Branch').replace(m)))
    renamed = pl.concat(parts, how='vertical_relaxed').with_columns(pl.lit(h.SECTOR).alias('Sector'))
    dropped = output.height - renamed.height
    if dropped:
        print(f'  Left out {dropped:,} target rows on old sub-nodes')
    return renamed.cast(pl.Utf8).select(OUTPUT_COLS)


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> pl.DataFrame:
    """Assemble mining calibration data and write one CSV per region."""
    print('=' * 60)
    print('MINING CALIBRATION')
    print('=' * 60)

    print('\nRunning NIR crosswalk (nir_crosswalk_tables_cims)...')
    crosswalk_df = pl.from_pandas(_crosswalk_mod.main())

    print('\nRunning NIR to CIMS (nir_to_cims)...')
    nir_df = _nir_mod.main()

    print('\nRunning CER demand (cer_resd_demand)...')
    cer_df = _cer_mod.main()
    if _structure.on_hierarchy(SECTOR_NAME):
        from CIMS.data_processing.sector import mining_hierarchy as _h
        print('  Mining energy from CEEDC (national NAICS 2122-2123 by group), split by province and product (M5)...')
        cer_df = _h.ceedc_energy(cer_df)

    print('\nBuilding CER energy demand rows...')
    cer_rows = build_cer_energy(cer_df, SECTOR_NAME)
    print(f'  Rows: {len(cer_rows):,}')

    print('Building crosswalk emission rows...')
    crosswalk_rows = build_crosswalk_emissions(crosswalk_df, SECTOR_NAME)
    print(f'  Rows: {len(crosswalk_rows):,}')

    print('Building NIR annual emission rows (tCO2e via AR5 GWP100)...')
    nir_rows = build_nir_emissions(nir_df, SECTOR_NAME)
    print(f'  Rows: {len(nir_rows):,}')

    print('Combining...')
    output = (
        pl.concat([cer_rows, crosswalk_rows, nir_rows], how='diagonal_relaxed')
        .select(OUTPUT_COLS)
    )

    print('Filtering to regions with Mining (see config/mapping/sector-region.csv)...')
    allowed_regions = load_sector_regions().get(SECTOR_NAME)
    if allowed_regions:
        before_count = len(output)
        output = output.filter(pl.col('Region').is_in(list(allowed_regions)))
        dropped_count = before_count - len(output)
        if dropped_count:
            print(f'  Dropped {dropped_count:,} rows for regions without Mining')

    output = filter_excluded_branches(output)

    if _structure.on_hierarchy(SECTOR_NAME):
        print('structure-source = hierarchy: renaming targets onto the new nodes...')
        output = _to_hierarchy(output)

    regions = write_per_region_csvs(output, OUTPUT_DIR, 'mining', skip_if_all_zero=True)

    if _structure.on_hierarchy(SECTOR_NAME):
        from CIMS.data_processing.sector import mining_hierarchy as h
        estimated = h.estimated_share_rows(h.regions())
        built = paths.MODEL_SECTOR / 'mining'
        if built.is_dir():
            # only nodes the model files have (mining_model_inputs prunes unrequested ones)
            names = set()
            for f in built.glob('mining_*.csv'):
                names |= set(pl.read_csv(f, infer_schema_length=0, columns=['Branch'])['Branch'].to_list())
            estimated = estimated.filter(pl.col('Branch').is_in(list(names)))
        write_per_region_csvs(estimated, ESTIMATED_DIR, 'mining')
        print(f'  Estimated shares: {estimated.height:,} rows → {ESTIMATED_DIR}')

    print(f'\n✅ Mining calibration complete')
    print(f'   Total rows:  {len(output):,}')
    print(f'   Files:       {len(regions)} (one per region)')

    return output


if __name__ == '__main__':
    main()
