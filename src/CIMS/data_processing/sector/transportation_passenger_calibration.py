"""
Extract Transportation Passenger calibration data and save to CIMS-formatted CSV files.

Sources
-------
Emissions  (calibration_emissions_total from crosswalk; calibration_emissions_by_type from nir_to_cims)
    nir_crosswalk_tables_cims.py  → total tCO2e per transportation passenger CIMS branch
                                    5-year intervals (2000–2020);
                                    abbreviation regions (AB, BC, …)
    nir_to_cims.py                → per-gas kt per transportation passenger CIMS branch,
                                    annual resolution (2000–latest NIR year);
                                    summed to tCO2e using AR5 GWP100 factors;
                                    full province names mapped to abbreviations

Energy demand  (calibration_quantity_requested)
    cer_resd_demand.py            → energy demand in PJ by fuel and CIMS node;
                                    abbreviation regions

Technology market shares  (calibration_market_share_total / calibration_market_share_new)
    transportation_passenger.py   → CEUD-derived market_share_total (2000–last CEUD year),
                                    written as calibration_market_share_total
                                    for Urban, Intercity Land modes;
                                    Passenger Vehicles;
                                    Transit Public Bus, Intercity Bus.
                                    Intercity Air, International Air and Intercity Rail get no market share
                                    target (not calibrated); their year-2000 shares are
                                    still written by transportation_passenger_model_inputs.
    stats_can/passenger_transportation.py
                                  → Build Passenger Vehicle Motors calibration_market_share_new 
                                  rows from StatCan vehicle sales and EPA engine-package data.
                                  → StatCan vehicle sales provides total annual vehicle sales by fuel type.
                                  → EPA table_export.csv provides U.S. production data
                                    used to calculate Low, Medium, and High efficiency market shares
                                    for gasoline vehicles. Efficiency shares are calculated by:
                                    1. Mapping engine packages to Low, Medium, and High efficiency classes.
                                    2. Calculating annual market shares for the three efficiency classes.
                                    4. Applying a centered 3-year moving average smoothing method.
                                    Given lack of data, gasoline shares as used as a proxy for diesel shares.
                                    More detail on method can be found in Renate's "Gasoline Market Shares" workbook

Output columns
--------------
Branch, Type, Region, Sector, Service, Technology, Parameter,
Context, Sub_Context, Target, Source, Unit, Year, Value
"""

from pathlib import Path

import numpy as np
import polars as pl
import pandas as pd

# ── path setup ────────────────────────────────────────────────────────────────


import CIMS.data_processing.source.eccc.nir.nir_crosswalk_tables_cims as _crosswalk_mod
import CIMS.data_processing.source.eccc.nir.nir_to_cims as _nir_mod
import CIMS.data_processing.source.cer.cer_resd_demand as _cer_mod
import CIMS.data_processing.source.nrcan.ceud.transportation_passenger.transportation_passenger as _tp_mod
import CIMS.data_processing.source.stats_can.passenger_transportation as _statcan_tp_mod
from CIMS.data_processing.common import paths
from CIMS.data_processing.utils.controls_conversions import load_control_config, load_sector_regions, filter_excluded_branches
from CIMS.data_processing.utils.calibration_helpers import (
    OUTPUT_COLS,
    REGION_MAP,
    branch_meta,
    build_cer_energy,
    build_crosswalk_emissions,
    build_nir_emissions,
    empty_df,
)
from CIMS.data_processing.utils.output_builder import write_per_region_csvs
from CIMS.data_processing.utils.estimated_shares import estimated_share_rows

# ── configuration ─────────────────────────────────────────────────────────────
OUTPUT_DIR = paths.CALIBRATION_TARGETS / 'transportation-passenger'
ESTIMATED_DIR = paths.CALIBRATION_ESTIMATED / 'transportation-passenger'

SECTOR_NAME = 'Transportation Passenger'

STATCAN_MARKET_SHARE_START_YEAR = 2000
STATCAN_MARKET_SHARE_SERVICE = 'Passenger Vehicle Motors'
STATCAN_MARKET_SHARE_BRANCH_SUFFIX = '.Passenger Vehicle Motors'
STATCAN_MARKET_SHARE_SOURCE = 'StatCan/EPA'

# Fixed data defining which technologies exist at each node; market share targets
# are aligned to it (see _align_share_techs_to_fixed).
FIXED_INPUT_DIR = paths.FIXED_DATA / 'transportation_passenger'

EPA_FILE = paths.EXTRACTED / 'gov-usa/epa/table_export.csv'


# EPA engine-package mapping used to split gasoline into efficiency classes.
# Diesel is assigned the same Low / Medium / High shares as gasoline.
EPA_ENGINE_PACKAGE_TO_EFFICIENCY = {
    'Carb, Fixed Valve Timing, Two-Valve': 'Low',
    'Carb, Fixed Valve Timing, Multi-Valve': 'Low',
    'TBI, Fixed Valve Timing, Two-Valve': 'Low',
    'TBI, Fixed Valve Timing, Multi-Valve': 'Low',
    'Port, Fixed Valve Timing, Two-Valve': 'Low',
    'Port, Fixed Valve Timing, Multi-Valve': 'Low',
    'GDPI, Fixed Valve Timing, Multi-Valve': 'Medium',
    'GDPI, Variable Valve Timing, Multi-Valve': 'Medium',
    'GDI, Fixed Valve Timing, Multi-Valve': 'Medium',
    'Port, Variable Valve Timing, Multi-Valve': 'Medium',
    'Port, Variable Valve Timing, Two-Valve': 'Medium',
    'GDI, Variable Valve Timing, Multi-Valve': 'High',
    'GDI, Variable Valve Timing, Two-Valve': 'High',
}

EPA_EXCLUDED_ENGINE_PACKAGES = {'PHEV', 'All', 'Diesel', 'BEV'}
EFFICIENCY_LEVELS = ('Low', 'Medium', 'High')

# Pipeline category → CIMS Technology for Urban mode tech shares
_URBAN_CAT_TO_TECH: dict[str, str] = {
    'Walk Cycle':            'Walk Cycle Urban',
    'Passenger Vehicle SOV': 'Passenger Vehicle Urban SOV',
    'Passenger Vehicle HOV': 'Passenger Vehicle Urban HOV',
    'Public Transit':        'Public Transit Urban',
}

# Pipeline category → CIMS Technology for Intercity Land mode tech shares
_INTERCITY_LAND_CAT_TO_TECH: dict[str, str] = {
    'Bus Intercity':     'Bus Intercity',
    'Rail Intercity':    'Rail Intercity',
    'Passenger Vehicle': 'Passenger Vehicle Intercity',
}

# (pipeline variable, CIMS service name, branch suffix after sector, category mapping, year_max)
# year_max=None → all historical years; year_max=N → years up to and including N
# Mode.Intercity Air, Mode.International Air and Intercity Rail are deliberately
# absent: they are not calibrated, so they get no market share counterfactual.
_TECH_SHARE_SERVICES: list[tuple[str, str, str, dict[str, str] | None, int | None]] = [
    ('Mode.Urban',               'Urban',                    '.Mode.Urban',               _URBAN_CAT_TO_TECH,          None),
    ('Mode.Intercity Land',      'Intercity Land',           '.Mode.Intercity Land',      _INTERCITY_LAND_CAT_TO_TECH, None),
    ('Passenger Vehicles',       'Passenger Vehicles',       '.Passenger Vehicles',       None,                        None),
    ('Transit.Public Bus',       'Public Bus',               '.Transit.Public Bus',       None,                        None),
    ('Intercity Bus',            'Intercity Bus',            '.Intercity Bus',            None,                        None),
]


# ── helpers ───────────────────────────────────────────────────────────────────

def _load_controls() -> dict:
    """Read CONTROLS from data/config/control.py."""
    return load_control_config()


def _last_data_year(source_name: str, default: int) -> int:
    """Return last_data_year[source_name] from control.py, falling back to default."""
    try:
        controls = _load_controls()
        return int(controls.get('last_data_year', {}).get(source_name, default))
    except Exception as exc:
        print(f'  Warning: could not read control.py for {source_name!r}; using {default}. ({exc})')
        return int(default)


def _region_abbr(region: str) -> str:
    """Convert full province/territory names from StatCan to CIMS abbreviations."""
    if region in set(REGION_MAP.values()):
        return region
    return REGION_MAP.get(region, region)


# Bottom-up roll-up chain: each parent branch suffix (after "CIMS.CAN.{region}")
# gets a calibration_quantity_requested row equal to the sum of its children's
# values (per Target fuel/Year). Where CER already maps a value directly onto
# the parent branch (only .Transportation Passenger itself), cer_resd_demand.py
# has made it a full rollup of the sector -- children plus CER categories with
# no single CIMS node (buses, motorcycles, LDV/LDT natural gas and propane) --
# so that value is used as-is rather than added on top of the children, which
# would double count.
# Order matters: each level must be computed before the level above it.
_ROLLUP_LEVELS: list[tuple[str, list[str]]] = [
    ('.Transportation Passenger.Mode', [
        '.Transportation Passenger.Mode.Intercity Air',
        '.Transportation Passenger.Mode.International Air',
    ]),
    ('.Transportation Passenger', [
        '.Transportation Passenger.Mode',
        '.Transportation Passenger.Passenger Vehicle Motors',
        '.Transportation Passenger.Intercity Rail',
    ]),
]


def _rollup_hierarchy(rows: pl.DataFrame) -> pl.DataFrame:
    """Roll calibration_quantity_requested up from leaf nodes to their
    parent Mode/Transportation Passenger branches, per _ROLLUP_LEVELS."""
    if rows.is_empty():
        return rows

    df = rows.to_pandas()
    df['Value_f'] = df['Value'].astype(float)

    for parent_suffix, child_suffixes in _ROLLUP_LEVELS:
        child_mask = df['Branch'].str.endswith(tuple(child_suffixes))
        children = df[child_mask]
        if children.empty:
            continue

        summed = children.groupby(['Region', 'Target', 'Year'], as_index=False)['Value_f'].sum()
        summed['Branch'] = 'CIMS.CAN.' + summed['Region'] + parent_suffix

        existing_mask = df['Branch'] == ('CIMS.CAN.' + df['Region'] + parent_suffix)
        existing = df[existing_mask][['Region', 'Target', 'Year', 'Value_f']]
        if not existing.empty:
            summed = summed.merge(
                existing, on=['Region', 'Target', 'Year'],
                how='outer', suffixes=('', '_existing'),
            )
            summed['Value_f'] = summed['Value_f_existing'].fillna(summed['Value_f'])
            summed = summed.drop(columns=['Value_f_existing'])
            summed['Branch'] = 'CIMS.CAN.' + summed['Region'] + parent_suffix

        df = df[~existing_mask]

        meta_cols = summed['Branch'].apply(branch_meta).apply(pd.Series).drop(columns=['Region'])
        summed = pd.concat([summed.reset_index(drop=True), meta_cols.reset_index(drop=True)], axis=1)
        summed['Technology']  = ''
        summed['Parameter']   = 'calibration_quantity_requested'
        summed['Context']     = ''
        summed['Sub_Context'] = ''
        summed['Source']      = 'CER (rolled up)'
        summed['Unit']        = 'GJ'
        summed['Value']       = summed['Value_f'].astype(str)

        df = pd.concat([df, summed[df.columns]], ignore_index=True)

    df = df.drop(columns=['Value_f'])
    return pl.DataFrame(df, schema={c: pl.Utf8 for c in OUTPUT_COLS})


# ── technology market share builder ───────────────────────────────────────────

def _build_tp_tech_shares(
    tp: pl.DataFrame,
    variable: str,
    service_name: str,
    branch_suffix: str,
    cat_to_tech: dict[str, str] | None = None,
    year_max: int | None = None,
) -> pl.DataFrame:
    """Extract CEUD market_share_total rows for one transportation passenger service,
    written as calibration_market_share_total.

    year_max=None outputs all historical years; year_max=N caps at year N inclusive.
    """
    mask = (pl.col('variable') == variable) & (pl.col('parameter') == 'market_share_total')
    if year_max is not None:
        mask = mask & (pl.col('year') <= year_max)
    data = tp.filter(mask)
    if data.is_empty():
        return empty_df()

    rows: list[dict] = []
    for r in data.iter_rows(named=True):
        region   = r['province']
        category = r['category']
        tech     = cat_to_tech.get(category, category) if cat_to_tech else category
        branch   = f'CIMS.CAN.{region}.Transportation Passenger{branch_suffix}'
        rows.append({
            'Branch':      branch,
            'Type':        'Service',
            'Region':      region,
            'Sector':      'Transportation Passenger',
            'Service':     service_name,
            'Technology':  tech,
            'Parameter':   'calibration_market_share_total',
            'Context':     '',
            'Sub_Context': '',
            'Target':      '',
            'Source':      'CEUD',
            'Unit':        '%',
            'Year':        str(r['year']),
            'Value':       str(r['value']),
        })
    if not rows:
        return empty_df()
    return pl.DataFrame(rows, schema={c: pl.Utf8 for c in OUTPUT_COLS})


def _find_column(df: pd.DataFrame, candidates: tuple[str, ...], label: str) -> str:
    """Return the first matching column, ignoring case and surrounding spaces."""
    lookup = {str(c).strip().lower(): c for c in df.columns}
    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    raise ValueError(
        f'Could not find {label} column. Expected one of {candidates}; '
        f'available columns are {list(df.columns)}.'
    )


def _load_efficiency_shares(epa_file: Path | str, epa_last_year: int) -> pd.DataFrame:
    """Calculate smoothed Low/Medium/High gasoline shares from EPA engine packages.

    The method mirrors the workbook Shares tab:
      1. sum production by year and efficiency class;
      2. divide each class by total mapped gasoline production;
      3. keep the first year unsmoothed;
      4. use a centred three-year average for interior years; and
      5. average the previous/current values for the final year.

    Diesel later receives the same smoothed efficiency shares.
    """
    epa_file = Path(epa_file)
    if epa_file.suffix.lower() in {'.xlsx', '.xlsm', '.xls'}:
        try:
            epa = pd.read_excel(epa_file, sheet_name='EPA data')
        except ValueError:
            epa = pd.read_excel(epa_file)
    else:
        epa = pd.read_csv(epa_file)

    engine_col = _find_column(
        epa,
        ('Engine Package', 'engine_package', 'engine package'),
        'EPA engine package',
    )
    year_col = _find_column(
        epa,
        ('Model Year', 'year', 'model_year', 'model year'),
        'EPA model year',
    )
    production_col = _find_column(
        epa,
        ('Production (000)', 'production', 'production_000', 'Production Share'),
        'EPA production',
    )

    epa = epa[[engine_col, year_col, production_col]].copy()
    epa['engine_package'] = epa[engine_col].astype(str).str.strip()
    epa['year'] = pd.to_numeric(epa[year_col], errors='coerce')
    epa['production'] = pd.to_numeric(
        epa[production_col].replace({'-': None, '—': None, '': None}),
        errors='coerce',
    )
    epa['efficiency'] = epa['engine_package'].map(EPA_ENGINE_PACKAGE_TO_EFFICIENCY)

    unknown = sorted(
        set(epa.loc[epa['efficiency'].isna(), 'engine_package'].dropna())
        - EPA_EXCLUDED_ENGINE_PACKAGES
        - {'nan', 'None'}
    )
    if unknown:
        print(
            '  Warning: excluding unmapped EPA engine packages: '
            + ', '.join(unknown)
        )

    mapped = epa[
        epa['efficiency'].notna()
        & epa['year'].notna()
        & epa['production'].notna()
        & (epa['year'] <= epa_last_year)
    ].copy()
    if mapped.empty:
        raise ValueError('No mapped gasoline EPA production data were found.')

    production = (
        mapped.groupby(['year', 'efficiency'], as_index=False)['production'].sum()
        .pivot(index='year', columns='efficiency', values='production')
        .reindex(columns=EFFICIENCY_LEVELS, fill_value=0.0)
        .sort_index()
        .fillna(0.0)
    )
    totals = production.sum(axis=1)
    if (totals <= 0).any():
        bad_years = production.index[totals <= 0].astype(int).tolist()
        raise ValueError(f'EPA mapped gasoline production is zero for years {bad_years}.')

    raw_shares = production.div(totals, axis=0)
    smoothed = raw_shares.rolling(window=3, center=True, min_periods=1).mean()
    smoothed.iloc[0] = raw_shares.iloc[0]  # Shares tab leaves the first year unchanged.
    smoothed = smoothed.div(smoothed.sum(axis=1), axis=0)

    return (
        smoothed.rename_axis(index='year', columns='efficiency')
        .reset_index()
        .assign(year=lambda x: x['year'].astype(int))
    )


def _expand_efficiency_technologies(
    annual: pd.DataFrame,
    efficiency_shares: pd.DataFrame,
) -> pd.DataFrame:
    """Split gasoline and diesel rows into Low/Medium/High technologies."""
    year_col = _find_column(annual, ('year', 'Year'), 'StatCan year')
    fuel_col = _find_column(
        annual,
        ('fuel_type', 'fuel type', 'Fuel Type', 'fuel'),
        'StatCan fuel type',
    )

    out = annual.copy()
    out[year_col] = pd.to_numeric(out[year_col], errors='coerce').astype('Int64')

    # Hold the nearest EPA year's split for StatCan years outside EPA coverage;
    # otherwise the inner merge below drops those years' gasoline/diesel sales
    # and the remaining techs are renormalized to 100%.
    statcan_years = out[year_col].dropna().astype(int)
    epa_years = efficiency_shares['year']
    uncovered = sorted(set(statcan_years) - set(epa_years))
    if uncovered:
        print(
            '  Holding nearest EPA efficiency split for StatCan years without EPA data: '
            + ', '.join(map(str, uncovered))
        )
        efficiency_shares = (
            efficiency_shares.set_index('year')
            .reindex(range(min(statcan_years.min(), epa_years.min()),
                           max(statcan_years.max(), epa_years.max()) + 1))
            .ffill()
            .bfill()
            .rename_axis('year')
            .reset_index()
        )

    shares_long = efficiency_shares.melt(
        id_vars='year',
        value_vars=list(EFFICIENCY_LEVELS),
        var_name='efficiency',
        value_name='_efficiency_share',
    )
    out['_base_fuel'] = out[fuel_col].astype(str).str.strip().str.lower()

    split_mask = out['_base_fuel'].isin({'gasoline', 'diesel'})
    split = out.loc[split_mask].merge(
        shares_long,
        left_on=year_col,
        right_on='year',
        how='inner',
        suffixes=('', '_share'),
    )
    unsplit = out.loc[~split_mask].copy()
    
    unsplit[fuel_col] = unsplit[fuel_col].replace({
        "Hybrid electric": "Hybrid",
        "Plug-in hybrid electric": "Plug-in Hybrid",
        "Battery electric": "BEV 500",
    })

    unsplit = unsplit[
        ~unsplit[fuel_col].isin([
            "Other fuel types",
            "All fuel types",
            "All zero-emission vehicles",
        ])
    ]

    # Detect the additive sales/registration field used by calculate_market_shares().
    measure_candidates = (
        'annual_sales', 'sales', 'registrations', 'registration',
        'vehicles', 'count', 'value',
    )
    measure_col = _find_column(out, measure_candidates, 'StatCan sales/registration')
    split[measure_col] = (
        pd.to_numeric(split[measure_col], errors='coerce')
        * split['_efficiency_share']
    )
    split[fuel_col] = (
        split['_base_fuel'].str.title()
        + '_'
        + split['efficiency']
        + ' Efficiency'
    )

    helper_cols = ['_base_fuel', '_efficiency_share', 'efficiency', 'year_share']
    split = split.drop(columns=[c for c in helper_cols if c in split.columns])
    unsplit = unsplit.drop(columns=['_base_fuel'])
    split = split.reindex(columns=unsplit.columns)
    return pd.concat([unsplit, split], ignore_index=True)


def _diesel_to_gasoline_intensity() -> float:
    """Diesel / gasoline Passenger Vehicle Motors fuel use per vkm in the fixed data
    (same ratio for every efficiency class and region: 0.85)."""
    ratios = []
    for path in sorted(FIXED_INPUT_DIR.glob('transportation_passenger_*.csv')):
        f = pd.read_csv(path, dtype=str, keep_default_na=False)
        f = f[(f['Parameter'] == 'service_request') & f['Branch'].str.endswith('Passenger Vehicle Motors')]
        v = f.set_index('Technology')['2000'].replace('', np.nan).astype(float)
        for cls in ('Low', 'Medium', 'High'):
            d, g = v.get(f'Diesel_{cls} Efficiency'), v.get(f'Gasoline_{cls} Efficiency')
            if d is not None and g and g > 0:
                ratios.append(d / g)
    return float(np.mean(ratios)) if ratios else 1.0


def _ceud_diesel_before_statcan(market_shares: pd.DataFrame, tp: pl.DataFrame) -> pd.DataFrame:
    """Diesel's share of new sales before StatCan sales-by-fuel data starts, from CEUD.

    StatCan data starts in FIRST_OBSERVED_YEAR (2017); earlier years are a backcast at each
    fuel's 2017-2025 growth rate, which shrinks diesel toward 2000 (and with it the 2000
    base stock, which is read from these 2000 shares). CEUD's diesel share of LDV
    liquid-fuel energy is roughly flat, so before 2017 diesel's share of gasoline + diesel
    sales is set to CEUD's diesel share in vkm terms (energy / the diesel:gasoline
    intensity ratio). Gasoline + diesel keep their total; the Low/Medium/High split
    within each fuel is unchanged.
    """
    ceud = (tp.filter(pl.col('variable') == 'ldv_diesel_energy_share')
              .select(['province', 'year', 'value']).to_pandas())
    if ceud.empty:
        return market_shares
    e = ceud.set_index(['province', 'year'])['value'].astype(float)
    k = _diesel_to_gasoline_intensity()
    vkm_share = (e / k) / (e / k + (1 - e))
    first = _statcan_tp_mod.FIRST_OBSERVED_YEAR
    out = market_shares.copy()
    out['_abbr'] = out['region'].map(lambda r: _region_abbr(str(r)))
    is_d = out['fuel_type'].str.startswith('Diesel_')
    is_g = out['fuel_type'].str.startswith('Gasoline_')
    n = 0
    for (abbr, year), idx in out[out['year'] < first].groupby(['_abbr', 'year']).groups.items():
        target = vkm_share.get((abbr, int(year)))
        if target is None or pd.isna(target):
            continue
        rows = out.loc[idx]
        d_rows, g_rows = rows[is_d.loc[idx]], rows[is_g.loc[idx]]
        d, g = d_rows['market_share'].sum(), g_rows['market_share'].sum()
        if d <= 0 or g <= 0:
            continue
        new_d = target * (d + g)
        out.loc[d_rows.index, 'market_share'] *= new_d / d
        out.loc[g_rows.index, 'market_share'] *= (d + g - new_d) / g
        n += 1
    print(f'  Diesel sales shares before {first} set from CEUD for {n} region-years '
          f'(diesel:gasoline intensity {k:.3f})')
    return out.drop(columns='_abbr')


def _build_statcan_vehicle_motor_shares(tp: pl.DataFrame | None = None) -> pl.DataFrame:
    """Build Passenger Vehicle Motors market shares from StatCan and EPA data.

    EPA engine packages determine gasoline Low/Medium/High efficiency shares.
    The gasoline shares are smoothed using the Shares-tab method and then applied
    identically to diesel. Other StatCan fuel technologies are mapped to cims techs
    or removed if not relevant.
    """
    statcan_last_year = _last_data_year(
        'stat_can_market_shares',
        getattr(_statcan_tp_mod, 'LAST_OBSERVED_YEAR', 2025),
    )
    epa_last_year = _last_data_year(
        'epa',
        getattr(_statcan_tp_mod, 'LAST_OBSERVED_YEAR', 2025),
    )

    _statcan_tp_mod.LAST_OBSERVED_YEAR = statcan_last_year
    annual = _statcan_tp_mod.read_statscan_vehicle_sales(
        _statcan_tp_mod.DEFAULT_STATCAN_FILE,
        first_observed_year=_statcan_tp_mod.FIRST_OBSERVED_YEAR,
        last_observed_year=statcan_last_year,
    )
    annual = _statcan_tp_mod.apply_region_proxies(annual, _statcan_tp_mod.PROXY_REGIONS)
    annual = _statcan_tp_mod.add_backcast_history(annual)

    efficiency_shares = _load_efficiency_shares(
        EPA_FILE,
        epa_last_year,
    )
    tech_sales = _expand_efficiency_technologies(annual, efficiency_shares)
    market_shares = _statcan_tp_mod.calculate_market_shares(tech_sales)
    market_shares = market_shares[
        market_shares['year'].between(STATCAN_MARKET_SHARE_START_YEAR, statcan_last_year)
    ].copy()
    if market_shares.empty:
        return empty_df()
    if tp is not None:
        market_shares = _ceud_diesel_before_statcan(market_shares, tp)

    rows: list[dict] = []
    for r in market_shares.to_dict('records'):
        region = _region_abbr(str(r['region']))
        year, tech, share = int(r['year']), str(r['fuel_type']), float(r['market_share'])
        branch = f'CIMS.CAN.{region}.Transportation Passenger{STATCAN_MARKET_SHARE_BRANCH_SUFFIX}'
        rows.append({
            'Branch':      branch,
            'Type':        'Service',
            'Region':      region,
            'Sector':      'Transportation Passenger',
            'Service':     STATCAN_MARKET_SHARE_SERVICE,
            'Technology':  tech,
            'Parameter':   'calibration_market_share_new',
            'Context':     '',
            'Sub_Context': '',
            'Target':      '',
            'Source':      STATCAN_MARKET_SHARE_SOURCE,
            'Unit':        '%',
            'Year':        str(year),
            'Value':       f"{share:.12g}",
        })
    return pl.DataFrame(rows, schema={c: pl.Utf8 for c in OUTPUT_COLS})


def _fixed_node_techs() -> dict[str, list[str]]:
    """Branch → technologies declared at that branch, across all regional fixed files."""
    techs: dict[str, list[str]] = {}
    for path in sorted(FIXED_INPUT_DIR.glob('transportation_passenger_*.csv')):
        fixed = pl.read_csv(path, infer_schema_length=0, columns=['Branch', 'Technology', 'Parameter'])
        declared = fixed.filter(pl.col('Parameter') == 'technology').drop_nulls(['Branch', 'Technology'])
        for branch, tech in declared.select(['Branch', 'Technology']).iter_rows():
            techs.setdefault(branch, [])
            if tech not in techs[branch]:
                techs[branch].append(tech)
    return techs


def _align_share_techs_to_fixed(tech_rows: pl.DataFrame) -> pl.DataFrame:
    """Make each node's market share targets cover exactly the node's fixed-data techs.

    The optimizer needs a target for every technology it competes, so:
      - technologies with no source category (e.g. BEV 800 — all battery-electric
        sales go to BEV 500 — Fuel Cell 650, or future bus technologies) get an
        explicit 0 for every year the node has targets;
      - targets for technologies the node doesn't define (e.g. Ferry Urban outside
        BC) are dropped, with a warning if any of them were non-zero.
    """
    node_techs = _fixed_node_techs()
    is_share = pl.col('Parameter').is_in(['calibration_market_share_new', 'calibration_market_share_total'])
    shares = tech_rows.filter(is_share)
    other = tech_rows.filter(~is_share)

    known = pl.DataFrame(
        [(b, t) for b, ts in node_techs.items() for t in ts],
        schema={'Branch': pl.Utf8, 'Technology': pl.Utf8},
        orient='row',
    )
    unknown = shares.join(known, on=['Branch', 'Technology'], how='anti')
    dropped_nonzero = unknown.filter(pl.col('Value').cast(pl.Float64, strict=False).fill_null(0) != 0)
    shares = shares.join(known, on=['Branch', 'Technology'], how='semi')
    if len(dropped_nonzero):
        print('  Warning: dropping non-zero share targets for techs not in fixed data '
              '(remaining shares rescaled to sum to 1): '
              + ', '.join(sorted(set(dropped_nonzero['Branch'] + ' / ' + dropped_nonzero['Technology']))))
        group = ['Branch', 'Parameter', 'Year']
        affected = dropped_nonzero.select(group).unique()
        value = pl.col('Value').cast(pl.Float64, strict=False)
        rescaled = (
            shares.join(affected, on=group, how='semi')
            .with_columns((value / value.sum().over(group)).cast(pl.Utf8).alias('Value'))
        )
        shares = pl.concat([shares.join(affected, on=group, how='anti'), rescaled])

    # One template row per branch/year/parameter, used to write the 0 targets.
    templates = shares.unique(subset=['Branch', 'Parameter', 'Year'], keep='first', maintain_order=True)
    fill = (
        templates.drop('Technology')
        .join(known, on='Branch', how='inner')
        .join(shares.select(['Branch', 'Parameter', 'Year', 'Technology']),
              on=['Branch', 'Parameter', 'Year', 'Technology'], how='anti')
        .with_columns(pl.lit('0.0').alias('Value'))
        .select(tech_rows.columns)
    )
    if len(fill):
        print(f'  Added {len(fill):,} zero share targets for techs with no source data')
    return pl.concat([other, shares, fill], how='diagonal_relaxed')


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> pl.DataFrame:
    """Assemble transportation passenger calibration data and write one CSV per region."""
    print('=' * 60)
    print('TRANSPORTATION PASSENGER CALIBRATION')
    print('=' * 60)

    print('\nRunning NIR crosswalk (nir_crosswalk_tables_cims)...')
    crosswalk_df = pl.from_pandas(_crosswalk_mod.main())

    print('\nRunning NIR to CIMS (nir_to_cims)...')
    nir_df = _nir_mod.main()

    print('\nRunning CER demand (cer_resd_demand)...')
    cer_df = _cer_mod.main()

    print('\nRunning transportation passenger pipeline (CEUD)...')
    tp_results = _tp_mod.main(export_csv=False)
    tp = (
        pl.concat(list(tp_results.values()), how='diagonal_relaxed')
        .filter(pl.col('year') <= _tp_mod.LAST_HIST_YEAR)
    )

    print('\nBuilding CER energy demand rows...')
    cer_rows = build_cer_energy(cer_df, SECTOR_NAME)
    print(f'  Leaf rows: {len(cer_rows):,}')
    cer_rows = _rollup_hierarchy(cer_rows)
    print(f'  Rows after rolling up to Mode/Transportation Passenger: {len(cer_rows):,}')

    print('Building crosswalk emission rows...')
    crosswalk_rows = build_crosswalk_emissions(crosswalk_df, SECTOR_NAME)
    print(f'  Rows: {len(crosswalk_rows):,}')

    print('Building NIR annual emission rows (tCO2e via AR5 GWP100)...')
    nir_rows = build_nir_emissions(nir_df, SECTOR_NAME)
    print(f'  Rows: {len(nir_rows):,}')

    print('Building technology market share rows...')
    tech_frames: list[pl.DataFrame] = []
    for variable, service_name, branch_suffix, cat_to_tech, year_max in _TECH_SHARE_SERVICES:
        frame = _build_tp_tech_shares(tp, variable, service_name, branch_suffix, cat_to_tech, year_max)
        tech_frames.append(frame)
        print(f'  {service_name}: {len(frame):,} rows')
    tech_rows = pl.concat(tech_frames, how='diagonal_relaxed') if tech_frames else empty_df()
    print(f'  CEUD tech share total: {len(tech_rows):,} rows')

    print('Building StatCan/EPA Passenger Vehicle Motors market share rows...')
    statcan_market_share_rows = _build_statcan_vehicle_motor_shares(tp)
    print(f'  StatCan/EPA Passenger Vehicle Motors: {len(statcan_market_share_rows):,} rows')
    # Passenger Vehicle Motors targets come only from StatCan/EPA (not in
    # _TECH_SHARE_SERVICES), so the two sets never overlap.
    tech_rows = pl.concat([tech_rows, statcan_market_share_rows], how='diagonal_relaxed')
    tech_rows = _align_share_techs_to_fixed(tech_rows)
    print(f'  Tech share total after StatCan/EPA merge: {len(tech_rows):,} rows')

    print('Combining...')
    output = (
        pl.concat([cer_rows, crosswalk_rows, nir_rows, tech_rows], how='diagonal_relaxed')
        .select(OUTPUT_COLS)
    )

    print('Filtering to regions with Transportation Passenger (see config/mapping/sector-region.csv)...')
    allowed_regions = load_sector_regions().get(SECTOR_NAME)
    if allowed_regions:
        before_count = len(output)
        output = output.filter(pl.col('Region').is_in(list(allowed_regions)))
        dropped_count = before_count - len(output)
        if dropped_count:
            print(f'  Dropped {dropped_count:,} rows for regions without Transportation Passenger')

    output = filter_excluded_branches(output)

    # Final output normalization:
    # - Remove any leading apostrophes that can make numeric-looking values
    #   appear as text markers in the generated calibration CSVs.
    # - Force every calibration market share row to use Unit = '%', including rows
    #   that originate from upstream sources with Unit values like 'fraction'.
    output = output.with_columns(
        pl.col(pl.Utf8).str.replace(r"^'", "")
    ).with_columns(
        pl.when(pl.col('Parameter').is_in(['calibration_market_share_new', 'calibration_market_share_total']))
        .then(pl.lit('%'))
        .otherwise(pl.col('Unit'))
        .alias('Unit')
    )

    regions = write_per_region_csvs(output, OUTPUT_DIR, 'transportation-passenger', skip_if_all_zero=True)

    # Judged Aircraft (Efficient share) mix: config/activity-share/transportation-passenger-estimated-share.csv
    # (transportation_passenger_model_inputs.py nets the air load-factor index at the same mix, so change both together).
    estimated = estimated_share_rows('transportation-passenger', SECTOR_NAME, range(2000, _tp_mod.LAST_HIST_YEAR + 1))
    if allowed_regions:
        estimated = estimated.filter(pl.col('Region').is_in(list(allowed_regions)))
    write_per_region_csvs(estimated, ESTIMATED_DIR, 'transportation-passenger')
    print(f'  Estimated shares: {estimated.height:,} rows -> {ESTIMATED_DIR}')

    print(f'\n✅ Transportation Passenger calibration complete')
    print(f'   Total rows:  {len(output):,}')
    print(f'   Files:       {len(regions)} (one per region)')

    return output


if __name__ == '__main__':
    main()
