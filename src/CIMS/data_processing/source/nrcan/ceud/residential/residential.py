"""
Residential Pipeline

Extracts and processes residential building data from the NRCan CEUD
(Comprehensive Energy Use Database) for all Canadian provinces and territories.

Key behavioural notes
---------------------
- BC has Marine climate heating technologies (heating only, not water heating).
- All provinces use Cold climate for water heating technologies.
- MB (Manitoba) uses "2022_after" as the last vintage bin; all others use
  "2021_after".
- All intermediate data is held as Polars DataFrames in long format:
      (province, variable, category, parameter, unit, year, value)
  This matches the shape produced by the pipeline's other modules.

Suppression handling
--------------------
RESD shares (Stats Can 2510002901-residential):
    Loaded via load_resd(), which reads all columns as strings and casts
    VALUE to Float64 with strict=False — suppressed 'x' cells become null
    (NaN in pandas). NaN demand values propagate through groupby sums and
    share divisions, producing NaN shares for suppressed territory-fuel
    pairs. Because territories drive disaggregation of Canada-level CEUD
    totals rather than contributing to them, a suppressed territory share
    gracefully falls back to the population proxy (_wood_proxy) in the
    disaggregation step.
"""

from pathlib import Path
from typing import Optional
import polars as pl
import pandas as pd
import numpy as np

from CIMS.data_processing.utils.extractors.nrcan_ceud import get_row_series, row_to_series, pct_series
from CIMS.data_processing.utils.output_builder import pl_to_series, pl_get_scalar
from CIMS.data_processing.utils.extractors.stats_can import build_population_shares
from CIMS.data_processing.utils.data_extensions import (
    extend_series_constant,
    extend_series_trend_dampener,
    load_cagr_assumptions,
    compute_cagr,
    extend_cagr_periods,
)
from CIMS.data_processing.utils.extractors.stats_can import load_resd
from CIMS.data_processing.common import paths
from CIMS.data_processing.utils.controls_conversions import load_control_config
import CIMS.data_processing.source.nrcan.ceud.residential.residential_heating_intensity as _heat_mod

CONTROLS = load_control_config()

# ==============================================================================
# CONFIGURATION
# ==============================================================================

SOURCE_DIR      = paths.EXTRACTED / 'gov-can/nrcan/ceud/residential'
ASSUMPTIONS_CSV = paths.ASSUMPTIONS / 'residential-assumptions.csv'
OUTPUT_DIR     = paths.PROCESSED / 'gov-can/nrcan/ceud'
RESD_CSV = paths.EXTRACTED / 'gov-can/statcan/resd/25100029.csv'
POP_CSV  = paths.EXTRACTED / 'gov-can/statcan/population/1710000901.csv'
ACTIVITY_CAGR_CSV = paths.ASSUMPTIONS / 'activity-cagr-projections.csv'
LAST_HIST_YEAR = CONTROLS["last_data_year"]["ceud"]

# Basis for space- and water-heating market shares:
#   'heat'  — share of heat delivered (CIMS market shares are shares of the
#             service a node provides). Space heating: heat_by_type_and_system
#             (CEUD fuel x the model's own efficiencies; dual systems split
#             between their two fuels' technologies).
#             Water heating: CEUD fuel shares / each technology's fixed_data
#             service_request (fuel per unit of service).
#   'stock' — space heating: share of dwellings (CEUD Tables 22-25); water
#             heating: CEUD fuel shares split by the space-heating tier mix.
HEATING_SHARE_BASIS = 'heat'
WH_FIXED_DATA_DIR = paths.FIXED_DATA / 'residential'

# Per-province overrides — explicit annual rate per period, bypasses computed CAGR.
CAGR_OVERRIDES: dict[str, tuple[float, ...]] = {
}

PROVINCES = {
    'AB': 'Alberta',
    'BC': 'British Columbia',
    'MB': 'Manitoba',
    'NB': 'New Brunswick',
    'NL': 'Newfoundland and Labrador',
    'NS': 'Nova Scotia',
    'ON': 'Ontario',
    'PE': 'Prince Edward Island',
    'QC': 'Quebec',
    'SK': 'Saskatchewan',
    'TR': 'Territories',
}

# Columns in the final output DataFrame
_SCHEMA = ['province', 'variable', 'category', 'parameter', 'unit', 'year', 'value']

# Maps internal variable keys to output metadata
VARIABLE_CONFIGS = [
    {'key': 'housing_thousand',       'name': 'housing_thousand',       'parameter': 'service_request',    'unit': 'household'},
    {'key': 'building_shares',        'name': 'building_shares',        'parameter': 'market_share_total', 'unit': '%'},
    {'key': 'floorspace_per_building','name': 'floorspace_per_building','parameter': 'service_request',    'unit': 'm2/building'},
    {'key': 'appliances_per_household','name': 'appliances_per_household','parameter': 'service_request', 'unit': 'unit/building'},
    {'key': 'vintage_bins_lowmed',    'name': 'vintage_bins_low_med',   'parameter': 'market_share_total', 'unit': '%'},
    {'key': 'vintage_bins_high',      'name': 'vintage_bins_high',      'parameter': 'market_share_total', 'unit': '%'},
    {'key': 'heating_lowmed_cold',    'name': 'heating_data_lowmed_cold','parameter': 'market_share_total','unit': '%'},
    {'key': 'heating_high_cold',      'name': 'heating_data_high_cold', 'parameter': 'market_share_total', 'unit': '%'},
    {'key': 'heating_lowmed_marine',  'name': 'heating_data_lowmed_marine','parameter': 'market_share_total','unit': '%'},
    {'key': 'heating_high_marine',    'name': 'heating_data_high_marine','parameter': 'market_share_total','unit': '%'},
    {'key': 'cooling_share_data',     'name': 'cooling_share_data',     'parameter': 'service_request',    'unit': 'GJ/GJ'},
    {'key': 'wh_lowmed',              'name': 'wh_lowmed',              'parameter': 'service_request',    'unit': 'GJ/GJ'},
    {'key': 'wh_high',                'name': 'wh_high',                'parameter': 'service_request',    'unit': 'GJ/GJ'},
    {'key': 'wh_tech_lowmed',         'name': 'wh_tech_lowmed',         'parameter': 'market_share_total', 'unit': '%'},
    {'key': 'wh_tech_high',           'name': 'wh_tech_high',           'parameter': 'market_share_total', 'unit': '%'},
    {'key': 'lighting_total_pj',      'name': 'lighting_total_pj',      'parameter': 'service_request',    'unit': 'PJ'},
    {'key': 'cooling_intensity',      'name': 'cooling_intensity',      'parameter': 'service_request',    'unit': 'GJ/m2'},
    {'key': 'cooling_total_pj',       'name': 'cooling_total_pj',       'parameter': 'service_request',    'unit': 'PJ'},
    {'key': 'heating_intensity',      'name': 'heating_intensity',      'parameter': 'service_request',    'unit': 'GJ/m2'},
    {'key': 'wh_intensity',           'name': 'wh_intensity',           'parameter': 'service_request',    'unit': 'GJ/household'},
    {'key': 'wh_total_pj',            'name': 'wh_total_pj',            'parameter': 'service_request',    'unit': 'PJ'},
    {'key': 'minor_appliance_gj',     'name': 'minor_appliance_gj',     'parameter': 'service_request',    'unit': 'GJ/household'},
]


# ==============================================================================
# HELPERS
# ==============================================================================



def _long(province: str, variable: str, category: str, parameter: str,
          unit: str, series: pd.Series, source: str = 'CEUD') -> pl.DataFrame:
    """
    Convert a year-indexed pd.Series to a Polars long-format DataFrame.

    Builds directly from Python lists to avoid the pyarrow dependency that
    pl.from_pandas() requires for object-dtype string columns.

    Parameters
    ----------
    province : str
    variable : str
    category : str
        Sub-dimension (e.g. building type, tech name). Empty string for scalars.
    parameter : str
    unit : str
    series : pd.Series
        Year-indexed values. NaN rows are dropped.
    source : str

    Returns
    -------
    pl.DataFrame with columns: province, variable, category, parameter,
    unit, source, year, value.
    """
    years  = [int(y)   for y, v in series.items() if pd.notna(v)]
    values = [float(v) for y, v in series.items() if pd.notna(v)]
    n = len(years)
    return pl.DataFrame({
        'province':  [province]  * n,
        'variable':  [variable]  * n,
        'category':  [category]  * n,
        'parameter': [parameter] * n,
        'unit':      [unit]      * n,
        'source':    [source]    * n,
        'year':      years,
        'value':     values,
    }).with_columns(pl.col('year').cast(pl.Int32))


# ==============================================================================
# PROJECTION PARAMETER LOADING
# ==============================================================================

def load_projection_params(assumptions_csv: Path = ASSUMPTIONS_CSV,
                           activity_cagr_csv: Path = ACTIVITY_CAGR_CSV) -> dict:
    """
    Parse the flat residential assumptions CSV and return projection parameters.

    Expected CSV columns:
        Variable, Method, Variable.1,
        1st period rate, 1st period start, 1st period end,
        2nd period rate, 2nd period start, 2nd period end,
        3rd period rate, 3rd period start, 3rd period end

    'first' in a start column means LAST_HIST_YEAR + 1.
    End values are stored inclusive and made exclusive (+1) here.

    Returns
    -------
    dict with keys 'housing_stock', 'building_shares', 'floorspace_per_building'.
    Empty dict if the file is not found.
    """
    def parse_pct(val) -> float | None:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return None
        s = str(val).strip()
        if s.lower() in ('trend', 'remainder', ''):
            return None
        try:
            return float(s.replace('%', '').strip()) / 100.0
        except ValueError:
            return None

    def parse_year(val) -> int | None:
        """Parse a single year value. 'first' -> LAST_HIST_YEAR + 1."""
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return None
        s = str(val).strip().lower()
        if s == 'first':
            return LAST_HIST_YEAR + 1
        try:
            return int(float(s))
        except ValueError:
            return None

    def parse_period(row, prefix) -> tuple[int, int] | None:
        """Read start/end columns, return (start, end+1) exclusive."""
        start = parse_year(row.get(f'{prefix} start'))
        end   = parse_year(row.get(f'{prefix} end'))
        if start is None or end is None:
            return None
        return start, end + 1

    try:
        raw = pd.read_csv(assumptions_csv)
    except FileNotFoundError:
        return {}

    params = {}

    # -- 1. Housing stock — activity-style CAGR (config/assumption/activity-cagr-projections.csv)
    cagr_start, cagr_end, periods = load_cagr_assumptions('Residential', activity_cagr_csv)
    params['housing_stock'] = {
        'cagr_start': cagr_start,
        'cagr_end':   cagr_end,
        'periods':    periods,
    }

    # -- 2. Building shares — trend then dampener ------------------------------
    bs_row = raw[(raw['Variable'] == 'Housing by type') &
                 (raw['Variable.1'] == 'Detached')].iloc[0]
    trend_yrs    = parse_period(bs_row, '1st period') or (LAST_HIST_YEAR + 1, 2031)
    decline1_yrs = parse_period(bs_row, '2nd period') or (2031, 2051)
    decline2_yrs = parse_period(bs_row, '3rd period') or (2051, 2101)
    decline1_rate = parse_pct(bs_row['2nd period rate']) or -0.05
    decline2_rate = parse_pct(bs_row['3rd period rate']) or -0.10

    params['building_shares'] = {
        'method': 'trend_dampener',
        'trend_start': 2000,
        'trend_end': LAST_HIST_YEAR,
        'trend_period': trend_yrs,
        'decline_periods': [
            (decline1_yrs[0], decline1_yrs[1], decline1_rate),
            (decline2_yrs[0], decline2_yrs[1], decline2_rate),
        ],
    }

    # -- 3. Floorspace — trend then dampener -----------------------------------
    fs_row = raw[raw['Variable'] == 'Floorspace'].iloc[0]
    fs_trend_yrs    = parse_period(fs_row, '1st period') or (LAST_HIST_YEAR + 1, 2031)
    fs_decline1_yrs = parse_period(fs_row, '2nd period') or (2031, 2051)
    fs_decline2_yrs = parse_period(fs_row, '3rd period') or (2051, 2101)
    fs_rate1 = parse_pct(fs_row['2nd period rate']) or -0.05
    fs_rate2 = parse_pct(fs_row['3rd period rate']) or -0.10

    params['floorspace_per_building'] = {
        'method': 'trend_dampener',
        'trend_start': 2000,
        'trend_end': LAST_HIST_YEAR,
        'trend_period': fs_trend_yrs,
        'decline_periods': [
            (fs_decline1_yrs[0], fs_decline1_yrs[1], fs_rate1),
            (fs_decline2_yrs[0], fs_decline2_yrs[1], fs_rate2),
        ],
    }

    return params


# ==============================================================================
# TABLE LOADING
# ==============================================================================

def load_tables(province_code: str) -> dict:
    """
    Load CEUD Excel sheets for a province and return them as Polars DataFrames.

    Parameters
    ----------
    province_code : str
        2-letter code (e.g. 'BC', 'ON').

    Returns
    -------
    dict mapping sheet names to pl.DataFrame.

    Raises
    ------
    FileNotFoundError if the province's data file does not exist.
    """
    file_path = SOURCE_DIR / f"res_{province_code.lower()}_e.xls"
    if not file_path.exists():
        raise FileNotFoundError(f"Data file not found: {file_path}")

    table_names = [
        "Table 3", "Table 4", "Table 6", "Table 10", "Table 11", "Table 13",
        "Table 15", "Table 18", "Table 19", "Table 20", "Table 22", "Table 23",
        "Table 24", "Table 25", "Table 27", "Table 31",
    ]
    return {name: pl.read_excel(str(file_path), sheet_name=name, has_header=False)
            for name in table_names}


# ==============================================================================
# EXTRACTION — HOUSING STOCK
# ==============================================================================

def extract_housing_stock(province: str, tables: dict) -> list[pl.DataFrame]:
    """
    Extract total housing stock (thousands → units) and per-type stock.

    Returns
    -------
    list of pl.DataFrame
        One long-format DataFrame per variable extracted.
    """
    t15 = tables["Table 15"]
    building_types = ["Single Detached", "Single Attached", "Apartments", "Mobile Homes"]

    total_raw = row_to_series(t15, "Total Housing Stock (thousands)") * 1000
    frames = [_long(province, 'housing_thousand', '', 'service_request', 'household', total_raw)]

    for bt in building_types:
        s = row_to_series(t15, bt, match_n=0)
        frames.append(_long(province, 'housing_by_type', bt, 'service_request', 'household', s))

    return frames


# ==============================================================================
# EXTRACTION — BUILDING SHARES
# ==============================================================================

def extract_building_shares(province: str, tables: dict) -> list[pl.DataFrame]:
    """
    Extract building share percentages as fractions (0–1).

    Returns
    -------
    list of pl.DataFrame
    """
    t15 = tables["Table 15"]
    building_types = ["Single Detached", "Single Attached", "Apartments", "Mobile Homes"]

    frames = []
    for bt in building_types:
        s = pct_series(t15, bt, match_n=1)
        frames.append(_long(province, 'building_shares', bt, 'market_share_total', '%', s))

    return frames


# ==============================================================================
# EXTRACTION — FLOORSPACE PER BUILDING
# ==============================================================================

def extract_floorspace_per_building(province: str, tables: dict) -> list[pl.DataFrame]:
    """
    Compute floor space per building (m²/building) = total_fs_m2 / stock_units.

    Returns
    -------
    list of pl.DataFrame
    """
    t15, t18 = tables["Table 15"], tables["Table 18"]
    building_types = ["Single Detached", "Single Attached", "Apartments", "Mobile Homes"]

    frames = []
    for bt in building_types:
        fs_m2   = row_to_series(t18, bt, match_n=0) * 1e6   # million m² → m²
        stock   = row_to_series(t15, bt, match_n=0) * 1000  # thousands → units
        ratio   = fs_m2 / stock.replace(0, np.nan)
        frames.append(_long(province, 'floorspace_per_building', bt,
                            'service_request', 'm2/building', ratio))

    return frames


# ==============================================================================
# EXTRACTION — APPLIANCES
# ==============================================================================

def extract_appliances(province: str, tables: dict) -> list[pl.DataFrame]:
    """
    Extract appliances per household for each appliance type.

    Returns
    -------
    list of pl.DataFrame
    """
    t31 = tables["Table 31"]

    appliance_mapping = {
        "Refrigerator":      "Refrigerators",
        "Freezer":           "Freezers",
        "Range":             "Ranges",
        "Dishwasher":        "Dishwashing",
        "Clothes Washer":    "Clothes Washing",
        "Other Appliances1": "Minor Appliances",
    }

    frames = []
    for excel_name, cims_name in appliance_mapping.items():
        try:
            s = row_to_series(t31, excel_name, match_n=1)
            frames.append(_long(province, 'appliances_per_household', cims_name,
                                'service_request', 'unit/building', s))
        except KeyError:
            pass

    return frames


# ==============================================================================
# EXTRACTION — VINTAGE BINS
# ==============================================================================

def extract_vintages(province: str, tables: dict,
                     building_shares_df: pl.DataFrame) -> list[pl.DataFrame]:
    """
    Aggregate vintage (age) bins by density type.

    Low/med density = weighted average of Single Detached, Single Attached,
    Mobile Homes using their building shares as weights.
    High density = Apartments.

    Parameters
    ----------
    building_shares_df : pl.DataFrame
        Output of extract_building_shares — used for weighting.

    Returns
    -------
    list of pl.DataFrame
    """
    t19, t20 = tables["Table 19"], tables["Table 20"]
    is_mb = province.upper() == 'MB'
    last_label = "2022_after" if is_mb else "2021_after"

    vintage_labels = [
        "Before 1946", "1946–1960", "1961–1977", "1978–1983", "1984–1995",
        "1996–2000", "2001–2005", "2006–2010", "2011–2015", "2016_2020",
        last_label,
    ]

    # Pull all raw vintage fractions into a dict of {label: {bt: series}}
    raw = {
        "Single Detached": {lbl: pct_series(t19, lbl, match_n=1) for lbl in vintage_labels},
        "Single Attached":  {lbl: pct_series(t19, lbl, match_n=3) for lbl in vintage_labels},
        "Apartments":       {lbl: pct_series(t20, lbl, match_n=1) for lbl in vintage_labels},
        "Mobile Homes":     {lbl: pct_series(t20, lbl, match_n=3) for lbl in vintage_labels},
    }

    # Build weight series for the three low/med types from building_shares_df
    def _weight(bt: str) -> pd.Series:
        return pl_to_series(building_shares_df.filter(pl.col('category') == bt))

    w_det  = _weight("Single Detached")
    w_att  = _weight("Single Attached")
    w_mob  = _weight("Mobile Homes")
    w_tot  = w_det.add(w_att, fill_value=0).add(w_mob, fill_value=0).replace(0, np.nan)

    def _weighted_avg(label: str) -> pd.Series:
        """Weighted average of Detached, Attached, Mobile for one vintage label."""
        numerator = (
            raw["Single Detached"][label].mul(w_det, fill_value=0)
            .add(raw["Single Attached"][label].mul(w_att, fill_value=0), fill_value=0)
            .add(raw["Mobile Homes"][label].mul(w_mob, fill_value=0), fill_value=0)
        )
        return numerator / w_tot

    # Aggregate into CIMS vintage bins
    bin_map_lowmed = {
        "<1960":     ["Before 1946", "1946–1960"],
        "1961-1980": ["1961–1977", "1978–1983"],
        "1981-2000": ["1984–1995", "1996–2000"],
        "2001-2020": ["2001–2005", "2006–2010", "2011–2015", "2016_2020"],
        "2021-2035": [last_label],
    }

    frames = []
    for bin_name, labels in bin_map_lowmed.items():
        s = sum(_weighted_avg(lbl) for lbl in labels)
        frames.append(_long(province, 'vintage_bins_lowmed', bin_name,
                            'market_share_total', '%', s))

    bin_map_high = {
        "<1960":     ["Before 1946", "1946–1960"],
        "1961-1980": ["1961–1977", "1978–1983"],
        "1981-2000": ["1984–1995", "1996–2000"],
        "2001-2020": ["2001–2005", "2006–2010", "2011–2015", "2016_2020"],
        "2021-2035": [last_label],
    }
    for bin_name, labels in bin_map_high.items():
        s = sum(raw["Apartments"][lbl] for lbl in labels)
        frames.append(_long(province, 'vintage_bins_high', bin_name,
                            'market_share_total', '%', s))

    return frames


# ==============================================================================
# EXTRACTION — HEATING TECHNOLOGIES
# ==============================================================================

def _extract_heating_bucket(table: pl.DataFrame, tech_rows: list[str]) -> pd.Series:
    """Sum one or more CEUD heating rows (already converted to fractions)."""
    if not tech_rows:
        return pd.Series(dtype=float)
    parts = []
    for row_label in tech_rows:
        try:
            parts.append(pct_series(table, row_label, match_n=1))
        except KeyError:
            pass
    if not parts:
        return pd.Series(dtype=float)
    total = parts[0]
    for p in parts[1:]:
        total = total.add(p, fill_value=0)
    return total


def _weighted_heat(tech_series: dict[str, pd.Series],
                   w_det: pd.Series, w_att: pd.Series,
                   w_mob: pd.Series) -> dict[str, pd.Series]:
    """
    Weighted average of Detached, Attached, Mobile heating shares.

    Parameters
    ----------
    tech_series : dict mapping tech_name → {bt: pd.Series}
        Outer key = CIMS tech name. Inner key = building type.
    w_det, w_att, w_mob : pd.Series
        Building-share weights for each of the three low/med types.

    Returns
    -------
    dict mapping tech_name → weighted pd.Series
    """
    w_tot = w_det.add(w_att, fill_value=0).add(w_mob, fill_value=0).replace(0, np.nan)
    out = {}
    for tech, bt_map in tech_series.items():
        num = (
            bt_map.get('det', pd.Series(dtype=float)).mul(w_det, fill_value=0)
            .add(bt_map.get('att', pd.Series(dtype=float)).mul(w_att, fill_value=0), fill_value=0)
            .add(bt_map.get('mob', pd.Series(dtype=float)).mul(w_mob, fill_value=0), fill_value=0)
        )
        out[tech] = num / w_tot
    return out


# Backup-fuel ASHP technology → CEUD heating-tech keys whose combined share
# defines that backup fuel's weight in the split. Order doesn't matter.
_ASHP_BACKUP_FUEL_SOURCES: dict[str, tuple[str, ...]] = {
    "Electricity_ASHP_Natural Gas_Backup": (
        "Natural Gas_Furnace_Low Efficiency",
        "Natural Gas_Furnace_Medium Efficiency",
        "Natural Gas_Furnace_High Efficiency",
    ),
    "Electricity_ASHP_Electricity_Backup": (
        "Electricity_Resistance_High Efficiency",
    ),
    "Electricity_ASHP_Oil_Backup": (
        "Light Fuel Oil_Furnace_Low Efficiency",
        "Light Fuel Oil_Furnace_Medium Efficiency",
        "Light Fuel Oil_Furnace_High Efficiency",
    ),
    "Electricity_ASHP_Wood_Backup": (
        "Wood_Furnace_Low Efficiency",
    ),
}


# Provinces where oil and wood heating are common enough that the model
# defines dedicated Electricity_ASHP_Oil_Backup / _Wood_Backup technologies
# (fixed_data/residential_*.csv). Everywhere else, only gas/electric backup
# ASHP technologies exist, so the CEUD 'Heat Pump' share must be split
# between just those two.
_ASHP_OIL_WOOD_PROVINCES = {'NB', 'NS', 'PE', 'NL', 'QC'}


def _split_ashp_backup(techs: dict[str, pd.Series], province: str) -> dict[str, pd.Series]:
    """
    Split CEUD's undifferentiated 'Heat Pump' share across backup-fuel ASHP
    technologies (gas, electric, and — in provinces with a dedicated
    technology for it — oil, wood).

    CEUD reports a single 'Heat Pump' row with no backup-fuel detail. We
    assume a household adopting an ASHP keeps its existing furnace as
    backup, so the split mirrors the region's existing non-heat-pump
    heating mix rather than defaulting entirely to gas. Regions with none
    of the applicable fuels present locally get an even split across
    whichever backup techs apply there, so the shares still sum to the
    original 'Heat Pump' total.

    Parameters
    ----------
    techs : dict mapping tech_name → pd.Series
        Must contain 'Electricity_ASHP_Natural Gas_Backup' (currently 100%
        of the CEUD 'Heat Pump' share) plus the region's Natural Gas, Light
        Fuel Oil, Wood, and Electricity resistance series to derive the
        split from.
    province : str
        Two-letter province/territory code. Only provinces in
        _ASHP_OIL_WOOD_PROVINCES get Oil_Backup / Wood_Backup shares;
        elsewhere the split is gas vs. electric only, matching the
        technologies actually defined in fixed_data for that region.

    Returns
    -------
    dict with each applicable backup-fuel ASHP entry replaced by its share
    of the original 'Heat Pump' total. Electricity_ASHP_Oil_Backup and
    Electricity_ASHP_Wood_Backup are dropped entirely for provinces outside
    _ASHP_OIL_WOOD_PROVINCES.
    """
    heat_pump = techs.get("Electricity_ASHP_Natural Gas_Backup", pd.Series(dtype=float))
    if heat_pump.empty:
        return techs

    fuel_sources = dict(_ASHP_BACKUP_FUEL_SOURCES)
    if province.upper() not in _ASHP_OIL_WOOD_PROVINCES:
        fuel_sources.pop("Electricity_ASHP_Oil_Backup", None)
        fuel_sources.pop("Electricity_ASHP_Wood_Backup", None)

    fuel_totals = {}
    for backup_tech, source_keys in fuel_sources.items():
        s = pd.Series(0.0, index=heat_pump.index)
        for key in source_keys:
            s = s.add(techs.get(key, pd.Series(dtype=float)), fill_value=0)
        fuel_totals[backup_tech] = s

    total = pd.Series(0.0, index=heat_pump.index)
    for s in fuel_totals.values():
        total = total.add(s, fill_value=0)
    total = total.replace(0, np.nan)

    n_fuels = len(fuel_sources)
    techs = dict(techs)
    techs.pop("Electricity_ASHP_Oil_Backup", None)
    techs.pop("Electricity_ASHP_Wood_Backup", None)
    for backup_tech, s in fuel_totals.items():
        ratio = (s / total).fillna(1.0 / n_fuels)
        techs[backup_tech] = heat_pump * ratio
    return techs


# CIMS heating technology -> CEUD heating-system rows (Tables 22-25, Table 8).
# Dual systems are assigned wholly to the first-named fuel's technology.
# CEUD's single 'Heat Pump' row lands on Electricity_ASHP_Natural Gas_Backup and
# is then re-split across backup fuels by _split_ashp_backup (Cold only).
COLD_HEATING_BUCKETS: dict[str, list[str]] = {
    "Natural Gas_Furnace_Low Efficiency":      ["Natural Gas – Normal Efficiency", "Natural Gas/Electric"],
    "Natural Gas_Furnace_Medium Efficiency":   ["Natural Gas – Medium Efficiency"],
    "Natural Gas_Furnace_High Efficiency":     ["Natural Gas – High Efficiency"],
    "Propane_Furnace_Medium Efficiency":       ["Other1"],
    "Electricity_Resistance_High Efficiency":  ["Electric"],
    "Light Fuel Oil_Furnace_Low Efficiency":   ["Heating Oil – Normal Efficiency", "Heating Oil/Electric"],
    "Light Fuel Oil_Furnace_Medium Efficiency":["Heating Oil – Medium Efficiency"],
    "Light Fuel Oil_Furnace_High Efficiency":  ["Heating Oil – High Efficiency"],
    "Wood_Furnace_Low Efficiency":             ["Wood", "Wood/Electric", "Wood/Heating Oil"],
    'Natural Gas_ASHP_Natural Gas_Backup':     [],
    "Electricity_ASHP_Natural Gas_Backup":     ["Heat Pump"],
    "Electricity_ASHP_Electricity_Backup":     [],
    "Electricity_ASHP_Oil_Backup":             [],
    "Electricity_ASHP_Wood_Backup":            [],
}

MARINE_HEATING_BUCKETS: dict[str, list[str]] = {
    "Natural Gas_Furnace_Low Efficiency":      ["Natural Gas – Normal Efficiency", "Natural Gas/Electric"],
    "Natural Gas_Furnace_Medium Efficiency":   ["Natural Gas – Medium Efficiency"],
    "Natural Gas_Furnace_High Efficiency":     ["Natural Gas – High Efficiency"],
    "Propane_Furnace_Medium Efficiency":       ["Other1"],
    "Electricity_Resistance_High Efficiency":  ["Electric"],
    "Light Fuel Oil_Furnace_Low Efficiency":   ["Heating Oil – Normal Efficiency", "Heating Oil/Electric"],
    "Light Fuel Oil_Furnace_Medium Efficiency":["Heating Oil – Medium Efficiency"],
    "Light Fuel Oil_Furnace_High Efficiency":  ["Heating Oil – High Efficiency"],
    "Wood_Furnace_Low Efficiency":             ["Wood", "Wood/Electric", "Wood/Heating Oil"],
    "Natural Gas_ASHP":                        [],
    "Electricity_ASHP":                        ["Heat Pump"],
}

LOWMED_TYPES = ("Single Detached", "Single Attached", "Mobile Homes")
HIGH_TYPES = ("Apartments",)


def _stock_based_heating_shares(tables: dict, building_shares_df: pl.DataFrame,
                                buckets: dict[str, list[str]]
                                ) -> tuple[dict[str, pd.Series], dict[str, pd.Series]]:
    """Heating shares as a fraction of dwellings (Tables 22-25 'Shares (%)' rows).

    LowMed is the building-share-weighted average of Detached, Attached and
    Mobile; High is Apartments.  Returns (lowmed, high) dicts of tech -> Series.
    """
    t22, t23, t24, t25 = (tables["Table 22"], tables["Table 23"],
                           tables["Table 24"], tables["Table 25"])

    def _weight(bt: str) -> pd.Series:
        return pl_to_series(building_shares_df.filter(pl.col('category') == bt))

    by_tech_lowmed, high = {}, {}
    for tech, row_labels in buckets.items():
        by_tech_lowmed[tech] = {
            'det': _extract_heating_bucket(t22, row_labels),
            'att': _extract_heating_bucket(t23, row_labels),
            'mob': _extract_heating_bucket(t25, row_labels),
        }
        high[tech] = _extract_heating_bucket(t24, row_labels)

    lowmed = _weighted_heat(by_tech_lowmed, _weight("Single Detached"),
                            _weight("Single Attached"), _weight("Mobile Homes"))
    return lowmed, high


# Heat from the second-named fuel of a CEUD dual system goes to this technology
# (the first-named fuel's heat stays in the bucket that lists the dual system).
# Must agree with residential_heating_intensity.DUAL_SYSTEM_TECH.
DUAL_SECONDARY_TECH = {
    'Wood/Electric':        'Electricity_Resistance_High Efficiency',
    'Wood/Heating Oil':     'Light Fuel Oil_Furnace_Low Efficiency',
    'Natural Gas/Electric': 'Electricity_Resistance_High Efficiency',
    'Heating Oil/Electric': 'Electricity_Resistance_High Efficiency',
}


def heat_by_type_and_system(province: str) -> dict[int, pd.DataFrame]:
    """Delivered space heat (PJ) by building type x CEUD heating system, per year.

    Uses the same allocation and efficiencies as residential_heating_intensity.py
    (the heating service): system stock (Tables 22-25) x provincial energy per
    unit (Table 8), balanced by IPF to Table 6 / Table 8 totals, then x
    efficiency -- by default the model's own (Options.efficiency_basis).
    Single systems are columns under their CEUD name; each dual system is two
    columns, '<dual>|1' (80 % of its fuel, first-named fuel) and '<dual>|2'
    (the rest), each at its own component efficiency.
    """
    opts = _heat_mod.Options()
    inp = _heat_mod.apply_efficiency_basis(_heat_mod.load_region(province.upper()), opts)
    p = opts.dual_primary_share
    out = {}
    for year in inp.sh_by_type.index:
        fuel = _heat_mod.allocate_fuel_ipf(inp, year)
        heat = pd.DataFrame(index=fuel.index)
        for s in _heat_mod.SINGLE_SYSTEMS:
            e = inp.eff_single.at[year, s] if year in inp.eff_single.index else np.nan
            heat[s] = fuel[s] * (0.0 if pd.isna(e) else e)
        for d, (e1, e2) in inp.eff_dual.items():
            a, b = e1.get(year, np.nan), e2.get(year, np.nan)
            heat[f'{d}|1'] = fuel[d] * p * (0.0 if pd.isna(a) else a)
            heat[f'{d}|2'] = fuel[d] * (1 - p) * (0.0 if pd.isna(b) else b)
        out[int(year)] = heat
    return out


def _heat_buckets(buckets: dict[str, list[str]]) -> dict[str, list[str]]:
    """Bucket rows as heat_by_type_and_system columns: a listed dual system
    becomes its first-named component; its second component is added to
    DUAL_SECONDARY_TECH's bucket."""
    out = {tech: [f'{r}|1' if r in _heat_mod.DUAL_SYSTEMS else r for r in rows]
           for tech, rows in buckets.items()}
    for rows in buckets.values():
        for r in rows:
            if r in _heat_mod.DUAL_SYSTEMS:
                tech = DUAL_SECONDARY_TECH[r]
                if tech not in out:
                    raise KeyError(f'{r}: secondary technology {tech} is not a heating bucket')
                out[tech].append(f'{r}|2')
    return out


def _heat_based_heating_shares(province: str, buckets: dict[str, list[str]]
                               ) -> tuple[dict[str, pd.Series], dict[str, pd.Series]]:
    """Heating shares as a fraction of delivered space heat.

    LowMed pools the heat of Detached, Attached and Mobile (so each type is
    weighted by its heat, not its dwelling count); High is Apartments.
    Returns (lowmed, high) dicts of tech -> year-indexed Series.
    """
    heat = heat_by_type_and_system(province)
    heat_rows = _heat_buckets(buckets)

    def _shares(types: tuple[str, ...]) -> dict[str, pd.Series]:
        out = {tech: {} for tech in buckets}
        for year, mat in heat.items():
            by_system = mat.loc[list(types)].sum(axis=0)
            total = by_system.sum()
            for tech, rows in heat_rows.items():
                out[tech][year] = (by_system[rows].sum() / total) if total > 0 else np.nan
        return {tech: pd.Series(v, dtype=float).sort_index() for tech, v in out.items()}

    lowmed, high = _shares(LOWMED_TYPES), _shares(HIGH_TYPES)
    # Match the stock basis's row set: an unmapped tech is an explicit zero at
    # LowMed (weighted average of nothing) but emits no rows at High.
    for tech, rows in buckets.items():
        if not rows:
            high[tech] = pd.Series(dtype=float)
    return lowmed, high


def extract_heating_technologies(province: str, tables: dict,
                                  building_shares_df: pl.DataFrame,
                                  basis: str = HEATING_SHARE_BASIS) -> list[pl.DataFrame]:
    """
    Extract heating technology market shares by density type and climate zone.

    BC receives both Cold and Marine data.  All other provinces get Cold only
    (the Marine buckets hold the same CEUD numbers under Marine tech names).

    Parameters
    ----------
    building_shares_df : pl.DataFrame
        Output of extract_building_shares — used for weighting (stock basis).
    basis : {'heat', 'stock'}
        'heat'  — share of delivered space heat (CIMS market shares are shares
                  of the service a node provides).
        'stock' — share of dwellings by heating system (CEUD Tables 22-25).

    Returns
    -------
    list of pl.DataFrame
    """
    if basis not in ('heat', 'stock'):
        raise ValueError(f"basis must be 'heat' or 'stock', got {basis!r}")
    is_bc = province.upper() == 'BC'

    def _compute(buckets):
        if basis == 'heat':
            return _heat_based_heating_shares(province, buckets)
        return _stock_based_heating_shares(tables, building_shares_df, buckets)

    climates = [('cold', COLD_HEATING_BUCKETS)]
    if is_bc:
        climates.append(('marine', MARINE_HEATING_BUCKETS))

    frames = []
    for climate, buckets in climates:
        lowmed, high = _compute(buckets)
        if climate == 'cold':
            lowmed = _split_ashp_backup(lowmed, province)
            high = _split_ashp_backup(high, province)
        for tech, s in lowmed.items():
            frames.append(_long(province, f'heating_lowmed_{climate}', tech,
                                'market_share_total', '%', s))
        for tech, s in high.items():
            frames.append(_long(province, f'heating_high_{climate}', tech,
                                'market_share_total', '%', s))
    return frames


# ==============================================================================
# EXTRACTION — COOLING TECHNOLOGIES
# ==============================================================================

def extract_cooling_technologies(province: str, tables: dict) -> list[pl.DataFrame]:
    """
    Extract cooling technology market shares as fractions.

    For Territories (TR), missing 2002 and 2014 values are filled from the
    adjacent year.

    Returns
    -------
    list of pl.DataFrame
    """
    t4 = tables["Table 4"]

    frames = []
    for cooling_type in ["Room", "Central"]:
        s = pct_series(t4, cooling_type, match_n=1)

        # Territories: patch known missing years
        if province.upper() == 'TR':
            for miss, fill in [(2002, 2001), (2014, 2013)]:
                if fill in s.index and (
                    miss not in s.index or
                    pd.isna(s.get(miss, np.nan)) or
                    s.get(miss, 0) == 0
                ):
                    s[miss] = s[fill]

        frames.append(_long(province, 'cooling_share_data', cooling_type,
                            'service_request', 'GJ/GJ', s))

    return frames


# ==============================================================================
# EXTRACTION — END-USE INTENSITIES (cooling, heating, minor appliances)
# ==============================================================================
#
# CEUD reports each end use's total energy intensity directly (e.g. GJ per m2
# of floor space, GJ per household). Unlike the technology/density *shares*
# extracted above, these intensities carry real annual variation (weather,
# equipment penetration, etc.) that the hand-curated fixed_data constants they
# replace do not.
# ==============================================================================

def extract_lighting_total(province: str, tables: dict) -> list[pl.DataFrame]:
    """
    Absolute province-wide Lighting energy total (PJ) from Table 3 -- used
    downstream to calibrate the Building Type.{Density}.Lighting constant
    against CEUD's real total. CEUD doesn't survey lighting by bulb
    technology, so this is the only Lighting quantity it can inform.

    Returns
    -------
    list of pl.DataFrame
    """
    t3 = tables["Table 3"]
    total_pj = row_to_series(t3, "Total Lighting Energy Use2 (PJ)")
    return [_long(province, 'lighting_total_pj', '', 'service_request', 'PJ', total_pj)]


def extract_cooling_intensity(province: str, tables: dict) -> list[pl.DataFrame]:
    """
    Space cooling energy intensity (GJ/m2 of floor space) from Table 4.

    Returns
    -------
    list of pl.DataFrame
    """
    t4 = tables["Table 4"]
    s = row_to_series(t4, "Energy Intensity (MJ/m2)") / 1000.0  # MJ -> GJ

    # Absolute province-wide total (PJ) -- used downstream to calibrate the
    # Building Type.{Density}.Cooling constant against CEUD's real total.
    total_pj = row_to_series(t4, "Total Space Cooling Energy Use2 (PJ)")

    return [
        _long(province, 'cooling_intensity', '', 'service_request', 'GJ/m2', s),
        _long(province, 'cooling_total_pj', '', 'service_request', 'PJ', total_pj),
    ]


def extract_cooling_efficiency(province: str, tables: dict) -> list[pl.DataFrame]:
    """
    Cooling system stock and efficiencies from Table 27, for Room (EER) and
    Central (SEER): 'cooling_new_eff' (new units sold that year),
    'cooling_stock_eff' (stock average) and 'cooling_stock' (units).
    CEUD publishes the efficiencies nationally (the same in every file).
    """
    t27 = tables["Table 27"]
    frames = []
    for cat, label in [('Room', 'Room (EER)1'), ('Central', 'Central (SEER)2')]:
        frames.append(_long(province, 'cooling_new_eff', cat, 'service_request', 'EER/SEER',
                            row_to_series(t27, label, match_n=0)))
        frames.append(_long(province, 'cooling_stock_eff', cat, 'service_request', 'EER/SEER',
                            row_to_series(t27, label, match_n=1)))
        frames.append(_long(province, 'cooling_stock', cat, 'service_request', 'unit',
                            row_to_series(t27, cat, match_n=0) * 1000))
    return frames


# CIMS appliance node -> CEUD row label (Tables 13 and 31)
TURNOVER_APPLIANCES = {'Refrigerators': 'Refrigerator', 'Freezers': 'Freezer', 'Ranges': 'Range'}


def extract_appliance_stock_energy(province: str, tables: dict) -> list[pl.DataFrame]:
    """
    Per TURNOVER_APPLIANCES node: 'appliance_energy_pj' (Table 13, all fuels),
    'appliance_stock' (Table 31, units) and, for Ranges, 'appliance_stock_ng'
    (Table 31 natural gas range stock, units).
    """
    t13, t31 = tables["Table 13"], tables["Table 31"]
    frames = []
    for node, label in TURNOVER_APPLIANCES.items():
        frames.append(_long(province, 'appliance_energy_pj', node, 'service_request', 'PJ',
                            row_to_series(t13, label, match_n=0)))
        frames.append(_long(province, 'appliance_stock', node, 'service_request', 'unit',
                            row_to_series(t31, label, match_n=0) * 1000))
    # 'Range' rows in Table 31: stock, per household, electric stock, electric
    # per household, natural gas stock, natural gas per household.
    frames.append(_long(province, 'appliance_stock_ng', 'Ranges', 'service_request', 'unit',
                        row_to_series(t31, 'Range', match_n=4) * 1000))
    return frames


def extract_heating_intensity(province: str, tables: dict) -> list[pl.DataFrame]:
    """
    Space heating energy intensity (GJ/m2 of floor space) from Table 6.

    Province-wide (CEUD has no climate-zone split); the same series is used
    downstream for both Cold and Marine heating in BC.

    Returns
    -------
    list of pl.DataFrame
    """
    t6 = tables["Table 6"]
    s = row_to_series(t6, "Energy Intensity (GJ/m2)")
    return [_long(province, 'heating_intensity', '', 'service_request', 'GJ/m2', s)]


def extract_minor_appliance_intensity(province: str, tables: dict) -> list[pl.DataFrame]:
    """
    "Other Appliances" (minor appliances) energy intensity (GJ/household)
    from Table 13, computed as Other Appliances energy (PJ) / Total Households.

    Returns
    -------
    list of pl.DataFrame
    """
    t13 = tables["Table 13"]
    energy_pj  = row_to_series(t13, "Other Appliances3", match_n=0)
    households = row_to_series(t13, "Total Households (thousands)")
    gj_per_household = (energy_pj * 1000.0) / households  # PJ -> GJ, thousands -> households
    return [_long(province, 'minor_appliance_gj', '', 'service_request', 'GJ/household',
                  gj_per_household)]


# ==============================================================================
# EXTRACTION — WATER HEATING
# ==============================================================================

def _wh_service_request(province: str) -> dict[tuple[str, str], float]:
    """Fuel per unit of water-heating service (GJ/GJ) by (density, technology).

    Read from the region's fixed_data residential CSV — the same coefficients
    CIMS uses — so that fuel shares convert to the service shares CIMS
    competes on.  TR uses YT's file.  Values are flat over time; the 2000
    column is used.
    """
    region = 'yt' if province.upper() == 'TR' else province.lower()
    df = pd.read_csv(WH_FIXED_DATA_DIR / f'residential_{region}.csv', encoding='utf-8-sig')
    out = {}
    for density in ('LowMed', 'High'):
        branch = f'CIMS.CAN.{region.upper()}.Residential.Water Heating.{density} Density'
        rows = df[(df['Branch'] == branch) & (df['Parameter'] == 'service_request')]
        for _, r in rows.iterrows():
            out[(density, r['Technology'])] = float(r['2000'])
    return out


def extract_water_heating(province: str, tables: dict,
                           building_shares_df: pl.DataFrame,
                           heating_df: pl.DataFrame,
                           basis: str = HEATING_SHARE_BASIS,
                           fallback_heating_df: Optional[pl.DataFrame] = None) -> list[pl.DataFrame]:
    """
    Derive water heating intensity and technology shares.

    CEUD does not break water heating by efficiency tier, so we borrow the
    NG and oil efficiency split from the heating technology data.

    With basis='heat' the tier split is a split of heat (from heat-based space
    heating shares), and each fuel's CEUD energy share is converted to heat
    with the technologies' fixed_data service_request (fuel per unit of
    service):  heat_fuel = fuel_share / sum_t(tier_t * sr_t),  heat_t =
    tier_t * heat_fuel,  electricity = fuel_share / sr_elec.  Shares are then
    normalised over the technologies present.  With basis='stock' the tier
    split is applied directly to the fuel shares (the original method).

    Parameters
    ----------
    building_shares_df : pl.DataFrame
        Output of extract_building_shares.
    heating_df : pl.DataFrame
        Output of extract_heating_technologies with the same basis (cold
        climate only needed here).
    basis : {'heat', 'stock'}
    fallback_heating_df : pl.DataFrame, optional
        Stock-basis heating shares, used for a year's NG or oil tier split when
        heating_df has none (CEUD can list furnace stock with zero Table 8
        energy, e.g. NS gas 2005-2008).

    Returns
    -------
    list of pl.DataFrame
    """
    t10, t11 = tables["Table 10"], tables["Table 11"]

    def _weight(bt: str) -> pd.Series:
        return pl_to_series(building_shares_df.filter(pl.col('category') == bt))

    def _heat_tech(variable: str, category: str, source: Optional[pl.DataFrame] = None) -> pd.Series:
        """Retrieve a heating tech series from the heating DataFrame."""
        subset = (heating_df if source is None else source).filter(
            (pl.col('variable') == variable) & (pl.col('category') == category)
        )
        return pl_to_series(subset) if len(subset) > 0 else pd.Series(dtype=float)

    # Water heating shares by building type — from Table 11 Shares (%) section
    # match_n=1 picks the second occurrence of each label (the % rows, not PJ rows)
    wh_det  = pct_series(t11, "Single Detached", match_n=1)
    wh_att  = pct_series(t11, "Single Attached",  match_n=1)
    wh_apt  = pct_series(t11, "Apartments",       match_n=1)
    wh_mob  = pct_series(t11, "Mobile Homes",     match_n=1)

    # wh_lowmed = sum of detached + attached + mobile shares
    wh_lowmed = wh_det.add(wh_att, fill_value=0).add(wh_mob, fill_value=0)

    # wh_high = apartments share
    wh_high = wh_apt

    # Overall water heating energy intensity (GJ/household) — carries CEUD's
    # real annual variation, unlike the flat fixed_data constant it replaces.
    wh_intensity = row_to_series(t11, "Energy Intensity (GJ/household)")

    # Absolute province-wide total (PJ) -- used downstream to calibrate the
    # combined Non-appliance Hot Water + Dishwashing + Clothes Washing
    # contributions to the Water Heating node against CEUD's real total.
    wh_total_pj = row_to_series(t10, "Total Water Heating Energy Use (PJ)")

    # Water heating fuel shares (aggregate from t10)
    ng_wh   = pct_series(t10, "Natural Gas", match_n=1).add(
                pct_series(t10, "Other2", match_n=1), fill_value=0)
    oil_wh  = pct_series(t10, "Heating Oil", match_n=1)
    elec_wh = (pct_series(t10, "Electricity", match_n=1)
               .add(pct_series(t10, "Wood", match_n=1), fill_value=0))
    
    # NG efficiency split from cold heating data
    def _ng_total(var: str, source: Optional[pl.DataFrame] = None) -> pd.Series:
        lo = _heat_tech(var, "Natural Gas_Furnace_Low Efficiency", source)
        md = _heat_tech(var, "Natural Gas_Furnace_Medium Efficiency", source)
        hi = _heat_tech(var, "Natural Gas_Furnace_High Efficiency", source)
        return lo.add(md, fill_value=0).add(hi, fill_value=0).replace(0, np.nan)

    def _oil_total(var: str, source: Optional[pl.DataFrame] = None) -> pd.Series:
        lo = _heat_tech(var, "Light Fuel Oil_Furnace_Low Efficiency", source)
        md = _heat_tech(var, "Light Fuel Oil_Furnace_Medium Efficiency", source)
        return lo.add(md, fill_value=0).replace(0, np.nan)

    ng_tiers = ("Natural Gas_Furnace_Low Efficiency", "Natural Gas_Furnace_Medium Efficiency",
                "Natural Gas_Furnace_High Efficiency")
    oil_tiers = ("Light Fuel Oil_Furnace_Low Efficiency", "Light Fuel Oil_Furnace_Medium Efficiency")
    ng_boilers = ("Natural Gas_Boiler_Low Efficiency", "Natural Gas_Boiler_Medium Efficiency",
                  "Natural Gas_Boiler_High Efficiency")
    oil_boilers = ("Light Fuel Oil_Boiler_Low Efficiency", "Light Fuel Oil_Boiler_Medium Efficiency")
    elec_boiler = "Electricity_Boiler_High Efficiency"
    sr = _wh_service_request(province) if basis == 'heat' else {}

    def _wh_techs(var: str, density: str) -> dict[str, pd.Series]:
        def _split(boilers, tiers, total_fn):
            tot = total_fn(var)
            split = {b: _heat_tech(var, t) / tot for b, t in zip(boilers, tiers)}
            if fallback_heating_df is None:
                return split
            fb_tot = total_fn(var, fallback_heating_df)
            for b, t in zip(boilers, tiers):
                fb = _heat_tech(var, t, fallback_heating_df) / fb_tot
                idx = split[b].index.union(fb.index)
                split[b] = split[b].reindex(idx).fillna(fb.reindex(idx))
            return split

        ng_split = _split(ng_boilers, ng_tiers, _ng_total)
        oil_split = _split(oil_boilers, oil_tiers, _oil_total)
        if basis == 'stock':
            techs = {b: ng_wh * f for b, f in ng_split.items()}
            techs.update({b: oil_wh * f for b, f in oil_split.items()})
            techs[elec_boiler] = elec_wh
            return techs

        def _fuel_to_heat(fuel_share: pd.Series, split: dict[str, pd.Series]) -> dict[str, pd.Series]:
            sr_mix = None
            for b, f in split.items():
                term = f * sr[(density, b)]
                sr_mix = term if sr_mix is None else sr_mix.add(term, fill_value=0)
            heat_fuel = fuel_share / sr_mix.replace(0, np.nan)
            return {b: f * heat_fuel for b, f in split.items()}

        heat = _fuel_to_heat(ng_wh, ng_split)
        heat.update(_fuel_to_heat(oil_wh, oil_split))
        heat[elec_boiler] = elec_wh / sr[(density, elec_boiler)]
        total = None
        for h in heat.values():
            total = h.fillna(0) if total is None else total.add(h.fillna(0), fill_value=0)
        total = total.replace(0, np.nan)
        return {b: h / total for b, h in heat.items()}

    wh_tech_lowmed = _wh_techs('heating_lowmed_cold', 'LowMed')
    wh_tech_high = _wh_techs('heating_high_cold', 'High')

    frames = [
        _long(province, 'wh_lowmed', '', 'service_request', 'GJ/GJ', wh_lowmed),
        _long(province, 'wh_high',   '', 'service_request', 'GJ/GJ', wh_high),
        _long(province, 'wh_intensity', '', 'service_request', 'GJ/household', wh_intensity),
        _long(province, 'wh_total_pj', '', 'service_request', 'PJ', wh_total_pj),
    ]
    for tech, s in wh_tech_lowmed.items():
        frames.append(_long(province, 'wh_tech_lowmed', tech,
                            'market_share_total', '%', s))
    for tech, s in wh_tech_high.items():
        frames.append(_long(province, 'wh_tech_high', tech,
                            'market_share_total', '%', s))

    return frames


# ==============================================================================
# PROJECTION EXTENSIONS
# ==============================================================================

def apply_extensions(df: pl.DataFrame, province: str, params: dict) -> pl.DataFrame:
    """
    Apply projection extensions to a province's long-format DataFrame.
 
    Parameters
    ----------
    df : pl.DataFrame
        Province data in long format (output of extract_all_data before extension).
    province : str
        Upper-case province code.
    params : dict
        Output of load_projection_params().
 
    Returns
    -------
    pl.DataFrame
        Same schema as input, extended through 2100.
    """
    if not params:
        return df

    frames = [df]
 
    def _apply_to_variable(variable: str, category: str,
                           series: pd.Series, fn, **kwargs) -> pl.DataFrame:
        """Apply fn to series and return a long-format Polars frame for new years only."""
        max_hist = int(series.dropna().index.max()) if not series.dropna().empty else LAST_HIST_YEAR
        extended = fn(series, base_year=max_hist, **kwargs)
        new = extended[extended.index > max_hist]
        meta = df.filter(
            (pl.col('variable') == variable) & (pl.col('category') == category)
        ).head(1)
        if len(meta) == 0 or new.empty:
            return pl.DataFrame()
        return _long(province, variable, category,
                     pl_get_scalar(meta, 'parameter'),
                     pl_get_scalar(meta, 'unit'),
                     new,
                     pl_get_scalar(meta, 'source') if 'source' in meta.columns else 'CEUD')
 
    def _series(variable: str, category: str) -> pd.Series:
        """Extract a year-indexed pd.Series for one variable/category combination."""
        return pl_to_series(
            df.filter((pl.col('variable') == variable) & (pl.col('category') == category))
        ).sort_index()
 
    # -- 1. Housing stock — activity-style CAGR --------------------------------
    hs_params = params.get('housing_stock', {})
    if hs_params:
        _cs = hs_params['cagr_start']
        _ce = hs_params['cagr_end']
        _p  = hs_params['periods']

        def _extend_households(series, base_year,
                               cs=_cs, ce=_ce, p=_p):
            raw_cagr = compute_cagr(series, cs, min(ce, base_year))
            base_val = float(series[base_year])
            projected = extend_cagr_periods(
                base_val, raw_cagr, p, CAGR_OVERRIDES.get(province)
            )
            return pd.concat([series, projected]).sort_index()

        s = _series('housing_thousand', '')
        frames.append(_apply_to_variable('housing_thousand', '', s, _extend_households))
 
    # -- 2. Building shares — trend then dampener; Apartments = remainder ------
    bs_params = params.get('building_shares', {})
    if bs_params:
        trend_kwargs = dict(
            trend_start=bs_params['trend_start'],
            trend_end=bs_params['trend_end'],
            trend_period=bs_params['trend_period'],
            decline_periods=bs_params['decline_periods'],
        )
 
        # Extend Detached, Attached, Mobile with dampener
        projected_other = {}
        for bt in ['Single Detached', 'Single Attached', 'Mobile Homes']:
            s = _series('building_shares', bt)
            max_hist_bs = int(s.dropna().index.max()) if not s.dropna().empty else LAST_HIST_YEAR
            ext = extend_series_trend_dampener(s, base_year=max_hist_bs, **trend_kwargs)
            projected_other[bt] = ext
            frames.append(_apply_to_variable('building_shares', bt, s,
                                             extend_series_trend_dampener, **trend_kwargs))
 
        # Apartments = 1 - sum(others) for every projected year
        max_hist = int(df.filter(pl.col('variable') == 'building_shares')['year'].max())
        apts_vals = {}
        for yr in range(max_hist + 1, 2101):
            total_other = sum(
                float(projected_other[bt].loc[yr])
                if yr in projected_other[bt].index and pd.notna(projected_other[bt].loc[yr])
                else 0.0
                for bt in projected_other
            )
            apts_vals[yr] = max(1.0 - total_other, 0.0)
        apts_series = pd.Series(apts_vals)
 
        meta = df.filter(
            (pl.col('variable') == 'building_shares') &
            (pl.col('category') == 'Apartments')
        ).head(1)
        if len(meta) > 0:
            frames.append(_long(province, 'building_shares', 'Apartments',
                                pl_get_scalar(meta, 'parameter'),
                                pl_get_scalar(meta, 'unit'),
                                apts_series))

 
    # -- 3. Floorspace — trend then dampener -----------------------------------
    fs_params = params.get('floorspace_per_building', {})
    if fs_params:
        trend_kwargs = dict(
            trend_start=fs_params['trend_start'],
            trend_end=fs_params['trend_end'],
            trend_period=fs_params['trend_period'],
            decline_periods=fs_params['decline_periods'],
        )
        for bt in ['Single Detached', 'Single Attached', 'Apartments', 'Mobile Homes']:
            s = _series('floorspace_per_building', bt)
            frames.append(_apply_to_variable('floorspace_per_building', bt, s,
                                             extend_series_trend_dampener, **trend_kwargs))
    
    # -- 4. Appliances per household — constant (hold last historical value) --
    appliance_types = ['Refrigerators', 'Freezers', 'Ranges', 'Dishwashing',
                       'Clothes Washing', 'Minor Appliances']
    for app in appliance_types:
        s = _series('appliances_per_household', app)
        if not s.dropna().empty:
            frames.append(_apply_to_variable('appliances_per_household', app,
                                             s, extend_series_constant))
 
    # -- 5. Water heating intensity — constant (hold last historical value) ----
    for var in ['wh_lowmed', 'wh_high']:
        s = _series(var, '')
        frames.append(_apply_to_variable(var, '', s, extend_series_constant))

    # -- 6. Cooling — constant (hold last historical value) --------------------
    for cooling_type in ['Room', 'Central']:
        s = _series('cooling_share_data', cooling_type)
        if not s.dropna().empty:
            frames.append(_apply_to_variable('cooling_share_data', cooling_type,
                                             s, extend_series_constant))

    # -- 7. End-use intensities — constant (hold last historical value) --------
    for var in ['cooling_intensity', 'heating_intensity', 'wh_intensity',
                'minor_appliance_gj', 'wh_total_pj', 'cooling_total_pj',
                'lighting_total_pj']:
        s = _series(var, '')
        if not s.dropna().empty:
            frames.append(_apply_to_variable(var, '', s, extend_series_constant))
 
    return pl.concat([f for f in frames if f is not None and len(f) > 0],
                     how='diagonal_relaxed')

# ==============================================================================
# TERRITORY DISAGGREGATION
# ==============================================================================
#
# Rules for splitting 'TR' (Territories) data into YT, NT, NU:
#
#   - Heating/WH technology market shares  → split by RESD fuel share, then
#                                            efficiency-corrected and renormalized
#   - Wood technologies (not in RESD)      → split by total RESD energy share,
#                                            efficiency-corrected and renormalized
#   - Housing stock                        → split by population share per year
#   - Building shares, floorspace,
#     vintage bins, appliances, cooling    → identical across all three territories
#
# ==============================================================================

# Maps RESD fuel names → CEUD category names
RESD_FUEL_TO_CEUD_CATEGORIES = {
    'Natural gas': [
        'Natural Gas_Furnace_Low Efficiency',
        'Natural Gas_Furnace_Medium Efficiency',
        'Natural Gas_Furnace_High Efficiency',
        'Natural Gas_ASHP_Natural Gas_Backup',
        'Natural Gas_Boiler_Low Efficiency',
        'Natural Gas_Boiler_Medium Efficiency',
        'Natural Gas_Boiler_High Efficiency',
    ],
    # RESD 'Kerosene and stove oil' is folded into 'Light fuel oil' in
    # _build_resd_shares (RESD_FUELS_COMBINED), so these categories split on the
    # two combined. Listing them under both fuels here would make the inverted
    # map pick kerosene alone, which is suppressed or zero for NT/NU in most years.
    'Light fuel oil': [
        'Light Fuel Oil_Furnace_Low Efficiency',
        'Light Fuel Oil_Furnace_Medium Efficiency',
        'Light Fuel Oil_Furnace_High Efficiency',
        'Light Fuel Oil_Boiler_Low Efficiency',
        'Light Fuel Oil_Boiler_Medium Efficiency',
    ],
    "Gas plant natural gas liquids (NGL's)": [
        'Propane_Furnace_Medium Efficiency',
    ],
    'Primary electricity, hydro and nuclear': [
        'Electricity_Resistance_High Efficiency',
        'Electricity_ASHP_Natural Gas_Backup',
        'Electricity_ASHP_Electricity_Backup',
        'Electricity_Boiler_High Efficiency',
    ],
    '_wood_proxy': [
        'Wood_Furnace_Low Efficiency',
    ],
}

# Variables where TR value is copied identically to all three territories
IDENTICAL_VARIABLES = {
    'building_shares',
    'floorspace_per_building',
    'vintage_bins_lowmed',
    'vintage_bins_high',
    'appliances_per_household',
    'cooling_share_data',
    'wh_lowmed',
    'wh_high',
    'cooling_intensity',
    'heating_intensity',
    'wh_intensity',
    'minor_appliance_gj',
}

# Variables split by population share
POPULATION_VARIABLES = {
    'housing_thousand',
    'housing_by_type',
    'wh_total_pj',
    'cooling_total_pj',
    'lighting_total_pj',
}

# Market share variables renormalized after the territorial split
MARKET_SHARE_VARIABLES = {
    'heating_lowmed_cold',
    'heating_high_cold',
    'heating_lowmed_marine',
    'heating_high_marine',
    'wh_tech_lowmed',
    'wh_tech_high',
}

# Territory map — keys must match GEO values in the Stats Can population CSV
TERRITORY_MAP = {
    'Yukon':                 'YT',
    'Northwest Territories': 'NT',
    'Nunavut':               'NU',
}

PROJECTION_END = 2100


# RESD fuels summed into another before territorial shares are computed.
RESD_FUELS_COMBINED = {
    'Kerosene and stove oil': 'Light fuel oil',
}


def _build_resd_shares(resd_csv: Path) -> pd.DataFrame:
    """
    Load RESD CSV and return territorial energy shares by fuel and year.
    Also computes '_wood_proxy' = each territory's share of total energy.

    Returns
    -------
    pd.DataFrame with columns: year, territory, fuel, share
    """
    resd = (
        load_resd(resd_csv)
        .filter(pl.col("characteristic") == "Residential")
        .select(["year", "geo", "fuel", "value"])
        .to_pandas()
    )
    resd.columns = ['year', 'territory', 'fuel', 'demand_TJ']
    # Fold combined fuels together; suppressed (NaN) values count as 0 in the sum.
    resd['fuel'] = resd['fuel'].replace(RESD_FUELS_COMBINED)
    resd = resd.groupby(['year', 'territory', 'fuel'], as_index=False)['demand_TJ'].sum()

    national = (
        resd.groupby(['year', 'fuel'])['demand_TJ']
        .sum().rename('national_total').reset_index()
    )
    resd = resd.merge(national, on=['year', 'fuel'])
    resd['share'] = resd['demand_TJ'] / resd['national_total']
    fuel_shares = resd[['year', 'territory', 'fuel', 'share']].copy()

    terr_total = (
        resd.groupby(['year', 'territory'])['demand_TJ']
        .sum().rename('terr_total').reset_index()
    )
    grand_total = (
        resd.groupby('year')['demand_TJ']
        .sum().rename('grand_total').reset_index()
    )
    wood = terr_total.merge(grand_total, on='year')
    wood['share'] = wood['terr_total'] / wood['grand_total']
    wood['fuel'] = '_wood_proxy'

    return pd.concat(
        [fuel_shares, wood[['year', 'territory', 'fuel', 'share']]],
        ignore_index=True
    )


def _build_category_to_fuel_map() -> dict:
    """Invert RESD_FUEL_TO_CEUD_CATEGORIES into {category: resd_fuel}."""
    cat_to_fuel = {}
    for fuel, categories in RESD_FUEL_TO_CEUD_CATEGORIES.items():
        for cat in categories:
            cat_to_fuel[cat] = fuel
    return cat_to_fuel


def disaggregate_territories(
    tr_df: pl.DataFrame,
    resd_csv: Path,
    pop_csv: Path,
) -> pl.DataFrame:
    """
    Split the lumped 'TR' Territories data into YT, NT, and NU.

    For technology market share variables (heating, water heating), each TR
    share is scaled by the territory's share of TR RESD energy for that
    technology's fuel, then renormalized so shares sum to 1.

    Parameters
    ----------
    tr_df : pl.DataFrame
        Output of extract_all_data('TR', apply_projections=True).
    resd_csv : Path
        Path to RESD CSV (Statistics Canada table 25-10-0029-01).
    pop_csv : Path
        Path to quarterly population CSV (Statistics Canada table 17-10-0009-01).

    Returns
    -------
    pl.DataFrame
        Same schema as tr_df, province replaced with 'YT', 'NT', or 'NU'.
        Rows beyond PROJECTION_END are dropped. TR rows are NOT included.
    """
    resd_shares  = _build_resd_shares(resd_csv)
    pop_shares = build_population_shares(
        pop_csv,
        regions=list(TERRITORY_MAP.keys()),  # ['Yukon', 'Northwest Territories', 'Nunavut']
        projection_end=PROJECTION_END,
    )
    cat_to_fuel  = _build_category_to_fuel_map()

    # Drop any rows beyond the projection end
    tr_pd = tr_df.to_pandas()
    tr_pd = tr_pd[tr_pd['year'] <= PROJECTION_END].copy()

    output_frames = []

    for geo_name, prov_code in TERRITORY_MAP.items():

        terr_df = tr_pd.copy()
        terr_df['province'] = prov_code

        def get_resd_share(row, geo=geo_name):
            """Look up RESD fuel share for this territory/year/category."""
            fuel = cat_to_fuel.get(row['category'], '_wood_proxy')
            mask = (
                (resd_shares['territory'] == geo) &
                (resd_shares['fuel'] == fuel)
            )
            available = resd_shares[mask].sort_values('year')

            if available.empty:
                mask_proxy = (
                    (resd_shares['territory'] == geo) &
                    (resd_shares['fuel'] == '_wood_proxy')
                )
                available = resd_shares[mask_proxy].sort_values('year')
                if available.empty:
                    return np.nan

            year_match = available[available['year'] == row['year']]
            if not year_match.empty:
                return float(year_match.iloc[0]['share'])
            return float(available.iloc[-1]['share'])

        def get_pop_share(row, geo=geo_name):
            try:
                result = pop_shares.loc[
                    (pop_shares['territory'] == geo) &
                    (pop_shares['year'] == row['year']),
                    'pop_share'
                ].iloc[0]
                return result
            except (IndexError, KeyError):
                available = pop_shares[pop_shares['territory'] == geo]
                if available.empty:
                    return np.nan
                return float(available.iloc[-1]['pop_share'])

        def apply_share(row):
            var = row['variable']
            if var in IDENTICAL_VARIABLES:
                return row['value']
            if var in POPULATION_VARIABLES:
                return row['value'] * get_pop_share(row)
            # For market share variables and everything else: apply RESD fuel share
            return row['value'] * get_resd_share(row)

        terr_df['value'] = terr_df.apply(apply_share, axis=1)
        output_frames.append(terr_df)

    combined = pd.concat(output_frames, ignore_index=True)

    # ------------------------------------------------------------------
    # Renormalization for market share variables
    # ------------------------------------------------------------------
    # TR heating and water-heating shares are already shares of service
    # (delivered heat: extract_heating_technologies / extract_water_heating
    # with basis='heat'). Scaling TR heat from tech i by the territory's share
    # of TR fuel(i) energy gives the territory's heat from tech i (same
    # efficiency of a technology across territories), so renormalizing is all
    # that is needed. No efficiency step: an earlier version divided by
    # Table 32 efficiency here, which shrank heat pumps / electric and inflated
    # wood, propane and low-efficiency oil (by 5-10 points of share).
    for var in MARKET_SHARE_VARIABLES:
        var_mask = combined['variable'] == var
        if not var_mask.any():
            continue

        totals = (
            combined[var_mask]
            .groupby(['province', 'year'])['value']
            .sum()
            .rename('total')
            .reset_index()
        )
        combined = combined.merge(totals, on=['province', 'year'], how='left')
        combined.loc[var_mask, 'value'] = (
            combined.loc[var_mask, 'value'] /
            combined.loc[var_mask, 'total'].replace(0, np.nan)
        )
        combined = combined.drop(columns='total')

    return pl.from_pandas(combined)

# ==============================================================================
# MAIN EXTRACTION FUNCTION
# ==============================================================================

def extract_all_data(
    province_code: str,
    apply_projections: bool = True,
    projection_params: Optional[dict] = None,
) -> pl.DataFrame:
    """
    Extract all residential data for a province and return a single long-format
    Polars DataFrame.

    Parameters
    ----------
    province_code : str
        2-letter code (e.g. 'BC', 'ON').
    apply_projections : bool
        Whether to extend data beyond 2022 (default True).
    projection_params : dict, optional
        Pre-loaded params from load_projection_params(). Loaded from file if None.

    Returns
    -------
    pl.DataFrame
        Columns: province, variable, category, parameter, unit, source, year, value.

    Raises
    ------
    ValueError if province_code is not in PROVINCES.
    """
    province = province_code.upper()
    if province not in PROVINCES:
        raise ValueError(f"Invalid province code: {province_code}. "
                         f"Valid codes: {list(PROVINCES.keys())}")

    tables = load_tables(province)

    # Extract historical data — each function returns list[pl.DataFrame]
    frames: list[pl.DataFrame] = []
    frames += extract_housing_stock(province, tables)

    building_shares_frames = extract_building_shares(province, tables)
    frames += building_shares_frames
    building_shares_df = pl.concat(building_shares_frames)

    frames += extract_floorspace_per_building(province, tables)
    frames += extract_appliances(province, tables)
    frames += extract_vintages(province, tables, building_shares_df)

    heating_frames = extract_heating_technologies(province, tables, building_shares_df)
    frames += heating_frames
    heating_df = pl.concat(heating_frames)   # water heating borrows its tier split
    stock_heating_df = (
        None if HEATING_SHARE_BASIS == 'stock'
        else pl.concat(extract_heating_technologies(province, tables, building_shares_df, basis='stock'))
    )

    frames += extract_cooling_technologies(province, tables)
    frames += extract_water_heating(province, tables, building_shares_df, heating_df,
                                    fallback_heating_df=stock_heating_df)
    frames += extract_lighting_total(province, tables)
    frames += extract_cooling_intensity(province, tables)
    frames += extract_cooling_efficiency(province, tables)
    frames += extract_appliance_stock_energy(province, tables)
    frames += extract_heating_intensity(province, tables)
    frames += extract_minor_appliance_intensity(province, tables)

    df = pl.concat(frames, how='diagonal_relaxed')

    if apply_projections:
        if projection_params is None:
            projection_params = load_projection_params()
        df = apply_extensions(df, province, projection_params)

    return df.sort(['province', 'variable', 'category', 'year'])


# ==============================================================================
# BATCH EXTRACTION
# ==============================================================================

def extract_all_provinces(
    province_codes: Optional[list[str]] = None,
    apply_projections: bool = True,
) -> dict[str, pl.DataFrame]:
    """
    Extract data for multiple provinces.

    Parameters
    ----------
    province_codes : list of str, optional
        Codes to extract. Defaults to all provinces in PROVINCES.
    apply_projections : bool

    Returns
    -------
    dict mapping province code → pl.DataFrame
    """
    if province_codes is None:
        province_codes = list(PROVINCES.keys())

    params = load_projection_params() if apply_projections else None
    results, failed = {}, []

    for prov in province_codes:
        try:
            results[prov] = extract_all_data(prov, apply_projections, params)
        except Exception as exc:
            failed.append((prov, str(exc)))

    return results


# ==============================================================================
# MAIN
# ==============================================================================

def main(
    province_codes: Optional[list[str]] = None,
    output_dir: Path = OUTPUT_DIR,
    apply_projections: bool = True,
    export_csv: bool = True,
) -> dict[str, pl.DataFrame]:
    """
    Run the full residential pipeline and optionally export a combined CSV.

    Parameters
    ----------
    province_codes : list of str, optional
    output_dir : Path
    apply_projections : bool
    export_csv : bool

    Returns
    -------
    dict mapping province code → pl.DataFrame
    """
    if province_codes is None:
        province_codes = list(PROVINCES.keys())

    if export_csv:
        output_dir.mkdir(parents=True, exist_ok=True)

    params = load_projection_params() if apply_projections else None
    results, failed, all_frames = {}, [], []

    for prov in province_codes:
        try:
            df = extract_all_data(prov, apply_projections, params)

            if prov.upper() == 'TR':
                territory_df = disaggregate_territories(df, RESD_CSV, POP_CSV)
                for terr_code in ['YT', 'NT', 'NU']:
                    terr_data = territory_df.filter(pl.col('province') == terr_code)
                    results[terr_code] = terr_data
                    all_frames.append(terr_data)
            else:
                results[prov] = df
                all_frames.append(df)

        except Exception as exc:
            failed.append((prov, str(exc)))

    if export_csv and all_frames:
        combined = pl.concat(all_frames, how='diagonal_relaxed')
        combined = combined.with_columns(
            pl.when(pl.col('year') <= LAST_HIST_YEAR)
            .then(pl.lit('CEUD'))
            .otherwise(pl.lit('Assumptions'))
            .alias('source')
        )
        combined = combined.sort(['province', 'variable', 'category', 'year'])
        output_file = output_dir / "residential.csv"
        output_file.parent.mkdir(parents=True, exist_ok=True)
        print(f"\n✅ Residential extraction complete")
        print(f"   Total rows:          {combined.height:,}")
        print(f"   Provinces processed: {combined['province'].n_unique()}")
        print(f"   Variables:           {sorted(combined['variable'].unique().to_list())}")
        print(f"   Years covered:       {combined['year'].min()} – {combined['year'].max()}")
        print(f"   Saved to:            {output_file}")
        combined = combined.rename({
            'province': 'Region', 'variable': 'Variable', 'category': 'Category',
            'parameter': 'Parameter', 'unit': 'Unit', 'source': 'Source',
            'year': 'Year', 'value': 'Value',
        })
        combined.write_csv(str(output_file))

    if failed:
        print(f"\n⚠️  Failed provinces ({len(failed)}):")
        for prov, err in failed:
            print(f"   • {prov}: {err}")

    return results


if __name__ == "__main__":
    main()
