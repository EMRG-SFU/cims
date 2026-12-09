"""
Territory shares of CEUD's combined 'British Columbia and Territories' transport data.

CEUD publishes BC and the territories as one region (tran_bct_e.xls). The
passenger and freight scripts split that region into BC, YT, NT and NU mode by
mode: each territory gets its share of the four-region total of CER transport
energy demand for the CER sectors and technologies behind that mode
(vTrDmd-CIMS.csv), and BC keeps the remainder -- the way commercial.py splits
BC + territories by CER demand shares. Population understates the territories
several-fold (heavy trucking to mines, air and sealift to remote communities).

Years outside the CER data take the nearest CER year. A mode with no CER
demand in any of the four regions in a year falls back to the population share
passed in.
"""
from __future__ import annotations

import pandas as pd
import polars as pl

from CIMS.data_processing.common import paths

CER_TRANSPORT_CSV = paths.EXTRACTED / 'gov-can/cer/demand-data-update/vTrDmd-CIMS.csv'

BCT_REGIONS = ('BC', 'YT', 'NT', 'NU')
_CER_AREA = {'British Columbia': 'BC', 'Yukon Territory': 'YT',
             'Northwest Territory': 'NT', 'Nunavut': 'NU'}

_HEAVY_TRUCK = ('HDV8', 'HDV67')


def _cer_mode(sector: str, technology: str) -> str | None:
    """CER (Sector, Technology) -> mode key used by the transport split."""
    if sector == 'Passenger':
        return 'passenger_road'                     # LDV, LDT, bus, motorcycle
    if sector == 'Air Passenger':
        return 'passenger_air'
    if sector == 'Foreign Passenger':
        return 'passenger_international_air'
    if sector == 'Air Freight':
        return 'freight_air'
    if sector == 'Off-Road':
        return 'off_road'
    if sector == 'Freight':
        if technology.startswith('Train'):
            return 'freight_rail'
        if technology.startswith('Marine'):
            return 'freight_marine'
        if technology.startswith(_HEAVY_TRUCK):
            return 'freight_heavy_truck'
        return 'freight_light_medium'               # LDT, HDV2B3, HDV45
    return None                                     # Foreign Freight: not in CEUD


def _cer_demand() -> pd.DataFrame:
    """CER transport demand (TJ) by year, region (BC/YT/NT/NU) and mode."""
    df = pd.read_csv(CER_TRANSPORT_CSV, sep=';')
    df = df[df['Area'].isin(_CER_AREA)].copy()
    df['region'] = df['Area'].map(_CER_AREA)
    df['mode'] = [_cer_mode(s, t) for s, t in zip(df['Sector'], df['Technology'])]
    df = df[df['mode'].notna()]
    return (df.groupby(['Year', 'region', 'mode'])['Data'].sum()
              .reset_index().rename(columns={'Year': 'year', 'Data': 'tj'}))


_MARINE_FUEL = {'Heavy Fuel Oil': 'Heavy Fuel Oil', 'Diesel': 'Diesel Fuel Oil', 'Biodiesel': 'Diesel Fuel Oil',
                'HDRD': 'Diesel Fuel Oil', 'Light Fuel Oil': 'Diesel Fuel Oil'}


def marine_fuel_energy(region: str) -> dict[int, dict[str, float]]:
    """CER domestic marine freight demand (TJ) {year: {'Heavy Fuel Oil' | 'Diesel Fuel Oil': TJ}}
    for one of BC/YT/NT/NU (diesel, biodiesel, renewable diesel and light fuel oil as diesel)."""
    area = {v: k for k, v in _CER_AREA.items()}[region]
    df = pd.read_csv(CER_TRANSPORT_CSV, sep=';')
    df = df[(df['Area'] == area) & (df['Sector'] == 'Freight')
            & df['Technology'].str.startswith('Marine') & df['Fuel'].isin(_MARINE_FUEL)].copy()
    df['fuel'] = df['Fuel'].map(_MARINE_FUEL)
    out: dict[int, dict[str, float]] = {}
    for (year, fuel), tj in df.groupby(['Year', 'fuel'])['Data'].sum().items():
        out.setdefault(int(year), {})[fuel] = float(tj)
    return out


def territory_mode_shares(years: list[int],
                          pop_shares: dict[str, pd.Series]) -> dict[str, dict[str, pd.Series]]:
    """
    {mode: {region: Series(year -> share)}}: each region's share of the BC +
    territories CER demand for the mode; the four regions sum to 1 each year.
    Years outside the CER data take the nearest CER year; a mode/year with no
    demand anywhere in the four regions uses `pop_shares`. Also carries
    'population' (the `pop_shares` themselves) for callers that want it.
    """
    dem = _cer_demand()
    out: dict[str, dict[str, pd.Series]] = {}
    for mode in sorted(dem['mode'].unique()):
        piv = (dem[dem['mode'] == mode]
               .pivot_table(index='year', columns='region', values='tj', aggfunc='sum')
               .reindex(columns=list(BCT_REGIONS)).fillna(0.0))
        tot = piv.sum(axis=1)
        piv = piv[tot > 0].div(tot[tot > 0], axis=0)
        have = sorted(int(y) for y in piv.index)
        shares: dict[str, dict[int, float]] = {r: {} for r in BCT_REGIONS}
        for y in years:
            for r in BCT_REGIONS:
                if have:
                    src = min(have, key=lambda h: (abs(h - y), h < y))
                    shares[r][y] = float(piv.loc[src, r])
                else:
                    shares[r][y] = float(pop_shares[r].get(y, pop_shares[r].iloc[-1]))
        out[mode] = {r: pd.Series(v, dtype=float) for r, v in shares.items()}
    out['population'] = {r: pop_shares[r].reindex(years).ffill().bfill() for r in BCT_REGIONS}
    return out


def split_mode_activity(mode_activity: dict[str, pd.Series],
                        mode_to_cer: dict[str, str],
                        shares: dict[str, dict[str, pd.Series]]) -> dict[str, dict[str, pd.Series]]:
    """
    Split BCT activity by mode into the four regions.

    mode_activity: {model mode: Series(year -> BCT activity)}
    mode_to_cer:   {model mode: CER mode key (see _cer_mode) or 'population'}
    Returns {region: {model mode: Series(year -> activity)}}.
    """
    out: dict[str, dict[str, pd.Series]] = {r: {} for r in BCT_REGIONS}
    for mode, act in mode_activity.items():
        sh = shares[mode_to_cer[mode]]
        for r in BCT_REGIONS:
            out[r][mode] = act * sh[r].reindex(act.index).fillna(0.0)
    return out


def rebuild_rows(df: pl.DataFrame, region: str, year_values: dict[tuple[str, str], pd.Series]) -> pl.DataFrame:
    """Overwrite `value` in df rows keyed by (variable, category) with year_values[(variable, category)]."""
    if not year_values:
        return df.with_columns(pl.lit(region).alias('province'))
    lookup = pl.DataFrame(
        [(v, c, int(y), float(x)) for (v, c), s in year_values.items() for y, x in s.items()],
        schema={'variable': pl.Utf8, '_cat': pl.Utf8, 'year': df.schema['year'], 'new_value': pl.Float64},
        orient='row',
    )
    return (df.with_columns(pl.col('category').fill_null('').alias('_cat'))
              .join(lookup, on=['variable', '_cat', 'year'], how='left')
              .with_columns(pl.coalesce('new_value', 'value').alias('value'))
              .drop('new_value', '_cat')
              .with_columns(pl.lit(region).alias('province')))
