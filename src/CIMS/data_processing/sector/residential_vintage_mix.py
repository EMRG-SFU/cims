"""
Residential heating technology mix by vintage bin
=================================================

CEUD gives one heating technology mix per region x density x climate x year
(Tables 22-25, rescaled to Table 5 fuels; see residential_heating_intensity).
Before this module every vintage bin ("<bin> Bldg Code" node) got that same
mix. Here each bin gets its own mix, with the bins' heat-weighted sum equal
to CEUD's mix for every technology and year:

    seed[bin, tech] = CEUD share[tech] x fuel tilt[bin, tech] x efficiency tilt[bin, tech]
    shares          = IPF(seed): each bin sums to 1, and
                      sum over bins of heat[bin] x share[bin, tech] = heat x CEUD share[tech]

Fuel tilt (oil and wood)
    SHEU 2015 and 2019 (Tables 1.1, 3.4, 3.7, 3.9) give household energy by
    fuel and construction period. A bin's tilt is its oil+wood share of
    household energy / the all-dwelling share, averaged over both surveys
    (Canada's value where a region's cell is suppressed). Oil and wood
    technologies in pre-2001 bins and wood in post-2000 bins are multiplied
    by it. Oil in post-2000 bins: SHEU can't separate oil from wood, so
    post-2000 homes get no oil furnaces except in Atlantic Canada and the
    territories (POST2000_OIL_REGIONS: little or no gas network; SHEU's
    post-2000 Atlantic oil+wood use is too large to be wood alone, and
    territorial heat is 80-95 % oil), where oil gets the tilt.

Efficiency tilt (natural gas and oil technologies with Low / Medium / High
Efficiency tiers, not heat pumps)
    seed multiplier exp(EFF_K x tier rank x bin age score): older bins lean
    to low-efficiency equipment, newer bins to high.

Inputs: the CEUD residential pipeline results (passed in), CEUD heat by
vintage (residential_heating_intensity.compute_region: heat split by CEUD's
heat-requirement model, independent of the technology mix) and the raw SHEU
tables. No calibration output files and no model runs are read.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import pandas as pd
import polars as pl

import CIMS.data_processing.source.nrcan.ceud.residential.residential_heating_intensity as _heating_mod
from CIMS.data_processing.common import paths

SHEU_DIR = paths.EXTRACTED / 'gov-can/nrcan/sheu'
SHEU_FILES = (('SH2015e.xls', ''), ('SH2019e.xls', 'a'))

BINS = ('<1960', '1961-1980', '1981-2000', '2001-2020', '2021-2035')
POST2000 = ('2001-2020', '2021-2035')

# SHEU construction periods -> bins (same grouping as CEUD's VINTAGE_BINS)
SHEU_TO_BIN = {'Before 1946': '<1960', '1946-1960': '<1960',
               '1961-1977': '1961-1980', '1978-1983': '1961-1980',
               '1984-1995': '1981-2000', '1996-2000': '1981-2000',
               '2001-2010': '2001-2020', '2011 or later': '2001-2020'}
SHEU_REGION = {'NL': 'Atlantic', 'PE': 'Atlantic', 'NS': 'Atlantic', 'NB': 'Atlantic',
               'QC': 'Quebec', 'ON': 'Ontario', 'MB': 'Manitoba / Saskatchewan',
               'SK': 'Manitoba / Saskatchewan', 'AB': 'Alberta', 'BC': 'British Columbia',
               'YT': 'Canada', 'NT': 'Canada', 'NU': 'Canada'}

POST2000_OIL_REGIONS: tuple[str, ...] = ('NL', 'PE', 'NS', 'NB', 'YT', 'NT', 'NU')

EFF_K = math.log(2.0)          # odds of a tier double per step of tier rank x age score
TIER_RANK = {'Low Efficiency': -1.0, 'Medium Efficiency': 0.0, 'High Efficiency': 1.0}
BIN_AGE_SCORE = {'<1960': -1.0, '1961-1980': -0.5, '1981-2000': 0.0,
                 '2001-2020': 1.0, '2021-2035': 1.5}

DENSITY_VARIABLES = (('LowMed Density', 'heating_lowmed_'), ('High Density', 'heating_high_'))
CLIMATES = ('cold', 'marine')
_DENSITY_OF_TYPE = {'Apartments': 'High Density', 'Single Detached': 'LowMed Density',
                    'Single Attached': 'LowMed Density', 'Mobile Homes': 'LowMed Density'}


# ── SHEU fuel tilt ────────────────────────────────────────────────────────────

def _sheu_block(path, sheet: str) -> pd.DataFrame:
    """Rows 'Dwelling construction date' of a SHEU table: period x region (GJ or households)."""
    x = pd.ExcelFile(path)
    name = [n for n in x.sheet_names if n.strip() == sheet][0]
    d = x.parse(name, header=None)
    regs = [str(v).strip() for v in d.iloc[2] if pd.notna(v)]
    col = d.iloc[:, 0].astype(str).str.strip()
    i = col[col.str.startswith('Dwelling construction date')].index[0]
    rows = d.iloc[i + 1:i + 10]
    rows = rows[rows.iloc[:, 0].notna()]
    v = rows.iloc[:, 1::2].iloc[:, :len(regs)].apply(pd.to_numeric, errors='coerce')
    v.index = (rows.iloc[:, 0].astype(str)
               .str.replace(r'[^0-9A-Za-z ]+', '-', regex=True)
               .str.replace(r'\s*-\s*', '-', regex=True).str.strip())
    v.columns = regs[:v.shape[1]]
    return v[[c for c in v.columns if c in set(SHEU_REGION.values())]]


@lru_cache(maxsize=1)
def sheu_oilwood_tilt() -> dict[str, dict[str, float]]:
    """{SHEU region: {bin: oil+wood share of household energy / all-dwelling share}}."""
    surveys = []
    for fname, suffix in SHEU_FILES:
        e = _sheu_block(SHEU_DIR / fname, 'Table 3.4' + suffix)
        g = _sheu_block(SHEU_DIR / fname, 'Table 3.7' + suffix)
        o = _sheu_block(SHEU_DIR / fname, 'Table 3.9' + suffix)
        t = {}
        for reg in e.columns:
            df = pd.DataFrame({'e': e[reg], 'g': g[reg], 'o': o[reg]})
            df = df[df.index.isin(SHEU_TO_BIN)]
            df = df.dropna(subset=['e', 'o']).fillna({'g': 0.0})   # suppressed gas (Atlantic, QC) ~ small
            if df.empty:
                continue
            df['bin'] = df.index.map(SHEU_TO_BIN)
            all_frac = df['o'].sum() / df[['e', 'g', 'o']].to_numpy().sum()
            gb = df.groupby('bin')[['e', 'g', 'o']].sum()
            t[reg] = (gb['o'] / gb.sum(axis=1) / all_frac).to_dict()
        surveys.append(t)
    out = {}
    for reg in set(SHEU_REGION.values()):
        out[reg] = {}
        for b in BINS[:4]:
            v = [t[reg][b] for t in surveys if b in t.get(reg, {}) and np.isfinite(t[reg][b])]
            if not v:
                v = [t['Canada'][b] for t in surveys if b in t['Canada']]
            out[reg][b] = float(np.mean(v))
        out[reg]['2021-2035'] = out[reg]['2001-2020']
    return out


# ── heat weights ─────────────────────────────────────────────────────────────

@lru_cache(maxsize=None)
def _heat_by_bin(ceud_region: str) -> pd.Series:
    """CEUD heat (PJ) by density x year x bin."""
    bv = _heating_mod.compute_region(_heating_mod.load_region(ceud_region))['by_vintage']
    to_bin = {v: b for b, vs in _heating_mod.VINTAGE_BINS.items() for v in vs}
    to_bin.update({'2021_after': '2021-2035', '2022_after': '2021-2035'})
    bv = bv.assign(bin=bv['vintage'].map(to_bin), density=bv['building_type'].map(_DENSITY_OF_TYPE))
    return bv.dropna(subset=['bin', 'density']).groupby(['density', 'year', 'bin'])['heat'].sum()


def _weights(region: str, density: str, year: int) -> pd.Series:
    hb = _heat_by_bin('TR' if region in _heating_mod.TERRITORIES else region)
    years = hb.loc[density].index.get_level_values('year')
    y = min(max(year, int(years.min())), int(years.max()))   # outside CEUD's years: nearest year
    return hb.loc[(density, y)].reindex(list(BINS)).fillna(0.0)


# ── seed and IPF ─────────────────────────────────────────────────────────────

def _tier(tech: str) -> str | None:
    return next((t for t in TIER_RANK if tech.endswith(t)), None)


def _seed(agg: pd.Series, region: str) -> pd.DataFrame:
    tilt = sheu_oilwood_tilt()[SHEU_REGION[region]]
    techs = list(agg.index)
    oil = [t for t in techs if t.startswith('Light Fuel Oil_')]
    wood = [t for t in techs if t.startswith('Wood_')]
    seed = pd.DataFrame(index=list(BINS), columns=techs, dtype=float)
    for b in BINS:
        row = agg.copy()
        post = b in POST2000
        row[oil] = agg[oil] * (0.0 if post and region not in POST2000_OIL_REGIONS else tilt[b])
        row[wood] = agg[wood] * tilt[b]
        for t in techs:
            tier = _tier(t)
            if tier and 'ASHP' not in t and (t.startswith('Natural Gas_') or t.startswith('Light Fuel Oil_')):
                row[t] *= math.exp(EFF_K * TIER_RANK[tier] * BIN_AGE_SCORE[b])
        seed.loc[b] = row
    return seed


def _ipf(seed: pd.DataFrame, w: pd.Series, agg: pd.Series,
         tol: float = 1e-12, max_iter: int = 5000) -> pd.DataFrame:
    x = seed.mul(w, axis=0).fillna(0.0)
    col_target = agg * w.sum()
    for _ in range(max_iter):
        cs = x.sum(axis=0)
        x = x * (col_target / cs.where(cs > 0)).fillna(0.0)
        rs = x.sum(axis=1)
        x = x.mul(w / rs.where(rs > 0), axis=0).fillna(0.0)
        if float((x.sum(axis=0) - col_target).abs().max()) < tol * float(w.sum()):
            break
    else:
        err = (x.sum(axis=0) - col_target).abs() / float(w.sum())
        raise RuntimeError(f'vintage mix IPF did not converge (max error {err.max():.2e} '
                           f'on {err.idxmax()})')
    return x.div(w, axis=0)


def _mix(agg: pd.Series, region: str, density: str, year: int) -> pd.DataFrame:
    """bins x techs shares for one region x density x climate x year."""
    agg = agg / agg.sum()
    seed = _seed(agg, region)
    w = _weights(region, density, year)
    live = w[w > 0].index
    out = seed.div(seed.sum(axis=1), axis=0)          # bins with no heat yet keep their seed
    if len(live):
        try:
            out.loc[live] = _ipf(seed.loc[live], w[live], agg)
        except RuntimeError as e:
            raise RuntimeError(f'{e}: {region} {density} {year}') from None
    return out


# ── public ───────────────────────────────────────────────────────────────────

def vintage_heating_shares(ceud_results: dict[str, pl.DataFrame]) -> pd.DataFrame:
    """Long frame: region, density, climate ('cold'/'marine'), bin, tech, year,
    share (0-1), for every heating variable in the CEUD pipeline results."""
    frames = []
    for region, df in ceud_results.items():
        region = region.upper()
        if region not in SHEU_REGION:
            continue
        pdf = df.filter(pl.col('variable').str.starts_with('heating_')).to_pandas()
        for density, prefix in DENSITY_VARIABLES:
            for climate in CLIMATES:
                v = pdf[pdf['variable'] == prefix + climate]
                if v.empty:
                    continue
                for year, g in v.groupby('year'):
                    agg = g.groupby('category')['value'].sum().astype(float)
                    if agg.sum() <= 0:
                        continue
                    m = _mix(agg, region, density, int(year))
                    s = m.stack().rename('share').reset_index()
                    s.columns = ['bin', 'tech', 'share']
                    frames.append(s.assign(region=region, density=density, climate=climate,
                                           year=int(year)))
    return pd.concat(frames, ignore_index=True)[
        ['region', 'density', 'climate', 'bin', 'tech', 'year', 'share']]


def share_lookup(shares: pd.DataFrame) -> dict[tuple, float]:
    """{(region, density, climate, bin, tech, year): share}."""
    return {k: v for k, v in zip(
        zip(shares['region'], shares['density'], shares['climate'], shares['bin'],
            shares['tech'], shares['year']), shares['share'])}
