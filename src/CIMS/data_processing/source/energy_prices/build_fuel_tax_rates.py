"""One-off: write extracted/ctf/gas-tax-honesty/road-fuel-tax-rate.csv

Provincial road fuel tax and city transit fuel tax, cents/L, calendar-year values, 2000-2025, by tax area
(BC: rest / Vancouver / Victoria; QC: rest / Montreal; other regions: all).

Sources: Canadian Taxpayers Federation (CTF) gas tax reports, taxpayer.com/media:
  2000 (Oct 2000 report), 2005, 2006, 2007 (rate tables, gasoline and diesel);
  2017 report: annual provincial gasoline rates 2008-2017 (history tables);
  2016-2020, 2022-2025 reports: per-city gasoline and diesel tables (May/Aug snapshots; 2025 = July prices).
Known mid-year changes are averaged over the year. Not in any report: 2001-2004 (interpolated between the 2000
and 2005 reports), 2021 (= rates in force at the end of 2020), diesel 2008-2015 (gasoline rate + a diesel-gasoline
gap moving linearly from its 2007 to its 2016 value), Vancouver/Victoria before 2005 (2005 area gaps held).
"""

import numpy as np
import pandas as pd

from CIMS.data_processing.common import paths

OUT_FILE = paths.EXTRACTED / 'ctf/gas-tax-honesty/road-fuel-tax-rate.csv'

Y = list(range(2000, 2026))
R = ['NL', 'PE', 'NS', 'NB', 'QC', 'ON', 'MB', 'SK', 'AB', 'BC', 'YT', 'NT', 'NU']


def avg(*parts):
    """Calendar-year average of (rate, months) pieces."""
    return sum(r * m for r, m in parts) / 12


# ---- gasoline, province-wide rate (BC: rest of province; QC: regular rate) ----
G = {
    2000: dict(NL=16.5, PE=13.0, NS=13.5, NB=10.7, QC=15.2, ON=14.7, MB=11.5, SK=15.0, AB=9.0, BC=11.0, YT=6.2),
    2005: dict(NL=16.5, PE=11.5, NS=15.5, NB=14.5, QC=15.2, ON=14.7, MB=11.5, SK=15.0, AB=9.0, BC=14.5, YT=6.2,
               NT=10.5, NU=6.4),
    2006: dict(NL=16.5, PE=11.5, NS=15.5, NB=14.5, QC=15.2, ON=14.7, MB=11.5, SK=15.0, AB=9.0, BC=14.5, YT=6.2,
               NT=10.7, NU=6.4),
    2007: dict(NL=16.5, PE=11.5, NS=15.5, NB=10.7, QC=15.2, ON=14.7, MB=11.5, SK=15.0, AB=9.0, BC=14.5, YT=6.2,
               NT=10.7, NU=6.4),
}
# 2008-2017: CTF 2017 annual history tables
ctf17 = {'BC': 14.5, 'SK': 15.0, 'ON': 14.7, 'NS': 15.5}
for y in range(2008, 2018):
    G[y] = dict(ctf17)
    G[y]['AB'] = 9.0 if y <= 2014 else 12.0 if y == 2015 else 13.0
    G[y]['MB'] = 11.5 if y <= 2011 else 13.2 if y == 2012 else 14.0
    G[y]['QC'] = {2008: 15.2, 2009: 15.2, 2010: 16.0, 2011: 17.0, 2012: 18.0, 2013: 19.0}.get(y, 19.2)
    G[y]['NB'] = 10.7 if y <= 2010 else 12.9 if y == 2011 else 13.6 if y <= 2014 else 15.0 if y == 2015 else 15.5
    G[y]['PE'] = {2008: 15.6, 2009: 15.2, 2010: 15.8, 2011: 15.8, 2012: 15.8, 2013: 13.8}.get(y, 13.1)
    G[y]['NL'] = 16.5 if y <= 2015 else 26.1 if y == 2016 else avg((33, 6), (24.5, 5), (20.5, 1))
snap = dict(BC=14.5, AB=13.0, SK=15.0, MB=14.0, ON=14.7, QC=19.2, NB=15.5, NS=15.5)
G[2018] = {**snap, 'PE': 13.1, 'NL': 20.5}
G[2019] = {**snap, 'PE': 9.7, 'NL': 16.5}
G[2020] = {**snap, 'NB': avg((15.5, 3), (10.87, 9)), 'PE': avg((9.7, 3), (8.47, 9)), 'NL': 16.5}   # cuts 1 Apr 2020
G[2021] = {**snap, 'NB': 10.87, 'PE': 8.47, 'NL': 16.5}
G[2022] = dict(BC=14.5, AB=avg((13.0, 3), (0.0, 9)), SK=15.0, MB=14.0, ON=avg((14.7, 6), (9.0, 6)), QC=19.2,
               NB=10.87, PE=8.47, NS=15.5, NL=14.5)
G[2023] = dict(BC=14.5, AB=0.0, SK=15.0, MB=14.0, ON=9.0, QC=19.2, NB=10.87, PE=8.47, NS=15.5, NL=7.5)
G[2024] = dict(BC=14.5, AB=avg((9.0, 3), (13.0, 9)), SK=15.0, MB=0.0, ON=9.0, QC=19.2, NB=10.87, PE=8.47, NS=15.5,
               NL=7.5)
G[2025] = dict(BC=14.5, AB=13.0, SK=15.0, MB=12.5, ON=9.0, QC=19.2, NB=10.87, PE=8.47, NS=15.5, NL=7.5)

# ---- diesel ----
D = {
    2000: dict(NL=16.5, PE=13.5, NS=15.4, NB=13.7, QC=16.2, ON=14.3, MB=10.9, SK=15.0, AB=9.0, BC=11.5, YT=7.2),
    2005: dict(NL=16.5, PE=11.5, NS=15.4, NB=16.9, QC=16.2, ON=14.3, MB=11.5, SK=15.0, AB=9.0, BC=15.0, YT=7.2,
               NT=8.9, NU=9.1),
    2006: dict(NL=16.5, PE=11.5, NS=15.4, NB=16.9, QC=16.2, ON=14.3, MB=11.5, SK=15.0, AB=9.0, BC=15.0, YT=7.2,
               NT=9.1, NU=9.1),
    2007: dict(NL=16.5, PE=11.5, NS=15.4, NB=16.9, QC=16.2, ON=14.3, MB=11.5, SK=15.0, AB=9.0, BC=15.0, YT=7.2,
               NT=9.1, NU=9.1),
    2016: dict(NL=16.5, PE=20.2, NS=15.4, NB=21.5, QC=20.2, ON=14.3, MB=14.0, SK=15.0, AB=13.0, BC=15.0),
    2017: dict(NL=21.5, PE=20.2, NS=15.4, NB=21.5, QC=20.2, ON=14.3, MB=14.0, SK=15.0, AB=13.0, BC=15.0),
    2018: dict(NL=21.5, PE=20.2, NS=15.4, NB=21.5, QC=20.2, ON=14.3, MB=14.0, SK=15.0, AB=13.0, BC=15.0),
    2019: dict(NL=16.5, PE=15.8, NS=15.4, NB=21.5, QC=20.2, ON=14.3, MB=14.0, SK=15.0, AB=13.0, BC=15.0),
    2020: dict(NL=16.5, PE=avg((15.8, 3), (14.2, 9)), NS=15.4, NB=avg((21.5, 3), (15.5, 9)), QC=20.2, ON=14.3,
               MB=14.0, SK=15.0, AB=13.0, BC=15.0),
    2021: dict(NL=16.5, PE=14.2, NS=15.4, NB=15.5, QC=20.2, ON=14.3, MB=14.0, SK=15.0, AB=13.0, BC=15.0),
    2022: dict(NL=16.5, PE=14.2, NS=15.4, NB=15.5, QC=20.2, ON=avg((14.3, 6), (9.0, 6)), MB=14.0, SK=15.0,
               AB=avg((13.0, 3), (0.0, 9)), BC=15.0),
    2023: dict(NL=9.5, PE=14.2, NS=15.4, NB=15.5, QC=20.2, ON=9.0, MB=14.0, SK=15.0, AB=0.0, BC=15.0),
    2024: dict(NL=9.5, PE=14.2, NS=15.4, NB=15.5, QC=20.2, ON=9.0, MB=0.0, SK=15.0, AB=avg((9.0, 3), (13.0, 9)),
               BC=15.0),
    2025: dict(NL=9.5, PE=14.2, NS=15.4, NB=15.5, QC=20.2, ON=9.0, MB=12.5, SK=15.0, AB=13.0, BC=15.0),
}
TERR_G = {'YT': 6.2, 'NT': 10.7, 'NU': 6.4}           # current rates; reported 2005-2007 (YT also 2000)
TERR_D = {'YT': 7.2, 'NT': 9.1, 'NU': 9.1}

SRC = {2000: 'CTF 2000 gas tax report', 2005: 'CTF 2005 report', 2006: 'CTF 2006 report', 2007: 'CTF 2007 report',
       2016: 'CTF 2016 report (May)', 2017: 'CTF 2017 report', 2018: 'CTF 2018 report (May)',
       2019: 'CTF 2019 report (May)', 2020: 'CTF 2020 report (May; NB and PE cuts of 1 Apr 2020 averaged)',
       2021: 'Rates in force at end of 2020 (CTF 2020 report; no 2021 report found)',
       2022: 'CTF 2022 report (Aug; mid-year changes averaged)', 2023: 'CTF 2023 report (Aug)',
       2024: 'CTF 2024 report (Aug; mid-year changes averaged)',
       2025: 'CTF 2025 report (Jul 2025 prices; MB 12.5 c/L from 1 Jan 2025)'}


def series(table, r, terr, fuel):
    """Rate by year for region r, with source labels."""
    out, src = {}, {}
    known = {y: v[r] for y, v in table.items() if r in v}
    for y in Y:
        if y in known:
            out[y] = known[y]
            src[y] = (SRC.get(y) if not (fuel == 'gasoline' and 2008 <= y <= 2017)
                      else 'CTF 2017 report, annual provincial tables')
    if r in terr:
        for y in Y:
            if y not in out:
                out[y] = terr[r] if y >= 2005 or r == 'YT' else known.get(2005, terr[r])
                src[y] = ('Current rate (Wikipedia), matches the 2005-2007 CTF reports' if y >= 2005 or r == 'YT'
                          else 'Held at 2005 report (UNCONFIRMED)')
    s = pd.Series(out).reindex(Y)
    gaps = s[s.isna()].index
    s = s.interpolate(limit_area='inside')
    for y in gaps:
        if y in s.index and not np.isnan(s[y]):
            src[y] = 'Interpolated between reports (UNCONFIRMED)'
    return s, src


rows = []
gas, gsrc = {}, {}
for r in R:
    gas[r], gsrc[r] = series(G, r, TERR_G, 'gasoline')
    if gas[r].isna().any():                       # e.g. NT/NU 2000-2004
        first = gas[r].first_valid_index()
        for y in gas[r][gas[r].isna()].index:
            gas[r][y] = gas[r][first]
            gsrc[r][y] = f'Held at {first} (UNCONFIRMED)'
dsl, dsrc = {}, {}
for r in R:
    s, src = series({y: v for y, v in D.items() if y not in range(2008, 2016)}, r, TERR_D, 'diesel')
    if r not in TERR_D:                            # 2008-2015: gasoline + gap moving from 2007 to 2016
        # NL: 2016 gasoline is a part-year hike (May 2016 diesel snapshot predates it) -> gap against 2015
        g07, g16 = s[2007] - gas[r][2007], s[2016] - gas[r][2015 if r == 'NL' else 2016]
        for y in range(2008, 2016):
            s[y] = gas[r][y] + g07 + (g16 - g07) * (y - 2007) / 9
            src[y] = f'Gasoline rate + diesel gap moving from {g07:+.1f} (2007) to {g16:+.1f} (2016) (UNCONFIRMED)'
    for y in s[s.isna()].index:
        first = s.first_valid_index()
        s[y] = s[first]
        src[y] = f'Held at {first} (UNCONFIRMED)'
    dsl[r], dsrc[r] = s, src

# tax areas: BC rest / Vancouver / Victoria, QC rest / Montreal
VAN_TRANSIT = {**{y: 12.0 for y in range(2000, 2010)}, 2010: 15.0, 2011: 15.0, 2012: 16.5,
               **{y: 17.0 for y in range(2013, 2020)}, **{y: 18.5 for y in range(2020, 2026)}}
VIC_TRANSIT = {**{y: 2.5 for y in range(2000, 2008)}, 2008: 3.3, **{y: 3.5 for y in range(2009, 2018)},
               **{y: 5.5 for y in range(2018, 2026)}}
MTL_TRANSIT = {**{y: 1.5 for y in range(2000, 2010)}, 2010: 2.5, **{y: 3.0 for y in range(2011, 2026)}}
VAN_GAP = 6.0          # Vancouver-area provincial rate = rest of BC - 6.0 c/L (8.5 vs 14.5 since 2005)

for r in R:
    for fuel, s, src in [('gasoline', gas[r], gsrc[r]), ('diesel', dsl[r], dsrc[r])]:
        areas = {'BC': ['rest', 'Vancouver', 'Victoria'], 'QC': ['rest', 'Montreal']}.get(r, ['all'])
        for a in areas:
            for y in Y:
                v, t, note = s[y], 0.0, src[y]
                if a == 'Vancouver':
                    v, t = s[y] - VAN_GAP, VAN_TRANSIT[y]
                    if y < 2005:
                        note += '; Vancouver area: 2005 gaps held, transit 12 c/L (UNCONFIRMED)'
                elif a == 'Victoria':
                    t = VIC_TRANSIT[y]
                    if y < 2005:
                        note += '; Victoria transit 2.5 c/L held (UNCONFIRMED)'
                elif a == 'Montreal' and fuel == 'gasoline':
                    t = MTL_TRANSIT[y]
                rows.append((r, a, fuel, y, round(float(v), 3), round(t, 3), note))

df = pd.DataFrame(rows, columns=['region', 'area', 'fuel', 'year', 'provincial_fuel_tax_cpl', 'transit_tax_cpl',
                                 'source'])
df.to_csv(OUT_FILE, index=False)
p = df[df.area.isin(['all', 'rest'])].pivot_table(index=['region', 'fuel'], columns='year',
                                                 values='provincial_fuel_tax_cpl')
print(p[[2000, 2005, 2010, 2016, 2020, 2024, 2025]].round(1).to_string())
print('UNCONFIRMED rows:', df.source.str.contains('UNCONFIRMED').sum(), 'of', len(df))
