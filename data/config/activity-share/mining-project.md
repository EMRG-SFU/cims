# Mining projects in Canada since 2000 (`mining-project.csv`)

A list of the principal metal, iron ore, potash, diamond, uranium, and industrial-mineral mines that operated in Canada from 2000, by province, with start and end years, products, mine type, and processing. Written Dec. 10, 2026, for the Phase 3a mining build (mining plan, open item 12). It helps reality-check the activity data and the route splits, and it gives reviewers a place to start.

## How to read it

- **Grade:**
  - `documented` rows were checked on Dec. 10 against the source named in `source`: company filings, NRCan Canadian Minerals Yearbooks, government releases, or the technology database's own sources.
  - `recall` rows come from Claude's recall and are **not yet checked**. Treat their dates, owners, and capacities as a first draft.
  - `documented (opening)` and similar mean only that part was checked.
- **Start:** the first year of commercial production (or the year the mine opened, for mines running before 2000).
- **End:** the last year of production; blank while operating. Gaps (care and maintenance, suspensions) are in `interruptions`.
- **cims-product:** the model product the mine's output feeds (`metal`, `iron-ore`, `potash`, `diamond`, `uranium`, `other-non-metallic`).
- **Left out:** coal (NAICS 2121, its own sector), aggregate (thousands of pits and quarries), peat, and most small industrial-mineral quarries. Sudbury's mines are one row per operator.

## Uses so far

- `tools/mining_project_check.py` compares production in `processed/activity/mining.csv` with the mines on the list, by province, product, and year, and writes `results/comparison/mining_project-check.csv`. It flagged:
  - Cantung (NT tungsten), which the activity data had left out, now added;
  - Alberta's placer gold and BC's magnetite, now on the list;
  - Renard's 2023 end.
- **Potash solution share by year:** `mining-route-split.csv`, from the Belle Plaine, Patience Lake, and Bethune rows.
- **Iron ore pellets by year:** `mining-request-scale-year.csv`, from the IOC, Wabush, Pointe-Noire, Mont-Wright, and Bloom Lake rows.

## To do

- Check the `recall` rows, starting with the ones the model leans on: diamonds (ore treated by mine and year), uranium (care and maintenance years), and the iron ore pellet plants.
- Add ore treated or milled by mine and year where companies report it, to check the ore-per-carat and ore-per-tonne factors.

## Diamond ore processed (`mining-diamond-ore.csv`), Dec. 10

- **Coverage:** ore processed by mine and year for Ekati, Diavik, Snap Lake, Gahcho Kué, Jericho, Victor, and Renard.
- **Sources:** NWT government exploration and mining overviews, company releases and filings (BHP, Dominion, Harry Winston, Mountain Province, Stornoway, Burgundy), miningdataonline, and Renard's GHG intensity indicator.
- **Grades:** 17 values are reported, 21 derived (fiscal years averaged to calendar years, or nine months plus a quarter), and 49 estimated (design rates, held values, care-and-maintenance years).
- **Underground share** (`underground-share`, added Dec. 10, M31): each mine's share of ore from underground, all estimated from the mine histories: Ekati (Panda, Koala North, and Koala underground 2005-2018; Misery underground 2022-2024), Diavik (underground from 2010, all underground 2014-2017 and 2024, the A21 pit 2018-2023), Snap Lake (all underground), and Renard (underground from 2017, about 60% from 2019). Gahcho Kué, Jericho, and Victor are open pits. The activity builder weights it by ore processed to split each province's diamond ore between the open-pit and underground routes.
- **Gaps to fill from a proper source:**
  - Ekati 2008-2010, 2012, and 2017-2021;
  - Diavik 2003-2010, 2015-2018, and 2023-2024;
  - Snap Lake and Victor (De Beers reports tonnes treated);
  - Renard 2020 and 2022-2023;
  - Jericho.
