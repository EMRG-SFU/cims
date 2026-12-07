# Decisions

The decisions behind the data processing pipeline, newest first. The
rules they lead to are stated in [conventions.md](conventions.md) and, as they are
written, in `design.md` and `pipeline.md`. Superseded decisions stay in the table, so
the chain can be followed.

A commit that changes outputs on purpose adds a row here (conventions §8).

**Status:** *current* is in force on `staging`; *in review* is on a branch with an open
pull request; *planned* is decided but not yet built; *open* still needs a ruling.

**Records:** *plan* is `data-reorganization-plan.md` (the section is given); a commit or
pull request is in this repository unless noted. The technology database keeps its own
log in [`technology_database/docs/decisions.md`](../technology_database/docs/decisions.md).

| Date | Decision | Status | Record |
| - | - | - | - |
| 2026-11-24 | Units come from a closed list, `config/vocabulary/unit.csv`, with each unit's display spelling, dimension, and factor to the dimension's base unit; a check fails on any unit not listed. Within a unit, `/` means "per" and `-` joins the words of one quantity; money is `yyyy_ccc`. | planned (phase 14) | #636; conventions §1.1 |
| 2026-11-24 | Every CSV the pipeline writes, model files included, is UTF-8 with a byte-order mark and `\n` line endings. Readers accept files with or without the mark. | planned (phase 5, `common/io.py`) | #636; conventions §4 |
| 2026-11-24 | An assumption that comes from a small analysis keeps its marimo notebook and its values together in `config/assumption/<topic>/`, with a README entry. The build reads only the values and never runs the notebook. | planned (phase 4) | #636; conventions §2 |
| 2026-11-24 | Policies will be built from sources like any other input (extracted, processed, then written by the policy stage), not kept as hand-edited records in `config/`. Until then, they're made by hand in `model_inputs/policies/`, and `flatten_policies` has no sources to read. Narrows D3. | planned | Brad, 2026-11-24 |
| 2026-11-23 | `uv` resolves only package versions that have a Windows wheel (`required-environments` in `pyproject.toml`), because `loro` 1.19.0, a marimo dependency, shipped without one and broke `uv sync` on Windows. | in review | `e79072e`, branch `uv-windows-wheels` |
| 2026-11-23 | Outputs are checked against a recorded snapshot (`tools/output_snapshot.py`). Files with the same rows in any order count as the same, and numbers are compared at 1e-9 relative. The Phase 0 baseline is snapshot `1eecb766d2`. | current on `data-reorganization` | `4a2f254`; plan §6, Phase 0 step 6 |
| 2026-11-20 | CIMS is the technology database's home: its code in the package and its records in `data/technology_database/`. The technology-database repository keeps the extractions' authoring copy and their scripts, the reviews, the review packages, and source intake, and installs CIMS to use the package. The package moved without its history, which stays in that repository (`97a29cf`). | in review | `88d1897`, `de4724b`, branch `techdb-into-cims`; D6 |
| 2026-11-20 | `CIMS/__init__.py` loads the model's public names (`Model`, `load_model`, and the rest) on first use, so importing the data processing package doesn't load the model. | in review | `3e00e96`, branch `techdb-into-cims` |
| 2026-11-19 | CER data is an interim source. Each series moves, over time, to the primary sources CER draws on (StatCan, NRCan, ECCC, and provincial data, for example). | current | D11; plan Appendix D, issue 9 |
| 2026-11-19 | Anything in the data processing pipeline may change: code, data, names, organization, file and stage order, methods, and outputs. Output changes are deliberate, in their own commits, and recorded here. The model core changes only for data paths and the phase 14 vocabulary. Calibration (the FIC fitting in `src/CIMS/calibration/`) is outside this decision: it changes only through the phase 11 renames and its own reviews (2026-11-23). | current | D10; plan §6 |
| 2026-11-19 | The Natural Gas Market is an optional sector, off by default. Off, each region's production serves its own region and Generic Fuels sets the price. On, the market file overrides that path, and the market's supply shares come from each region's share of national production requests in each year, replacing the JCIMS shares. | in review | `0ac7384`, `686d88c`, branch `natural-gas-market`; `docs/design/natural-gas-market.md` |
| 2026-11-19 | Exogenous electricity demand targets `.Electricity.Utility Generation` instead of `.Electricity`, so the demand reaches generation. | in review | `90a774c`, branch `emh-port` |
| 2026-11-19 | CER source processing: `cer_source_files.py` reads CER's published files, removes carbon from end-use prices, extends CER's series back to 2000, and writes to `processed_data/cer/`, which the energy price, price multiplier, and population and GDP stages read. National oil product prices move up to about 2% (2015 to 2020), and price multipliers up to about 59% (2008 to 2024, where provincial carbon prices had been embedded). | in review | `f6156d3`, branch `emh-port`; plan Phase 0 step 3 |
| 2026-11-19 | Policies: `flatten_policies.py` uses emh's wide-file handling and naming, with `data-processing-calibration`'s long-file pass-through and currency step. | in review | `8f90b47`, branch `emh-port`; plan Phase 0 step 4 |
| 2026-11-19 | Currency labels: a blank `fic` or `dic_min` unit takes the untagged currency year, and new FIC fits carry the run's label. One control key, `currency_year_untagged`, sets the untagged year. | in review | `c2c824f`, branch `emh-port`; D9 |
| 2026-11-19 | Steam fuel targets are built in a source stage, so no script that builds calibration targets reads another's output. This removes an order dependence: with one sector's files missing, another sector's CHP shares changed. | current | #628 |
| 2026-11-12 | Data layers: `primary-sources/`, `extracted/`, `config/`, `processed/`, and `model/` under `data/`. | planned (phase 3) | D1; plan §2.1 |
| 2026-11-12 | Everything in `fixed_data` moves to the layer it belongs in (structure to `config/cims-hierarchy.csv`, sourced values to extracted and processed data, assumptions to `config/model-parameter/`), and `fixed_data` is retired. The technology database's hierarchy is the starting point. | planned (phase 13) | D2; plan §2.1 |
| 2026-11-12 | The hand-made model inputs (defaults, policy records, hierarchy, parameter records) are versioned, in `config/`. `model/` holds only build output. | planned (phase 3); policies superseded 2026-11-24 | D3 |
| 2026-11-12 | Names are lowercase kebab-snake throughout, including parameters, regions, fuels, units, branch paths, and headers. `config/display-name.csv` gives display spellings for results. | planned (phases 3 to 14) | D4, D5; plan §3 |
| 2026-11-12 | One pull request per phase. | current | D7 |
| 2026-11-12 | The calibration package is renamed after the pipeline work, in its own pull request. | planned (phase 11) | D8 |
| 2026-11-12 | Currency: `utils/currency.py`, which converts with the model's own converter and handles the defaults, with the key `currency_year_untagged`, plus emh's blank-unit rule for `fic` and `dic_min`. The model converts defaults when it builds. | current (the blank-unit rule in review) | D9; plan Appendix A |
| 2026-11-12 | Processed tables and model files share one schema, in lowercase kebab-snake. Columns the build can derive may be left blank in processed tables, and only anchor years are kept for parameters the model interpolates. | planned | Q1; plan §2.3 |
| 2026-11-12 | Generated files always come from the build. A release tags the model and the FRDR version together. | planned (phase 15) | Q2 |
| 2026-11-12 | Fetching primary sources stays manual. The build never reads them. | current | Q3 |
| 2026-11-12 | Which sources FRDR can host. Meanwhile, every raw data source goes through the technology database's intake, with its licence recorded, and doubtful cases go to a hosting review. | open | Q4; plan phase 9 |
| 2026-11-06 | CSV files are written as UTF-8 with a byte-order mark, so Excel reads accents and symbols. | current for the technology database; extended to the pipeline 2026-11-24 | technology database `pipeline/common.py`; conventions §4 |

## Earlier decisions in the sector modules

These were recorded, undated, in the "Decisions/notes" lists of the sector modules'
docstrings. They are in force. Each proxy moves to `config/proxy-region.csv`, with its
rationale (phase 4), and the method and data review (phase 16) looks at each one again.

| Sector | Decision | Record |
| - | - | - |
| Iron and Steel | Slabs and billets, and their technologies, are removed from SK. | `sector/iron_and_steel_model_inputs.py` |
| Iron and Steel | SK is the proxy for the missing BC, AB, and MB data. | same |
| Iron and Steel | Whether to remove the COREX technology. | same (open) |
| Light Industrial | The missing rubber parameters for AT and TR are copied from BC (all regions had the same values). | `sector/light_industrial_model_inputs.py` |
| Light Industrial | The missing fixed O&M row for AB is copied from BC (all regions had the same values). | same |
| Metal Smelting | Heat processes use thermal coal. | `sector/metal_smelting_model_inputs.py` |
| Metal Smelting | The blast furnace, electrochemical furnace, vertical retort, and sinter roast use coke. | same |
| Metal Smelting | QC, ON, and MB use AT's lead rows (BC's are too detailed). | same |
| Metal Smelting | Aluminium smelting is removed from NL. | same |
| Metal Smelting | BC's magnesium rows are copied from MB (ON, MB, and QC are the same). | same |
| Metal Smelting | ON is the proxy for AB (the QC and BC sectors are too big). | same |
| Metal Smelting | QC's fixed data has titanium, which the activity script doesn't produce. | same (open) |
| Mining | "Size reduced iron and non-iron product" is renamed "iron and non-iron product". | `sector/mining_model_inputs.py` |
| Mining | Underground mining keeps the JCIMS data, because the activity data lacks it. | same (open: add it to the activity script?) |
| Mining | Sintering uses coke. | same |
| Mining | MB's iron product comes from BC (a better proxy than QC's detailed rows). | same |
| Mining | SK's open-pit mining comes from BC. | same |
| Mining | SK is the proxy for NB, the only other region with potash. | same; plan Appendix D, issue 1 |
| Mining | QC is the proxy for NL, which has a similarly detailed mining sector. | same |
| Mining | BC is the proxy for NS (a smaller mining sector), NT, YT, and AB. | same |
| Mining | BC is the proxy for NU, with QC's more detailed iron product nodes, which BC lacks. | same |
| Natural Gas | Only SK, AB, and BC have natural gas production. The other regions are small, and CER's Energy Futures supply data, which the stage reads, doesn't report them. | `sector/natural_gas_model_inputs.py` |
| Petroleum Crude | Exploration stays in the fixed data, because the activity script doesn't produce it. | `sector/petroleum_crude_model_inputs.py` |
| Petroleum Crude | Heavy oil is added to NL and BC, copied from AB. | same |
| Petroleum Crude | Onshore production is removed from NL, and offshore from the regions without it. | same |
| Petroleum Crude | MB is the proxy for NT. | same (open: NT likely has more exploration) |
| Pulp and Paper | MB and SK use AB's fixed data. | `sector/pulp_and_paper_model_inputs.py` |

## Phase 3a: light industrial on the hierarchy (2026-12-03)

Approved plan (Brad): `C:\_dev\phase-3a_light-industrial_plan.md`, decisions L1 to L6. Where more input was needed, a model decided and the decision is marked **for review**.

| ID | Decision | Where |
| - | - | - |
| IA12 (L2) | Each product requests the energy no service represents as fuel directly, as a fixed request. | `sector/light_industrial_hierarchy.py` |
| IA13 (L3) | The provincial service ratios are held constant from 2000 to 2050. | `config/activity-share/light-industrial-service-share.csv` |
| IA14 (L4) | Data market-share targets at the heat sub-nodes, HVAC heating, off-road transport, and steam; machine drive, lighting, refrigeration, HVAC cooling, and forming-pressing get assumed shares, set by hand in the estimated-share notebook (Brad, option 2b). | same |
| IA15 (L5, D1) | Natural gas goes to the sector's `service.fuel-blend.pipeline-gas` node (named `fuel-blend.methane` until 2026-12-04), which carries the old Methane Blend's four technologies, limits included. This revises L5 for methane. **Confirmed by Brad 2026-12-04:** archetypes in every sector with a methane blend node request the blend node, not natural gas, so scenarios can blend non-fossil gas. | `config/technology-database/carrier-map.csv` |
| IA16 (D2) | ~~Diesel goes to the regional `Fuel Blends.Diesel_Industrial` node.~~ **Superseded by IA26.** | same |
| IA17 (D3) | The build writes `data/model/policy-built/` from the hand-made `data/model/policy/`, renaming branches for hierarchy sectors; `Reference.py` loads `policy-built/`. **Approved by Brad 2026-12-04.** | `model/policies.py` |
| IA18 (D4) | ~~Feedstock stays on a build-added `light-industrial.feedstock` node.~~ **Superseded by IA27** (done for light industrial 2026-12-04). |
| IA19 (D5, revised) | The Sector column carries `light-industrial`: the model's validator requires the Sector in the branch path. The decider had chosen to keep "Light Industrial". **Approved by Brad 2026-12-04.** | `sector/light_industrial_hierarchy.py` |
| IA20 (D6) | FIC, limit, DCC, and DIC rows naming the old nodes are dropped (logged to `results/logs/retired-rows.csv`); the Methane Blend rows are renamed. **Approved by Brad 2026-12-04.** | `model/structure.py` |
| IA21 (D7) | The residual fuel mix follows each province's StatCan RESD light-industrial mix by year: a 3-year centred mean to 2024, then the 2020-24 mean. **Brad 2026-12-04: annual.** | `sector/light_industrial_hierarchy.py` |
| IA22 (D8) | The heat sub-node targets (MECS 2018 electricity share x provincial fuel mix, StatCan RESD since IA29) are written as `calibration_market_share_total`, graded US proxy; shares set in the notebook override them. **Approved by Brad 2026-12-04.** | same |
| IA23 | Spark-ignition mobile equipment burns LPG, not natural gas (the ratio file sizes its work from CEUD LPG). **Brad 2026-12-04:** fix it in the technology database (the archetype's carrier becomes LPG); the archetype row in `carrier-map.csv` is a stopgap until then. | `config/technology-database/carrier-map.csv` |
| IA24 | Steam stays in `utils/techdb_steam.py`, renamed onto `service.steam`; the plan's steam refactor into the general exporter is not done. **Brad 2026-12-04: agreed**; move it into the general exporter when the next steam sector switches. | `utils/techdb_steam.py`, `sector/light_industrial_hierarchy.py` |
| IA25 | Node types, competitions, and units go in `config/model-structure/hierarchy-node.csv`, not as new columns in the database's `cims-hierarchy.csv`, so the database records stay as the database writes them. **Approved by Brad 2026-12-04.** | same |
| IA26 | Blend nodes are regional, one per fuel market: `CIMS.CAN.<R>.fuel-blend.<market>.<fuel>`, for the markets and fuels that exist or that policy treats differently (industrial: pipeline-gas, diesel, gasoline if used; buildings: pipeline-gas; transportation: pipeline-gas, diesel, gasoline; agriculture: pipeline-gas, diesel, gasoline). Sectors' archetypes request their market's node; policies on the old `Fuel Blends.*` nodes move to the market node. The nodes stay demand-side service nodes (not supply, no aggregation rows), so quantities and emissions reach the requesting sectors in proportion to use and do not collect at the region; a check enforces this. `pipeline-gas`, not methane, since the blend can hold hydrogen. Brad 2026-12-04; replaces IA16 and the first version of IA26 (blend nodes in every sector). Done for light industrial (industrial market): `CIMS.CAN.<R>.fuel-blend.industrial.{pipeline-gas, diesel, gasoline}`, Sector column blank as on the old `Fuel Blends` rows. The diesel and gasoline nodes take the technologies of the old `Fuel Blends.Diesel_Industrial` and `Fuel Blends.Gasoline_Transportation` (the only gasoline blend; light industrial buys gasoline for its residual fuel), which stay for the sectors on fixed data; their Clean Fuel Regulations and FIC rows are copied to the new nodes. | plan step 15m; `model/fuel_blend.py`; `config/model-structure/fuel-blend-node.csv`; `fuel-market` in `config/mapping/sector.csv` |
| IA27 | Feedstocks are requested by each sub-sector (product) as ratios per unit of activity, sized so the sector totals match RESD (CER vFsDmd, 2018-22 mean), in every industrial sector and any other sector with feedstock. The split among products is each product's share of the province's purchases of that feedstock in StatCan's supply and use tables (36-10-0478, use at purchaser prices, 2018-22); Canada's split where the province's industries buy none; GDP where Canada's buy none. Brad 2026-12-04; replaces IA18. Done for light industrial. | `sector/light_industrial_hierarchy.py`; plan step 15n |
| IA28 | Everything in the market-share-limit files moves, sector by sector as the industrial sectors are built, to a constraint in the technology database (`example-constraint.csv`) or to a policy file. Brad 2026-12-04. | plan step 15o |
| IA29 | The CER demand files (`extracted/gov-can/cer/demand-data-update/`) are replaced by public StatCan sources, sector by sector, through a new `energy-source` column in `config/mapping/sector.csv` (`cer` or `resd`). With `resd`, energy comes from StatCan RESD (25-10-0029, CEEDC filled, `RESD_filled_2000-2024.xlsx`) plus StatCan biomass (25-10-0031), and feedstock from StatCan 25-10-0027 (manufacturing use of asphalt and lubricants) x the sector's supply and use share (36-10-0478). Light industrial is the first sector on `resd`. RESD has no end uses, so the machine-drive target becomes RESD electricity x the MECS 2018 machine-drive share of electricity, weighted by product (US proxy). Brad 2026-12-04. | `source/stats_can/resd_sector_demand.py`; plan step 15p |
| IA30 | Data centres go in commercial (a `commercial.data-centres` node), not light industrial. Brad 2026-12-04; logged in `tech_data/cims/hierarchy-change-requests.md`. | commercial (not phase 3a) |
| IA31 | The steam each light-industrial product uses for process heating (MECS 2018 share of its sector's steam) moves from the product's steam request to the drying and process-heating nodes, as GJ of process heat at the steam-heated archetypes' steam use; the steam-heated archetypes (`heat-exchanger_steam-heated`; at drying, `dryer_indirect-steam`, and `kiln_lumber-steam` for wood products, IA33) hold that share of the node's stock. Brad 2026-12-04. | `tools/move_process_steam_to_heat.py`; `config/activity-share/light-industrial-service-share.csv` |
| IA32 | Product energy targets are the sector-head target by fuel and year (StatCan RESD) split among the products by their share of that fuel (CEUD intensity x GDP x national CEUD fuel shares; feedstock by the products' feedstock requests), so the products add up to the head. Brad 2026-12-04. | `sector/light_industrial_calibration.py` |
| IA33 | A generic steam-heated dryer, `dryer_indirect-steam` (drum, belt, tray, and steam-tube dryers; judged by analogy with `dryer_direct-fired`: 75% of steam heat reaches the product, capex 1.2x), holds non-wood steam-delivered drying; `dryer_steam-heated` was already the paper machine's cylinder section, so the new archetype took another name. Wood products request no steam in the ratio files, so BIOMASS_STEAM_SHARE (BC 50%, AB 0%, other provinces 100%) of the wood waste's part of wood products' drying becomes steam-delivered drying at `kiln_lumber-steam`, and that wood waste leaves the direct fuel mix at the heat nodes. Brad 2026-12-04 (archetype values claude-draft, to review). | `tools/move_process_steam_to_heat.py`; `sector/light_industrial_hierarchy.py`; technology database records |

## Phase 3a: coal mining on the hierarchy (2026-12-04)

| ID | Decision | Where |
| --- | --- | --- |
| C1 | Detailed chain (raw product, crushing, coal preparation) in BC, AB, and SK; simplified chain (whole mines) in NB and NS, whose production ends by 2010. Saskatchewan was set to zero from 2019, but its lignite mines still supply SaskPower: it is now the Canada total less Canada bituminous and Alberta sub-bituminous (2020+), 2019 interpolated, 2003 the Canada residual. This also takes Saskatchewan's lignite out of BC's 2021+ residual. Brad 2026-12-04 (build coal mining; plan recommendations). | `source/activity/coal_mining.py`; `config/model-structure/hierarchy-node.csv` |
| C2 | The chain ratios come from the legacy fixed data (`config/activity-share/coal-mining-chain.csv`); HVAC and lighting per tonne from the legacy fixed data. The product node requests the CER energy the archetypes do not account for, at the 2000 stock: electricity on the machine-drive nodes by the BCS 2007 coal-mining end-use shares (9.1% directly), other fuels directly (blends through the industrial blend nodes). No residual where the archetypes already use more than the CER target. Energy stays on the CER demand files: StatCan RESD and NRCan CEUD have no coal-mining split (IA29 open for coal). | `sector/coal_mining_hierarchy.py` |
| C3 | Market-share targets: mine methane all unabated 2000-24 (no recovery in the NIR). Extraction mine type, haulage (derived from it), off-road, and the general services are assumed shares for the fitted FICs (option 2b); stock shares by judgement in `industrial-base-year-share.csv`. | `sector/coal_mining_hierarchy.py`; `sector/coal_mining_calibration.py` |
| C4 | OBPS benchmarks priced per kt on the old Coal node are restated per t on `coal-mining.product` (the hierarchy counts tonnes). | `model/policies.py` |
| C5 | Coal-mining energy (residual requests and calibration targets) is CEEDC's national NAICS 2121 energy by fuel (NAICS 2025 calc workbook, sheet GJ; national only), split among the provinces by the archetypes' own use of each fuel at each province's production, chain, and haulage; fuels the archetypes do not use (gasoline) by production; the diesel pool split by each province's CER blend mix; lubricants and kerosene stay on the CER files; after 2024, the 2024 national energy per tonne x national production. It replaces the CER demand files (AB and SK at about a tenth of BC's energy per tonne) and the BC proxy tried first. Brad 2026-12-05. | `sector/coal_mining_hierarchy.py` (`ceedc_energy`); `extracted/ceedc/naics-2025/coal-mining_2121_gj.csv` |
| C6 | Provincial request factors: open-pit haulage is 6 t moved per t coal in Alberta (thermal mines about 3-6, metallurgical more) and 3 in Saskatchewan (dragline lignite strip mines), against the database's 10. Brad 2026-12-05 (judgement values). | `config/activity-share/coal-mining-request-scale.csv` |
| C7 | Technology review (Brad 2026-12-06): (a) one extraction unit per marketable t, since the extraction archetypes are per t of clean coal (the old run-of-mine ratios, BC 1.45 and AB 1.13, counted the washing loss twice, in haulage and mine methane too); (b) open-pit excavation electricity 0.06 -> 0.02 GJ/t (Canadian truck-and-shovel pits; CEEDC about 0.035 GJ/t for all coal mining); (c) a coal wash plant archetype, `separator_dense-medium-coal` (0.02 GJ/t of electricity per t clean coal, no machine-drive split), replaces the iron-ore `separator_gravity-magnetic` at coal washing; (d) support fleet 0.0205 -> 0.017 GJ of mobile work per t, so excavation, haulage, and support add up to the whole open-pit mine (0.35 GJ of diesel per t); dozers are in the support fleet only. | `config/activity-share/coal-mining-chain.csv`; technology database records |
| C8 | Coal drying: a coal thermal dryer archetype, `dryer_fluid-bed-coal` (0.33 GJ of fuel and 0.018 GJ of electricity per t dried, no machine-drive split), replaces the asphalt-drum `dryer_rotary-direct-fired` at coal drying. CEEDC's coal and natural gas together stay near 10 PJ a year while coal gives way to gas, so the gas target is drying, not heating. The technology exporter gains fuel variants (`config/model-parameter/fuel-variant.csv`): the dryer is one archetype in the database and two CIMS technologies, `_natural-gas` and `_coal`, each burning all the fuel as that carrier. 2000 stock and market-share targets 2000-24 follow CEEDC coal / (coal + gas), national. Brad 2026-12-06. | `utils/techdb_export.py`; `sector/coal_mining_hierarchy.py`; technology database records |

