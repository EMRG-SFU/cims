# Energy prices

Production costs, price multipliers and taxes for every CIMS fuel, region and sector, 2000–2100, in 2025 C$/GJ.
Full method: the "CIMS Fuel Price Methodology" document.

| Script | What it does |
|---|---|
| `price_history.py` | 2000–2025 from public sources (StatCan, NRCan, Hydro-Québec, CER, EIA, AFDC, CTF); writes nothing |
| `price_projection.py` | Runs `price_history`, projects 2026–2050 with CER Energy Futures paths (flat to 2100), writes the outputs |
| `load.py` | `load_production_costs()`, `load_multipliers()`, `load_tax(name)` for the sector `*_model_inputs.py` scripts |
| `build_fuel_tax_rates.py` | Writes `extracted/ctf/gas-tax-honesty/road-fuel-tax-rate.csv` (rates transcribed from the CTF reports) |
| `extract_hydro_quebec.py` | Reads the Hydro-Québec price comparison PDFs in `primary-sources/` into `extracted/gov-qc/hydro-quebec/…` (needs `uv sync --extra extraction`) |
| `extract_cimt.py` | Keeps the HS codes the price build uses (`CIMT_FUELS` in `price_history.py`) from the StatCan trade (CIMT) zips in `primary-sources/`, into `extracted/gov-can/statcan/cimt/` |
| `extract_nrcan_rack_prices.py` | Adds the NRCan rack-price Excel exports in `primary-sources/` to `extracted/gov-can/nrcan/rack-prices/rack-price_monthly.csv` |
| `extract_all.py` | Runs the three `extract_` scripts and `build_fuel_tax_rates.py`, for adding a new year |

The `extract_` scripts and `build_fuel_tax_rates.py` turn files you download into `data/primary-sources/` into the
files in `data/extracted/`. Neither folder is in git: run them only when adding or refreshing source data, then share
the files. `process_source_data.py` runs only `price_projection`.

Outputs in `data/processed/energy-prices/`:

| File | Content |
|---|---|
| `energy-prices.csv` | Production cost by fuel (`generic`, or by region for electricity, hydrogen and biofuels) |
| `energy-price-multipliers.csv` | End-use price / production cost, by region × fuel × CIMS sector; the end-use price includes the four taxes |
| `tax-federal-fuel.csv` | Federal fuel tax (excise), $/GJ, same rows as the multipliers |
| `tax-provincial-fuel.csv` | Provincial road fuel tax + city transit tax |
| `tax-federal-sales.csv` | GST (federal part of HST) |
| `tax-provincial-sales.csv` | Provincial part of HST, QST, PST/RST |

Businesses recover GST/HST, so the sales taxes are zero outside residential (and passenger pump) prices, except
non-recoverable provincial taxes. Carbon pricing and subsidies are policies (`data/model/policy`), not prices.

Rows priced: every fuel in `config/mapping/energy.csv` for every region × sector in `config/mapping/sector-region.csv`.
Production costs are national (`generic`) except the fuels in `REGIONAL_PC` (`price_history.py`), which have one per
region. A fuel added to `energy.csv` needs a price source before the build runs.

Inputs, in `data/extracted/` (as published; documents read by hand are in `data/primary-sources/` under the same
publisher folders):

| Folder | Contents | How it's made |
|---|---|---|
| `gov-can/statcan/energy-prices/` | StatCan tables 18-10-0001, 18-10-0204, 25-10-0017, -0018, -0033, -0059, -0084 | Downloaded (full table CSV) |
| | `cpi-electricity_province.csv`, `cpi-electricity_whitehorse-yellowknife.csv` | By hand, from StatCan CPI electricity (18-10-0004) |
| `gov-can/statcan/cimt/` | Trade by HS code, province and unit, imports and exports by year | `extract_cimt.py` |
| `gov-can/nrcan/rack-prices/` | NRCan monthly rack prices by city | `extract_nrcan_rack_prices.py` |
| `gov-can/cer/` | CER Energy Futures (benchmark and end-use prices), NGL exports | Downloaded |
| `gov-usa/eia/energy-prices/` | EIA spot and wholesale price series | Downloaded |
| `gov-usa/doe/alternative-fuels-data-center/` | AFDC biofuel retail prices | Downloaded |
| `gov-on/energy/fuel-prices/` | Ontario fuel prices | Downloaded |
| `gov-qc/hydro-quebec/electricity-price-comparison/` | Hydro-Québec average prices by city | `extract_hydro_quebec.py` |
| `gov-nu/qec/` | Iqaluit electricity rates (QEC) | By hand, from the QEC rate documents in `primary-sources/` |
| `ctf/gas-tax-honesty/` | Provincial road fuel and city transit tax rates | `build_fuel_tax_rates.py` |

Tax inputs:
- Provincial road fuel and city transit taxes: `extracted/ctf/gas-tax-honesty/road-fuel-tax-rate.csv`.
- Federal excise, GST/HST, QST and PST/RST rates: constants and rate functions in `price_history.py`
  (`EXCISE_CPL`, `_gst`, `recoverable_sales_tax`, `household_sales_tax`, `qst_recovered_share`,
  `provincial_energy_tax`).
- Consumer carbon prices (`CARBON`) are only used to take carbon out of observed retail prices.

To add a year, see "Updating to a new year" in the methodology document: download the year's files, run the
`extract_` scripts, set `HIST_END` and the tax constants in `price_history.py`, then run `price_projection`.
