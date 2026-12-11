"""
CER calibration residual: close the gap between the model and history at every sector node.

For each sector x region in a model run, this adds two nodes under the sector node:

    CIMS.CAN.<R>.<Sector>.Calibration Residual             Fixed Ratio; requests the missing
                                                           energy by fuel (node level)
    CIMS.CAN.<R>.<Sector>.Calibration Residual.Emissions   one technology; emits the missing
                                                           emissions by gas

so the sector total matches `calibration_quantity_requested` (CER) and
`calibration_emissions_by_type` (NIR). Both can be negative. The fuel requests are node level
because the model vintage-weights technology requests: even with lifetime 1, part of last
year's stock survives, so a technology's request would blend this year's value with last year's.

CER only. Nothing else in CIMS depends on this. Turn it on in scenarios/Reference.py
(`use_cer_residual` loads the inputs, `compute_cer_residual` recomputes them after a run).

What a run of `compute_residuals(model)` does
---------------------------------------------
1. Works on whatever the model covers: any mix of sectors, regions and historical years.
2. Model values are measured *without* the residual: if the run already has a residual node,
   its own fuel use and emissions are subtracted from the sector total first. So you can
   recompute with the residual on or off.
3. Energy gap per fuel = calibration GJ - model GJ, positive or negative. A fuel the
   calibration doesn't name counts as 0 there, and is flagged.
4. Combustion emissions of the energy gap = gap x the fuel's emission factor, either sign.
   The model charges emissions only for a technology's fuel requests, not node-level ones, so
   these are written on the Emissions technology as Combustion emissions (and biogenic CO2 as
   `emissions_biomass`). Electricity's factor is 0, so an electricity residual brings no
   generation emissions.
5. Emissions gap per gas = calibration - model - the combustion emissions in step 4, written
   as Process emissions (positive or negative).
6. All values are per unit of sector output (GJ/unit, t gas/unit), so they scale with activity.
7. Projection years: the 2022-2024 average intensity x `phase_out(year)` (static for now).
8. Writes:
   - model inputs: data/model/calibration/fitted/cer_residual/<sector>_<region>.csv.
     Only years computed in this run are replaced; other years already in the file are kept.
   - the residual table (long format) to `table_path`.

Reading the results
-------------------
A negative fuel request lowers that fuel's supply (the fuel node nets all its requests), but
the model books it as `quantity_distributed` (like CHP electricity), not as a lower
`quantity_requested`. So in results_general.csv the residual node's negative fuel is in
`quantity_distributed`; net sector demand = quantity_requested - quantity_distributed of the
residual node. Emissions are booked directly, so the totals already include the negatives.

The residual is diagnostic only (DIAGNOSTIC_ONLY): it has no cost, price or tax, so it doesn't
change any node's price or any market share. Its fuel quantities do still reach the fuel
supply nodes. This assumes supply sectors are run exogenously (exogenous prices and
demand), as CER runs are; with endogenous supply, the residual's fuel would change supply
output and possibly prices.

Not covered
-----------
- Supply sectors (e.g. Electricity, whose sector node is the electricity supply node) are skipped.
- Gases with no GWP in the model (HFCs, PFCs, NF3) are reported in the table but not written
  as model inputs: the model has no way to weight them.
- A model fuel the calibration doesn't name is taken as 0 in the calibration, so its residual
  removes it, and flagged: `name_mismatch?` when a calibration fuel has a similar name,
  otherwise `not_in_calibration`. See the flag list below TABLE_COLS.
- No cost, price or carbon tax on the residual (DIAGNOSTIC_ONLY). TODO: may want it priced and
  taxed eventually.

Usage
-----
    from CIMS.calibration.cer_residual import compute_residuals
    compute_residuals(model, table_path="results/Reference/cer_residuals.csv")

    python -m CIMS.calibration.cer_residual results/Reference/model.pkl [table.csv]
"""
from __future__ import annotations

import difflib
import gzip
import pickle
import re
import sys
from pathlib import Path

import pandas as pd

from CIMS.data_processing.common import paths

# ── settings ──────────────────────────────────────────────────────────────────

RESIDUAL_DIR = paths.CALIBRATION_OUTPUTS / 'cer_residual'
NODE_NAME = "Calibration Residual"
EMISSIONS_NODE = "Emissions"   # child of the residual node holding its emissions technology
TECH_NAME = "Residual"
SOURCE = "CER calibration residual"

PROJECTION_BASE_YEARS = (2022, 2023, 2024)  # averaged for the projection intensity
PROJECTION_YEARS = range(2025, 2051)        # written every year; the model reads the ones it runs

# Diagnostic only: the residual has no effect on costs, prices or taxes.
#   - lcc_financial = 0 on the residual node (exogenous), so the model never prices its fuel
#     and it adds nothing to the sector's cost or price;
#   - tax = 0 on the residual node for every gas and emission type (overrides the inherited
#     regional tax; the Emissions child inherits it), so no carbon cost or revenue.
# Its fuel *quantities* still reach the fuel supply nodes (see "Reading the results").
# TODO: we may eventually want the residual priced and taxed like real fuel use (set False).
DIAGNOSTIC_ONLY = True


def phase_out(year: int) -> float:
    """Share of the projection-base residual kept in `year`. Static for now.

    To phase out linearly by 2035 later:
        return max(0.0, 1 - (year - 2024) / (2035 - 2024))
    """
    return 1.0


# ── output layout ─────────────────────────────────────────────────────────────

COLS = ['Branch', 'Type', 'Region', 'Sector', 'Service', 'Technology', 'Parameter',
        'Context', 'Sub_Context', 'Target', 'Source', 'Unit', 'Year', 'Value']
TABLE_COLS = ['region', 'sector', 'year', 'metric', 'type', 'unit', 'model', 'calibration',
              'residual', 'pct', 'share_of_sector', 'intensity', 'intensity_unit', 'flag', 'note']

# Importance (historical years only):
#   share_of_sector  |residual| / the sector's calibration total that year (Energy "Total" GJ or
#                    Emissions "Total CO2e"). Ranks a gap by how much it matters to the sector,
#                    unlike pct, which blows up for tiny fuels.
#   "Total gross"    extra row per sector-year: sum of |fuel| (or |gas|) residuals. The net
#                    Total lets gaps cancel (e.g. -9 PJ electricity, +9 PJ gas looks fine).
GROSS = "Total gross"

# Flags in the residual table (`flag` column, ';'-separated):
#   not_in_calibration  model uses a fuel/gas the calibration doesn't name (taken as 0)
#   name_mismatch?      ...and a calibration fuel has a similar name: probably a naming issue
#   calibration_zero    calibration names the fuel with 0 but the model uses it
#   not_in_model        calibration has the fuel but the model uses none of it
#   target_missing      calibration names a fuel node that doesn't exist in the model
#   no_gwp              gas has no GWP in the model; reported only
#   no_output           sector output is 0 that year; nothing written

CAL_ENERGY = "calibration_quantity_requested"
CAL_EMISSIONS = "calibration_emissions_by_type"
CO2E_TOTAL = "Total CO2e"


def _yv(entry):
    """`entry['year_value']` as a float, or None."""
    if not isinstance(entry, dict):
        return None
    v = entry.get("year_value")
    return None if v is None else float(v)


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _fuel_name(fuel_node: str) -> str:
    return fuel_node.split(".")[-1]


# ── reading the model ─────────────────────────────────────────────────────────

def _sector_nodes(model):
    """CIMS.CAN.<R>.<Sector> demand-sector nodes that carry calibration data in some year."""
    G = model.graph
    out, skipped = [], []
    for node, nd in G.nodes(data=True):
        parts = node.split(".")
        if len(parts) != 4 or parts[1] != "CAN" or parts[3] == NODE_NAME:
            continue
        if str(nd.get("competition", "")).lower() != "sector":
            continue
        has_cal = any(isinstance(nd.get(str(y)), dict)
                      and (nd[str(y)].get(CAL_ENERGY) or nd[str(y)].get(CAL_EMISSIONS))
                      for y in model.years)
        if not has_cal:
            continue
        if node in model.supply_nodes or nd.get("is_supply"):
            skipped.append(node)
            continue
        out.append(node)
    return sorted(out), skipped


def _energy_by_fuel(yd) -> dict[str, float]:
    qr = (yd.get("quantity_requested") or {}).get("year_value")
    if qr is None:
        return {}
    return {fuel: float(sum(by_child.values())) for fuel, by_child in qr.requested_quantities.items()}


def _emissions_by_gas(yd) -> dict[str, float]:
    em = (yd.get("emissions_total_cumul_net") or {}).get("year_value")
    if em is None:
        return {}
    return {gas: float(v or 0.0) for gas, v in em.sum_emissions_by_ghg().items()}


def _minus(a: dict, b: dict) -> dict:
    return {k: a.get(k, 0.0) - b.get(k, 0.0) for k in a.keys() | b.keys()}


def _fuel_rates(model, fuel: str, year: str, param: str = "emissions") -> dict[tuple, float]:
    """{(gas, emission type): tCO2e per GJ} of `fuel`'s `emissions` (or `emissions_biomass`).

    These are what emissions.calc_emissions_rate charges a *technology* that requests the fuel.
    The residual's fuel requests are node-level, which the model doesn't charge, so the
    residual writes these itself on its Emissions technology.
    """
    nd = model.graph.nodes.get(fuel)
    if nd is None or year not in nd or fuel not in model.supply_nodes:
        return {}
    return {(gas, em_type): float(_yv(entry) or 0.0)
            for gas, by_type in (nd[year].get(param) or {}).items()
            for em_type, entry in by_type.items()}


def _similar_fuels(fuel: str, cal_listed: dict, model_e: dict, G) -> list[str]:
    """Calibration fuels whose name looks like `fuel` (a model fuel the calibration doesn't name).

    A match is a calibration fuel whose short name contains, or is contained in, this one
    (e.g. "Natural Gas Feedstock" / "Natural Gas"), or is close by spelling. Calibration fuels
    that aren't model nodes, or that the model doesn't use, are listed first: those are the
    likeliest renamings.
    """
    name = _fuel_name(fuel).lower()
    hits = []
    for cf in cal_listed:
        cname = _fuel_name(cf).lower()
        if cname in name or name in cname or \
                difflib.SequenceMatcher(None, name, cname).ratio() >= 0.75:
            unused = cf not in G.nodes or model_e.get(cf, 0.0) == 0
            hits.append((not unused, cf if cf not in G.nodes else _fuel_name(cf)))
    return [h for _, h in sorted(hits)]


def _gwp(model) -> dict[str, float]:
    gwp = {g: float(v["year_value"] if isinstance(v, dict) else v) for g, v in model.gwp.items()}
    gwp.setdefault("CO2", 1.0)
    return gwp


# ── the calculation ───────────────────────────────────────────────────────────

def _node_year(model, sector: str, year: str, gwp: dict):
    """Gaps and intensities for one sector node and year.

    Returns (table_rows, energy_intensity {fuel: GJ/unit}, emission_intensity {gas: t/unit}, unit).
    """
    G = model.graph
    yd = G.nodes[sector][year]
    res_node = f"{sector}.{NODE_NAME}"
    res_yd = G.nodes[res_node][year] if res_node in G.nodes else {}

    region, sector_name = sector.split(".")[2], sector.split(".")[3]
    qp = (yd.get("quantity_provided") or {}).get("year_value")
    output = float(qp.sum_provided_by_total()) if qp is not None else 0.0
    unit = "unit"
    for child_req in (yd.get("service_request") or {}).values():
        unit = child_req.get("unit") or unit
        break

    def row(metric, typ, unit_, model_v, cal_v, resid, inten, inten_unit, flags=(), notes=()):
        pct = resid / cal_v if (resid is not None and cal_v) else None
        return dict(region=region, sector=sector_name, year=int(year), metric=metric, type=typ,
                    unit=unit_, model=model_v, calibration=cal_v, residual=resid, pct=pct,
                    intensity=inten, intensity_unit=inten_unit,
                    flag=";".join(f for f in flags if f), note="; ".join(n for n in notes if n))

    rows, e_int, g_int = [], {}, {}
    no_output = output <= 0
    out_flag = "no_output" if no_output else ""
    out_note = "sector output is 0: no residual written" if no_output else ""

    # Energy
    model_e = _minus(_energy_by_fuel(yd), _energy_by_fuel(res_yd))
    cal_listed = {f: _yv(v) for f, v in (yd.get(CAL_ENERGY) or {}).items()}
    cal_listed = {f: v for f, v in cal_listed.items() if v is not None}
    e_gap = {}
    if cal_listed:  # no energy calibration this year: report nothing rather than flag every fuel
        for fuel in sorted(model_e.keys() | cal_listed.keys()):
            m = model_e.get(fuel, 0.0)
            in_cal = fuel in cal_listed
            c = cal_listed.get(fuel, 0.0)   # a fuel the calibration doesn't name is taken as 0
            if not in_cal and abs(m) == 0:
                continue
            gap = c - m
            flags, notes = [out_flag], [out_note]

            if in_cal and fuel not in G.nodes:
                flags.append("target_missing")
                notes.append(f"calibration names {fuel}, which isn't a node in the model: "
                             "check naming. No residual written")
            elif not in_cal:
                flags.append("not_in_calibration")
                match = _similar_fuels(fuel, cal_listed, model_e, G)
                if match:
                    flags.append("name_mismatch?")
                    notes.append(f"model uses it but the calibration doesn't name it; similar "
                                 f"calibration fuel(s): {', '.join(match)}")
                else:
                    notes.append("model uses it but the calibration doesn't name it: taken as 0 "
                                 "(fuel may not be used in this sector)")
            elif c == 0 and m > 0:
                flags.append("calibration_zero")
                notes.append("calibration says this sector uses none of this fuel")
            elif c > 0 and m == 0:
                flags.append("not_in_model")
                notes.append("model uses none of this fuel: the residual supplies all of it")

            if gap < 0:
                notes.append("negative: shows as quantity_distributed at the residual node")

            inten = None
            if fuel in G.nodes and not no_output:
                e_gap[fuel] = gap
                inten = gap / output
                e_int[fuel] = inten
            rows.append(row("Energy", _fuel_name(fuel), "GJ", m, c, gap, inten, f"GJ/{unit}",
                            flags, notes))
        tm, tc = sum(model_e.values()), sum(cal_listed.values())
        rows.append(row("Energy", "Total", "GJ", tm, tc, tc - tm, None, None,
                        notes=["all fuels; fuels the calibration doesn't name count as 0"]))

    # Emissions (tCO2e)
    model_g = _minus(_emissions_by_gas(yd), _emissions_by_gas(res_yd))
    cal_raw = {g: _yv(v) for g, v in (yd.get(CAL_EMISSIONS) or {}).items()}
    cal_g = {g: v * gwp.get(g, 1.0) for g, v in cal_raw.items() if v is not None}
    # Combustion emissions of the energy gap (gap x fuel emission factor, either sign), tCO2e.
    # The residual's fuel requests are node-level, which the model doesn't charge emissions
    # for, so they're written on the Emissions technology under the fuel's own emission type
    # (Combustion). Biogenic CO2 (`emissions_biomass`) is written the same way so the bio
    # totals match the fuel; it isn't part of net emissions or the NIR comparison.
    added = {}
    if not no_output:
        for param in ("emissions", "emissions_biomass"):
            per_key = {}
            for fuel, gap in e_gap.items():
                for key, rate in _fuel_rates(model, fuel, year, param).items():
                    per_key[key] = per_key.get(key, 0.0) + gap * rate
            for (gas, em_type), v in per_key.items():
                if gas in gwp and v:
                    g_int[(param, gas, em_type)] = v / gwp[gas] / output  # t of gas per unit
                    if param == "emissions":
                        added[gas] = added.get(gas, 0.0) + v
    for gas in sorted(model_g.keys() | cal_g.keys()):
        m = model_g.get(gas, 0.0)
        if gas not in cal_g:
            if abs(m) > 0:
                rows.append(row("Emissions", gas, "tCO2e", m, None, None, None, None,
                                ["not_in_calibration"], ["no calibration for this gas"]))
            continue
        gap = cal_g[gas] - m
        process_gap = gap - added.get(gas, 0.0)
        flags, notes = [out_flag], [out_note]
        inten = None
        if gas not in gwp:
            flags.append("no_gwp")
            notes.append("no GWP in model: reported only, not written")
        elif not no_output:
            inten = process_gap / gwp[gas] / output  # tonnes of gas per unit
            g_int[("emissions", gas, "Process")] = inten
        if added.get(gas):
            notes.append(f"{added[gas]:,.0f} tCO2e of the gap is combustion of the residual's "
                         f"fuel; the rest is Process (intensity column)")
        rows.append(row("Emissions", gas, "tCO2e", m, cal_g[gas], gap, inten,
                        f"t{gas}/{unit}", flags, notes))
    if cal_g:
        tm, tc = sum(model_g.get(g, 0.0) for g in cal_g), sum(cal_g.values())
        rows.append(row("Emissions", CO2E_TOTAL, "tCO2e", tm, tc, tc - tm, None, None))

    return rows, e_int, g_int, unit


# ── writing model inputs ──────────────────────────────────────────────────────

def _structure_rows(sector: str, unit: str, tax_keys=()) -> list[dict]:
    region, sector_name = sector.split(".")[2], sector.split(".")[3]
    node = f"{sector}.{NODE_NAME}"
    em_node = f"{node}.{EMISSIONS_NODE}"
    base = dict(Region=region, Sector=sector_name, Context="", Sub_Context="", Target="",
                Source=SOURCE, Unit="", Year="", Value="")
    nrow = lambda **kw: {**base, 'Branch': node, 'Type': 'Service', 'Service': NODE_NAME,
                         'Technology': '', **kw}
    erow = lambda **kw: {**base, 'Branch': em_node, 'Type': 'Service', 'Service': EMISSIONS_NODE,
                         'Technology': '', **kw}
    trow = lambda **kw: {**base, 'Branch': em_node, 'Type': 'Service', 'Service': EMISSIONS_NODE,
                         'Technology': TECH_NAME, **kw}
    # A node's own tax overrides what it inherits from the region, for every year; the
    # Emissions child inherits the 0 from the residual node.
    taxes = [nrow(Parameter='tax', Context=gas, Sub_Context=em_type, Unit='$/tCO2e', Value=0.0)
             for gas, em_type in tax_keys]
    # An exogenous lcc_financial is used as the node's cost and price as is, without pricing
    # its requests (lcc_calculation's first branch), so the residual costs nothing.
    cost = [nrow(Parameter='lcc_financial', Unit=f'$/{unit}', Value=0.0)] if DIAGNOSTIC_ONLY else []
    return taxes + cost + [
        {**base, 'Branch': sector, 'Type': 'Sector', 'Service': '', 'Technology': '',
         'Parameter': 'service_request', 'Target': node, 'Unit': unit, 'Value': 1.0},
        # Residual node: Fixed Ratio, fuel requests at node level (_value_rows). Node-level
        # requests aren't vintage-weighted, so each year gets exactly that year's value.
        nrow(Parameter='competition', Source='', Value='Fixed Ratio'),
        nrow(Parameter='service_provide', Unit=unit),
        nrow(Parameter='service_request', Target=em_node, Unit=unit, Value=1.0),
        # Emissions child: one technology carrying the residual's emissions.
        erow(Parameter='competition', Source='', Value='Tech Compete'),
        erow(Parameter='service_provide', Unit=unit),
        trow(Parameter='technology', Source=''),
        trow(Parameter='available', Unit='Year', Value=1900),
        trow(Parameter='unavailable', Unit='Year', Value=2101),
        trow(Parameter='lifetime', Unit='Years', Value=1),
        trow(Parameter='market_share_total', Unit='%', Year=2000, Value=1.0),
        trow(Parameter='output', Unit='node unit', Value=1.0),
        trow(Parameter='fcc', Unit='$', Value=0.0),
        trow(Parameter='fom', Unit='$', Value=0.0),
    ]


def _value_rows(sector: str, unit: str, e_int: dict, g_int: dict, year: int) -> list[dict]:
    region, sector_name = sector.split(".")[2], sector.split(".")[3]
    node = f"{sector}.{NODE_NAME}"
    base = dict(Type='Service', Region=region, Sector=sector_name, Source=SOURCE, Year=year)
    rows = [{**base, 'Branch': node, 'Service': NODE_NAME, 'Technology': '',
             'Parameter': 'service_request', 'Context': '', 'Sub_Context': '',
             'Target': fuel, 'Unit': f'GJ/{unit}', 'Value': v} for fuel, v in sorted(e_int.items())]
    rows += [{**base, 'Branch': f"{node}.{EMISSIONS_NODE}", 'Service': EMISSIONS_NODE,
              'Technology': TECH_NAME, 'Parameter': param, 'Context': gas,
              'Sub_Context': em_type, 'Target': '', 'Unit': f't{gas}', 'Value': v}
             for (param, gas, em_type), v in sorted(g_int.items())]
    return rows


def _write_inputs(sector: str, unit: str, by_year: dict[int, tuple[dict, dict]], tax_keys=()):
    """Write one sector x region file, replacing only the years in `by_year`."""
    region, sector_name = sector.split(".")[2], sector.split(".")[3]
    path = RESIDUAL_DIR / f"{_slug(sector_name)}_{region.lower()}.csv"

    kept = pd.DataFrame(columns=COLS)
    if path.exists():
        old = pd.read_csv(path, dtype=str, keep_default_na=False)
        is_value = (old["Year"] != "") & (old["Parameter"].isin(["service_request", "emissions"]))
        old_years = pd.to_numeric(old["Year"], errors="coerce")
        kept = old[is_value & ~old_years.isin(list(by_year))]

    new = _structure_rows(sector, unit, tax_keys)
    for year in sorted(by_year):
        # Every fuel/gas seen in any year gets a row in every year (0 where no gap), so the
        # model never carries a value forward from a neighbouring year.
        e_int, g_int = by_year[year]
        new += _value_rows(sector, unit, e_int, g_int, year)
    out = pd.concat([pd.DataFrame(new, columns=COLS).astype(str), kept], ignore_index=True)
    out = out.replace({"None": "", "nan": ""})
    out["_y"] = pd.to_numeric(out["Year"], errors="coerce")
    out = out.sort_values(["_y", "Parameter", "Target", "Context"], na_position="first",
                          kind="stable").drop(columns="_y")
    RESIDUAL_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return path


def _fill_keys(by_year):
    """Give every year the same fuels and gases (0 where missing)."""
    fuels = set().union(*(e for e, _ in by_year.values())) if by_year else set()
    gases = set().union(*(g for _, g in by_year.values())) if by_year else set()
    return {y: ({f: e.get(f, 0.0) for f in fuels}, {g: gs.get(g, 0.0) for g in gases})
            for y, (e, gs) in by_year.items()}


# ── importance ────────────────────────────────────────────────────────────────

def _totals(df: pd.DataFrame) -> pd.Series:
    """True for the net Total rows (Energy 'Total', Emissions 'Total CO2e')."""
    return df["type"] == df["metric"].map({"Energy": "Total", "Emissions": CO2E_TOTAL})


def add_importance(df: pd.DataFrame) -> pd.DataFrame:
    """Add share_of_sector and 'Total gross' rows to the residual table. Safe to re-apply."""
    df = df[df["type"] != GROSS].drop(columns=["share_of_sector"], errors="ignore")
    keys = ["region", "sector", "year", "metric"]
    hist = df[df["residual"].notna()]
    parts = hist[~_totals(hist)]
    gross = (parts.assign(residual=parts["residual"].abs())
             .groupby(keys, as_index=False).agg(residual=("residual", "sum"), unit=("unit", "first")))
    gross["type"] = GROSS
    gross["note"] = "sum of |fuel| or |gas| residuals: gaps that cancel out in the net Total"
    df = pd.concat([df, gross], ignore_index=True)

    denom = hist[_totals(hist)][keys + ["calibration"]].rename(columns={"calibration": "_total"})
    df = df.merge(denom, on=keys, how="left")
    ok = df["residual"].notna() & (df["_total"] > 0)
    df["share_of_sector"] = (df["residual"].abs() / df["_total"]).where(ok)
    df = df.drop(columns="_total")
    order = {t: i for i, t in enumerate(["Total", CO2E_TOTAL, GROSS])}
    df["_o"] = df["type"].map(order).fillna(-1)
    df = df.sort_values(["region", "sector", "year", "metric", "_o"], kind="stable").drop(columns="_o")
    return df[TABLE_COLS].reset_index(drop=True)


# ── entry point ───────────────────────────────────────────────────────────────

def compute_residuals(model, table_path: str | Path | None = "results/Reference/cer_residuals.csv",
                      write_inputs: bool = True) -> pd.DataFrame:
    """Compute residuals for every sector x region x year in `model` (after model.run()).

    Returns the residual table and, unless write_inputs=False, writes the model inputs.
    """
    gwp = _gwp(model)
    tax_keys = sorted((g, t) for g in model.GHGs for t in model.emission_types) \
        if DIAGNOSTIC_ONLY else []
    sectors, skipped = _sector_nodes(model)
    years = [str(y) for y in model.years]
    print(f"CER residual: {len(sectors)} sector nodes, years {years[0]}-{years[-1]}"
          if sectors else "CER residual: no sector nodes with calibration data")
    if skipped:
        print(f"  skipped supply sectors: {', '.join(skipped)}")

    table, written = [], []
    for sector in sectors:
        by_year, unit = {}, "unit"
        for y in years:
            if not (model.graph.nodes[sector].get(y) or {}).get("quantity_requested"):
                continue
            rows, e_int, g_int, unit = _node_year(model, sector, y, gwp)
            table += rows
            if e_int or g_int:
                by_year[int(y)] = (e_int, g_int)
        if not by_year:
            continue
        by_year = _fill_keys(by_year)

        base = [by_year[y] for y in PROJECTION_BASE_YEARS if y in by_year]
        if len(base) == len(PROJECTION_BASE_YEARS):
            fuels, gases = base[0][0].keys(), base[0][1].keys()
            e_avg = {f: sum(b[0][f] for b in base) / len(base) for f in fuels}
            g_avg = {g: sum(b[1][g] for b in base) / len(base) for g in gases}
            region, sector_name = sector.split(".")[2], sector.split(".")[3]
            for y in PROJECTION_YEARS:
                k = phase_out(y)
                by_year[y] = ({f: v * k for f, v in e_avg.items()},
                              {g: v * k for g, v in g_avg.items()})
                for f, v in e_avg.items():
                    table.append(dict(region=region, sector=sector_name, year=y, metric="Energy",
                                      type=_fuel_name(f), unit="GJ", intensity=v * k,
                                      intensity_unit=f"GJ/{unit}",
                                      note=f"projection: {PROJECTION_BASE_YEARS[0]}-"
                                           f"{PROJECTION_BASE_YEARS[-1]} mean x phase_out"))
                for (param, g, em_type), v in g_avg.items():
                    table.append(dict(region=region, sector=sector_name, year=y,
                                      metric="Emissions", type=g, unit="tCO2e", intensity=v * k,
                                      intensity_unit=f"t{g}/{unit} ({param}, {em_type})",
                                      note=f"projection: {PROJECTION_BASE_YEARS[0]}-"
                                           f"{PROJECTION_BASE_YEARS[-1]} mean x phase_out"))
        else:
            print(f"  {sector}: run doesn't cover {PROJECTION_BASE_YEARS}, "
                  "projection years left as they were")

        if write_inputs:
            written.append(_write_inputs(sector, unit, by_year, tax_keys))

    df = add_importance(pd.DataFrame(table, columns=TABLE_COLS))
    if table_path is not None:
        table_path = Path(table_path)
        table_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(table_path, index=False)
        print(f"  residual table: {table_path} ({len(df):,} rows)")
    if written:
        print(f"  model inputs: {len(written)} files in {RESIDUAL_DIR}")
    flagged = df[df["flag"].fillna("") != ""]
    if not flagged.empty:
        counts = flagged.assign(flag=flagged["flag"].str.split(";")).explode("flag")
        counts = counts.groupby(["flag", "metric"])["type"].agg(
            rows="size", types=lambda s: ", ".join(sorted(set(s))[:6]))
        print("  flags (filter the table's `flag` column for details):")
        print("\n".join("    " + line for line in counts.to_string().splitlines()))
    return df


if __name__ == "__main__":
    pkl = sys.argv[1] if len(sys.argv) > 1 else "results/Reference/model.pkl"
    out = sys.argv[2] if len(sys.argv) > 2 else str(Path(pkl).parent / "cer_residuals.csv")
    print(f"Loading {pkl}...", flush=True)
    with gzip.open(pkl, "rb") as f:
        compute_residuals(pickle.load(f), table_path=out)
