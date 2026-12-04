"""Energy an archetype produces on the side, calculated where no source gives it
(Brad 2026-11-27: "calculations/judgements for heat produced (and possibly
waste-heat) for any appropriate archetypes").

Two quantities, each per unit of the archetype's product, written as output flows
(archetype-flow.csv) so the energy-produced sheet shows them like a sourced flow:

  * electricity from a CHP unit whose product is heat: 1 / heat-to-power ratio
    GJ per GJ of heat; for an archetype that raises steam on the side and holds a
    heat-to-power ratio (a recovery boiler), the steam / that ratio. An identity
    from the archetype's own values.

  * heat-rejected, all the heat the unit rejects (flue gas, shell, jacket and
    cooling losses):
    - an energy-conversion archetype (its product is heat, electricity, shaft work
      or compressed air): energy delivered less its product (1) less the energy it
      produces on the side. An identity from its own energy balance.
    - a process archetype with a thermal efficiency from
      records/reference/process-heat-efficiency.csv (heat into the product over
      energy in): energy delivered x (1 - efficiency). Graded as the efficiency is.
    - any other process archetype whose equipment class has a judged rejected share
      in records/reference/waste-heat-judgement.csv: energy delivered x that share
      (a guess). Not where its heat-waste tier is not-applicable.

  * waste-heat, the part of it worth recovering: heat-rejected x the recoverable
    share judged for the archetype's heat-waste tier (high 0.6, medium 0.45, low
    0.2; the mean where it lists several), in the same file. A guess. Not written
    where a source gives the waste heat.

Not written where a source already gives the flow, for units whose input is
ambient or renewable energy (solar, wind, geothermal), heat pumps and chillers
(they take in ambient heat), storage, recovery units, steam turbines (their
exhaust is the product), motors, pumps, fans, and mobile equipment (their losses
are low-grade heat spread through a plant).
"""
from __future__ import annotations

from .common import REFERENCE, fnum, read, split_list

SEC = "specific-energy-consumption"
ENERGY_PRODUCT = {"heat", "hvac heating", "electricity", "shaft work", "useful compressed-air output"}
SKIP_EQUIPMENT = {"solar-collector", "solar-concentrator", "photovoltaic-array", "wind-turbine",
                  "geothermal-well", "heat-pump", "chiller", "cooling-tower", "thermal-storage",
                  "heat-recovery-unit", "turboexpander", "steam-turbine", "motor", "pump", "fan",
                  "mobile-equipment"}
ENERGY_OUT = {"heat", "steam", "hot-water", "electricity", "hydrogen", "natural-gas", "biogas",
              "process-off-gas", "refinery-gas", "blast-furnace-gas", "basic-oxygen-furnace-gas",
              "coke-oven-gas"}
TAG = "derived (pipeline/heat_produced.py, Brad 2026-11-27)"


def _gj(unit: str) -> bool:
    return unit.split("/")[0] == "GJ"


def _g(v):
    return float(f"{v:.6g}")


def derive(psum, fsum, rec) -> tuple[list[dict], dict]:
    """Append derived output flows to fsum; return them and the grade of each
    ({(archetype, commodity): grade}) for the energy-produced sheet's shading."""
    by = {}
    for r in psum:
        by.setdefault(r["archetype"], {})[(r["parameter"], r.get("target", ""))] = r
    outs = {}
    for f in fsum:
        if f["direction"] == "output":
            outs.setdefault(f["archetype"], {})[f["commodity"]] = f
    new, grades = [], {}
    J = read(REFERENCE / "waste-heat-judgement.csv")
    REJ = {r["key"]: fnum(r["share"]) for r in J if r["kind"] == "rejected"}
    REC = {r["key"]: fnum(r["share"]) for r in J if r["kind"] == "recoverable"}
    for a in rec.archetypes:
        k = a["archetype"]
        if a.get("equipment") in SKIP_EQUIPMENT:
            continue
        h, o = by.get(k, {}), outs.setdefault(k, {})
        pu = a.get("product-unit", "")
        prod = a.get("product", "")
        energy_prod = prod in ENERGY_PRODUCT

        def add(com, c, lo, hi, how, grade, sources=""):
            row = {"archetype": k, "direction": "output", "commodity": com, "unit": f"GJ/{pu}",
                   "central": _g(c), "low": _g(min(lo, hi)) if abs(hi - lo) > 1e-12 else "",
                   "high": _g(max(lo, hi)) if abs(hi - lo) > 1e-12 else "", "p25": "", "p75": "",
                   "n": 0, "n-external": "", "n-corrected": "", "central-from": f"{grade}: {how} ({TAG})",
                   "external-factors": "", "sources": sources, "examples": ""}
            fsum.append(row)
            new.append(row)
            o[com] = row
            grades[(k, com)] = grade

        # CHP electricity from the heat-to-power ratio
        hpr = h.get(("heat-to-power-ratio", ""))
        r = fnum(hpr.get("central")) if hpr else None
        if r and r > 0 and "electricity" not in o:
            if prod == "heat":
                add("electricity", 1 / r, 1 / r, 1 / r, f"1 / heat-to-power ratio {r:.4g}", "identity",
                    hpr.get("sources", ""))
            elif "steam" in o and _gj(o["steam"]["unit"]) and fnum(o["steam"].get("central")):
                s = fnum(o["steam"]["central"])
                add("electricity", s / r, s / r, s / r, f"steam {s:.4g} / heat-to-power ratio {r:.4g}",
                    "identity", hpr.get("sources", ""))
        tiers = [t for t in split_list(a.get("heat-waste-tier", "")) if t in REC]
        tot = h.get((SEC, ""))
        e = fnum(tot.get("central")) if tot else None
        if "heat-rejected" in o or not e or e <= 0 or not _gj(tot.get("unit", "")):
            continue
        el = fnum(tot.get("low")) or e
        eh = fnum(tot.get("high")) or e
        side = sum(fnum(f.get("central")) or 0 for c, f in o.items()
                   if c in ENERGY_OUT and _gj(f.get("unit", "")) and (fnum(f.get("central")) or 0) > 0)
        rej = None
        if energy_prod and pu == "GJ":
            w = e - 1 - side
            if w > 0.02:                        # else nothing rejected to speak of (an electric unit)
                rej = (w, max(el - 1 - side, 0), max(eh - 1 - side, 0),
                       f"energy delivered {e:.4g} less the product 1 less energy produced on the side {side:.4g}",
                       "identity")
        elif not energy_prod:
            eff = h.get(("efficiency", ""))
            x = fnum(eff.get("central")) if eff and eff.get("method") == "process-heat-efficiency" else None
            if x is not None and 0 < x < 100:
                xl, xh = fnum(eff.get("low")) or x, fnum(eff.get("high")) or x
                rej = (e * (1 - x / 100), el * (1 - max(xl, xh) / 100), eh * (1 - min(xl, xh) / 100),
                       f"energy delivered {e:.4g} x (1 - thermal efficiency {x:.3g}%)",
                       "guess" if eff.get("grade") == "guess" else "estimated")
            elif REJ.get(a.get("equipment")) and a.get("heat-waste-tier") != "not-applicable":
                f = REJ[a["equipment"]]
                rej = (e * f, el * f, eh * f,
                       f"energy delivered {e:.4g} x the share a {a['equipment']} rejects as heat, {f:g} "
                       f"(judgement, reference/waste-heat-judgement.csv)", "guess")
        if rej is None:
            continue
        c, lo, hi, how, g = rej
        add("heat-rejected", c, lo, hi, how, g, tot.get("sources", ""))
        if "waste-heat" in o or not tiers:
            continue
        r = sum(REC[t] for t in tiers) / len(tiers)
        add("waste-heat", c * r, lo * r, hi * r,
            f"heat rejected {c:.4g} x the recoverable share at its heat-waste tier "
            f"({', '.join(tiers)}), {r:.3g} (judgement, reference/waste-heat-judgement.csv)", "guess")
    return new, grades
