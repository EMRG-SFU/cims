"""Build the harmonized technology database. The one entry point.

    python -m CIMS.data_processing.technology_database.build            everything
    python -m CIMS.data_processing.technology_database.build --check    stop after the checks (no outputs)
    python -m CIMS.data_processing.technology_database.build --record-keys
                                               first add the key of every newly keyed record
                                               to records/reference/record-key.csv
    python -m CIMS.data_processing.technology_database.build --quantified-only
    python -m CIMS.data_processing.technology_database.build --save-extract PATH --check, then
        ... build --load-extract PATH   (two runs, for a slow shared folder)
                                               the wide view lists only archetypes with
                                               pooled numbers (default: every archetype)

Stages (src/CIMS/data_processing/technology_database/docs/pipeline.md):
  1. hierarchy   stamp records/cims-hierarchy.csv, report what changed, and hold
                 every path in the records to it
  2. records     load the archetypes and vocabularies and hold them to the rules
  3. extract     read every extraction as reported (layer 1 -> facts)
  4. clean       evaluate arithmetic, one spelling per unit, per-source record ids
  5. examples    attach each example to its archetype (records/source-example.csv)
  6. checks      the gate: any failure stops the build here
  7. normalise   every fact on its archetype's basis (currency, units, product)
  8. summarise   one value set per archetype and parameter (layer 3)
     fill        graded values for empty cells: identity, estimated, proxy, guess,
                 and not-applicable markers (records/fill/); the summaries before
                 the fill are also written, to output/unfilled/
  9. views       archetype, application, and the wide views (for the workbook only)
 10. reports     source list, citation review, mapping review, data/processed_data/technology_database/vocabulary.md
 11. workbook    the Excel workbook, last, from the outputs

Reads data/raw_data/technology_database/ and data/technology_database/. Writes data/processed_data/technology_database/
and data/processed_data/technology_database/vocabulary.md, and appends new examples to records/source-example.csv.
"""
from __future__ import annotations

import sys
from collections import Counter, defaultdict

from .pipeline import (assembly, heat_produced, machine_drive, net_sec, feedstock, supplied_heat, capital_share, service_request, chain_validation, gwp, capture_energy, capture_share, carriers, checks, correction, ukerc_saving, currency, examples, extract,
                      bands, factor_use, facts, fill, hierarchy, normalise, placement, records, reports, roll_in, roll_up, sources,
                      summarise, views, whole_plant, workbook,
                      carbon_balance, fuel_choice, levelized_check, midden_carriers, sector_size)
from .pipeline.common import OUTPUT, REFERENCE, fnum, read, split_list, write

FACT_COLS = ["record-id", "example-id", "archetype", "source-technology", "parameter", "target",
             "value", "value-min", "value-max", "unit", "value-norm", "value-min-norm",
             "value-max-norm", "unit-norm", "target-norm", "conversion", "heating-value",
             "conversion-class", "conversion-factors", "excluded", "set-aside", "correction", "duplicate-of", "whole-plant", "uncertainty-type",
             "value-type", "formula", "derived-from", "cost-basis", "capacity-basis", "currency",
             "discount-rate", "region", "year", "source-id", "source-file", "source-locator",
             "extraction-file", "via-source-id", "via-locator", "confidence", "status", "note"]
FLOW_COLS = ["record-id", "example-id", "archetype", "source-technology", "direction",
             "commodity", "value", "value-min", "value-max", "unit", "per-unit", "value-norm",
             "value-min-norm", "value-max-norm", "unit-norm", "conversion", "excluded", "co-product",
             "value-type", "formula", "region", "year", "source-id", "source-file",
             "source-locator", "via-source-id", "status", "note"]
CONS_COLS = ["record-id", "example-id", "archetype", "source-technology", "constraint", "region",
             "year", "value", "unit", "constraint-basis", "value-min", "value-max", "value-type",
             "source-id", "source-file", "source-locator", "via-source-id", "status", "note"]
EX_COLS = ["example-id", "archetype", "mapping", "source-id", "source-technology", "process",
           "detail", "sector-reported", "end-use-reported", "step-reported",
           "service-unit-reported", "description", "trl", "trl-as-reported", "trl-scale",
           "state-of-development", "year-available", "extraction-file", "note"]
SUM_COLS = ["central", "low", "high", "p25", "p75", "n", "n-external", "n-corrected", "central-from", "external-factors",
            "sources", "examples"]
FILL_COLS = ["grade", "method", "rule-id", "inputs", "rationale"]


def main(argv) -> int:
    print("hierarchy")
    hier = hierarchy.Hierarchy()
    print(f"  {len(hier.nodes)} nodes, {len(hier.leaves)} leaves, sha256 {hier.digest}")
    print("records")
    rec = records.Records()
    print(f"  {len(rec.archetypes)} archetypes, {len(rec.service)} service links, "
          f"{len(rec.annotations)} annotations")
    linked = {s["archetype"] for s in rec.service}
    loose = [a["archetype"] for a in rec.archetypes if a["archetype"] not in linked]
    if loose:
        print(f"  {len(loose)} with no connection to the hierarchy: {', '.join(loose)}")
    print("extract")
    # --save-extract PATH / --load-extract PATH: keep the raw extraction load in a pickle,
    # for a slow shared folder where one build would run past a time limit (2026-11-25)
    cache = next((argv[i + 1] for i, x in enumerate(argv) if x in ("--save-extract", "--load-extract")
                  and i + 1 < len(argv)), None)
    if cache and "--load-extract" in argv:
        import pickle
        with open(cache, "rb") as fh:
            L = pickle.load(fh)
        print(f"  extraction loaded from {cache}")
    else:
        L = extract.load()
        if cache:
            import pickle
            with open(cache, "wb") as fh:
                pickle.dump(L, fh, protocol=pickle.HIGHEST_PROTOCOL)
            print(f"  extraction saved to {cache}")
    for m in L.missing:
        print(f"  warning: {m} not found, skipped")
    stats = facts.clean(L.facts, L.flows, L.cons)
    print(f"  {len(L.examples)} examples, {len(L.facts)} parameter rows, {len(L.flows)} flow "
          f"rows, {len(L.cons)} constraint rows; " + ", ".join(f"{v} {k}" for k, v in stats.items()))
    print("examples")
    ex = examples.apply(L, rec)
    m = Counter(e["mapping"] for e in L.examples.values())
    print(f"  {m['mapped']} mapped, {m['none']} (none), {m['unmapped']} not yet mapped"
          + (f"; {len(ex['new'])} new rows appended to records/source-example.csv" if ex["new"] else ""))
    if ex["stale"]:
        print(f"  {len(ex['stale'])} rows in source-example.csv match no extraction: "
              + ", ".join(ex["stale"][:5]))

    wp = whole_plant.derive(L)
    print(f"  UKERC measures: {wp.get('whole-plant rows', 0)} whole-plant rows derived, "
          f"{wp.get('set aside', 0)} measure costs set aside for a host-plant cost")
    asm = assembly.derive(L)
    if asm:
        print(f"  assembled whole-plant costs: {asm.get('rows', 0)} rows derived, "
              f"{asm.get('checks', 0)} consistency checks against printed totals"
              + (f" ({asm['check mismatches']} differ)" if asm.get("check mismatches") else ""))
    cor = correction.apply(L)
    if cor:
        print(f"  source corrections: {cor.get('added', 0)} values added, {cor.get('replaced', 0)} "
              f"replaced, {cor.get('marked', 0)} already-corrected rows marked, "
              f"{cor.get('rebased', 0)} restated on the archetype's product "
              "(records/reference/source-correction.csv)")
    # a record whose parameter the extraction got wrong (biogenic CO2 entered as
    # combustion or process CO2): records/reference/parameter-remap.csv (2026-10-14)
    remap = {r["record-id"]: r for r in read(REFERENCE / "parameter-remap.csv")}
    unknown = set(remap) - {r["record-id"] for r in L.facts}
    if unknown:
        print(f"  parameter-remap.csv names unknown record-ids: {sorted(unknown)}")
        return 1
    for r in L.facts:
        x = remap.get(r["record-id"])
        if x:
            r["note"] = (r.get("note") or "") + (f"  PARAMETER RE-MAPPED from {r['parameter']} to "
                                                 f"{x['parameter']}: {x['reason']} ({x['decided']}).")
            r["parameter"] = x["parameter"]
    if remap:
        print(f"  parameters re-mapped: {len(remap)} rows (records/reference/parameter-remap.csv)")
    mc = midden_carriers.apply(L.facts)
    print("  " + ", ".join(f"{k} {v}" for k, v in mc.items()))
    if "--record-keys" in argv:
        n = checks.write_record_keys(L)
        print(f"  record keys: {n} added to records/reference/record-key.csv")
    print("checks")
    fail = checks.run(rec, hier, L, ex)
    # service requests and chain validations (general rules 2 and 3, 2026-11-05)
    service_request.check(rec, {n for n in hier.nodes}, fail)
    chain_validation.check(rec, fail)
    capital_share.check(rec, fail)
    backlog = fail.pop("_backlog")
    if backlog:
        print(f"  basis backfill outstanding: {sum(backlog.values())} rows marked for review "
              f"({', '.join(f'{s} {n}' for s, n in backlog.most_common())})")
    if fail:
        for k, v in fail.items():
            print(f"\n  {k.upper()} ({len(v)}):")
            for x in v[:12]:
                print(f"      {x}")
            if len(v) > 12:
                print(f"      ... and {len(v) - 12} more")
        return 1
    print("  all checks passed")
    if "--check" in argv:
        return 0

    print("normalise")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    stamp = hierarchy.stamp(hier)
    factors, skipped = currency.factors(L.facts + L.flows)
    if skipped:
        print(f"  no currency factor for {', '.join(skipped)}; those rows are not pooled")
    units = normalise.Units(factors)
    normalise.normalise(L.facts, L.examples, rec, units)
    ns = net_sec.apply(L.facts, L.flows, rec)
    print("  gross energy use: " + (", ".join(f"{k} {v}" for k, v in ns.items()) or "nothing net"))
    print(f"  recovered-product output flows: {net_sec.recovered_flows(L.flows, rec)}")
    gw = gwp.species(L.facts, units.factors)
    print("  CO2-eq on AR5: " + (", ".join(f"{k} {v}" for k, v in gw.items()) or "none"))
    fs = feedstock.apply(L.facts, rec)
    print("  feedstock out of energy use: " + (", ".join(f"{k} {v}" for k, v in fs.items()) or "none"))
    shs = supplied_heat.apply(L.facts, rec)
    print("  supplied heat bought from the heat node: " + (", ".join(f"{k} {v}" for k, v in shs.items()) or "none"))
    cps = capital_share.apply(L.facts)
    print("  capital the unit chain misses (capital-share.csv): " + (", ".join(f"{k} {v}" for k, v in cps.items()) or "none"))
    normalise.normalise_flows(L.flows, rec, units, L.examples)
    xf = normalise.apply_flow_exclusions(L.flows, units.factors)
    print("  flow rows ruled out or rebased (excluded-flow.csv): " + (", ".join(f"{k} {v}" for k, v in xf.items()) or "none"))
    ce = capture_energy.apply(L.facts, L.examples, rec)
    print(f"  capture energy on host plants: {ce.get('set aside', 0)} rows set aside, "
          f"{ce.get('derived per t CO2', 0)} restated per t CO2 on capture archetypes")
    ru = roll_up.apply(L.facts, rec)
    print("  targets rolled into their base parameter: "
          + (", ".join(f"{k} {v}" for k, v in ru.items()) or "none"))
    # example totals before the UKERC savings, which apply to the host's total
    # (sanity-check 2026-10-23, S136)
    et = carriers.example_totals(L.facts, rec)
    print("  energy totals from example carriers: " + (", ".join(f"{k} {v}" for k, v in et.items()) or "none"))
    us = ukerc_saving.derive(L.facts, rec, summarise.summarise)
    correction.propagate(L.facts)
    print("  UKERC buckets: " + ", ".join(f"{k} {v}" for k, v in us.items()))
    pooled = [r for r in L.facts if r.get("value-norm") and not r.get("excluded")]
    cc = Counter(r.get("conversion-class") or "as reported" for r in pooled)
    print("  pooled parameter rows by conversion class: "
          + ", ".join(f"{k} {cc[k]}" for k in ["as reported"] + normalise.convert.CLASSES if cc[k]))
    print("summarise")
    unknown = sorted(set(summarise.projected()) - set(L.examples))
    if unknown:   # records/reference/projected-example.csv must name live examples
        raise SystemExit(f"projected-example.csv names unknown example-ids: {unknown[:10]}")
    psum = summarise.summarise(L.facts, rec, ("parameter", "target-norm"), L.examples)
    for r in psum:
        r["target"] = r.pop("target-norm")
    cs = carriers.apply(psum, L.facts, rec)
    print("  energy carriers: " + ", ".join(f"{k} {v}" for k, v in cs.items()))
    sh = capture_share.apply(psum, rec, L.facts)
    print("  share-to-capture: " + (", ".join(f"{k} {v}" for k, v in sh.items()) or "none derived"))
    fsum = summarise.summarise(L.flows, rec, ("direction", "commodity"), L.examples)
    # the summaries as the sources alone give them, kept apart so every check can
    # be run with and without the fills (modeller 2026-10-09): output/unfilled/
    unfilled = [dict(r) for r in psum]
    print("fill")
    fst = fill.apply(psum, rec, normalise.target_unit, L.facts, units)
    bt = fst.pop("_backtest")
    above = fst.pop("_above_host", [])
    cc = fst.pop("_comb_conflict", [])
    cco = fst.pop("_comb_conflict_old", [])
    tbp = fst.pop("_total_below_parts", [])
    if tbp:
        print(f"  sourced totals below their parts, replaced by the parts ({len(tbp)}): " + "; ".join(tbp))
    # a conflict whose sourced total the parts then replace is already reported above
    # (scope review 2026-11-27)
    replaced = {x.split(" ")[0] for x in tbp}
    cco = [x for x in cco if x.split(":")[0] not in replaced]
    if cco:
        print(f"  combustion CO2 written but above a sourced total with the process CO2 ({len(cco)}; to review): " + "; ".join(cco))
    if cc:
        print(f"  combustion CO2 not written, fuel plus process above a sourced total ({len(cc)}): " + "; ".join(cc))
    if above:
        print(f"  efficiency variants above their host's energy use ({len(above)}): " + "; ".join(above))
    write(OUTPUT / "ccs-variant.csv", ["archetype", "host", "parameter", "unit", "host-value", "add-on",
                                       "tier", "tier1", "tier2", "co2-captured", "all-in", "grade"],
          fst.pop("_ccs"))
    fch = fst.pop("_fuel_choice", {})
    print("  fuel choice: " + ", ".join(f"{k} {v}" for k, v in fch.items()))
    unp = fst.pop("_unpriced")
    if unp:
        print("  carriers with no reference price (records/reference/energy-price.csv): " + ", ".join(unp))
    print("  " + (", ".join(f"{k} {v}" for k, v in fst.items()) or "nothing to fill"))
    ri = roll_in.apply(psum, rec)
    print("  roll-ins: " + ", ".join(f"{k} {v}" for k, v in ri.items()))
    # central choices on temperatures the roll-in made from -min and -max (full check F035)
    fill._central_choices(psum, late=True)
    td = roll_in.tier_disagreements(psum, rec)
    if td:
        print(f"  heat tiers against their temperatures: {len(td)} to correct in "
              f"archetype.csv: " + "; ".join(td))
    # a carrier another example names but the archetype's split leaves out (S160,
    # 2026-10-27): listed for the modeller to add by hand (a judgement or an
    # additive row), never added by the pipeline
    have = {(r["archetype"], r.get("target", "")) for r in psum
            if r["parameter"] == "specific-energy-consumption" and r.get("central") not in ("", None)}
    # carriers moved to the alternatives table on purpose (fuel_choice, 2026-11-07)
    moved = {(r["archetype"], r.get("target", "")) for r in fuel_choice.alternatives}
    gaps = {}
    for r in L.facts:
        a = rec.by_key.get(r.get("archetype", ""))
        t = (r.get("target-norm") or r.get("target") or "").strip()
        if (not a or r["parameter"] != "specific-energy-consumption" or t not in rec.carriers
                or not (r.get("value-norm") or r.get("value-min-norm"))):
            continue
        ex = r.get("excluded") or ""
        if ex and "kept out until" not in ex:
            continue
        if (a["archetype"], t) in have or (a["archetype"], t) in moved:
            continue
        g = gaps.setdefault((a["archetype"], t), {"archetype": a["archetype"], "carrier": t,
                                                   "listed": "yes" if t in split_list(a.get("carriers", "")) else "no",
                                                   "examples": set(), "records": [], "values": []})
        g["examples"].add(r["example-id"])
        g["records"].append(r["record-id"])
        g["values"].append(r.get("value-norm") or r.get("value-min-norm"))
    rows = [dict(g, examples="; ".join(sorted(g["examples"])), records="; ".join(g["records"]),
                 values="; ".join(g["values"])) for g in gaps.values()]
    write(OUTPUT / "carrier-check.csv", ["archetype", "carrier", "listed", "values", "records", "examples"],
          sorted(rows, key=lambda r: (r["archetype"], r["carrier"])))
    print(f"  carriers named by an example but missing from the archetype: {len(rows)} "
          "(output/carrier-check.csv; add by hand)")
    for r in unfilled:
        r.update({"grade": "sourced", "method": "pooled", "rule-id": "", "inputs": "", "rationale": ""})
    roll_in.apply(unfilled, rec)
    cov = fill.coverage(psum, rec)
    write(OUTPUT / "coverage.csv", ["archetype", "family", "product-unit"] + [c for c, _ in fill.CIMS_CELLS] + ["trl"], cov)
    cc = Counter(g for r in cov for c, _ in fill.CIMS_CELLS for g in [r[c]])
    print("  coverage of the CIMS cells (" + ", ".join(c for c, _ in fill.CIMS_CELLS) + "): "
          + ", ".join(f"{k} {cc[k]}" for k in fill.GRADES + [fill.MARKER, "missing"] if cc[k]))
    for rid in dict.fromkeys(b["rule-id"] for b in bt):
        rs = [b for b in bt if b["rule-id"] == rid]
        near = sum(1 for b in rs if b["ratio"] and 0.75 <= float(b["ratio"]) <= 1.25)
        print(f"  back-test {rid}: {sum(b['inside'] == 'yes' for b in rs)}/{len(rs)} sourced "
              f"values inside the estimate's range, {near}/{len(rs)} within 25%")
    write(OUTPUT / "fill-backtest.csv", ["rule-id", "archetype", "parameter", "sourced", "estimate",
                                         "low", "high", "inside", "ratio", "inputs"], bt)
    write(OUTPUT / "example.csv", EX_COLS, sorted(L.examples.values(), key=lambda e: e["example-id"]))
    write(OUTPUT / "example-parameter.csv", FACT_COLS, L.facts)
    write(OUTPUT / "set-aside-host-cost.csv",
          ["archetype", "example-id", "record-id", "parameter", "value", "unit", "source-id",
           "via-source-id", "source-locator", "note"],
          sorted((r for r in L.facts if r.get("set-aside") == "needs-host-cost"),
                 key=lambda r: (r["archetype"], r["example-id"], r["record-id"])))
    # costs sources give on host-with-capture archetypes: capture cost, to move to
    # a co2-capture archetype (reviews/sanity-checks/sanity-check-list.csv)
    write(OUTPUT / "ccs-addon-cost.csv",
          ["archetype", "example-id", "record-id", "parameter", "value", "unit", "cost-basis",
           "source-id", "via-source-id", "source-locator", "note"],
          sorted((r for r in L.facts if r.get("set-aside") == "ccs-add-on"),
                 key=lambda r: (r["archetype"], r["example-id"], r["record-id"])))
    # energy sources give on host plants with capture: the capture plant's, set
    # aside and (where ccs-host-energy.csv maps it) restated per t CO2 captured
    write(OUTPUT / "ccs-addon-energy.csv",
          ["archetype", "example-id", "record-id", "parameter", "target", "value", "unit",
           "value-norm", "unit-norm", "source-id", "via-source-id", "source-locator", "note"],
          sorted((r for r in L.facts if r.get("set-aside") == capture_energy.SET_ASIDE),
                 key=lambda r: (r["archetype"], r["example-id"], r["record-id"])))
    # the worklist for establishing efficiency factors later
    sec = {}
    for r in L.facts:
        if r["parameter"] == "specific-energy-consumption" and r.get("value"):
            sec.setdefault(r["example-id"], f"{r['value']} {r['unit']}")
    aside = [dict(r, **{"fuel-per-unit": sec.get(r["example-id"], "")})
             for r in L.facts if r.get("set-aside") in ("needs-efficiency", "not-bridged")]
    write(OUTPUT / "set-aside-efficiency.csv",
          ["archetype", "example-id", "record-id", "parameter", "value", "unit",
           "fuel-per-unit", "set-aside", "excluded", "duplicate-of", "formula", "source-id",
           "via-source-id", "source-locator", "note"],
          sorted(aside, key=lambda r: (r["archetype"], r["example-id"], r["record-id"])))
    write(OUTPUT / "example-flow.csv", FLOW_COLS, L.flows)
    factor_use.write_outputs(L.facts, units.factors)
    write(OUTPUT / "example-constraint.csv", CONS_COLS, L.cons)
    order = {a["archetype"]: i for i, a in enumerate(rec.archetypes)}
    psum.sort(key=lambda r: (order.get(r["archetype"], 9999), r["parameter"], r["target"]))
    print(f"  carbon-balance fixes (S184): {carbon_balance.apply_fixes(psum, rec)} rows")
    post = checks.summaries(psum, rec)
    if post:
        for k, v in post.items():
            print(f"  FAIL {k}: {len(v)}: " + "; ".join(v[:8]))
        return 1
    # emissions-total = emissions-combustion + emissions-process - emissions-captured, gas by
    # gas, for every archetype (Brad 2026-11-27: the total was missing on 327 archetypes with
    # parts, and below or above its parts on others). After every step that writes species.
    rec_n = emission_identity(psum, rec)
    print("  emissions-total = combustion + process - captured: " + ", ".join(f"{k} {v}" for k, v in rec_n.items()))
    # the archetypes sheet's CO2-eq is the sum of the species on emissions-produced
    # (Brad 2026-11-27): any left that differ by more than 2% are listed here
    G = {"co2": 1.0, **gwp.ar5(units.factors)}
    cells = defaultdict(dict)
    for r in psum:
        if r["parameter"] in ("emissions-combustion", "emissions-process", "emissions-total") and fnum(r.get("central")) is not None:
            cells[(r["archetype"], r["parameter"])][r["target"]] = fnum(r["central"])
    # last pass, after every step that writes species (the carbon-balance fixes above, the
    # capture variants): a cell with species gets the CO2-eq they sum to
    rows_by = {(r["archetype"], r["parameter"], r["target"]): r for r in psum}
    made = 0
    for (a, p), t in cells.items():
        sp = {g: v for g, v in t.items() if g in G}
        if not sp:
            continue
        s_ = sum(G[g] * v for g, v in sp.items())
        if "co2e" in t and abs(s_ - t["co2e"]) <= 0.02 * max(abs(s_), abs(t["co2e"]), 1e-9):
            continue
        base = rows_by[(a, p, "co2")] if "co2" in sp else rows_by[(a, p, next(iter(sp)))]
        old_e = rows_by.get((a, p, "co2e"))
        lo = sum(G[g] * (fnum(rows_by[(a, p, g)].get("low")) if fnum(rows_by[(a, p, g)].get("low")) is not None else v)
                 for g, v in sp.items())
        hi = sum(G[g] * (fnum(rows_by[(a, p, g)].get("high")) if fnum(rows_by[(a, p, g)].get("high")) is not None else v)
                 for g, v in sp.items())
        new = dict(base, **{"target": "co2e", "central": f"{s_:.6g}",
                            "low": f"{lo:.6g}" if abs(hi - lo) > 1e-12 else "",
                            "high": f"{hi:.6g}" if abs(hi - lo) > 1e-12 else "",
                            "p25": "", "p75": "", "n": 0, "grade": "identity" if base.get("grade") == "sourced" else base.get("grade", ""),
                            "method": "co2e-from-species", "rule-id": "id-co2e-consistency-build",
                            "central-from": "identity: the species x AR5 100-year GWPs (after the last step that "
                                            "writes species)" + (f"; was {t['co2e']:.4g}" if "co2e" in t else ""),
                            "inputs": "; ".join(f"{p}_{g}" for g in sp)})
        if old_e is not None:
            psum.remove(old_e)
        psum.append(new)
        t["co2e"] = s_
        made += 1
    psum.sort(key=lambda r: (order.get(r["archetype"], 9999), r["parameter"], r["target"]))
    print(f"  CO2-eq written from the species after the last step: {made}")
    off = []
    for (a, p), t in cells.items():
        sp = {g: v for g, v in t.items() if g in G}
        if "co2e" in t and sp:
            s_ = sum(G[g] * v for g, v in sp.items())
            if abs(s_ - t["co2e"]) > 0.02 * max(abs(s_), abs(t["co2e"]), 1e-9):
                off.append(f"{a} {p} CO2-eq {t['co2e']:.4g} vs species {s_:.4g}")
        elif sp and "co2e" not in t:
            off.append(f"{a} {p}: species without a CO2-eq")
        elif "co2e" in t and not sp:
            off.append(f"{a} {p}: CO2-eq {t['co2e']:.4g} without species")
    print(f"  CO2-eq against the species: {len(off)} cells differ" + (": " + "; ".join(off[:12]) if off else ""))
    print(f"  carrier rows that are not carriers set aside (full check F023): {carrier_parents(psum)}")
    print(f"  ranges tidied (full check F033): {tidy_ranges(psum)}")
    # heat rejected and CHP electricity where no source gives them (Brad 2026-11-27)
    hp_rows, _ = heat_produced.derive(psum, fsum, rec)
    print(f"  energy produced, calculated: {len(hp_rows)} flows ("
          + ", ".join(f"{k} {v}" for k, v in sorted(Counter(r['commodity'] for r in hp_rows).items())) + ")")
    # machine-drive requests split out of each process archetype's electricity (Brad 2026-11-27)
    md_rows = machine_drive.apply(psum, rec, {n for n in hier.nodes})
    print(f"  machine-drive requests: {len(md_rows)} rows on {len({r['archetype'] for r in md_rows})} archetypes, "
          f"{sum(fnum(r['electricity-equivalent']) or 0 for r in md_rows if r.get('at-node') == min(x.get('at-node', '') for x in md_rows if x['archetype'] == r['archetype'])):.4g} "
          f"GJ of electricity per unit split out in all; "
          f"{len({r['archetype'] for r in md_rows if r.get('at-node')})} archetypes ask per node (more than one sector)")
    fsum.sort(key=lambda r: (order.get(r["archetype"], 9999), r["direction"], r["commodity"]))
    # secondary parameters (values by stream or part) have their own file
    # (modeller 2026-10-09); views still see every summary
    # the interquartile range describes the pooled median only (S172): blank it where
    # the central value came from elsewhere (a central choice, a fill, a host)
    for r in psum:
        if not str(r.get("central-from", "")).startswith(("median of", "weighted median")):
            r["p25"] = r["p75"] = ""
    # emissions in their reporting form: gross fossil, gross biogenic, captured, and net
    # (Brad 2026-12-01, full check F016, F018); the working names stay in psum for the
    # carbon balance and chain validation below
    from .pipeline import emission_reporting
    psum_out = emission_reporting.report(psum)
    psum_out.sort(key=lambda r: (order.get(r["archetype"], 9999), r["parameter"], r["target"]))
    print(f"  emissions reported as gross fossil, gross biogenic, captured, and net: "
          f"{sum(1 for r in psum_out if r.get('rule-id') == 'id-emission-reporting')} rows")
    sec = [r for r in psum_out if placement.placement(r["parameter"], r["target"]) == "secondary"]
    main = [r for r in psum_out if placement.placement(r["parameter"], r["target"]) != "secondary"]
    write(OUTPUT / "archetype-parameter.csv",
          ["archetype", "parameter", "target", "unit"] + SUM_COLS + FILL_COLS, main)
    levelized_check.write_check(psum, L.facts)
    print(f"  sector sizes for the export to CIMS: {sector_size.write_sizes(psum, OUTPUT)} rows")
    print("  carbon balance (S184): " + ", ".join(f"{k} {v}" for k, v in sorted(carbon_balance.check(psum, rec).items())))
    # the carriers left out of the wide view: other fuels, purchased steam against
    # on-site firing, other estimates (Brad 2026-11-07); CSV only, not in the workbook
    alt = fuel_choice.alt_rows(psum, rec)
    alt.sort(key=lambda r: (order.get(r["archetype"], 9999), r["rank"] == "", r["rank"] or 0, r["carrier"]))
    write(OUTPUT / "archetype-alternative-carrier.csv", fuel_choice.ALT_COLS, alt)
    unfilled = emission_reporting.report(unfilled)
    unfilled.sort(key=lambda r: (order.get(r["archetype"], 9999), r["parameter"], r["target"]))
    write(OUTPUT / "unfilled" / "archetype-parameter.csv",
          ["archetype", "parameter", "target", "unit"] + SUM_COLS + FILL_COLS,
          [r for r in unfilled if placement.placement(r["parameter"], r["target"]) != "secondary"])
    write(OUTPUT / "unfilled" / "archetype-secondary-parameter.csv",
          ["archetype", "parameter", "target", "unit"] + SUM_COLS + FILL_COLS,
          [r for r in unfilled if placement.placement(r["parameter"], r["target"]) == "secondary"])
    write(OUTPUT / "archetype-secondary-parameter.csv",
          ["archetype", "parameter", "target", "unit"] + SUM_COLS + FILL_COLS, sec)
    write(OUTPUT / "archetype-flow.csv",
          ["archetype", "direction", "commodity", "unit"] + SUM_COLS, fsum)
    nf = Counter(r["example-id"] for r in L.facts + L.flows + L.cons
                 if r.get("value") or r.get("value-min") or r.get("value-max"))
    for e in L.examples.values():
        e["n-facts"] = nf.get(e["example-id"], 0)
    sr = service_request.build(rec, md_rows)
    cv = chain_validation.build(psum, rec, md_rows)
    print(f"  service requests: {len(sr)}; chain validations: {len({r['chain-id'] for r in cv})} chains")
    print("views")
    v = views.build(rec, hier, L.examples, psum_out, fsum, include_empty="--quantified-only" not in argv)
    # heat-pump COPs by sector for the export to CIMS (Brad 2026-11-25, Navius review)
    from .pipeline import sector_cop
    app_rows = read(OUTPUT / "archetype-application.csv")
    print(f"  sector heat-pump COPs for the export to CIMS: {sector_cop.write_cops(psum, app_rows, OUTPUT)} rows")
    print("reports")
    srcs = sources.source_list(rec, L.examples, (L.facts, L.flows, L.cons))
    sources.citation_review(srcs)
    reports.mapping_review(rec, hier, L, {"rows": len(hier.nodes), "sha": hier.digest, **stamp},
                           v, ex)
    reports.vocabulary_md(rec, hier, v)
    print("  mapping-review.md, citation-review.md, data/processed_data/technology_database/vocabulary.md")
    print("workbook")
    fam = {f: r["label"] for f, r in rec.families.items()}
    W = v["wide"]
    wcols, wrows = W["wide-archetype"][0], W["wide-archetype"][1]
    fcols, frows, fgroups, funits = v["wide-flow"]
    acols, arows = v["archetype"]
    fam_rank = {f: i for i, f in enumerate(rec.families)}
    src_band = []
    # band the source list in the same family order as the wide view (the main table)
    wide_order = list(dict.fromkeys(r.get("family", "") for r in wrows if r.get("family")))
    fam_order = wide_order + [f for f in rec.families if f not in wide_order]
    for f in fam_order + [""]:
        n0 = len(src_band)
        for r in sorted(srcs, key=lambda x: str(x.get("short-name", "")).lower()):
            fs = [x.strip() for x in str(r.get("families", "")).split(";") if x.strip()]
            if (f in fs) or (not f and not fs):
                src_band.append(dict(r, _band=f))
        if f and len(src_band) == n0:
            # keep the family band visible even when no source informs it yet
            src_band.append({"_band": f, "note": "no source informs this family yet"})
    # general reading notes and the shading key are on the workbook's readme sheet
    # (pipeline/workbook.py README); each banner keeps only what is about its sheet
    # (Brad 2026-10-29)
    # The workbook (Brad 2026-11-04): the archetypes sheet, the carriers-and-species
    # view split into energy, emissions and feedstocks (as in the review packages),
    # and the source list. wide-flow, the archetype list and the long tables are
    # left to the CSVs in output/, which the readme lists.
    wa, wc = W["wide-archetype"], W["wide-carriers-species"]
    wa_rows = bands.expand(wa[1], rec, wa[3])
    wc_rows = bands.expand(wc[1], rec, wc[3], wa[1])
    ident = [c for c in wc[0] if not c.startswith(("specific-energy-consumption", "emissions-",
                                                   "feedstock-consumption"))]
    SPLIT = {"energy-requests": ("specific-energy-consumption",
                        "The fuels and electricity each archetype uses directly, per product-unit, for the same rows "
                        "as the archetypes sheet. Steam and heat it buys from its sector's steam or heat node are on "
                        "the service-requests sheet, and so is the machine drive split out of its electricity (pumps, fans, "
                        "compressed air, materials handling and processing). These carriers, the steam and heat, and the "
                        "machine-drive electricity add up to energy-delivered-to-archetype on the archetypes sheet, each GJ counted once. Fuel is on the most likely fuel (or the fuels "
                        "a co-fired process needs); fuel is the sum of the named fuels beside it, so add the named "
                        "fuels or fuel, not both. Other fuels that could serve the same end use, and purchased steam "
                        "against on-site firing, are in archetype-alternative-carrier.csv, which is not in this "
                        "workbook."),
             "emissions-produced": ("emissions-",
                           "Emissions by type and species, per product-unit, for the same rows as the "
                           "archetypes sheet, totals first. The CO2-equivalent columns on the archetypes sheet "
                           "are these species at AR5 100-year GWPs. For each gas, total = combustion + process "
                           "- captured (the CO2 captured is on the archetypes sheet)."),
             "feedstock-requests": ("feedstock-consumption",
                            "Feedstock each archetype uses by carrier (feed whose energy ends up in the product, not "
                            "counted as energy use), per product-unit, for the same rows as the archetypes sheet.")}
    banded = {"archetypes": (wa[0], wa_rows) + wa[2:4] + ("_family", "_sub",
                             "One row per archetype in each end use it serves, with the heat its process needs. "
                             "Capacity is in the unit named in capacity-unit. energy-delivered-to-archetype is all the energy "
                             "delivered to the unit: the fuels and electricity it uses directly (energy-requests sheet) "
                             "plus the steam and heat and the machine drive it asks of other nodes (service-requests sheet), each GJ "
                             "once. What else it asks "
                             "of other nodes and its feedstocks are on the service-requests and feedstock-requests "
                             "sheets; the energy it produces and its emissions by species on the energy-produced and "
                             "emissions-produced sheets.")}
    split = {name: (ident + [c for c in wc[0] if c.startswith(pre)], wc_rows) + wc[2:4] + ("_family", "_sub", banner)
             for name, (pre, banner) in SPLIT.items()}
    # steam and heat bought from the sector's steam or heat node are service requests: they sit
    # on the service-requests sheet, not with the fuels and electricity the unit uses directly;
    # energy-delivered-to-archetype on the archetypes sheet counts both, each GJ once (Brad 2026-11-27).
    # Machine-drive requests, once added, count there at the electricity a typical system uses.
    REQUESTED = ("steam", "heat")

    def _requested(c):
        for k in REQUESTED:
            b = f"specific-energy-consumption_{k}"
            if c in (b, f"{b}_low", f"{b}_high", f"{b}_n"):
                return k
        return None
    er = split["energy-requests"]
    split["energy-requests"] = ([c for c in er[0] if not _requested(c)],) + er[1:]

    # column order (Brad 2026-11-27): on energy-requests, fuel first after product and
    # not-stated last; on emissions-produced, the totals first after product. Each value
    # keeps its _low, _high, and _n beside it.
    def _reorder(cols, pre, first=(), last=()):
        head = [c for c in cols if not c.startswith(pre)]
        body = [c for c in cols if c.startswith(pre)]

        def key(c):
            base = c
            for d in ("_low", "_high", "_n"):
                if base.endswith(d):
                    base = base[: -len(d)]
            k = base[len(pre):]
            rank = (0, first.index(k)) if k in first else (2, last.index(k)) if k in last else (1, 0)
            return rank, body.index(base) if base in body else body.index(c)
        return head + sorted(body, key=key)
    er = split["energy-requests"]
    split["energy-requests"] = (_reorder(er[0], "specific-energy-consumption_", first=("fuel",),
                                         last=("not-stated",)),) + er[1:]
    ep = split["emissions-produced"]
    tot_sp = [c[len("emissions-"):] for c in ep[0] if c.startswith("emissions-total_")
              and not c.endswith(("_low", "_high", "_n"))]
    tot_sp.sort(key=lambda k: (k != "total_co2", k))
    split["emissions-produced"] = (_reorder(ep[0], "emissions-", first=tuple(tot_sp)),) + ep[1:]
    # service requests, one row per archetype like the other sheets (Brad 2026-11-25): a
    # column per request, quantity per product-unit, low and high folded beside it. The
    # steam an archetype gives back shows on the energy-produced sheet; the CSV keeps every row.
    a_pu = {a["archetype"]: a.get("product-unit", "") for a in rec.archetypes}
    # energy an archetype gives back (a negative request in GJ: steam, electricity, a fuel) shows on
    # the energy-produced sheet, not here
    returned = [r for r in sr if (fnum(r.get("quantity")) or 0) < 0 and (r.get("unit") or "").startswith("GJ ")]
    reqs = [r for r in sr if r not in returned]
    by_req = {}
    for r in reqs:
        by_req.setdefault(r["request"], []).append(r)
    order = sorted(by_req, key=lambda q: (-len({x["archetype"] for x in by_req[q]}), q))
    s_cols = ["archetype", "label", "product-unit", "product"]
    s_units, s_groups, s_notes, s_graded = {}, {c: "identity" for c in s_cols}, {}, {}
    GRADE = {"judgement": "guess"}
    cells = {}
    # the steam and heat each archetype buys, first on the sheet (Brad 2026-11-27)
    have_req = [k for k in REQUESTED if any(row.get(f"specific-energy-consumption_{k}") not in (None, "")
                                            for row in wc[1])]
    req_col = {k: (k if k not in by_req else f"{k}-bought") for k in have_req}
    REQ_NOTE = {
        "steam": "Steam the archetype buys from its sector's steam node, GJ of steam delivered per product-unit; "
                 "boilers, CHP, heat pumps, and electric boilers compete to supply it there. Counted once, in "
                 "energy-delivered-to-archetype on the archetypes sheet.",
        "heat": "Heat the archetype buys from its sector's heat node (hot water or supplied process heat), GJ "
                "delivered per product-unit. Counted once, in energy-delivered-to-archetype on the archetypes sheet."}
    wc_grades, wc_flags = W["wide-carriers-species"][6], W["wide-carriers-species"][5]
    s_flags = set()
    for k in have_req:
        q = req_col[k]
        s_cols += [q, f"{q}_low", f"{q}_high"]
        for c in (q, f"{q}_low", f"{q}_high"):
            s_groups[c] = "service request"
            s_units[c] = "GJ/product-unit"
        s_notes[q] = REQ_NOTE[k]
    # the electricity the machine-drive requests take from the archetype's own (Brad 2026-11-27):
    # energy-requests + steam and heat + this = energy-delivered-to-archetype
    md_el = {}
    # an archetype in more than one sector repeats its requests per node (at-node): count each once
    first_at = {}
    for r in reqs:
        x = fnum(r.get("electricity-equivalent"))
        if x is None:
            continue
        if first_at.setdefault(r["archetype"], r.get("at-node", "")) != r.get("at-node", ""):
            continue
        md_el[r["archetype"]] = md_el.get(r["archetype"], 0.0) + x
    MDQ = "machine-drive-electricity"
    if md_el:
        s_cols += [MDQ]
        s_groups[MDQ], s_units[MDQ] = "service request", "GJ/product-unit"
        s_notes[MDQ] = ("The electricity the machine-drive requests to the right take from the archetype's own "
                        "electricity, at the typical system's efficiency, GJ per product-unit. The fuels and "
                        "electricity on the energy-requests sheet, the steam and heat here, and this add up to "
                        "energy-delivered-to-archetype on the archetypes sheet.")
        for a, x in md_el.items():
            cells.setdefault(a, {})[MDQ] = float(f"{x:.6g}")
            s_graded[(a, MDQ)] = "estimated"
    MD_NOTE = {"pumps": "useful output of the sector's pumping systems", "fans and blowers": "useful output of the "
               "sector's fan and blower systems", "compressed air": "useful output of the sector's compressed-air "
               "systems", "materials handling": "shaft work for the sector's conveyors, cranes, and hoists",
               "materials processing": "shaft work for the sector's mixers, separators, and other machines its own "
               "archetypes do not hold", "machine drive": "shaft work for light industry's machine drive"}
    for q in order:
        s_cols += [q, f"{q}_low", f"{q}_high"]
        u = by_req[q][0].get("unit", "")
        s_units[q] = (u.split(" per ")[0] + "/product-unit") if " per " in u else u
        for c in (q, f"{q}_low", f"{q}_high"):
            s_groups[c] = "service request"
            s_units[c] = s_units[q]
        nodes = sorted({x.get("node", "") for x in by_req[q]})
        s_notes[q] = f"Requested at: {'; '.join(nodes)}. Basis and source per archetype in archetype-service-request.csv."
        if q in MD_NOTE:
            s_notes[q] = (f"Machine drive split out of the archetype's own electricity at its sector's DOE energy-footprint "
                          f"share: {MD_NOTE[q]}, per product-unit. Requested at: {'; '.join(nodes)}. Its electricity is "
                          f"in machine-drive-electricity; the basis per archetype is in archetype-service-request.csv.")
        for a, xs in {x["archetype"]: [y for y in by_req[q] if y["archetype"] == x["archetype"]] for x in by_req[q]}.items():
            v = [fnum(x.get("quantity")) for x in xs if fnum(x.get("quantity")) is not None]
            lo = [fnum(x.get("low")) for x in xs if fnum(x.get("low")) is not None] or v
            hi = [fnum(x.get("high")) for x in xs if fnum(x.get("high")) is not None] or v
            if not v:
                continue
            v.sort()
            mid = v[len(v) // 2] if len(v) % 2 else (v[len(v) // 2 - 1] + v[len(v) // 2]) / 2
            cells.setdefault(a, {}).update({q: float(f"{mid:.6g}"), f"{q}_low": float(f"{min(lo + v):.6g}"),
                                           f"{q}_high": float(f"{max(hi + v):.6g}")})
            g = GRADE.get(xs[0].get("grade", ""), xs[0].get("grade", ""))
            for c in (q, f"{q}_low", f"{q}_high"):
                s_graded[(a, c)] = g
    s_rows = []
    for row in wc[1]:
        base = {c: v for c, v in row.items()
                if not c.startswith(("specific-energy-consumption", "emissions-", "feedstock-consumption"))}
        base.update(cells.get(row["archetype"], {}))
        for k in have_req:
            b, q = f"specific-energy-consumption_{k}", req_col[k]
            mid = row.get(b)
            if mid in (None, ""):
                continue
            for suf in ("", "_low", "_high"):
                v = row.get(f"{b}{suf}")
                base[f"{q}{suf}"] = mid if v in (None, "") else v
                g = wc_grades.get((row["archetype"], f"{b}{suf}")) or wc_grades.get((row["archetype"], b))
                if g:
                    s_graded[(row["archetype"], f"{q}{suf}")] = g
                if (row["archetype"], f"{b}{suf}") in wc_flags or (row["archetype"], b) in wc_flags:
                    s_flags.add((row["archetype"], f"{q}{suf}"))
        s_rows.append(base)
    s_view = (s_cols, bands.expand(s_rows, rec, {**wc[3], **s_units}, wa[1]), s_groups, s_units)
    # the energy-produced sheet (Brad 2026-11-25): the product and its energy content, then the
    # heat it delivers or rejects, then electricity and the fuels it makes on the side, each per unit of its product (its product-unit)
    wh = W["wide-heat"]
    a_by = {a["archetype"]: a for a in read(OUTPUT / "archetype.csv")}
    PRIMARY = {"heat": "heat", "hvac heating": "heat", "hvac cooling": None, "cooling": None,
               "electricity": "electricity", "shaft work": None, "hydraulic work": None, "mobile work": None,
               "hydrogen": "hydrogen", "hydrogen delivered": "hydrogen", "biodiesel": None, "biogas": "biogas",
               "biomethane": None, "renewable natural gas": None, "synthetic natural gas": None,
               "ethanol": "ethanol", "gasoline": "gasoline", "liquid fuels": None, "pyrolysis oil": None,
               "renewable diesel and sustainable aviation fuel": None, "refined petroleum products": None,
               "synthetic crude": None, "crude oil": None, "bitumen": None, "liquefied natural gas": None,
               "coal": None, "coke": "coke", "charcoal": None, "pellets": None, "torrefied pellets": None,
               "dimethyl ether": "dme", "methylal": None, "oxymethylene dimethyl ethers": None,
               "higher alcohols": None, "lignin": "lignin", "solid biofuel": None}
    # the heat columns first, in this order; the other energy after them alphabetically,
    # as on the other sheets (Brad 2026-11-27)
    HEAT_Q = ["heat", "steam", "hot-water", "waste-heat", "heat-rejected"]
    OTHER_Q = sorted(["electricity", "hydrogen", "natural-gas", "biogas", "blast-furnace-gas", "basic-oxygen-furnace-gas",
                      "coke-oven-gas", "process-off-gas", "refinery-gas", "lpg", "gasoline", "diesel", "heavy-fuel-oil",
                      "dme", "ethanol", "benzole-and-tars", "coke", "coke-breeze", "petroleum-coke", "biomass-solid",
                      "lignin"])
    # to GJ (HHV) from the flow's own unit; the factors are those in reference/conversion-factor.csv
    GAL = 0.003785411784
    TO_GJ = {"GJ": 1.0, "Btu": 1.055056e-6, "MMBtu": 1.055056, "mmBtu": 1.055056}
    TO_GJ_BY = {("hydrogen", "m3"): 0.012747, ("hydrogen", "m3N"): 0.012747, ("natural-gas", "m3"): 0.03839,
                ("natural-gas", "1000-m3"): 38.39, ("biogas", "m3"): 0.02389, ("diesel", "gal"): GAL * 38.352,
                ("gasoline", "gal"): GAL * 0.74 * 47.3, ("ethanol", "t"): 29.67, ("dme", "t"): 31.70}
    QTY_NOTE = {
        "heat": "Heat the archetype delivers or recovers on the side, per unit of its product.",
        "steam": ("Steam the archetype raises or recovers, per unit of its product. Where it gives the "
                  "steam back to its sector's steam node (recovered refiner steam, steam raised from black "
                  "liquor), CIMS takes it as a negative request on that node: archetype-service-request.csv."),
        "hot-water": "Hot water the archetype delivers on the side, per unit of its product.",
        "waste-heat": ("Heat the archetype rejects that waste-heat recovery could use, per unit of its product. "
                       "Where no source gives it: heat-rejected x a recoverable share judged for the heat-waste "
                       "tier (high 0.6, medium 0.45, low 0.2; records/reference/waste-heat-judgement.csv)."),
        "heat-rejected": ("All the heat the archetype rejects (flue gas, shell, jacket, and cooling losses), per "
                          "unit of its product: from its energy balance, its thermal efficiency, or a share judged "
                          "for its equipment class (records/reference/waste-heat-judgement.csv). Only part of it "
                          "is worth recovering: see waste-heat."),
        "electricity": "Electricity the archetype generates, per unit of its product."}
    e_q = defaultdict(dict)
    for com in HEAT_Q + OTHER_Q:
        e_q[f"energy-produced_{com}"] = {}
    for f in read(OUTPUT / "archetype-flow.csv"):
        a = f["archetype"]
        if f["direction"] != "output" or f["commodity"] not in HEAT_Q + OTHER_Q or a not in a_by:
            continue
        if PRIMARY.get(a_by[a].get("product", "")) == f["commodity"]:
            continue                                     # the primary output itself
        num = f["unit"].split("/")[0]
        k = TO_GJ.get(num) or TO_GJ_BY.get((f["commodity"], num))
        col = f"energy-produced_{f['commodity']}" + ("" if k else f"_{num}")
        v = fnum(f.get("central"))
        if v is None:
            continue
        lo, hi = fnum(f.get("low")), fnum(f.get("high"))
        k = k or 1.0
        e_q[col].setdefault(a, {}).update({col: float(f"{v * k:.6g}"),
                                          f"{col}_low": float(f"{(v if lo is None else lo) * k:.6g}"),
                                          f"{col}_high": float(f"{(v if hi is None else hi) * k:.6g}")})
        if "heat_produced.py" in (f.get("central-from") or ""):
            # calculated, not sourced: shaded by its grade (identity, estimated, or guess)
            g = f["central-from"].split(":")[0]
            for c in (col, f"{col}_low", f"{col}_high"):
                W["wide-heat"][6][(a, c)] = g
    # energy given back as a negative service request fills in where no output flow has it
    for r in returned:
        q = (r.get("request") or "").lower()
        com = ("steam" if "steam" in q else "electricity" if "electricity" in q else "hydrogen" if "hydrogen" in q
               else "biogas" if "biogas" in q else "natural-gas" if "gas" in q else None)
        col = f"energy-produced_{com}"
        if com is None or r["archetype"] in e_q.get(col, {}):
            continue
        v = -(fnum(r.get("quantity")) or 0)
        lo, hi = -(fnum(r.get("low")) or -v), -(fnum(r.get("high")) or -v)
        e_q[col][r["archetype"]] = {col: v, f"{col}_low": min(lo, hi), f"{col}_high": max(lo, hi)}
        if r.get("grade") == "judgement":
            for c in (col, f"{col}_low", f"{col}_high"):
                W["wide-heat"][6][(r["archetype"], c)] = "guess"
    # an archetype's own energy product, 1 per unit of itself: on a row an end use restates in a
    # product that is not energy (a let-down turboexpander per 1000 m3 of gas), it moves to its
    # carrier's column, rescaled with the row; elsewhere it is the row's product and is cleared
    for a, x in a_by.items():
        com = PRIMARY.get(x.get("product", ""))
        if com:
            col = f"energy-produced_{com}"
            e_q.setdefault(col, {})[a] = {col: 1.0, f"{col}_low": 1.0, f"{col}_high": 1.0}
    # a value converted to GJ wins; a column in the source's own unit shows only where there is none
    for col in [c for c in e_q if c.count("_") == 2]:
        gj = e_q.get(col.rsplit("_", 1)[0], {})
        for a in [a for a in e_q[col] if a in gj]:
            del e_q[col][a]
        if not e_q[col]:
            del e_q[col]
    for col in [c for c in e_q if not e_q[c]]:
        del e_q[col]
    rank = {c: n for n, c in enumerate(HEAT_Q + OTHER_Q)}
    q_cols = sorted(e_q, key=lambda c: (rank[c.split("_")[1]], c))
    # the product and product-unit columns name the primary output (Brad 2026-11-25); its
    # energy content sits beside them where the product is measured in mass or volume
    PRIM = ["product-energy-content", "product-energy-content-unit"]
    e_cols = list(wh[0][:4]) + PRIM + list(wh[0][4:])
    e_units, e_groups = dict(wh[3]), dict(wh[2])
    for c in wh[0][4:]:
        e_groups[c] = "heat produced"
    for c in PRIM:
        e_groups[c] = "identity"
    notes_e = W["wide-heat"][4]
    notes_e.update({
        "product-energy-content": "Energy content of the product where its unit is mass or volume (HHV), per product-unit.",
        "product-energy-content-unit": "Unit of product-energy-content."})
    for c in q_cols:
        e_cols += [c, f"{c}_low", f"{c}_high"]
        com = c.split("_")[1]
        unit = "GJ" if c.count("_") == 1 else c.split("_", 2)[2]
        for x in (c, f"{c}_low", f"{c}_high"):
            e_units[x] = f"{unit}/product-unit"
            e_groups[x] = "heat produced" if com in HEAT_Q else "energy produced"
        notes_e[c] = QTY_NOTE.get(com, f"{com.replace('-', ' ').capitalize()} the archetype makes on the side, "
                                       f"per unit of its product (HHV where converted to GJ).")
    e_rows = []
    for r in wh[1]:
        a = a_by.get(r["archetype"], {})
        row = dict(r)
        for c in q_cols:
            row.update(e_q[c].get(r["archetype"], {}))
        e_rows.append(row)
    e_band = bands.expand(e_rows, rec, e_units, wa[1])
    for row in e_band:
        # the unit follows the row, which an end use may restate (hydrogen per t, not per GJ)
        a = a_by.get(row.get("archetype", ""), {})
        own = PRIMARY.get(a.get("product", ""))
        if row.get("product", "") in PRIMARY and own:
            # the row's product is the archetype's own energy: not repeated as a by-product
            for c in (f"energy-produced_{own}", f"energy-produced_{own}_low", f"energy-produced_{own}_high"):
                row.pop(c, None)
        pu = row.get("product-unit", "")
        if pu and pu == a.get("product-energy-content-unit", "").split("/")[-1]:
            row["product-energy-content"] = fnum(a.get("product-energy-content"))
            row["product-energy-content-unit"] = a.get("product-energy-content-unit", "")
    used = {c for row in e_band for c, v in row.items() if v not in (None, "")}
    e_cols = [c for c in e_cols if not c.startswith("energy-produced_") or c.split("_low")[0].split("_high")[0] in used]
    heat_view = (e_cols, e_band, e_groups, e_units)
    banded["service-requests"] = s_view + (
        "_family", "_sub",
        "What each archetype asks of other nodes per unit of its product, for the same rows as the archetypes "
        "sheet: an intermediate it buys (clinker, hydrogen, oxygen), a step done elsewhere, or CO2 it sends to "
        "capture. The steam and heat it buys come first, then the machine drive split out of its own electricity "
        "at its sector's DOE energy-footprint shares (machine-drive-electricity, then pumps, fans and blowers, "
        "compressed air, materials handling, and materials processing, each in its node's unit); the fuels and "
        "electricity it uses directly are on the energy-requests sheet. Hover over a heading for the node; the basis and source of each "
        "intermediate request are in archetype-service-request.csv, and of steam and heat in "
        "archetype-parameter.csv (their carrier rows).")
    banded["feedstock-requests"] = split["feedstock-requests"]
    banded["energy-requests"] = split["energy-requests"]
    banded["energy-produced"] = heat_view + (
        "_family", "_sub",
        "The energy each archetype produces, for the same rows as the archetypes sheet: its product and that "
        "product's energy content where it has one, then the heat it delivers or rejects, then the "
        "electricity and fuels it makes on the side (alphabetical), each per unit of its product. heat-rejected "
        "is all the heat the unit rejects and waste-heat the part worth recovering; where no source gives them "
        "they are calculated or judged (records/reference/waste-heat-judgement.csv), and CHP electricity comes "
        "from the heat-to-power ratio. Calculated values are shaded by grade. "
        "Each heat tier is on every archetype, a temperature where the sources give one; a tier from a sourced "
        "temperature is shaded as sourced, a judgement as a guess. The heat a process needs is on the "
        "archetypes sheet.")
    banded["emissions-produced"] = split["emissions-produced"]
    banded["source-list"] = (sources.COLS, src_band, {}, {}, "_band", "", "The sources, by the family they inform.")
    sheet_of = {"archetypes": "wide-archetype", **{n: "wide-carriers-species" for n in SPLIT},
                "energy-produced": "wide-heat"}
    notes_by = {n: W[k][4] for n, k in sheet_of.items()}
    flags_by = {n: W[k][5] for n, k in sheet_of.items()}
    grades_by = {n: W[k][6] for n, k in sheet_of.items()}
    notes_by["service-requests"], flags_by["service-requests"], grades_by["service-requests"] = s_notes, s_flags, s_graded
    # the all-carrier total shows as energy-delivered-to-archetype on the archetypes sheet (Brad 2026-11-27);
    # the CSVs keep specific-energy-consumption
    DELIVERED = ("Energy delivered to the unit per product-unit: the fuels and electricity it uses directly "
                 "(energy-requests sheet) plus the steam and heat it buys from its sector's steam or heat node "
                 "(service-requests sheet), as delivered energy, each GJ once, and the machine drive split out of its "
                 "electricity (pumps, fans, compressed air, materials handling and processing), counted at the "
                 "electricity a typical system uses to deliver it. Intermediates it requests "
                 "(oxygen, hydrogen, clinker, CO2 to capture) are not counted: their energy is on their own "
                 "archetypes. HHV. specific-energy-consumption in the CSVs.")
    notes_by["archetypes"] = dict(notes_by["archetypes"], **{"specific-energy-consumption": DELIVERED})
    # electricity on the energy-requests sheet is what the archetype keeps after the machine-drive split
    # (Brad 2026-11-30)
    EL_NOTE = ("Electricity the archetype uses directly, per product-unit, excluding the electricity its machine-drive "
               "requests take (pumps, fans, compressed air, materials handling and processing; "
               "machine-drive-electricity on the service-requests sheet). Add the two for all the electricity the "
               "archetype uses. HHV. specific-energy-consumption_electricity in the CSVs.")
    notes_by["energy-requests"] = dict(notes_by["energy-requests"],
                                       **{"specific-energy-consumption_electricity": EL_NOTE})
    # the column legend gains the service-request columns and steam-returned (2026-11-25)
    leg = read(OUTPUT / "column-legend.csv")
    for r in leg:
        if r["sheet"] == "archetypes" and r["column"] == "specific-energy-consumption":
            r["column"], r["note"] = "energy-delivered-to-archetype", DELIVERED
        if r["column"] == "specific-energy-consumption_electricity":
            r["note"] = EL_NOTE
    leg += [{"sheet": "service-requests", "column": c, "group": s_groups.get(c, ""), "unit": s_units.get(c, ""),
             "note": s_notes.get(c, "")} for c in s_cols if not c.endswith(("_low", "_high")) and c not in
            ("archetype", "label", "product-unit", "product")]
    leg = [r for r in leg if r["sheet"] != "energy-produced"]
    leg += [{"sheet": "energy-produced", "column": c, "group": e_groups.get(c, ""), "unit": e_units.get(c, ""),
             "note": notes_e.get(c, "")} for c in e_cols if not c.endswith(("_low", "_high"))]
    write(OUTPUT / "column-legend.csv", ["sheet", "column", "group", "unit", "note"], leg)
    print("  " + workbook.write_book(
        banded, {},
        {**fam, "": "(not tied to one family)"},
        notes_by, flags_by, grades_by,
        grouped=set(sheet_of) | {"service-requests"},
        band_notes=bands.FAMILY_NOTE))
    q = Counter(a["core-sourced"] for a in arows)
    print(f"\ndone: {len(arows)} archetypes (core values sourced: "
          + ", ".join(f"{n} of 7: {q[n]}" for n in range(7, -1, -1)) + f"); wide view {len(wrows)} rows x {len(wcols)} columns "
          f"(carriers-species {len(W['wide-carriers-species'][0])}, secondary {len(W['wide-secondary-parameter'][0])} columns)")
    return 0



def tidy_ranges(psum) -> int:
    """Small range slips (full check F033, Brad 2026-12-01): a low or high that sits
    past the central by a rounding difference (under 0.1%) takes the central; a carrier
    that is the archetype's only carrier (equal to the total within 1%) takes the
    total's range."""
    sec = "specific-energy-consumption"
    n = 0
    for r in psum:
        c = fnum(r.get("central"))
        if c is None:
            continue
        for f, bad in (("high", lambda x: x < c), ("low", lambda x: x > c)):
            x = fnum(r.get(f))
            if x is not None and bad(x) and abs(x - c) <= 1e-3 * max(abs(c), 1e-12):
                r[f] = r["central"]
                n += 1
    tots = {r["archetype"]: r for r in psum if r["parameter"] == sec and not (r.get("target") or "")
            and fnum(r.get("central"))}
    cars = defaultdict(list)
    for r in psum:
        t = r.get("target") or ""
        if r["parameter"] == sec and t and not t.startswith("as-sourced") and fnum(r.get("central")) is not None:
            cars[r["archetype"]].append(r)
    for k, rs in cars.items():
        tot = tots.get(k)
        if not tot or fnum(tot.get("low")) is None or fnum(tot.get("high")) is None:
            continue
        tc = fnum(tot["central"])
        named = [r for r in rs if r["target"] != "fuel"]
        for r in rs:
            if abs(fnum(r["central"]) - tc) <= 0.01 * tc and (r["target"] == "fuel" or len(named) == 1):
                if (r.get("low"), r.get("high")) != (tot["low"], tot["high"]):
                    r["low"], r["high"] = tot["low"], tot["high"]
                    n += 1
    return n


def carrier_parents(psum) -> int:
    """Carrier rows that do not add to the total move to target as-sourced-<target>
    (secondary), so the carriers add up (Brad 2026-11-07; full check F023,
    2026-12-01): a `not-stated` or `component` row (another source's total or a part
    of it), and a `heat` row whose named sub-carriers (steam, fuels) already add up to
    it while electricity + heat make the total (the parent of a split)."""
    sec = "specific-energy-consumption"
    by = defaultdict(dict)
    for r in psum:
        if r["parameter"] == sec and fnum(r.get("central")) is not None:
            by[r["archetype"]][r.get("target") or ""] = r
    n = 0

    def aside(r, why):
        r["central-from"] = f"{r.get('central-from', '')}; set aside: {why} (full check F023, Brad 2026-12-01)".lstrip("; ")
        r["target"] = f"as-sourced-{r['target']}"

    for k, h in by.items():
        for t in ("not-stated", "component"):
            if t in h:
                aside(h[t], f"a '{t}' row is another source's total or a part, not a carrier")
                n += 1
        tot, heat = h.get(""), h.get("heat")
        if tot and heat:
            subs = [x for tg, x in h.items() if tg not in ("", "heat", "fuel", "electricity") and not tg.startswith("as-sourced")]
            sv, hv = sum(fnum(x["central"]) for x in subs), fnum(heat["central"])
            ev = fnum((h.get("electricity") or {}).get("central")) or 0.0
            tv = fnum(tot["central"])
            if subs and abs(sv - hv) <= 0.02 * max(hv, 1e-12) and abs(ev + hv - tv) <= 0.02 * max(tv, 1e-12):
                aside(heat, "the heat row is the parent of the named carriers it is split into")
                n += 1
    return n


EM_GASES = ("co2", "ch4", "n2o", "sf6", "cf4", "c2f6", "nox", "pfc")


def emission_identity(psum, rec):
    """Make emissions-total = combustion + process - captured hold for each gas (the
    total is net of capture, S116). Where the total is missing, write it from the parts.
    Where the total is above its parts and the archetype has no process row for that gas,
    the remainder is process (a source's total holds what its combustion does not).
    Otherwise the parts win and the total takes their sum (`was` noted). A capture unit's
    product is the CO2 it captures: 1 t per t, so its total is its own emissions less 1.
    Captured CO2 above the fossil parts of any other archetype (a biogenic stream) leaves
    the total as it is. A capture variant's total is always its parts less its capture."""
    from .pipeline.fill import worst
    by = defaultdict(dict)
    for r in psum:
        if r["parameter"].startswith("emissions-") and fnum(r.get("central")) is not None:
            by[r["archetype"]][(r["parameter"], r.get("target", ""))] = r
    arch = {a["archetype"]: a for a in rec.archetypes}
    n = Counter()

    def v(r, f="central"):
        x = fnum(r.get(f)) if r else None
        return x if x is not None else (fnum(r.get("central")) if r else 0.0) or 0.0

    def new_row(base, k, p, t, c, lo, hi, grade, how):
        row = dict(base, **{"archetype": k, "parameter": p, "target": t, "central": f"{c:.6g}",
                            "low": f"{lo:.6g}" if abs(hi - lo) > 1e-12 else "",
                            "high": f"{hi:.6g}" if abs(hi - lo) > 1e-12 else "", "p25": "", "p75": "",
                            "n": 0, "grade": grade, "method": "identity", "rule-id": "id-emission-identity",
                            "central-from": f"{grade}: {how} (build.emission_identity, Brad 2026-11-27)",
                            "inputs": how})     # not the template row's inputs (full check F021)
        return row

    for k, h in by.items():
        a = arch.get(k, {})
        if a.get("equipment") == "capture-unit" and ("emissions-captured", "co2") not in h \
                and (a.get("product") or "") == "carbon dioxide" and (a.get("product-unit") or "") == "t":
            base = h.get(("emissions-combustion", "co2")) or next(iter(h.values()))
            r = new_row(base, k, "emissions-captured", "co2", 1.0, 1.0, 1.0, "identity",
                        "a capture unit's product is the CO2 it captures, 1 t per t")
            r["unit"] = base.get("unit", "")
            psum.append(r)
            h[("emissions-captured", "co2")] = r
            n["capture units given their captured CO2"] += 1
        for gas in EM_GASES:
            cb, pr, tt = (h.get((p, gas)) for p in ("emissions-combustion", "emissions-process", "emissions-total"))
            cp = h.get(("emissions-captured", gas)) if gas == "co2" else None
            if not (cb or pr):
                continue
            parts = [x for x in (cb, pr) if x]
            pc = sum(v(x) for x in parts)
            pl = sum(v(x, "low") for x in parts)
            ph = sum(v(x, "high") for x in parts)
            cc, cl, chh = (v(cp), v(cp, "high"), v(cp, "low")) if cp else (0.0, 0.0, 0.0)
            unit_cap = a.get("equipment") == "capture-unit"
            bio = h.get(("emissions-biomass", "co2")) if gas == "co2" else None
            if cp and bio and tt and "iogenic" in (cp.get("central-from") or "") and v(tt) < pc - 1e-9:
                # a biogenic stream captured (fermentation CO2): the capture comes off the
                # biogenic CO2, not the fossil total (Brad 2026-11-27)
                x = pc - v(tt)
                was = tt["central"]
                tt["central"], tt["low"], tt["high"] = f"{pc:.6g}", (f"{pl:.6g}" if abs(ph - pl) > 1e-12 else ""), \
                    (f"{ph:.6g}" if abs(ph - pl) > 1e-12 else "")
                tt["central-from"] = (f"{tt.get('grade') or 'estimated'}: emissions-combustion + emissions-process; the CO2 "
                                      f"captured is biogenic, so it comes off emissions-biomass (was {was}; "
                                      "build.emission_identity, Brad 2026-11-27)")
                # emissions-biomass stays gross; the biogenic capture is its own row (F016)
                if ("emissions-captured-biogenic", "co2") not in h:
                    cbr = new_row(cp, k, "emissions-captured-biogenic", "co2", cc, cc, cc,
                                  cp.get("grade") or "estimated", "the CO2 captured above the fossil parts is biogenic")
                    cbr["unit"] = cp.get("unit", "")
                    psum.append(cbr)
                    h[("emissions-captured-biogenic", "co2")] = cbr
                n["biogenic captures moved off the fossil total"] += 1
                continue
            if cp and cc > pc + 1e-9 and not unit_cap:
                continue                                    # captured biogenic CO2
            net = pc - cc
            g = worst([x.get("grade") or "sourced" for x in parts + ([cp] if cp else [])] + ["identity"])
            if not tt:
                psum.append(new_row(parts[0], k, "emissions-total", gas, net, pl - cl, ph - chh, g,
                                    "emissions-combustion + emissions-process" + (" - emissions-captured" if cp else "")))
                n["totals written from their parts"] += 1
                continue
            t = v(tt)
            if abs(t - net) <= 0.02 * max(abs(t), abs(net), 1e-9) or abs(t - net) < 1e-9:
                continue
            if tt.get("rule-id") == "carbon-balance-fix" and pc > 0 and pr and cb:
                # a carbon-balance total is the better figure: the parts take its size, in their shares
                f = (t + cc) / pc
                for x in parts:
                    was = x["central"]
                    for fld in ("central", "low", "high"):
                        if fnum(x.get(fld)) is not None:
                            x[fld] = f"{fnum(x[fld]) * f:.6g}"
                    x["central-from"] = (f"{x.get('central-from', '')}; scaled x {f:.4g} to the carbon-balance total "
                                         f"(was {was}; build.emission_identity, Brad 2026-11-27)")
                n["parts scaled to a carbon-balance total"] += 1
                continue
            if not pr and cb and not cp and "_ccs-" not in k and t > v(cb) * 1.02:
                rem = t + cc - v(cb)
                psum.append(new_row(cb, k, "emissions-process", gas, rem, max(v(tt, "low") + cc - v(cb, "high"), 0),
                                    v(tt, "high") + cc - v(cb, "low"),
                                    worst([tt.get("grade") or "sourced", cb.get("grade") or "sourced", "estimated"]),
                                    f"emissions-total {t:.4g}" + (f" + captured {cc:.4g}" if cp else "")
                                    + f" - emissions-combustion {v(cb):.4g}: the part of the total the combustion does not hold"))
                n["process written as the total's remainder"] += 1
                continue
            was = tt["central"]
            tt["central"], tt["low"], tt["high"] = f"{net:.6g}", (f"{pl - cl:.6g}" if abs(ph - pl) > 1e-12 else ""), \
                (f"{ph - chh:.6g}" if abs(ph - pl) > 1e-12 else "")
            tt["grade"], tt["rule-id"], tt["method"] = g, "id-emission-identity", "identity"
            tt["central-from"] = (f"{g}: emissions-combustion + emissions-process" + (" - emissions-captured" if cp else "")
                                  + f" (was {was}; build.emission_identity, Brad 2026-11-27)")
            n["totals set to their parts"] += 1
    return dict(n)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
