"""Machine-drive service requests, split out of each process archetype's own
electricity (Brad 2026-11-27, after Navius' review: process archetypes should ask
the sector's machine-drive nodes for their pumps, fans, compressed air, materials
handling, and materials processing).

The rule:
  * The archetype's electricity covers the unit and its dedicated drives, fans, and
    pumps (the scope rule of 2026-11-27). The motor share of that electricity is
    split out at its sector's DOE energy-footprint shares (MECS 2018,
    records/reference/machine-drive-share.csv), and the archetype keeps the rest.
    The total (energy-delivered-to-archetype) does not change: a request counts there at the
    electricity a typical system uses to deliver it.
  * Each request is in its node's own unit: useful system output for pumps, fans
    and blowers, and compressed air (electricity x the typical system's efficiency:
    pump_system, fan_system, compressor_air-system), shaft work for materials
    handling and processing (electricity x motor_induction-standard's efficiency).
  * Each archetype is ruled in records/reference/machine-drive-request.csv:
      process-unit: a process unit (kiln, furnace, reactor, digester, mine). Its
        electricity covers its own pumps, fans, compressed air, and handling;
        those are split out and requested, and the unit keeps the rest;
      sector-machine: a machine whose own drive is the process (grinding mill,
        refiner, paper machine, rolling mill, caster, press, extruder). It keeps
        its drive and requests only its pumps, fans, compressed air, and handling;
      no-split: electricity that is heat or electrolysis (arc furnace, smelting
        cell), motor equipment itself (pump, compressor, air-separation unit,
        heat pump), a measure or field operation, or a sector with no
        machine-drive nodes. Nothing is split.
  * records/reference/machine-drive-share.csv says how each sector's electricity
    divides among those groups, as shares, one row per footprint and end use
    (pumps, fans and blowers, compressed air, materials handling, materials
    processing, process heating, process cooling, electro-chemical, process
    other). end-use-share_of-sector is the end use's share of the sector's process
    electricity (MECS 2018; BCS 2007 for mining). The six group columns
    (process-units_requested, process-units_kept, sector-machines_requested,
    sector-machines_kept, no-split-archetypes, no-archetype) divide that end use
    among the groups and add to 1. A `total` row per footprint gives each group's
    share of all the sector's electricity and describes the groups;
    allocation-basis gives the reasoning for each row.
  * A process unit's request for an end use = end-use share x
    process-units_requested for that end use / the sum over all end uses of
    end-use share x (process-units_requested + process-units_kept). The same with
    the sector-machines columns for a sector machine. The archetype's own
    electricity is split at those shares.
  * The requests go to the machine-drive nodes of each sector the archetype
    serves (records/archetype-service.csv; `sector` in machine-drive-request.csv
    is used only for an archetype that serves no node). An archetype that serves
    nodes in more than one sector gets one set of requests per node, each limited
    to that node by `at-node` (Brad 2026-11-30), so a dryer at a coal-preparation
    node asks coal mining's nodes and the same dryer at a metal mine asks
    mining's. The split is the same at every node: only the parts every serving
    sector has a node for are split out (light industry's single node takes them
    all). A serving sector with no machine-drive nodes stops the build: give the
    sector the nodes, or rule the archetype no-split. `footprint` names the
    machine-drive-share.csv shares the split uses.
  * A capture variant takes its host's split, so the capture plant's own
    electricity stays with it.
  * `motor-share` (machine-drive-request.csv, optional; Brad 2026-12-01, full check
    F003): for a process unit whose electricity is mostly electrolysis, electric
    heating, or a heat-pump compressor, only that share of its electricity is motor
    work. Only the motor share is split, at the footprint's process-unit shares of
    the five machine-drive end uses (the part the unit keeps of those end uses
    stays with it); the electrolysis or heating electricity always stays. The share
    is a judgement, so its requests are graded guess.
  * A request takes the worse of estimated and the grade of the electricity it is
    split from (full check F020).
  * Only nodes the hierarchy has are asked for; the share of a missing node stays
    in the archetype's electricity. Light industry has one machine-drive node,
    asked for all of it as useful output on the MECS basis (electricity x motor
    efficiency x cf-useful-per-shaft_machine-drive-light-industrial, IA40), the
    unit its motors are restated in.
"""
from __future__ import annotations

from .common import RECORDS, REFERENCE, fnum, read

SEC = "specific-energy-consumption"
PARTS = [("pumps", "pumps", "pump_system"), ("fans-and-blowers", "fans and blowers", "fan_system"),
         ("compressed-air", "compressed air", "compressor_air-system"),
         ("materials-handling", "materials handling", None), ("materials-processing", "materials processing", None)]
DEFAULT_EFF = {"pump_system": 40.0, "fan_system": 40.0, "compressor_air-system": 6.4, "motor": 90.6}
TAG = "machine-drive split (pipeline/machine_drive.py, Brad 2026-11-27)"


def _g(v):
    return float(f"{v:.6g}")


GRADE_ORDER = ["sourced", "converted", "identity", "estimated", "proxy", "guess"]


def _worse(g, floor="estimated"):
    order = GRADE_ORDER
    return g if g in order and order.index(g) > order.index(floor) else floor


GROUP = {"process-unit": "process-units", "sector-machine": "sector-machines"}
COLS = ["process-units_requested", "process-units_kept", "sector-machines_requested",
        "sector-machines_kept", "no-split-archetypes", "no-archetype"]


def load_shares() -> dict:
    """{footprint: {ruling: {part: share of the archetype's own electricity}}} from
    machine-drive-share.csv, after checking that each row's group shares add to 1."""
    by = {}
    for r in read(REFERENCE / "machine-drive-share.csv"):
        fp, eu = r["footprint"], r["end-use"]
        v = {c: fnum(r[c]) or 0.0 for c in COLS}
        if abs(sum(v.values()) - 1) > 0.005:
            raise SystemExit(f"machine-drive-share.csv: {fp} {eu}: the group shares add to {sum(v.values()):.4g}, not 1")
        if eu != "total":
            m = fnum(r["end-use-share_of-sector"]) or 0.0
            by.setdefault(fp, {})[eu] = {c: m * x for c, x in v.items()}
    out = {}
    for fp, rows in by.items():
        if abs(sum(sum(v.values()) for v in rows.values()) - 1) > 0.005:
            raise SystemExit(f"machine-drive-share.csv: {fp}: the end-use shares do not add to 1")
        out[fp] = {}
        for rule, g in GROUP.items():
            base = sum(v[f"{g}_requested"] + v[f"{g}_kept"] for v in rows.values())
            if base <= 0:
                continue
            sh = {p: rows.get(p, {}).get(f"{g}_requested", 0.0) / base for p, _, _ in PARTS}
            if sum(sh.values()) >= 1:
                raise SystemExit(f"machine-drive-share.csv: {fp} ({rule}) requests {sum(sh.values()):.0%} of the electricity")
            out[fp][rule] = sh
        # the motor end uses only, for a process unit with a motor-share (F003)
        mb = sum(rows.get(p, {}).get("process-units_requested", 0.0) + rows.get(p, {}).get("process-units_kept", 0.0)
                 for p, _, _ in PARTS)
        if mb > 0:
            out[fp]["process-unit-motor"] = {p: rows.get(p, {}).get("process-units_requested", 0.0) / mb
                                             for p, _, _ in PARTS}
    return out


def apply(psum, rec, hier_nodes) -> list[dict]:
    """Split the machine drive out of each ruled archetype's electricity in psum and
    return the service-request rows (with `electricity-equivalent`)."""
    share_rows = load_shares()
    src_of = {r["footprint"]: r.get("source-id") or "judgement" for r in read(REFERENCE / "machine-drive-share.csv")}
    rulings = {r["archetype"]: r for r in read(REFERENCE / "machine-drive-request.csv")}
    hosts = {r["archetype"]: r["host"] for r in read(RECORDS / "fill" / "host-archetype.csv")
             if (r.get("status") or "active") == "active"}
    served = {}
    for r in read(RECORDS / "archetype-service.csv"):
        b = (r.get("branch") or "").strip()
        if b.startswith("<sector>.") and "*" not in b:
            served.setdefault(r["archetype"], {}).setdefault(b.split(".")[1], [])
            if b not in served[r["archetype"]][b.split(".")[1]]:
                served[r["archetype"]][b.split(".")[1]].append(b)
    by = {}
    for r in psum:
        by.setdefault(r["archetype"], {})[(r["parameter"], r.get("target", ""))] = r

    def eff(k):
        r = by.get(k, {}).get(("efficiency", ""))
        v = fnum(r.get("central")) if r else None
        return (v or DEFAULT_EFF[k]) / 100
    motor = (fnum((by.get("motor_induction-standard", {}).get(("efficiency", "")) or {}).get("central"))
             or DEFAULT_EFF["motor"]) / 100
    pu = {a["archetype"]: a.get("product-unit", "") for a in rec.archetypes}
    # a single-node sector restated on useful output (IA40): its motors' factor, by sector
    cf_single = {r["factor-id"].removeprefix("cf-useful-per-shaft_machine-drive-"): fnum(r["factor"])
                 for r in read(REFERENCE / "conversion-factor.csv")
                 if r["factor-id"].startswith("cf-useful-per-shaft_machine-drive-")}

    def nodes_of(sec):
        """(light, parts with a node) for a sector's machine-drive nodes."""
        single = f"<sector>.{sec}.service.machine-drive"
        light = single in hier_nodes and not any(f"{single}.{p}" in hier_nodes for p, _, _ in PARTS)
        return light, ({p for p, _, _ in PARTS} if light else
                       {p for p, _, _ in PARTS if f"{single}.{p}" in hier_nodes})

    out, missing = [], []
    # hosts before their capture variants, so a variant can take its host's split
    order = sorted(rulings, key=lambda k: "_ccs-" in k)
    split_of, split_base = {}, {}
    for k in order:
        rule = rulings[k]
        cls = rule.get("apply", "no-split")
        if cls == "no-split" or k not in by:
            continue
        er = by[k].get((SEC, "electricity"))
        e = fnum(er.get("central")) if er else None
        if not e or e <= 0:
            continue
        fp = rule.get("footprint", "")
        if fp not in share_rows:
            raise SystemExit(f"machine-drive-request.csv: {k} names footprint {fp!r}, not in machine-drive-share.csv")
        secs = served.get(k) or ({rule["sector"]: []} if rule.get("sector") else {})
        if not secs:
            continue
        avail = {sec: nodes_of(sec) for sec in secs}
        bare = [sec for sec, (_, ps) in avail.items() if not ps]
        if bare:
            missing.append(f"{k} ({', '.join(bare)})")
            continue
        host = hosts.get(k)
        if "_ccs-" in k:
            if host not in split_of:
                continue                            # no host split: the capture variant keeps its electricity
            amounts = dict(split_of[host])          # the host's absolute split, per unit of product
            basis_e = split_base[host]
        else:
            if cls not in share_rows[fp]:
                raise SystemExit(f"machine-drive-request.csv: {k} is a {cls}, but footprint {fp!r} has no {GROUP.get(cls, cls)}")
            m = fnum(rule.get("motor-share"))
            if m is not None:
                if cls != "process-unit" or "process-unit-motor" not in share_rows[fp]:
                    raise SystemExit(f"machine-drive-request.csv: {k} has a motor-share but is not a process unit "
                                     f"with process-unit shares in footprint {fp!r}")
                if not 0 < m <= 1:
                    raise SystemExit(f"machine-drive-request.csv: {k}: motor-share {m} is not in (0, 1]")
                sh = share_rows[fp]["process-unit-motor"]
                amounts = {p: e * m * sh[p] for p in sh}
            else:
                sh = share_rows[fp][cls]
                amounts = {p: e * sh[p] for p in sh}
            basis_e = e
        common = set.intersection(*(ps for _, ps in avail.values()))
        asked = {p: amounts[p] for p, _, _ in PARTS if p in common and amounts.get(p, 0) > 0}
        if not asked:
            continue
        tot = sum(asked.values())
        if tot >= e:
            continue
        split_of[k] = asked
        split_base[k] = basis_e
        f = tot / e
        e_grade = er.get("grade") or "sourced"
        m_share = fnum(rule.get("motor-share")) if "_ccs-" not in k else fnum((rulings.get(host) or {}).get("motor-share"))
        req_grade = _worse(e_grade, "guess" if m_share is not None else "estimated")
        lo, hi = fnum(er.get("low")), fnum(er.get("high"))
        # the archetype keeps the rest of its electricity
        old = er["central"]
        er["central"] = _g(e - tot)
        if lo is not None:
            er["low"] = _g(lo * (1 - f))
        if hi is not None:
            er["high"] = _g(hi * (1 - f))
        er["central-from"] = (f"{er.get('central-from') or ''}; less {tot:.4g} GJ of machine drive asked of "
                              f"{', '.join(secs)}'s machine-drive nodes (was {old}; {TAG})").lstrip("; ")
        if "grade" in er:
            er["grade"] = _worse(er.get("grade") or "sourced")
        rl = lo / e if lo is not None else 1.0
        rh = hi / e if hi is not None else 1.0
        many = len(secs) > 1
        for sec, branches in secs.items():
            light, _ = nodes_of(sec)
            single = f"<sector>.{sec}.service.machine-drive"
            for at in (branches if many else [""]):
                if light:
                    cf = cf_single.get(sec)
                    q = tot * motor * (cf or 1.0)
                    out.append(_row(k, "machine drive", single, at, q, q * rl, q * rh, src_of[fp],
                                    (f"GJ useful output per {pu.get(k, '')}" if cf else f"GJ shaft work per {pu.get(k, '')}"),
                                    tot, rule, fp,
                                    f"electricity {tot:.4g} GJ x motor efficiency {motor:.3g}"
                                    + (f" x cf-useful-per-shaft_machine-drive-{sec} {cf:.4g} (MECS useful output, IA40)" if cf else ""),
                                    req_grade, m_share))
                    continue
                for p, name, sysk in PARTS:
                    if p not in asked:
                        continue
                    x = asked[p]
                    k_eff = eff(sysk) if sysk else motor
                    unit = (f"GJ useful output per {pu.get(k, '')}" if sysk else f"GJ shaft work per {pu.get(k, '')}")
                    q = x * k_eff
                    what = (f"electricity {x:.4g} GJ ({x / basis_e:.1%} of the unit's electricity) x "
                            + (f"{sysk}'s system efficiency {k_eff:.3g}" if sysk else f"motor efficiency {k_eff:.3g}"))
                    out.append(_row(k, name, f"{single}.{p}", at, q, q * rl, q * rh, src_of[fp], unit, x, rule, fp, what,
                                    req_grade, m_share))
    if missing:
        raise SystemExit("machine-drive-request.csv: these archetypes serve a sector with no machine-drive nodes; "
                         "give the sector the nodes or rule them no-split: " + "; ".join(missing))
    return out


def _row(k, name, node, at, q, lo, hi, src, unit, elec, rule, fp, what, grade="estimated", m_share=None):
    motor = (f"; only the motor share of the unit's electricity is split ({m_share:.0%}, judgement; the "
             f"electrolysis or heating electricity stays with the unit)") if m_share is not None else ""
    return {"archetype": k, "request": name, "node": node, "at-node": at, "quantity": _g(q),
            "low": _g(min(lo, hi)), "high": _g(max(lo, hi)), "unit": unit, "grade": grade,
            "source-id": src, "electricity-equivalent": _g(elec),
            "basis": (f"{what}{motor}; split out of its own electricity at the {fp} footprint shares "
                      f"(records/reference/machine-drive-share.csv). Scope: {rule.get('scope', '')}"),
            "finding": "", "decided": rule.get("decided", "")}
