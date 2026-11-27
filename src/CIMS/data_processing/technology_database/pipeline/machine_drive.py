"""Machine-drive service requests, split out of each process archetype's own
electricity (Brad 2026-11-27, after Navius' review: process archetypes should ask
the sector's machine-drive nodes for their pumps, fans, compressed air, materials
handling, and materials processing).

The rule:
  * The archetype's electricity covers the unit and its dedicated drives, fans, and
    pumps (the scope rule of 2026-11-27). The motor share of that electricity is
    split out at its sector's DOE energy-footprint shares (MECS 2018,
    records/reference/machine-drive-share.csv), and the archetype keeps the rest.
    The total (energy-delivered) does not change: a request counts there at the
    electricity a typical system uses to deliver it.
  * Each request is in its node's own unit: useful system output for pumps, fans
    and blowers, and compressed air (electricity x the typical system's efficiency:
    pump_system, fan_system, compressor_air-system), shaft work for materials
    handling and processing (electricity x motor_induction-standard's efficiency).
  * Materials processing leaves out the motor work the sector's own archetypes
    already hold (grinding mills, refiners, rolling mills, paper machines): the
    share of the footprint's materials processing that is sector machinery is a
    judgement per sector (`sector-machine-share`), taken out of the base too.
  * records/reference/machine-drive-request.csv rules each archetype: `all`, or
    `no-processing` for a sector machine (it asks for no materials processing, and
    its shares are on the sector's whole process electricity), or `none` (motor
    equipment itself, electric heating or electrolysis, or a sector with no
    machine-drive nodes). `sector` names the CIMS sector whose nodes it asks.
  * A capture variant takes its host's split, so the capture plant's own
    electricity stays with it.
  * Only nodes the hierarchy has are asked for; the share of a missing node stays
    in the archetype's electricity. Light industry has one machine-drive node,
    asked for all of it as shaft work.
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


def _worse(g):
    order = ["sourced", "identity", "estimated", "proxy", "guess"]
    return g if g in order and order.index(g) > order.index("estimated") else "estimated"


def shares(row, cls):
    """Electricity share per part for one footprint row and ruling class."""
    P, MD = fnum(row["process-electricity-tbtu"]), fnum(row["machine-drive-electricity-tbtu"])
    f = fnum(row["sector-machine-share"]) or 0.0
    c = {k: fnum(row[k]) or 0.0 for k, _, _ in PARTS}
    mach = MD * c["materials-processing"] * f
    if cls == "no-processing":
        base = P
        out = {k: MD * c[k] / base for k in c if k != "materials-processing"}
        out["materials-processing"] = 0.0
    else:
        base = P - mach
        out = {k: MD * c[k] / base for k in c if k != "materials-processing"}
        out["materials-processing"] = MD * c["materials-processing"] * (1 - f) / base
    return out


def apply(psum, rec, hier_nodes) -> list[dict]:
    """Split the machine drive out of each ruled archetype's electricity in psum and
    return the service-request rows (with `electricity-equivalent`)."""
    share_rows = {r["footprint"]: r for r in read(REFERENCE / "machine-drive-share.csv")}
    rulings = {r["archetype"]: r for r in read(REFERENCE / "machine-drive-request.csv")}
    hosts = {r["archetype"]: r["host"] for r in read(RECORDS / "fill" / "host-archetype.csv")
             if (r.get("status") or "active") == "active"}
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
    out = []
    # hosts before their capture variants, so a variant can take its host's split
    order = sorted(rulings, key=lambda k: "_ccs-" in k)
    split_of, split_base = {}, {}
    for k in order:
        rule = rulings[k]
        cls = rule.get("apply", "none")
        if cls == "none" or k not in by:
            continue
        er = by[k].get((SEC, "electricity"))
        e = fnum(er.get("central")) if er else None
        if not e or e <= 0:
            continue
        sec, fp = rule.get("sector", ""), rule.get("footprint", "")
        if fp not in share_rows:
            raise SystemExit(f"machine-drive-request.csv: {k} names footprint {fp!r}, not in machine-drive-share.csv")
        host = hosts.get(k)
        if "_ccs-" in k:
            if host not in split_of:
                continue                            # no host split: the capture variant keeps its electricity
            amounts = dict(split_of[host])          # the host's absolute split, per unit of product
            basis_e = split_base[host]
        else:
            s = shares(share_rows[fp], cls)
            amounts = {p: e * s[p] for p in s}
            basis_e = e
        single = f"<sector>.{sec}.service.machine-drive"
        light = single in hier_nodes and not any(f"{single}.{p}" in hier_nodes for p, _, _ in PARTS)
        asked = {}
        for p, name, sysk in PARTS:
            node = single if light else f"{single}.{p}"
            if node not in hier_nodes or amounts.get(p, 0) <= 0:
                continue
            asked[p] = amounts[p]
        if not asked:
            continue
        tot = sum(asked.values())
        if tot >= e:
            continue
        split_of[k] = asked
        split_base[k] = basis_e
        f = tot / e
        lo, hi = fnum(er.get("low")), fnum(er.get("high"))
        # the archetype keeps the rest of its electricity
        old = er["central"]
        er["central"] = _g(e - tot)
        if lo is not None:
            er["low"] = _g(lo * (1 - f))
        if hi is not None:
            er["high"] = _g(hi * (1 - f))
        er["central-from"] = (f"{er.get('central-from') or ''}; less {tot:.4g} GJ of machine drive asked of "
                              f"{sec}'s machine-drive nodes (was {old}; {TAG})").lstrip("; ")
        if "grade" in er:
            er["grade"] = _worse(er.get("grade") or "sourced")
        rl = lo / e if lo is not None else 1.0
        rh = hi / e if hi is not None else 1.0
        if light:
            q = tot * motor
            out.append(_row(k, "machine drive", single, q, q * rl, q * rh, f"GJ shaft work per {pu.get(k, '')}",
                            tot, rule, fp, f"electricity {tot:.4g} GJ x motor efficiency {motor:.3g}"))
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
            out.append(_row(k, name, f"{single}.{p}", q, q * rl, q * rh, unit, x, rule, fp, what))
    return out


def _row(k, name, node, q, lo, hi, unit, elec, rule, fp, what):
    return {"archetype": k, "request": name, "node": node, "at-node": "", "quantity": _g(q),
            "low": _g(min(lo, hi)), "high": _g(max(lo, hi)), "unit": unit, "grade": "estimated",
            "source-id": "doe_2021_001", "electricity-equivalent": _g(elec),
            "basis": (f"{what}; split out of its own electricity at the {fp} footprint shares "
                      f"(records/reference/machine-drive-share.csv). Scope: {rule.get('scope', '')}"),
            "finding": "", "decided": rule.get("decided", "")}
