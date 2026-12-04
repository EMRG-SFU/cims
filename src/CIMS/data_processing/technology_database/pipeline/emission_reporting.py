"""Emissions as the database reports them (Brad 2026-12-01, full check F016 and F018).

Every emissions value says whether it is gross or net:

  emissions-combustion          fossil, gross: burning fuel at the unit
  emissions-process             fossil, gross: the process reaction
  emissions-gross-fossil        combustion + process
  emissions-gross-biogenic      biogenic CO2 released at the unit, gross (before capture)
  emissions-captured            all CO2 captured (fossil and biogenic)
  emissions-captured-fossil     its fossil part: emissions avoided
  emissions-captured-biogenic   its biogenic part: a negative emission
  emissions-net                 gross fossil + gross biogenic - captured; it may go
                                negative (a capture unit, or biogenic capture)

The build keeps its working names (emissions-total, the fossil total net of capture,
and emissions-biomass) for the steps that read them (the carbon balance, chain
validation); `report` turns them into the names above for the outputs. A total a
source printed (target as-sourced) is kept as emissions-total-as-reported.
"""
from __future__ import annotations

from collections import defaultdict

from .common import fnum

PARTS = ("emissions-combustion", "emissions-process")
WORKING = {"emissions-total", "emissions-biomass"}
TAG = "pipeline/emission_reporting.py, Brad 2026-12-01 (full check F016, F018)"


def _v(r, f="central"):
    if not r:
        return 0.0
    x = fnum(r.get(f))
    return x if x is not None else (fnum(r.get("central")) or 0.0)


def _worst(rows, floor="identity"):
    order = ["sourced", "converted", "identity", "estimated", "proxy", "guess"]
    gs = [(r.get("grade") or "sourced") for r in rows if r] + [floor]
    gs = [g for g in gs if g in order]
    return max(gs, key=order.index) if gs else floor


def _better(g1, g2):
    order = ["sourced", "converted", "identity", "estimated", "proxy", "guess"]
    g1, g2 = g1 or "sourced", g2 or "sourced"
    return min((g for g in (g1, g2) if g in order), key=order.index, default=g1)


def _agrees(x, y):
    return abs(x - y) <= 0.02 * max(abs(x), abs(y), 1e-12)


def _row(base, k, p, t, c, lo, hi, grade, how, inputs):
    r = dict(base)
    r.update({"archetype": k, "parameter": p, "target": t, "central": f"{c:.6g}",
              "low": f"{lo:.6g}" if abs(hi - lo) > 1e-12 else "",
              "high": f"{hi:.6g}" if abs(hi - lo) > 1e-12 else "",
              "p25": "", "p75": "", "n": 0, "grade": grade, "method": "identity",
              "rule-id": "id-emission-reporting", "central-from": f"{grade}: {how} ({TAG})",
              "inputs": "; ".join(inputs)})
    for col in ("n-external", "n-corrected", "external-factors", "rationale"):
        if col in r:
            r[col] = ""
    return r


def report(psum: list) -> list:
    """The summaries with the emissions in their reporting form (see the module
    docstring). Returns a new list; psum is not changed."""
    by = defaultdict(dict)
    for r in psum:
        if r["parameter"].startswith("emissions-") and fnum(r.get("central")) is not None:
            by[r["archetype"]][(r["parameter"], r.get("target") or "")] = r
    out = []
    for r in psum:
        p, t = r["parameter"], r.get("target") or ""
        if p == "emissions-total" and not t.startswith("as-sourced"):
            continue                                    # replaced below
        if p == "emissions-total":                     # a source's own printed total
            r = dict(r, parameter="emissions-total-as-reported")
        elif p == "emissions-biomass":
            r = dict(r, parameter="emissions-gross-biogenic")
        out.append(r)
    for k, h in by.items():
        cap = h.get(("emissions-captured", "co2"))
        capb = h.get(("emissions-captured-biogenic", "co2"))
        bio = h.get(("emissions-biomass", "co2"))
        gases = sorted({t for (p, t) in h if p in PARTS + ("emissions-total",) and t and not t.startswith("as-sourced")})
        gross = {}
        for g in gases:
            parts = [h.get((p, g)) for p in PARTS if h.get((p, g))]
            tot = h.get(("emissions-total", g))
            base = (parts or [tot])[0]
            if parts:
                c = sum(_v(x) for x in parts)
                lo = sum(_v(x, "low") for x in parts)
                hi = sum(_v(x, "high") for x in parts)
                how, ins = "emissions-combustion + emissions-process (fossil, gross)", [f"{x['parameter']}_{g}" for x in parts]
                src = parts
            else:
                # only a total (fossil, net of capture): add the fossil capture back
                cf = (_v(cap) - _v(capb)) if (g == "co2" and cap) else 0.0
                c, lo, hi = _v(tot) + cf, _v(tot, "low") + cf, _v(tot, "high") + cf
                how = "the fossil total" + (" plus the fossil CO2 captured" if cf else "") + " (no parts recorded)"
                ins, src = [f"emissions-total_{g}"], [tot, cap]
            # a copy of one row keeps that row's grade (a sourced total stays sourced)
            gg = (tot.get("grade") or "sourced") if (not parts and not (g == "co2" and cap)) else \
                (parts[0].get("grade") or "sourced") if len(parts) == 1 else _worst(src)
            # a total the build kept (it agreed with its parts within 2%) backs the sum
            if tot and parts and not (g == "co2" and cap) and _agrees(_v(tot), c):
                gg = _better(gg, tot.get("grade"))
            gross[g] = (c, lo, hi, gg)
            out.append(_row(base, k, "emissions-gross-fossil", g, c, lo, hi, gg, how, ins))
        # the captured CO2 split into its fossil (avoided) and biogenic (negative) parts
        cc = cl = ch = 0.0
        if cap:
            cc, cl, ch = _v(cap), _v(cap, "low"), _v(cap, "high")
            bc, bl, bh = (_v(capb), _v(capb, "low"), _v(capb, "high")) if capb else (0.0, 0.0, 0.0)
            out.append(_row(cap, k, "emissions-captured-fossil", "co2", cc - bc, cl - bl, ch - bh,
                            _worst([cap, capb]), "emissions-captured - emissions-captured-biogenic: emissions avoided",
                            ["emissions-captured_co2", "emissions-captured-biogenic_co2"]))
        b0, b1, b2 = (_v(bio), _v(bio, "low"), _v(bio, "high")) if bio else (0.0, 0.0, 0.0)
        for g in gases:
            c, lo, hi, gg = gross[g]
            base = h.get(("emissions-total", g)) or next(x for x in (h.get((p, g)) for p in PARTS) if x)
            if g in ("co2", "co2e"):
                net, nlo, nhi = c + b0 - cc, lo + b1 - ch, hi + b2 - cl
                how = ("emissions-gross-fossil + emissions-gross-biogenic - emissions-captured"
                       + ("; the biogenic CO2 counts at its global warming potential of 1" if g == "co2e" and bio else ""))
                src = [base, bio, cap]
            else:
                net, nlo, nhi, how, src = c, lo, hi, "emissions-gross-fossil (nothing captured)", [base]
            ng = gg if (g not in ("co2", "co2e") or not (bio or cap)) else _worst(src + [{"grade": gg}])
            tt = h.get(("emissions-total", g))
            if tt and not bio and _agrees(_v(tt), net):
                ng = _better(ng, tt.get("grade"))      # the kept net total backs it
            out.append(_row(base, k, "emissions-net", g, net, min(nlo, nhi), max(nlo, nhi), ng, how,
                            [f"emissions-gross-fossil_{g}"] + (["emissions-gross-biogenic_co2"] if bio and g in ("co2", "co2e") else [])
                            + (["emissions-captured_co2"] if cap and g in ("co2", "co2e") else [])))
        # biogenic CO2 with no fossil rows at all (a biomass boiler): its net is the biogenic CO2
        if bio and "co2" not in gases:
            out.append(_row(bio, k, "emissions-net", "co2", b0 - cc, b1 - ch, b2 - cl, _worst([bio, cap]),
                            "emissions-gross-biogenic - emissions-captured (no fossil CO2)",
                            ["emissions-gross-biogenic_co2"] + (["emissions-captured_co2"] if cap else [])))
    return out
