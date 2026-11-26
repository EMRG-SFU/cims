"""Heat-pump COPs by sector for the export to CIMS (Brad 2026-11-25, Navius review).

The database's heat-pump efficiencies are for an ambient source (central-choice.csv).
In CIMS a heat pump on a sector's steam node can draw that sector's waste heat, so
its COP depends on the waste heat the sector has almost all the time. This module
writes archetype-sector-cop.csv: for each heat pump and each node it serves, the
COP from the lift fit (records/reference/heat-pump-cop.csv) between the sector's
reliable waste-heat source (records/reference/sector-heat-pump-source.csv) and the
archetype's delivery temperature, with the electricity and the waste heat per GJ
delivered. Low and high span the source-temperature range and the middle half of
the examples around the fit.
"""
from __future__ import annotations

from .common import REFERENCE, fnum, read, write

COLS = ["branch", "archetype", "source", "source-temp", "source-temp-low", "source-temp-high",
        "delivery-temp", "lift", "cop", "cop-low", "cop-high", "efficiency",
        "electricity", "waste-heat", "unit", "basis", "decided"]
ARCHETYPES = ("heat-pump_industrial", "heat-pump_very-high-temperature")


def fit():
    f = {r["item"]: r for r in read(REFERENCE / "heat-pump-cop.csv")}
    return (fnum(f["coefficient"]["value"]), fnum(f["exponent"]["value"]),
            fnum(f["residual-factor"]["low"]), fnum(f["residual-factor"]["high"]))


MIN_LIFT = 24.0   # the smallest lift the fit's examples cover (K); below it the fit is not used


def cop(lift, a, b):
    return a * max(lift, MIN_LIFT) ** b


def rows(psum, app_rows) -> list[dict]:
    a, b, rlo, rhi = fit()
    delivery = {r["archetype"]: fnum(r["central"]) for r in psum
                if r["archetype"] in ARCHETYPES and r["parameter"] == "heat-output-temp" and not r.get("target")}
    served = {(r["archetype"], r["node"]) for r in app_rows if r["archetype"] in ARCHETYPES}
    out = []
    for s in read(REFERENCE / "sector-heat-pump-source.csv"):
        for k in ARCHETYPES:
            if (k, s["branch"]) not in served or not delivery.get(k):
                continue
            t, tlo, thi, td = (fnum(s["source-temp"]), fnum(s["source-temp-low"]),
                               fnum(s["source-temp-high"]), delivery[k])
            c = cop(td - t, a, b)
            lo, hi = cop(td - tlo, a, b) * rlo, cop(td - thi, a, b) * rhi
            out.append({"branch": s["branch"], "archetype": k, "source": s["source"],
                        "source-temp": f"{t:g}", "source-temp-low": f"{tlo:g}", "source-temp-high": f"{thi:g}",
                        "delivery-temp": f"{td:g}", "lift": f"{td - t:g}",
                        "cop": f"{c:.3g}", "cop-low": f"{lo:.3g}", "cop-high": f"{hi:.3g}",
                        "efficiency": f"{100 * c:.3g}", "electricity": f"{1 / c:.4g}",
                        "waste-heat": f"{max(0.0, 1 - 1 / c):.4g}", "unit": "GJ per GJ heat delivered",
                        "basis": s["basis"], "decided": s["decided"]})
    return out


def write_cops(psum, app_rows, outdir) -> int:
    r = rows(psum, app_rows)
    write(outdir / "archetype-sector-cop.csv", COLS, r)
    return len(r)
