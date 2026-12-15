"""Fit mining FICs against the estimated market shares, headless.

Does what src/CIMS/calibration/estimated_market_share_calibration.py does when you
press "Run fit" (fics only), for every mining node that has
estimated_market_share_total, then re-aggregates and writes
data/model/calibration/fitted/mining/fitted_fics/fitted_fics_<region>.csv.

Mining has no calibration_market_share_total (no CEUD survey by technology), so
the estimated shares (data/model/calibration/estimated/mining) are the only
share targets. The quantity and emission targets are checks, not fit targets.

Usage, from the repo root:
    .venv/Scripts/python.exe tools/mining_fic_fit.py results/reference/model.pkl
    .venv/Scripts/python.exe tools/mining_fic_fit.py results/reference/model.pkl --regions BC ON
    .venv/Scripts/python.exe tools/mining_fic_fit.py results/reference/model.pkl --ridge 1e-4

Then add 'mining' to calibration_output_sectors in scenarios/Reference.py and re-run.
"""
import argparse
import gzip
import pickle
import time

from CIMS.data_processing.common import paths
from CIMS.calibration.Calibration.Optimization.optimize_ms import (
    optimize_total_market_share_fic,
    optimize_on_slice,
)
from CIMS.calibration.Calibration.CIMS_Functions.aggregation_traversal import aggregation_traversal
from CIMS.calibration.Calibration.Utility.calibration_outputs import (
    log_file_for,
    market_share_l1,
    record_fit,
    write_calibration_outputs,
)
import CIMS.calibration.Calibration.Data.node_info as node_info

TARGET_KEY = "estimated_market_share_total"
SCORE_KEY = "market_share_total"
STAGE = "estimated_fic"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pickle", help="gzipped model.pkl from a Reference.py run")
    ap.add_argument("--regions", nargs="*", help="two-letter codes; default all")
    ap.add_argument("--ridge", type=float, default=None, help="e.g. 1e-4 to hold FIC magnitudes down")
    ap.add_argument("--nodes", nargs="*", help="node-name substrings to keep, e.g. hvac.heating")
    args = ap.parse_args()

    with gzip.open(args.pickle, "rb") as f:
        model = pickle.load(f)

    nodes = sorted(n for n in node_info.find_nodes_with_parameter(model, TARGET_KEY)
                   if ".mining." in n)
    if args.regions:
        nodes = [n for n in nodes if n.split(".")[2] in args.regions]
    if args.nodes:
        nodes = [n for n in nodes if any(s in n for s in args.nodes)]
    print(f"{len(nodes)} mining node(s) with {TARGET_KEY}")

    fit_kwargs = dict(scale_by_output=True)  # as batch_optimization.py
    if args.ridge is not None:
        fit_kwargs["ridge"] = args.ridge

    root = str(paths.CALIBRATION_OUTPUTS)
    results, failed = {}, []
    t0 = time.time()
    for i, n in enumerate(nodes, start=1):
        kw = dict(fit_kwargs)
        kw.setdefault("logFile", log_file_for(root, n, STAGE))
        start = time.time()
        try:
            before = market_share_l1(model, n, TARGET_KEY, SCORE_KEY)
            res = optimize_on_slice(model, n, fit=optimize_total_market_share_fic,
                                    objective_counterFactual=TARGET_KEY, verbose=False, **kw)
            after = sum(r["end"] for r in res.values())
            results[n] = (before, after)
            print(f"[{i}/{len(nodes)}] {n}  {time.time() - start:6.1f}s  L1 {before:.4f} -> {after:.4f}", flush=True)
        except Exception as exc:
            failed.append(n)
            print(f"[{i}/{len(nodes)}] {n}  {time.time() - start:6.1f}s  FAILED: {exc}", flush=True)

    if not results:
        print("nothing fitted")
        return
    aggregation_traversal(model)
    for n, (before, after) in results.items():
        write_calibration_outputs(model, n, root, lifetimes=False,
                                  fic_source="calibration_estimated_fic_export",
                                  lifetime_source="calibration_estimated_lifetime_export")
        record_fit(root, n, STAGE, TARGET_KEY, before, after)
    print(f"wrote fics for {len(results)} node(s) under {root}/mining in {(time.time() - t0) / 60:.1f} min")
    if failed:
        print(f"{len(failed)} failed:", *failed, sep="\n  ")


if __name__ == "__main__":
    main()
