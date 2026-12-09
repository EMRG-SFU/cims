"""
Market-share calibration: fit fixed intangible costs, and optionally technology
lifetimes, so that modelled market shares reproduce a calibration counterfactual.

Two entry points:

    optimize_total_market_share_fic(model, node, **kwargs)
        Fit one FIC per technology per year.

    optimize_total_market_share_fic_lifetime(model, node, **kwargs)
        The same fit, plus a search for shorter lifetimes on technologies whose
        modelled share does not fall as fast as the counterfactual asks.

Both mutate the model they are given and return a dict of diagnostics.


How the fit is posed
--------------------

**The competition, inverted.** At a tech-compete node a technology's share of new
stock is proportional to `softplus(lcc_competition) ** -v`, where `v` is the
node's heterogeneity. Only the RATIO of lifecycle costs between two technologies
sets the ratio of their shares, so each year is seeded in closed form: one
technology is taken as the reference — the one with the largest counterfactual
share that year, the best-conditioned denominator — and every other technology's
required cost follows from

    lcc_i = lcc_ref * (target_i / target_ref) ** (-1 / v)

The gap between that required cost and the technology's actual cost becomes a FIC
by dividing through `d(lcc_competition)/d(fic)`, measured numerically once per
year. This seeding is the single most important part of the method. Once a
technology's share reaches 0 or 1 the logit is exponentially flat in its FIC and
the gradient vanishes, so a gradient method started from a flat point returns
that point unchanged. Starting from the analytic solution puts the optimizer
somewhere the gradient is informative. A start carried over from the previous
year's solution would inherit any saturation in it: a technology driven to 0 or 1
starts the next year on a flat stretch of the logit and its FIC stays put, even
when that year's target has moved. Where shares saturate throughout, as they do
at many nodes, that freezes the FICs at the same values year after year — which
is why no such start is offered.

**Scaled variables.** A FIC runs to hundreds or thousands while the objective is
a sum of share differences of order one, so raw gradient components come out at
1e-3 to 1e-7 and a solver's default step and finite-difference sizes are
meaningless against them. The fitted variable is `z = fic / fic_scale` with
`fic_scale = 100`, which puts the free variables at order one. Every penalty and
bound below is expressed in those same scaled units, so the weights mean the same
thing at any node.

**A smooth objective.** The quantity minimised is the sum of squared share
differences. L-BFGS-B assumes a smooth objective, and an absolute difference is
kinked exactly at the solution, which stalls the line search. The reported
diagnostic is still the L1 sum, so the numbers stay readable as "total share
error".

**Explicit tolerances.** `ftol`, `xtol` and `gtol` are set separately and
directly. Passing scipy's single `tol` to L-BFGS-B sets BOTH `ftol` and `gtol`,
and a `gtol` loose enough to be a sensible function tolerance is satisfied at the
starting point by gradients this small — the optimizer then returns without
moving.

**Gauss-Newton, not quasi-Newton.** `solver='least_squares'` (the default) hands
scipy's `least_squares` (trust-region reflective) the VECTOR of share residuals
rather than their squared sum. Both solvers pay the same price for derivatives —
`n + 1` evaluations per step for `n` free technologies, by finite differences —
but a gradient is `n` numbers while a Jacobian is `m x n`, and for a
sum-of-squares objective that is enough to take a Gauss-Newton step, which
converges in a handful of iterations where L-BFGS-B needs tens. Measured across
twelve residential nodes (13 and 6 technologies, 23 annual years), that was 2.4-3.4x
faster at every node with the fit equal or better at eleven of them (the twelfth
0.004 worse on an L1 of 1.1). `ridge` and `smooth` become extra residual rows
(`sqrt(ridge) * z`, `sqrt(smooth) * (z - anchor)`), so the minimised quantity is
identical. `solver='lbfgsb'` is the previous behaviour.

**Only responsive technologies are fitted.** Removed from the free variables:
the base year (all market shares are exogenous there), technologies outside their
available/unavailable window, and any technology whose objective response to a
scale-aware two-sided FIC probe is numerically zero.


The answer is not unique, and what to do about it
-------------------------------------------------

Wherever the competition saturates — one technology taking essentially all of the
new share — a wide range of FIC vectors produce exactly the same shares. Adding a
constant across a wide window can leave the objective unchanged to seven
significant figures. Nothing in the share objective picks a point on that
plateau, and an unpenalised fit lands somewhere arbitrary on it, with a series
that can swing by a hundred or more between adjacent years.

`ridge` adds `ridge * sum(z ** 2)`: a preference for the smallest FICs that fit.
With `anchor` on (the default), the level is set after the fit instead (see
below), so `ridge` mostly matters where the fit is saturated.

`smooth` adds `smooth * sum((z_year - z_neighbour) ** 2)`: a preference against
year-to-year movement, which pins down the arbitrary PATH. `smooth_passes`
sweeps the year range more than once, so each year is anchored to both its
neighbours rather than only the one before it.

**`ridge` is not a portable constant — scale it to the node.** Its marginal cost
grows linearly in the FIC while the share error it can buy back is bounded by the
squared residual, so it caps the fitted FICs at whatever magnitude the crossover
happens to fall at. Where a node's counterfactual asks a technology to fall to a
fraction of a percent, suppressing it takes a very large cost penalty, and a
ridge weight that was almost free elsewhere becomes the binding constraint.
Compare two nodes, same weight:

    node                                   ridge     fit L1    max |FIC|
    14 techs, mild counterfactual            0        3.401       145
                                           1e-4       3.047        83
    13 techs, one tech pushed to 0.003       0        1.706      4139
                                           1e-5       2.568       702
                                           1e-4       5.113       467

At the first node `ridge=1e-4` improves the fit AND halves the magnitudes. At the
second it triples the error, because the fit needs FICs near 2000 and the penalty
overtakes the objective in the low hundreds. Budget one fit at `ridge=0` to see
which regime a node is in. Where the aim is a steady series rather than small
numbers, prefer `smooth`, which penalises movement and is indifferent to level.


The level of the FICs
---------------------

The choice rule weights each technology by `T(L) ** -v`, where `L` is its
competition LCC and `T` is the transform in `allocation_utils._stable_transform`
(softplus for positive costs). Shares depend only on ratios of `T(L)`, so
multiplying every `T(L)` at a node by the same `lambda` leaves them unchanged
(tested to 2e-13 over 2,000 random nodes); adding the same constant to every `L`
does not. Each fitted year therefore has a one-dimensional family of FIC sets
with identical shares, along a multiplicative direction, and the fit lands on
one of them by accident. Ontario commercial gas furnaces came out at about -50
(2020 C$), which put competition LCCs at 10 to 20 against financial LCCs of 70
to 85 and made projections about six times as sensitive to cost changes as the
financial costs imply.

`anchor=True` (the default) sets that level after each year's fit:

1. Before fitting, the technologies are ranked by average counterfactual share
   over `anchor_window` (2017-2023, the FIC extension's window; the pandemic
   years are left out at travel-mode nodes). The first in that order is the
   node's anchor.
2. Each year is fitted as before.
3. After the solve, every competing technology's `T(L)` is multiplied by
   `lambda = T(L_anchor - its FIC effect) / T(L_anchor)`, and its FIC moved by
   the matching change in `L`. The anchor's FIC becomes 0 and the shares stay
   as they were. `lambda` is bounded so no technology falls below `T(-500)`,
   the transform's floor.
4. The L1 error is scored again. At a retrofit node the rescale is not exact:
   existing stock competes on `calc_lcc_retrofit`, with no upfront cost, so the
   same FIC change moves its cost by more or less than `lambda`. Where the L1
   moves by more than `anchor_polish_tol` (0.001), a `least_squares` polish
   starts from the rescaled FICs with the anchor held at 0. That works because
   the solve starts beside the answer, with the level already set.
5. All this happens inside the year loop, before the next year is fitted,
   because retrofits change the stock passed on. Smoothing sweeps rescale and
   polish each year as they re-solve it.
6. Guard: a technology whose competition LCC without its FIC is below
   `anchor_guard` (half) of its financial LCC (cogeneration with electricity
   revenue, for example) is passed over for the next in the ranking, and the
   year records it.
7. Each year's result records the anchor, `lambda`, the L1 before the rescale
   (`end_unanchored`), after it (`end_rescaled`), and whether a polish ran.

Historical fits do not change; projections become less sensitive to cost
changes. `anchor=False` keeps the unanchored fit.

This replaces `pin_reference`, which held one technology at `fic = 0` during the
fit and fitted badly, inflating the largest FICs several-fold. It pinned the
base-year leader in every year, even where that technology's later targets were
small or 0; `_analytic_seed` then inverted against a badly conditioned
reference, or returned zeros where the reference's target was 0; zero-target
suppression skipped the pinned technology; and pushing the pinned technology
down took costs deep into the flat negative branch of `T`. Anchoring after the
fit avoids all four: the fit is free, and the level moves only along the
direction that leaves shares unchanged.


Zero-target technologies
------------------------

A logit hands every competing technology a strictly positive share, so a
counterfactual share of exactly zero is only reachable as the FIC goes to
infinity — and the objective keeps improving, by less and less, the further out
the solver walks. Carrying those technologies as free variables sends the
optimizer chasing that limit, produces implausible FICs, and is where most of the
run time goes at a node with many of them.

`zero_targets='freeze'` (the default) instead suppresses each one analytically,
aiming the same closed-form inversion at `suppress_floor` rather than at zero,
and then holds it fixed. The technology is pushed to a negligible share, the FIC
that does it stays a sane number, and the solver spends its evaluations on
technologies whose targets it can actually hit. The same floor guards the seed,
so a target of zero never becomes a division by zero.

`target_floor` is a blunter alternative: clip the targets themselves away from
exactly 0. Prefer marking such technologies unavailable in the model description
where that is what is meant.


Run time
--------

Wall time is evaluations times the cost of one evaluation (6-10 ms at a
13-technology node; `get_param` is about two thirds of it). Three things set the
evaluation count: the solver (above), the tolerances, and — for the lifetime
search — how many full fits the ladder runs. At a residential heating node with
23 annual years the default L-BFGS-B fit took ~7,200 evaluations; `least_squares`
at the same tolerances ~2,700; `least_squares` at the fast-search tolerances
~1,600.

`skip_retrofits`: `calc_retrofits` is roughly 40% of an objective evaluation.
It is gated by `retrofit_existing_max`, and where that is 0 for every
technology in every year the competition runs and returns nothing, so
skipping it changes no result and saves 35-45%. `'auto'`, the default, checks
that and skips only where it is safe. Note this changes what is being modelled
during the search rather than how the solver searches, which is why it is
guarded.

`fast_search` (lifetime search only): the ladder has to RANK lifetimes, not
deliver FICs, so by default every search fit runs at loosened tolerances
(`FAST_SEARCH_TOLERANCES`) while the final fit uses exactly the arguments you
passed. Measured, that picked the same lifetime and reached the same or a
better final error in a third of the time. Nodes are independent of each
other: `run_stage1_nodes_parallel` fits several at once, one subprocess each.


Pandemic years at travel-mode nodes
-----------------------------------

Passenger travel fell so far in 2020 and 2021 that at travel-mode nodes (mode
choice, and the bus nodes below transit) the fit has little or nothing to work
with: where no technology needs new stock, no FIC moves the competition, and
the year came out with FICs of exactly 0 between large values either side
(Ontario urban transit: 22 million, 0, 43 million). At those nodes the fit
holds the FICs of the year before 2020 through 2020 and 2021 instead of fitting
them (`pandemic_years`, `travel_mode_nodes`; see `Calibration/pandemic_years.py`).
The held years are still run and scored, so stock carries through them and
their L1 error is reported as usual.


What a FIC cannot fix
---------------------

The objective targets `market_share_total`, which includes surviving vintage
stock, while a FIC only moves `market_share_new`. Once a technology's new share
has been driven near zero, what remains is its own past purchases decaying at its
lifetime, and no FIC reaches them. A technology sitting persistently above a
falling counterfactual, with a large FIC already applied, is usually showing
stock rather than a failure of the fit.

That is the gap `optimize_total_market_share_fic_lifetime` exists to close: it searches
for a shorter lifetime, which is the retirement lever. Note that lifetime has two
effects, both pushing share down — it sets the retirement rate, and where
`capital_recovery` is not defined at the technology it is also the payback period
in the capital recovery factor, so a shorter lifetime raises annualised capital
cost. The FIC fit absorbs part of that second effect, so a fitted lifetime is not
a pure retirement statement.

Two things no fit can fix at all, and worth checking when a residual will not
close: a counterfactual that assigns share to a technology the model has already
retired through its availability window, and a counterfactual that asks a
technology to grow while the technologies it would grow out of are unavailable.
Both are model-description problems, and the roster printed by the lifetime
search names the technologies where they show up.


Using it
--------

    from CIMS.calibration.Calibration.Optimization.optimize_ms import (
        optimize_total_market_share_fic, optimize_total_market_share_fic_lifetime)

    # FICs only, smallest that fit
    res = optimize_total_market_share_fic(model, node, ridge=1e-5)
    total_error = sum(r['end'] for r in res.values())

    # FICs and lifetimes, with a figure at every step
    res = optimize_total_market_share_fic_lifetime(model, node, ridge=1e-5, plot=True)
    res['lifetimes']       # tech -> fitted lifetime
    res['changed']         # only the technologies that were shortened
    res['rosters']         # what was considered at each pass, and why not

Both functions mutate `model` in place, so re-load it between runs that are meant
to be compared. Per-year solver output goes to `logFile`, not to the console;
`verbose` controls the progress summary.
"""

import os
import warnings

import numpy as np
import scipy.optimize as SO
from contextlib import contextmanager, redirect_stdout, redirect_stderr

from CIMS.utils.parameter import list as PARAM

import CIMS.calibration.Calibration.Data.node_info as node_info
from CIMS.calibration.Calibration.Optimization._objectiveFunctions import make_objective_localNode
from CIMS.calibration.Calibration.CIMS_Functions.set_param_calibration import set_param_calibration
from CIMS.calibration.Calibration.pandemic_years import (
    PANDEMIC_YEARS, TRAVEL_MODE_NODES, pandemic_years_for)

DEAD_TECH_PROBE = 10.0      # FIC perturbation used to detect non-responding techs
DEAD_TECH_TOL = 1e-12       # objective change below this counts as no response
SLOPE_PROBE = 100.0         # FIC perturbation used to measure d(lcc)/d(fic)
SEED_FLOOR = 1e-4           # smallest target share the analytic seed will aim at
SEED_CLIP = 5000.0          # cap on the magnitude of a seeded FIC


def _no_retrofits(model, node, year, stock_existing):
    """Stand-in for `calc_retrofits`: no retrofit competition happens."""
    return stock_existing, {}, {}


def _retrofits_are_active(model, node, all_techs, all_years):
    """
    Whether retrofits can actually do anything at this node.

    `calc_retrofits` is gated by `retrofit_existing_max` — the share of a
    technology's existing stock that may be retrofitted away. Where that is 0 for
    every technology in every year, the retrofit competition runs and returns
    nothing, so skipping it changes no result.
    """
    for tech in all_techs:
        for year in all_years:
            try:
                limit = model.get_param(PARAM.retrofit_existing_max, node, year, tech=tech)
            except Exception:
                return True                   # cannot tell — assume they matter
            if limit:
                return True
    return False


@contextmanager
def _retrofits_disabled(enabled):
    """
    Temporarily replace `calc_retrofits` inside the stock allocation module.

    `stock_allocation.py` does `from .retrofits import calc_retrofits`, so the
    name has to be patched in that module's namespace rather than in
    `retrofits`. Restored on exit, including on error.
    """
    if not enabled:
        yield
        return

    from CIMS.stock_allocation import stock_allocation as _sa
    original = _sa.calc_retrofits
    _sa.calc_retrofits = _no_retrofits
    try:
        yield
    finally:
        _sa.calc_retrofits = original


def _competing_techs(model, node, year, all_techs):
    """Technologies inside their available/unavailable window in `year`."""
    base = str(model.base_year)
    live = []
    for tech in all_techs:
        try:
            avail = model.get_param(PARAM.available, node, base, tech=tech)
            unavail = model.get_param(PARAM.unavailable, node, base, tech=tech)
        except Exception:
            live.append(tech)
            continue
        if avail is None or unavail is None or avail <= int(year) < unavail:
            live.append(tech)
    return live


def _probe_magnitude(model, node, year, all_techs, live, apply):
    """
    FIC perturbation large enough to reorder the competition.

    Market share depends on the SPREAD of competition lifecycle costs, so a
    probe has to be able to cross that spread to tell whether a technology can
    respond at all. Scaled by the measured `d(lcc)/d(fic)` and floored at
    `DEAD_TECH_PROBE`.
    """
    costs = []
    for tech in live:
        value = model.get_param(PARAM.lcc_competition, node, year, tech=tech)
        if value is not None:
            costs.append(float(value))
    if len(costs) < 2:
        return DEAD_TECH_PROBE

    spread = max(costs) - min(costs)
    idx = all_techs.index(live[0]) if live else 0
    slope = _lcc_slope(model, node, year, all_techs, idx, apply)
    if not slope:
        slope = 1.0
    return max(DEAD_TECH_PROBE, 2.0 * spread / abs(slope))


def _lcc_slope(model, node, year, all_techs, probe_idx, apply):
    """
    Measure d(lcc_competition)/d(fic) numerically for one technology.

    FIC enters competition annual cost as `(fom + fic + dic) / output`, so the
    slope is 1/output — constant across technologies at a node, but measured
    rather than assumed. Returns None if the response is not usable.
    """
    tech = all_techs[probe_idx]
    before = model.get_param(PARAM.lcc_competition, node, year, tech=tech)
    probe = np.zeros(len(all_techs))
    probe[probe_idx] = SLOPE_PROBE
    apply(probe)
    after = model.get_param(PARAM.lcc_competition, node, year, tech=tech)
    apply(np.zeros(len(all_techs)))
    if before is None or after is None:
        return None
    slope = (after - before) / SLOPE_PROBE
    return slope if abs(slope) > 1e-9 else None


def _anchor_order(model, node, all_techs, years, counterfactual, window, skip=()):
    """
    Technology indices in the order they are tried as the anchor: largest
    average counterfactual share over `window` (the FIC extension's window,
    2017-2023 by default) first.

    Years in `skip` are left out (the pandemic years at a travel-mode node).
    Where no year falls in the window, every year in `years` is used.
    """
    in_window = [y for y in years
                 if window[0] <= int(y) <= window[1] and int(y) not in skip]
    use = in_window or [y for y in years if int(y) not in skip] or list(years)
    average = []
    for tech in all_techs:
        values = []
        for y in use:
            try:
                v = model.get_param(counterfactual, node, year=y, tech=tech)
            except Exception:
                v = None
            if v is not None:
                values.append(float(v))
        average.append(float(np.mean(values)) if values else 0.0)
    return sorted(range(len(all_techs)), key=lambda i: -average[i])


def _transform(lcc):
    """CIMS's choice-rule transform, T in `weight = T(lcc_competition) ** -v`."""
    from CIMS.stock_allocation.allocation_utils import _stable_transform
    return float(_stable_transform(float(lcc)))


def _transform_inverse(value):
    """
    Inverse of `_transform` (`allocation_utils._stable_transform`).

    T is the identity above 20, softplus on [0, 20], and
    (0.7495 + softplus(-x)) ** -1 below 0, so its inverse is taken branch by
    branch. T is continuous to within 2e-9 at 20 and 3e-5 at 0, where the
    branches meet.
    """
    value = float(value)
    if value > 20.0:
        return value
    if value >= np.log(2.0):
        return float(np.log(np.expm1(value)))
    return float(-np.log(np.expm1(1.0 / value - 0.7495)))


# T at the transform's floor: below an lcc of -500 the weight stops changing.
TRANSFORM_FLOOR = None


def _transform_floor():
    global TRANSFORM_FLOOR
    if TRANSFORM_FLOOR is None:
        TRANSFORM_FLOOR = _transform(-500.0)
    return TRANSFORM_FLOOR


def _rescale_to_anchor(model, node, year, all_techs, vec, order, live_idx,
                       apply, unit, outputs, guard):
    """
    Rescale a year's fitted FICs so the anchor technology's FIC is 0 without
    changing the new-stock competition.

    A technology's weight is T(L) ** -v, with L its competition LCC, so shares
    depend only on ratios of T(L): multiplying every T(L) at the node by the
    same lambda leaves them unchanged. With the anchor `a` and its competition
    LCC without its FIC `L_a0`, lambda = T(L_a0) / T(L_a), and each competing
    technology moves to L' = T^-1(lambda * T(L)), with its FIC changed by
    (L' - L) / (dL/dFIC). The anchor lands at L_a0, so its FIC is 0.

    The anchor is the first technology in `order` that competes this year and
    whose LCC without its FIC is at least `guard` times its financial LCC. A
    technology that fails that test (cogeneration with electricity revenue,
    say) is skipped, and the next one tried. lambda is bounded so no technology
    falls below T(-500), the transform's floor; where the bound binds, the
    anchor's FIC is left above 0 and the year says so.

    `vec` is in solver units (raw FIC / `unit`). Returns the rescaled vector
    (a copy) and a dict: 'anchor' (name, or None where no technology passed),
    'anchor_lambda', 'anchor_skipped' (technologies the guard passed over),
    'anchor_clipped', and 'note'.
    """
    vec = np.asarray(vec, dtype=float)
    info = {'anchor': None, 'anchor_lambda': None, 'anchor_skipped': [],
            'anchor_clipped': False, 'note': ''}
    if not live_idx:
        info['note'] = 'no anchor: no technology competes'
        return vec.copy(), info

    apply(vec)
    lcc = {i: model.get_param(PARAM.lcc_competition, node, year, tech=all_techs[i])
           for i in live_idx}
    live_idx = [i for i in live_idx if lcc[i] is not None]
    if not live_idx:
        info['note'] = 'no anchor: no competition LCCs'
        return vec.copy(), info

    # d(lcc)/d(fic) is 1/output in raw FIC. Measure it once, at one technology,
    # and carry it to the others through their outputs and solver units.
    probe_i = live_idx[0]
    probe = vec.copy()
    probe[probe_i] += SLOPE_PROBE
    apply(probe)
    moved = model.get_param(PARAM.lcc_competition, node, year, tech=all_techs[probe_i])
    apply(vec)
    measured = (moved - lcc[probe_i]) / SLOPE_PROBE if moved is not None else 0.0
    if abs(measured) < 1e-12:
        info['note'] = 'no anchor: the competition LCC does not respond to the FIC'
        return vec.copy(), info
    per_output = measured * outputs[probe_i] / unit[probe_i]
    slope = {i: per_output * unit[i] / outputs[i] for i in live_idx}

    anchor = None
    for i in order:
        if i not in lcc or lcc[i] is None or i not in slope:
            continue
        without_fic = lcc[i] - vec[i] * slope[i]
        try:
            financial = model.get_param(PARAM.lcc_financial, node, year, tech=all_techs[i])
        except Exception:
            financial = None
        if financial is None or financial <= 0 or without_fic < guard * financial:
            info['anchor_skipped'].append(all_techs[i])
            continue
        anchor = i
        break
    if anchor is None:
        info['note'] = ('no anchor: no competing technology has a competition LCC '
                        f'without its FIC of at least {guard:g} times its financial LCC '
                        f"(tried {', '.join(info['anchor_skipped']) or 'none'}); FICs left unanchored")
        return vec.copy(), info

    t_now = {i: _transform(lcc[i]) for i in live_idx}
    lam = _transform(lcc[anchor] - vec[anchor] * slope[anchor]) / t_now[anchor]
    lam_min = _transform_floor() / min(t_now.values())
    if lam < lam_min:
        lam = lam_min
        info['anchor_clipped'] = True

    out = vec.copy()
    for i in live_idx:
        moved_lcc = _transform_inverse(lam * t_now[i])
        out[i] = vec[i] + (moved_lcc - lcc[i]) / slope[i]
    if not info['anchor_clipped']:
        out[anchor] = 0.0
    info.update(anchor=all_techs[anchor], anchor_lambda=float(lam))
    if info['anchor_clipped']:
        info['note'] = (f"anchor {all_techs[anchor]}: rescale bounded so no technology "
                        f"falls below the transform's floor; its FIC is not 0")
    return out, info


def _analytic_seed(model, node, year, all_techs, targets, free_idx, apply):
    """
    Invert the market-share logit to get a starting FIC vector.

    For a tech-compete node the new market share of technology i is
    proportional to `softplus(lcc_competition_i) ** -v`, so matching a target
    share relative to the reference technology requires

        lcc_i = lcc_ref * (target_i / target_ref) ** (-1 / v)

    Falls back to zeros if heterogeneity, the lifecycle costs, or the FIC slope
    cannot be read.
    """
    n_all = len(all_techs)
    seed = np.zeros(n_all)
    if not free_idx:
        return seed

    try:
        v = float(model.get_param(PARAM.heterogeneity, node, year))
    except (TypeError, ValueError):
        return seed
    if not v:
        return seed

    slope = _lcc_slope(model, node, year, all_techs, free_idx[0], apply)
    if slope is None:
        return seed

    lcc = {}
    for i in range(n_all):
        lcc[i] = model.get_param(PARAM.lcc_competition, node, year, tech=all_techs[i])

    ref = int(np.argmax(targets))
    if lcc.get(ref) is None or targets[ref] <= 0:
        return seed

    for i in free_idx:
        if i == ref or lcc.get(i) is None:
            continue
        wanted = lcc[ref] * (max(targets[i], SEED_FLOOR) / targets[ref]) ** (-1.0 / v)
        seed[i] = float(np.clip((wanted - lcc[i]) / slope, -SEED_CLIP, SEED_CLIP))

    return seed


class PolicyDrivenShareWarning(UserWarning):
    """A fitted FIC looks like it is standing in for a policy (see `_policy_driven`)."""


class FitResult(dict):
    """
    What `optimize_total_market_share_fic` returns: a dict keyed by year, as
    before, with the policy-driven technology check attached as
    `.policy_driven` (a list of dicts, empty when nothing was flagged or the
    check was off).
    """
    policy_driven = ()


def _policy_driven(model, node, fit, share_max, fic_ratio):
    """
    Technologies whose fitted FIC looks like it stands in for a policy.

    A technology is flagged when both hold:
      (a) in some fitted year its FIC lowers its competition LCC by more than
          `fic_ratio` times its own annualized capital cost
          (`financial_cost_upfront`, or its financial LCC where that cannot be
          read): a FIC that large, of the sign that buys share, and
      (b) its counterfactual share is under `share_max` in every fitted year.

    Hydrogen buses are the case this was written for: demonstration fleets at
    0.02 to 0.04% of sales, with financial costs 3 to 4 times diesel. The fit
    reproduces those shares with FICs of about -400,000 a bus a year; carried
    forward, they make the competition cost negative and the buses take every
    new sale from 2040. A share like that comes from a policy or a program, not
    from costs, so it should not be fitted from costs.
    """
    years = [y for y, r in fit.items() if r['free'] or r['held_from']]
    if not years:
        return []
    techs = list(fit[years[0]]['targets'])
    flagged = []
    for tech in techs:
        targets = [fit[y]['targets'][tech] for y in years]
        if max(targets) >= share_max:
            continue
        worst = None
        for y in years:
            per_output = fit[y]['fics_per_output'][tech]
            if per_output >= 0:
                continue
            cost, basis = _own_cost(model, node, y, tech)
            if cost is None:
                continue
            ratio = -per_output / cost
            if ratio > fic_ratio and (worst is None or ratio > worst['ratio']):
                worst = {'year': y, 'ratio': float(ratio), 'fic_per_output': float(per_output),
                         'cost': float(cost), 'cost_basis': basis}
        if worst:
            flagged.append({'node': node, 'tech': tech, 'max_share': float(max(targets)), **worst})
    return flagged


def _own_cost(model, node, year, tech):
    """A technology's annualized capital cost, or its financial LCC where that
    cannot be read: (value, which one), or (None, None)."""
    for param, basis in ((PARAM.financial_cost_upfront, 'annualized capital cost'),
                         (PARAM.lcc_financial, 'financial LCC')):
        try:
            value = model.get_param(param, node, year, tech=tech)
        except Exception:
            value = None
        if value is not None and value > 0:
            return float(value), basis
    return None, None


def _policy_driven_message(row):
    return (f"{row['node']}: {row['tech']} holds at most {row['max_share']:.3%} of the "
            f"node in any fitted year, and its fitted FIC lowers its "
            f"competition LCC by {row['ratio']:.1f} times its {row['cost_basis']} "
            f"({row['year']}: {row['fic_per_output']:,.0f} against {row['cost']:,.0f}). "
            f"Consider whether its historical market shares should be set by a policy, "
            f"to avoid including it in the FIC fit.")


def optimize_total_market_share_fic(
        model,
        nodeName,
        fic_scale=100.0,
        fic_min=None,
        start='analytic',
        smooth=0.0,
        smooth_passes=1,
        restarts=0,
        target_floor=None,
        zero_targets='freeze',
        suppress_floor=1e-4,
        skip_retrofits='auto',
        ridge=0.0,
        anchor=True,
        anchor_window=(2017, 2023),
        anchor_guard=0.5,
        anchor_polish_tol=1e-3,
        solver='least_squares',
        ftol=1e-10,
        xtol=1e-10,
        gtol=1e-7,
        maxiter=5000,
        maxfun=20000,
        skip_base_year=True,
        seed=0,
        logFile="log_optimize_total_market_share_fic.log",
        verbose=True,
        objective_counterFactual='calibration_market_share_total',
        objective_estimate=PARAM.market_share_total,
        scale_by_output=False,
        travel_mode_nodes=TRAVEL_MODE_NODES,
        pandemic_years=PANDEMIC_YEARS,
        policy_warning=True,
        policy_share_max=0.001,
        policy_fic_ratio=1.0):
    """
    Calibrate FICs so modelled market shares match the calibration counterfactual.

    Parameters
    ----------
    objective_counterFactual : str
        The calibration-input key holding the target series, e.g.
        `'calibration_market_share_total'` (default) or
        `'calibration_market_share_new'`.
    objective_estimate : str
        The model parameter compared against it, e.g. `PARAM.market_share_total`
        (default) or `PARAM.market_share_new`. Change this alongside
        `objective_counterFactual` — the two have to describe the same quantity,
        or the fit is scored against a mismatched pair. See
        `optimize_new_market_share_fic` below for the new-share pairing.
    start : {'analytic', 'zero'}
        Where each year's optimization starts. 'analytic' (default) inverts the
        market share logit for that year's costs and targets. 'zero' starts every
        FIC at 0 and is kept only as an unseeded baseline for diagnostics. For a
        guard against a poor seed in some year, use `restarts` rather than a
        start carried over from the previous year (see the module docstring).
    smooth : float
        Weight on a penalty against year-to-year FIC movement, added to the
        squared share error as `smooth * sum((z_year - z_neighbour) ** 2)` with
        `z = fic / fic_scale`. 0 disables it. Because the share objective is
        flat over wide regions of FIC space, this buys a far steadier FIC series
        for very little fit — see the table in the module docstring.
    smooth_passes : int
        How many times to sweep the whole year range. The first sweep can only
        anchor a year to the year before it; later sweeps anchor to both
        neighbours, which is what keeps the series from drifting forward.
        Pointless when `smooth` is 0.
    zero_targets : {'freeze', 'free', 'drop'}
        How to treat technologies whose counterfactual share is zero. A logit
        gives every competing technology a strictly positive share, so a zero
        target is only approachable as FIC goes to infinity — carrying those
        technologies as free variables makes the optimizer chase that limit and
        is where most of the run time goes at a node with many of them.
        'freeze' (default) suppresses them once, analytically, aiming at
        `suppress_floor`, then holds them fixed. 'free' optimizes them like any
        other technology. 'drop' leaves their FIC at 0.
    suppress_floor : float
        Share the analytic suppression aims a zero-target technology at.
    skip_retrofits : {'auto', True, False}
        Replace `calc_retrofits` with a no-op for the duration of the fit.
        Retrofits are about 40% of an objective evaluation, so this is the
        largest single saving available in the inner loop — but it changes the
        model rather than the solver, and FICs fitted without retrofits would
        not reproduce a run that has them.

        'auto' (the default) skips them only where they cannot do anything:
        `calc_retrofits` is gated by `retrofit_existing_max`, and where that is 0
        for every technology in every year the competition runs and returns
        nothing, so the fit is bit-identical and 35-45% faster. Where the limit is
        non-zero, 'auto' keeps retrofits and says so, because skipping would then
        change the answer rather than just the run time. `True` forces the skip
        regardless; `False` always keeps them.
    ridge : float
        Weight on `ridge * sum(z ** 2)`, z = fic / fic_scale — a preference for
        the smallest FICs that fit. The share objective says nothing about FIC
        magnitude and is flat over wide regions. With `anchor` on, the level is
        set after the fit instead, so this matters mostly where shares saturate.
        NOT a portable constant: it caps
        the fitted FICs at the magnitude where its marginal cost overtakes the
        share error, which at a node needing large FICs can dominate the fit
        entirely. See the module docstring for measured values and how to check
        which regime a node is in.
    anchor : bool
        After each year's fit, rescale its FICs so the anchor technology's FIC
        is 0 without changing the shares (see "The level of the FICs" in the
        module docstring). Default True; False keeps the unanchored fit.
    anchor_window : (int, int)
        Years over which the anchor ranking averages counterfactual shares.
        Default 2017-2023, the FIC extension's window.
    anchor_guard : float
        A technology whose competition LCC without its FIC is below this
        fraction of its financial LCC is not used as the anchor; the next one
        in the ranking is. Default 0.5.
    anchor_polish_tol : float
        Where the rescale moves a year's L1 by more than this (at retrofit
        nodes, where it is not exact), a `least_squares` polish runs from the
        rescaled FICs with the anchor held at 0. Default 0.001.
    solver : {'least_squares', 'lbfgsb'}
        'least_squares' (default) minimises the residual vector with scipy's
        `least_squares` (method 'trf', bounded). 'lbfgsb' minimises the squared
        sum with L-BFGS-B, the previous behaviour. See the module docstring for
        why the first needs a third of the evaluations.
    ftol, xtol, gtol : float
        Termination tolerances, passed straight through. L-BFGS-B has no `xtol`
        and ignores it. Keep these tight when the FICs are the deliverable:
        at loose values `least_squares` can accept the analytic seed outright
        (gtol met after two evaluations), which is fine for ranking lifetimes
        and costs ~0.01 L1 per year in an answer.
    maxiter, maxfun : int
        Iteration and evaluation caps. `least_squares` has only an evaluation
        cap (`max_nfev`), which counts residual calls, not Jacobian columns.
    scale_by_output : bool
        Fit each technology's FIC divided by its `output` instead of the raw FIC.
        FIC enters competition cost as `fic / output`, so a raw-FIC fit assumes
        output ~1: at a node where output is large (e.g. Mode.Urban, 20,683) the
        FICs it needs are ~1e7-1e8, far past `SEED_CLIP` and `fic_scale`, and the
        solver sees no usable gradient, so it stops at the clipped seed. Where
        outputs differ between technologies, one measured d(lcc)/d(fic) is also
        wrong for some of them. With this on, the solver variable is in
        lifecycle-cost units for every technology, so `fic_scale`, `SEED_CLIP`,
        `fic_min`, `ridge` and `smooth` are all in cost units too. FICs applied to
        the model, and reported under 'fics', are still raw FICs. Identical to
        the default wherever every output is 1.
    travel_mode_nodes : str
        Regular expression matched against `nodeName`; see `pandemic_years`.
        Default `pandemic_years.TRAVEL_MODE_NODES` (mode choice and the bus
        nodes). '' turns the exception off.
    pandemic_years : sequence of int
        Years not fitted at a travel-mode node: each holds the FICs of the year
        before it (the raw FICs, carried from 2019 through 2020 and 2021 by
        default), then runs and is scored as usual. `()` fits every year.
    policy_warning : bool
        After the fit, warn (`PolicyDrivenShareWarning`, and a line in
        `logFile`) about technologies whose share looks set by a policy rather
        than by costs: a historical share under `policy_share_max` (0.1%) in
        every fitted year, and in some year a fitted FIC that lowers its
        competition LCC by more than `policy_fic_ratio` (1) times its own
        annualized capital cost (`financial_cost_upfront`). The warning asks the user to consider whether its historical
        market shares should be set by a policy, to avoid including it in the
        FIC fit. Default True.
    policy_share_max, policy_fic_ratio : float
        The two thresholds above.

    Returns
    -------
    FitResult : a dict keyed by year, with the technologies the policy check
    flagged as `.policy_driven`. Each year's entry holds
        'start'   – L1 market-share error before optimization
        'end'     – L1 market-share error after optimization
        'fics'    – {tech: fic} applied to the model
        'fics_per_output' – {tech: fic / output}, the FIC's effect on
                    competition cost per unit of service
        'free'    – technologies that were optimized in that year
        'held_from' – the year whose FICs a pandemic year held (None when the
                    year was fitted)
        'anchor'  – the anchor technology (None when the year was not anchored)
        'anchor_lambda' – the factor every T(L) was multiplied by
        'anchor_skipped' – technologies the guard passed over as anchor
        'end_unanchored', 'end_rescaled' – L1 after the solve, and after
                    the rescale (before any polish)
        'polished' – whether a polish ran after the rescale
        'result'  – the scipy OptimizeResult, normalised across solvers:
                    `fun` is the minimised sum of squares (penalties included),
                    `nfev` the number of objective evaluations the solve
                    actually made (finite differences included), `nit` the
                    solver's iteration count, `message` its termination text.
                    The raw attributes stay on the object.
    """
    if solver not in ('least_squares', 'lbfgsb'):
        raise ValueError(f"solver must be 'least_squares' or 'lbfgsb', got {solver!r}")
    all_techs = node_info.list_techs(model.graph, nodeName)
    all_years = node_info.list_years(model.graph, nodeName)
    rng = np.random.default_rng(seed)
    n_all = len(all_techs)

    if start not in ('analytic', 'zero'):
        raise ValueError(f"start must be 'analytic' or 'zero', got {start!r}")

    out = {}
    responsive_cache = {}

    fit_years = [y for y in all_years
                 if not (skip_base_year and int(y) == model.base_year)]
    held_years = pandemic_years_for(nodeName, travel_mode_nodes, pandemic_years)
    anchor_order = (_anchor_order(model, nodeName, all_techs, fit_years,
                                  objective_counterFactual, anchor_window, held_years)
                    if anchor else [])
    no_anchor = {'anchor': None, 'anchor_lambda': None, 'anchor_skipped': [],
                 'anchor_clipped': False, 'note': '',
                 'end_unanchored': None, 'end_rescaled': None, 'polished': False}
    # FIC path being solved for, {year: full-length FIC vector}. Used as the
    # anchor for the temporal smoothness penalty.
    path = {y: np.zeros(n_all) for y in fit_years}
    solved = set()

    # Each sweep re-solves every year; with smoothing on, later sweeps can also
    # anchor a year to the year that follows it, not just the one before.
    schedule = [(sweep, year)
                for sweep in range(max(1, int(smooth_passes)))
                for year in fit_years]

    if skip_retrofits == 'auto':
        active = _retrofits_are_active(model, nodeName, all_techs, all_years)
        skipping = not active
        if active and verbose:
            print("retrofits kept: retrofit_existing_max is non-zero at this node, "
                  "so skipping them would change the result")
    else:
        skipping = bool(skip_retrofits)

    with open(logFile, 'w', buffering=1) as fh, redirect_stdout(fh), redirect_stderr(fh), \
            _retrofits_disabled(skipping):
        for sweep, year in schedule:

            objective = make_objective_localNode(
                model, nodeName, year, all_techs,
                objective_counterFactual=objective_counterFactual,
                objective_estimate=objective_estimate)

            # Everything below works in solver units; `unit` converts them to raw
            # FIC. With scale_by_output the solver unit is FIC per unit output.
            outputs = np.array([float(model.get_param(PARAM.output, nodeName, year, tech=t) or 1.0)
                                for t in all_techs])
            unit = outputs if scale_by_output else np.ones(n_all)

            def apply(vec):
                """Full-length FIC vector (solver units) -> objective detail dict."""
                return objective(np.asarray(vec, dtype=float) * unit, retAll=True)

            zeros = np.zeros(n_all)
            start_detail = apply(zeros)
            targets = list(start_detail['y'])
            if target_floor is not None:
                targets = [max(t, target_floor) for t in targets]

            def l1(vec):
                d = apply(vec)
                return sum(abs(a - b) for a, b in zip(targets, d['y_est']))

            start_l1 = l1(zeros)

            # ---- pandemic years at travel-mode nodes --------------------------
            # Not fitted: hold the raw FICs of the year before (see the module
            # docstring), then run the year so stock carries through it.
            y_pos = fit_years.index(year)
            if int(year) in held_years and y_pos > 0 and fit_years[y_pos - 1] in out:
                prev = fit_years[y_pos - 1]
                raw = np.array([out[prev]['fics'][t] for t in all_techs])
                vec = raw / unit
                end_detail = apply(vec)
                end_l1 = sum(abs(a - b) for a, b in zip(targets, end_detail['y_est']))
                out[year] = {'start': start_l1, 'end': end_l1,
                             'fics': {all_techs[i]: float(raw[i]) for i in range(n_all)},
                             'fics_per_output': {all_techs[i]: float(raw[i] / outputs[i])
                                                 for i in range(n_all)},
                             'free': [],
                             'held_from': out[prev].get('held_from') or prev,
                             **no_anchor,
                             'targets': {all_techs[i]: float(targets[i])
                                         for i in range(n_all)},
                             'estimates': {all_techs[i]: float(end_detail['y_est'][i])
                                           for i in range(n_all)},
                             'result': None}
                path[year] = vec
                solved.add(year)
                continue

            # ---- choose the free variables ------------------------------------
            # Which technologies can move the objective at all. Cached: this costs
            # one evaluation per technology and does not change between sweeps.
            if year in responsive_cache:
                responsive = responsive_cache[year]
            else:
                live = _competing_techs(model, nodeName, year, all_techs)
                # The probe has to be big enough to move the logit and has to be
                # tried in BOTH directions. A technology sitting at 0% of new
                # share does not react to being made more expensive, and one
                # sitting at 100% with a wide cost margin does not react to a
                # small penalty — a one-sided nudge classifies both as dead, and
                # a technology classified dead keeps fic = 0, which for the
                # saturated one means it keeps winning everything.
                magnitude = _probe_magnitude(model, nodeName, year, all_techs,
                                             live, apply)
                responsive = []
                for i, tech in enumerate(all_techs):
                    if tech not in live:
                        continue
                    moved = False
                    for signed in (magnitude, -magnitude):
                        probe = np.zeros(n_all)
                        probe[i] = signed
                        if abs(apply(probe)['totalDiff']
                               - start_detail['totalDiff']) > DEAD_TECH_TOL:
                            moved = True
                            break
                    if moved:
                        responsive.append(i)
                apply(zeros)
                responsive_cache[year] = responsive

            # Technologies whose counterfactual share is zero cannot be fitted —
            # a logit gives every competing technology a strictly positive share,
            # so the optimizer walks their FIC toward infinity and burns
            # iterations doing it. Suppress them once, analytically, and hold
            # them fixed rather than carrying them as free variables.
            zero_idx = [i for i in responsive if targets[i] <= 0]
            free_idx = [i for i in responsive if targets[i] > 0]
            fixed = np.zeros(n_all)

            # The fallback below keys on `zero_targets` alone, and deliberately
            # does NOT free everything when no responsive technology has a positive
            # target. A year like that is one where the counterfactual says every
            # purchasable technology should have no share; freeing them to avoid an
            # empty optimization lets the optimizer hand one of them 100% of new
            # stock, which then persists for that technology's whole lifetime. Such
            # years are suppressed and skipped instead.
            if zero_targets == 'free':
                free_idx, zero_idx = responsive, []
            if zero_targets == 'freeze' and zero_idx:
                lifted = [max(t, suppress_floor) if i in zero_idx else t
                          for i, t in enumerate(targets)]
                suppression = _analytic_seed(model, nodeName, year, all_techs,
                                             lifted, responsive, apply)
                for i in zero_idx:
                    fixed[i] = suppression[i]
            # zero_targets == 'drop' leaves them at fic = 0

            if not free_idx:
                end_detail = apply(fixed)
                end_l1 = sum(abs(a - b) for a, b in zip(targets, end_detail['y_est']))
                out[year] = {'start': start_l1, 'end': end_l1,
                             'fics': {all_techs[i]: float(fixed[i] * unit[i]) for i in range(n_all)},
                             'fics_per_output': {all_techs[i]: float(fixed[i] * unit[i] / outputs[i])
                                                 for i in range(n_all)},
                             'free': [],
                             'held_from': None,
                             **no_anchor,
                             'targets': {all_techs[i]: float(targets[i])
                                         for i in range(n_all)},
                             'estimates': {all_techs[i]: float(end_detail['y_est'][i])
                                           for i in range(n_all)},
                             'result': None}
                path[year] = fixed
                solved.add(year)
                continue

            # ---- smoothness neighbours ----------------------------------------
            # Neighbouring years' FICs, in scaled units. The previous year is
            # available from this sweep; the following year only once a sweep has
            # already solved it.
            neighbours = []
            if smooth:
                for nb in (y_pos - 1, y_pos + 1):
                    if 0 <= nb < len(fit_years) and fit_years[nb] in solved:
                        neighbours.append(path[fit_years[nb]] / fic_scale)

            lo = -np.inf if fic_min is None else fic_min / fic_scale

            def solve(free, base, starts, use_solver):
                """
                Fit the technologies in `free`, the rest held at `base`.

                Both solvers see the same quantity: the share residuals, plus the
                smoothness and ridge penalties expressed as extra residual rows so
                that sum(residuals ** 2) == sum_sq exactly. Returns the best
                result over `starts` and the full-length vector it gives.
                """
                n_evals = [0]
                lo_arr = np.full(len(free), lo)

                def residuals(z):
                    vec = base.copy()
                    for zi, i in zip(z, free):
                        vec[i] = zi * fic_scale
                    d = apply(vec)
                    n_evals[0] += 1
                    r = [a - b for a, b in zip(targets, d['y_est'])]
                    for nb_vec in neighbours:
                        r.extend(np.sqrt(smooth) * (zi - nb_vec[i])
                                 for zi, i in zip(z, free))
                    if ridge:
                        r.extend(np.sqrt(ridge) * z)
                    return np.asarray(r, dtype=float)

                def sum_sq(z):
                    r = residuals(z)
                    return float(np.dot(r, r))

                best = None
                for z0 in starts:
                    before = n_evals[0]
                    if use_solver == 'lbfgsb':
                        res = SO.minimize(
                            sum_sq, z0, method="L-BFGS-B", bounds=[(lo, None)] * len(free),
                            options={'maxiter': maxiter, 'maxfun': maxfun,
                                     'ftol': ftol, 'gtol': gtol})
                        res.fun = float(res.fun)
                    else:
                        # trf needs a strictly feasible start.
                        z0 = np.asarray(z0, dtype=float)
                        if not np.isinf(lo):
                            z0 = np.maximum(z0, lo_arr + 1e-12)
                        res = SO.least_squares(
                            residuals, z0, method='trf', bounds=(lo_arr, np.inf),
                            ftol=ftol, xtol=xtol, gtol=gtol, max_nfev=maxfun, x_scale=1.0)
                        # Normalise to what the L-BFGS-B result carries: the scalar
                        # objective, and an iteration count. The raw residual vector
                        # and Jacobian count stay available as `residual`/`njev`.
                        res.residual = res.fun
                        res.fun = float(np.dot(res.residual, res.residual))
                        res.nit = int(res.njev)
                    res.nfev = n_evals[0] - before     # true cost, finite differences included
                    res.solver = use_solver
                    if best is None or res.fun < best.fun:
                        best = res
                vec = base.copy()
                for zi, i in zip(best.x, free):
                    vec[i] = zi * fic_scale
                return best, vec

            starts = []
            if start == 'analytic':
                seeded = _analytic_seed(model, nodeName, year, all_techs,
                                        targets, free_idx, apply)
                starts.append(np.array([max(seeded[i] / fic_scale, lo) for i in free_idx]))
            if start == 'zero':
                starts.append(np.zeros(len(free_idx)))
            for _ in range(restarts):
                starts.append(rng.uniform(max(lo, -5.0), 5.0, len(free_idx)))

            best, vec = solve(free_idx, fixed, starts, solver)
            end_l1 = l1(vec)

            # ---- anchor the level ---------------------------------------------
            # Rescale so the anchor technology's FIC is 0, leaving shares as they
            # are (see "The level of the FICs" in the module docstring). Where
            # retrofits make the rescale inexact, polish from the rescaled FICs
            # with the anchor held at 0.
            anchor_info = {**no_anchor, 'end_unanchored': end_l1}
            if anchor:
                live = _competing_techs(model, nodeName, year, all_techs)
                live_idx = [i for i in range(n_all) if all_techs[i] in live]
                rescaled, info = _rescale_to_anchor(
                    model, nodeName, year, all_techs, vec, anchor_order, live_idx,
                    apply, unit, outputs, anchor_guard)
                anchor_info.update(info)
                if info['anchor'] is not None:
                    if fic_min is not None:
                        # The rescale can carry a free FIC below its bound.
                        for i in free_idx:
                            rescaled[i] = max(rescaled[i], fic_min)
                    vec = rescaled
                    end_l1 = l1(vec)
                    anchor_info['end_rescaled'] = end_l1
                    a_idx = all_techs.index(info['anchor'])
                    polish_free = [i for i in free_idx if i != a_idx]
                    if abs(end_l1 - anchor_info['end_unanchored']) > anchor_polish_tol and polish_free:
                        z0 = np.array([vec[i] / fic_scale for i in polish_free])
                        p_best, p_vec = solve(polish_free, vec, [z0], 'least_squares')
                        p_l1 = l1(p_vec)
                        anchor_info['polished'] = True
                        if p_l1 <= end_l1:
                            best, vec, end_l1 = p_best, p_vec, p_l1
                if info['anchor'] is None or info.get('anchor_clipped'):
                    print(f"{year}: {info['note']}")

            # Leave the model holding the result.
            end_detail = apply(vec)
            path[year] = vec
            solved.add(year)

            out[year] = {
                'start': start_l1,
                'end': end_l1,
                'fics': {all_techs[i]: float(vec[i] * unit[i]) for i in range(n_all)},
                'fics_per_output': {all_techs[i]: float(vec[i] * unit[i] / outputs[i])
                                    for i in range(n_all)},
                'free': [all_techs[i] for i in free_idx],
                'held_from': None,
                **anchor_info,
                'targets': {all_techs[i]: float(targets[i]) for i in range(n_all)},
                'estimates': {all_techs[i]: float(end_detail['y_est'][i])
                              for i in range(n_all)},
                'result': best,
            }

    out = FitResult(out)
    if policy_warning:
        out.policy_driven = _policy_driven(model, nodeName, out, policy_share_max,
                                           policy_fic_ratio)
        if out.policy_driven:
            with open(logFile, 'a') as fh:
                for row in out.policy_driven:
                    fh.write(f"WARNING {_policy_driven_message(row)}\n")
        for row in out.policy_driven:
            warnings.warn(_policy_driven_message(row), PolicyDrivenShareWarning, stacklevel=2)

    if verbose:
        print(f"{'year':<6}{'start L1':>10}{'end L1':>10}{'free':>6}")
        for year, r in out.items():
            print(f"{year:<6}{r['start']:>10.4f}{r['end']:>10.4f}{len(r['free']):>6}")
        print(f"{'TOTAL':<6}{sum(r['start'] for r in out.values()):>10.4f}"
              f"{sum(r['end'] for r in out.values()):>10.4f}")
        if anchor:
            used = sorted({r['anchor'] for r in out.values() if r['anchor']})
            fitted = [y for y, r in out.items() if r['free']]
            unanchored = [y for y in fitted if not out[y]['anchor']]
            polished = [y for y, r in out.items() if r['polished']]
            print(f"anchor: {', '.join(used) or 'none'}"
                  f"; polished in {len(polished)} of {len(fitted)} fitted years"
                  + (f"; not anchored in {', '.join(unanchored)}" if unanchored else ''))
        held = [y for y, r in out.items() if r['held_from']]
        if held:
            print(f"held (pandemic years at a travel-mode node): {', '.join(held)}")

    return out


def optimize_new_market_share_fic(
        model,
        nodeName,
        objective_counterFactual='calibration_market_share_new',
        **kwargs):
    """
    Calibrate FICs so modelled NEW market share matches a new-share
    counterfactual, instead of the total-share target `optimize_total_market_share_fic`
    fits by default.

    This is the easier case, not a harder one. The module docstring's "What a
    FIC cannot fix" section explains why a total-share fit can leave a residual:
    the objective there includes surviving vintage stock that no FIC reaches,
    which is what `optimize_total_market_share_fic_lifetime` exists to close with a
    second lever (lifetime). A new-share target has no such gap — FIC is
    exactly the lever that sets `market_share_new` within a single competition
    year, with no vintage stock mixed in — so a plain FIC-only fit here should
    already converge cleanly. There is no `..._new_share_and_lifetimes`
    counterpart: shortening a lifetime changes retirement of EXISTING stock,
    which a new-share objective cannot see at all, so that lever has nothing to
    offer it.

    Thin wrapper: sets `objective_estimate=PARAM.market_share_new` and passes
    everything else straight to `optimize_total_market_share_fic` — see its docstring
    for every other parameter (`ridge`, `anchor`, `smooth`, etc.).

    Parameters
    ----------
    objective_counterFactual : str
        The calibration-input key holding the new-share target series.
        Defaults to `'calibration_market_share_new'`, the naming counterpart of
        `'calibration_market_share_total'`. Pass a different key if your raw
        data was loaded under another name — nothing else has to change.
    **kwargs
        Forwarded to `optimize_total_market_share_fic` (`ridge`, `anchor`,
        `smooth`, `logFile`, `verbose`, and so on).
    """
    return optimize_total_market_share_fic(
        model, nodeName,
        objective_counterFactual=objective_counterFactual,
        objective_estimate=PARAM.market_share_new,
        **kwargs)


# ---------------------------------------------------------------------------
# Lifetime as a second fitted output
# ---------------------------------------------------------------------------

LIFETIME_LADDER = (0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1)

# Tolerances for fits whose only job is to RANK lifetimes. Loose enough to cut
# the evaluations roughly in half, tight enough that the ranking survived at
# every node measured. The final fit never uses these.
FAST_SEARCH_TOLERANCES = {'ftol': 1e-6, 'xtol': 1e-6, 'gtol': 1e-5}


def _set_lifetime(model, node, tech, value, years):
    """Write one lifetime value into every year for `tech`.

    Retirement reads `lifetime` at the VINTAGE year (`_base_stock_retirement` and
    `_purchased_stock_retirement` both look it up at the year the stock was
    bought), so a single per-technology lifetime has to be written to every year
    to behave as one number.
    """
    for year in years:
        set_param_calibration(model, float(value), PARAM.lifetime, node,
                              year=year, tech=tech, save=False)


def _purchasable_years(model, node, years, tech):
    """How many of `years` the technology is inside its availability window."""
    base = str(model.base_year)
    try:
        avail = model.get_param(PARAM.available, node, base, tech=tech)
        unavail = model.get_param(PARAM.unavailable, node, base, tech=tech)
    except Exception:
        return len(years)
    if avail is None or unavail is None:
        return len(years)
    return sum(1 for y in years if avail <= int(y) < unavail)


def _longest_nonrising(values, rise_tol=0.002):
    """
    Longest stretch over which a series never rises, in years.

    Returns (length_in_years, start_index). Flat counts as non-rising, which
    matters: a counterfactual pinned at 0 for the whole period never "declines"
    in a strict sense, yet it is the clearest possible statement that the
    technology should not be gaining share. A strictly-falling test excludes
    exactly the technologies most in need of a shorter lifetime.

    `rise_tol` allows a wiggle of up to half a percentage point year to year, so
    a counterfactual digitised from a chart does not have its run chopped into
    pieces. The stretch as a whole must still end no higher than it started, so
    the tolerance cannot accumulate into a rise.
    """
    if len(values) < 2:
        return len(values), 0
    best_len, best_start = 1, 0
    start = 0
    for i in range(1, len(values) + 1):
        broken = (i == len(values)
                  or values[i] > values[i - 1] + rise_tol
                  or values[i] > values[start] + rise_tol)
        if broken:
            if i - start > best_len:
                best_len, best_start = i - start, start
            start = i
        # a broken run restarts at the year that broke it
    return best_len, best_start


def _lifetime_roster(fit, all_techs, model=None, node=None, lifetimes=None,
                     min_decline_run=5, min_overshoot=0.005, peak_overshoot=0.05,
                     max_techs=None, exclude=()):
    """
    Report EVERY technology in the competition, whether or not it is a candidate
    for a lifetime reduction, with the reason it was or was not selected.

    A technology is a candidate when

      1. its counterfactual share is flat or falling for at least
         `min_decline_run` consecutive years somewhere in the fitted range, and
      2. from the first year of that decline onward, its modelled share sits
         above the counterfactual by a mean of `min_overshoot` or more, or by
         `peak_overshoot` or more in some single year.

    Everything else gets a reason instead.

    Both tests are shaped by what goes wrong with the obvious alternatives.
    Comparing only the first and last year of the counterfactual misses the
    rise-then-fall shape a technology displaced part-way through the period
    actually has, and admits one that merely ends lower than it started with no
    sustained fall anywhere — hence a run test. Flat has to count as non-rising: a
    counterfactual pinned at 0 never declines in a strict sense while being the
    clearest possible statement that the technology should not be holding share,
    and a strictly-falling test excludes exactly the technologies most in need of
    a shorter lifetime. On the second test, counting how many later years are
    above target throws away technologies whose overshoot is large but
    concentrated where it matters, and keeps ones a hair above target for most of
    the period — hence a magnitude test with a peak arm. Measuring the overshoot
    from the start of the non-rising stretch rather than over a fixed tail puts
    the window where the lifetime lever is supposed to be acting.

    Technologies that are outside their availability window for the whole fitted
    range but still hold stock are ordered FIRST, regardless of score. They cannot
    receive new stock, so `_find_competing_weights` drops them from the
    competition and no FIC has any effect on them — retirement is the only lever
    there is. Ranking them against technologies the FIC fit can still move would
    let a bigger but fixable overshoot crowd them out.

    Returns a list of dicts, one per technology, in print order: the ones that
    will be tested (in testing order, `order` 1..n), then the candidates cut by
    `max_techs`, then the ineligible ones worst-overshoot first. Each row carries
    `tech`, `score` (mean overshoot from the start of the decline, counting only
    the years above target), `peak` (largest single-year overshoot in that
    window), `run` (longest flat-or-falling stretch of the counterfactual, in
    years),
    `window` (the years the overshoot was measured over), `stock_only`,
    `purchasable`, `n_years`, `lifetime`, `eligible`, `tested`, `order` and
    `reason`.

    `exclude` names technologies to report but never select — used by the second
    roster check, where a technology that has already walked its ladder must not
    be re-opened against a fit its own reduction produced.
    """
    years = sorted(fit.keys())
    if not years:
        return []
    lifetimes = lifetimes or {}
    rows = []

    for tech in all_techs:
        row = {'tech': tech, 'score': 0.0, 'peak': 0.0, 'run': 0,
               'window': (), 'stock_only': False, 'purchasable': None,
               'n_years': len(years), 'lifetime': lifetimes.get(tech),
               'eligible': False, 'tested': False, 'order': None, 'reason': ''}
        rows.append(row)

        try:
            targets = [fit[y]['targets'][tech] for y in years]
            excess = [fit[y]['estimates'][tech] - fit[y]['targets'][tech]
                      for y in years]
        except KeyError:
            row['reason'] = 'no fitted result for this technology'
            continue

        purchasable = (_purchasable_years(model, node, years, tech)
                       if model is not None and node is not None else len(years))
        holds_stock = any(fit[y]['estimates'][tech] > min_overshoot for y in years)
        row['purchasable'] = purchasable
        row['stock_only'] = purchasable == 0 and holds_stock

        run_len, run_start = _longest_nonrising(targets)
        row['run'] = run_len

        # The overshoot is measured from the year the counterfactual stops
        # rising to the end of the range: that is the stretch a shorter lifetime
        # is meant to bend, and it is where an overshoot is a real miss rather
        # than a technology that has simply not been displaced yet.
        window = excess[run_start:] if run_len else excess
        row['window'] = (years[run_start], years[-1]) if run_len else ()
        row['score'] = float(sum(e for e in window if e > 0) / len(window))
        row['peak'] = float(max(window))

        if tech in exclude:
            row['reason'] = 'ladder already walked — not re-opened'
            continue
        if tech in lifetimes and lifetimes[tech] is None:
            row['reason'] = 'no lifetime defined at the technology'
            continue
        if run_len < min_decline_run:
            row['reason'] = (f'counterfactual is rising — never flat or falling for '
                             f'{min_decline_run} consecutive years '
                             f'(longest stretch {run_len}y)')
            continue
        if row['peak'] <= 0:
            row['reason'] = ('modelled share is already at or below target '
                             'throughout that stretch')
            continue
        if row['score'] < min_overshoot and row['peak'] < peak_overshoot:
            row['reason'] = (f'overshoot too small — mean {row["score"]:.4f} '
                             f'(< {min_overshoot:g}), peak {row["peak"]:.4f} '
                             f'(< {peak_overshoot:g})')
            continue

        row['eligible'] = True

    # Among the candidates, stock-only technologies lead (see above); the
    # ineligible remainder is simply worst overshoot first.
    rows.sort(key=lambda r: (not r['eligible'],
                             not (r['stock_only'] and r['eligible']),
                             -r['score']))

    order = 0
    for row in rows:
        if not row['eligible']:
            continue
        if max_techs is not None and order >= max_techs:
            row['reason'] = f'ranked past max_techs={max_techs}'
            continue
        order += 1
        row['tested'] = True
        row['order'] = order
        row['reason'] = ('stock only: outside its availability window all period, '
                         'so no FIC can move it'
                         if row['stock_only']
                         else f'purchasable in {row["purchasable"]} of {row["n_years"]} years')
    return rows


def _print_roster(rows, node):
    """Print the full competition and the lifetime testing order it implies."""
    name_w = max([len(r['tech']) for r in rows] + [30])
    print(f"\ntechnologies in the competition at {node}  ({len(rows)}):")
    print(f"   {'#':>2}  {'technology':<{name_w}}  {'lifetime':>8}  {'no rise':>7}"
          f"  {'overshoot':>9}  {'peak':>7}  status")
    for row in rows:
        num = str(row['order']) if row['order'] else '-'
        life = f"{row['lifetime']:g}" if row['lifetime'] is not None else '-'
        run = f"{row['run']}y" if row['run'] else '-'
        verb = 'test' if row['tested'] else 'not tested'
        print(f"   {num:>2}  {row['tech']:<{name_w}}  {life:>8}  {run:>7}  "
              f"{row['score']:9.4f}  {row['peak']:7.4f}  {verb} \u2014 {row['reason']}")
    tested = [r for r in rows if r['tested']]
    if tested:
        print("   no rise = longest stretch the counterfactual is flat or falling; "
              "overshoot = mean excess over target from the start of that stretch on")
        print(f"   testing order: {', '.join(r['tech'] for r in tested)}")
    else:
        print("   no technology overshoots a declining counterfactual "
              "\u2014 nothing to do")


def _kept_note(accepted, original):
    """One-line summary of the reductions kept so far, for a figure title."""
    if not accepted:
        return 'none'
    return ', '.join(f"{t} {original[t]:g}->{v:g}" for t, v in accepted.items())


def _plot_step(model, node, label, plot_kwargs, figures, aggregate=True,
               verbose=True):
    """
    Render the node's market-share series for one step of the search.

    Calls `plot_ms_for_node.plot_ms_line`, which builds its own figure and calls
    `fig.show()` on it. To label each step and keep the figures afterwards,
    `plotly.io.show` is temporarily wrapped: the wrapper prefixes the figure
    title with `label`, stores the figure, and then shows it as normal. Each call
    produces a separate figure, so nothing is overwritten — in an interactive
    session they stack up as separate outputs, and the whole list comes back in
    the result as 'figures' so they can be re-rendered or written out later.

    Never raises. A missing plotting dependency or a renderer that cannot display
    (a headless run, say) reports itself once and lets the fit continue.
    """
    try:
        from CIMS.calibration.Calibration.CIMS_Functions.aggregation_traversal import aggregation_traversal
        import CIMS.calibration.Calibration.Plotting.plot_ms_for_node as plotMS
        import plotly.io as pio
    except Exception as exc:                       # plotly/plotting not installed
        if verbose:
            print(f"   [plot] skipped, plotting is unavailable: {exc}")
        return

    try:
        if aggregate:
            # Market shares are already on the graph, but the aggregated
            # quantities the plot may draw on are not until this runs.
            with open(os.devnull, 'w') as fh, redirect_stdout(fh):
                aggregation_traversal(model)
    except Exception as exc:
        if verbose:
            print(f"   [plot] aggregation_traversal failed: {exc}")

    real_show = pio.show

    def labelled_show(fig, *args, **kwargs):
        try:
            base = fig.layout.title.text or ''
        except Exception:
            base = ''
        fig.update_layout(title=f"{label}<br><sub>{base}</sub>" if base else label)
        figures.append(fig)
        return real_show(fig, *args, **kwargs)

    pio.show = labelled_show
    try:
        plotMS.plot_ms_line(model, node, **(plot_kwargs or {}))
    except Exception as exc:
        if verbose:
            print(f"   [plot] could not render '{label}': {exc}")
    finally:
        pio.show = real_show


def optimize_total_market_share_fic_lifetime(
        model,
        nodeName,
        lifetime_ladder=LIFETIME_LADDER,
        lifetime_min=3.0,
        min_gain=0.02,
        max_techs=3,
        min_decline_run=5,
        min_overshoot=0.005,
        peak_overshoot=0.05,
        plot=False,
        plot_kwargs=None,
        plot_aggregate=True,
        search_kwargs=None,
        fast_search=True,
        verbose=True,
        **fit_kwargs):
    """
    Fit FICs, and additionally shorten the lifetime of technologies whose
    modelled share does not decline fast enough against the counterfactual.

    Lifetime is a single number per technology, applied to every year, and is
    only ever reduced. The search is deliberately conservative: candidates are
    tried one at a time, each walks a ladder of reductions from smallest to
    largest, and a reduction is kept only while it kept earning at least
    `min_gain` of the baseline error. The first step that stops paying ends that
    technology's ladder, so lifetimes are shortened as far as the fit rewards
    and no further.

    There is one roster per technology, not one per batch. Each pass ranks
    what is left against the CURRENT fit, takes the single worst offender, walks
    its ladder, and re-ranks. This matters because shortening a lifetime frees
    that technology's stock into the competition and whichever technologies
    absorb it can move a long way: a batch of candidates picked from one roster
    is scored against a fit that stopped being true after the first ladder in the
    batch. Re-ranking between ladders means every choice after the first is made
    on current information, and a technology that becomes an offender only
    because of an earlier reduction gets its turn.

    Technologies that have already walked a ladder are reported in later rosters
    but never re-opened: their ladder ended where it stopped paying, and
    re-opening it against a fit their own reduction produced is how a search like
    this talks itself into shortening everything at the node. The loop stops when
    a roster nominates nobody, when a ladder keeps nothing (the fit is unchanged,
    so the next roster would repeat the current one), or after `max_techs`
    ladders.

    Note that lifetime has two effects, both pushing share down. It sets the
    retirement rate — the intended lever — and, wherever `capital_recovery` is not
    defined at the technology, it is also the payback period in the capital
    recovery factor, so a shorter lifetime raises the annualised capital cost. The
    FIC fit absorbs part of that second effect, but a fitted lifetime is not a
    pure retirement statement.

    Parameters
    ----------
    lifetime_ladder : sequence of float
        Multipliers on the original lifetime, tried in order.
    lifetime_min : float
        Floor on the fitted lifetime, in years. A modelling judgement, not
        something the fit can tell you — set it to what the technology could
        plausibly last. Defaults to 3, low enough to stay out of the fit's way;
        raise it where a shorter life than that is not credible for the node.
    min_gain : float
        A reduction has to cut total L1 error by at least this fraction of the
        baseline to be kept. This is the "substantially" in the rule above.
    max_techs : int
        How many ladders to walk, i.e. how many roster/ladder passes to run at
        most. Each pass nominates one technology. Technologies that hold stock but
        are outside their availability window for the whole fitted range are
        nominated first, because retirement is the only lever that touches them
        at all — `_find_competing_weights` drops them from the competition, so no
        FIC has any effect. The rest follow, worst overshoot first. With
        `verbose`, the whole competition is printed at every pass, with the reason
        beside every technology that is not nominated.
    plot : bool
        Plot the node's market-share series at every step — the baselines, each
        rung of every ladder, and the final fit — via
        `plot_ms_for_node.plot_ms_line`. Each call renders its own figure, titled
        with the step it belongs to, so nothing is overwritten; the figures are
        also returned as `result['figures']`. Off by default: a fit at a
        thirteen-technology node walks a dozen rungs, and that is a dozen
        figures.

        Figure order is: the BEFORE baseline; a second BEFORE baseline at the
        final settings, only when `search_kwargs` is set to something different
        from `fit_kwargs`; then one figure per ladder rung, labelled with the
        pass, the technology, the lifetime being tried and the reductions kept so
        far; then the AFTER fit. The baselines come first deliberately — they are
        the untouched model, and a picture of it after every ladder figure reads
        as a step that undid the progress.
        Note also that the last rung of a ladder is normally the REJECTED one:
        the ladder stops at the first rung that does not pay, so the final fit
        matches the second-to-last rung, not the last.
    plot_kwargs : dict or None
        Passed through to `plot_ms_line` — `techFilters` in particular, which is
        worth setting when the node has enough technologies to make the legend
        unreadable.
    plot_aggregate : bool
        Run `aggregation_traversal` on the step's model before plotting. The
        market shares themselves are already on the graph; this fills in the
        aggregated quantities. Set False if it is not needed at your node, since
        it is not free.
    min_decline_run : int
        How many consecutive years the counterfactual has to go without rising
        before a technology is considered at all. This is the "is a shorter
        lifetime even the right lever" test: a counterfactual that keeps climbing
        is not asking for faster retirement, whatever the endpoints do. Flat
        counts as non-rising, so a technology the counterfactual holds at zero
        qualifies here. Set it to 0 to skip the test and judge on overshoot
        alone.
    min_overshoot : float
        Mean excess over the counterfactual, measured from the first year of that
        stretch to the end of the range, needed to qualify.
    peak_overshoot : float
        A single-year excess this large qualifies a technology on its own, even
        when the mean is below `min_overshoot` — a short, large miss is still a
        miss. Lower it to catch more, raise it to insist the overshoot be
        sustained.
    search_kwargs : dict or None
        Settings for the fits used to SEARCH — ranking candidates and scoring
        every rung of every ladder. None (default) means **`**fit_kwargs`**,
        with the tolerances loosened when `fast_search` is on: the ladder is
        scored under the same `ridge`/`smooth`/`solver` as the answer, so a
        rung's gain means the same thing as the final number.

        Pass a dict to take full control. `search_kwargs={}` searches at the
        module's defaults, which drops `ridge` and the rest — quicker, at the
        price of ranking lifetimes under one objective and reporting them under
        another, which can select different technologies than the consistent
        search does. A dict disables `fast_search`; add the tolerances yourself.
    fast_search : bool
        When `search_kwargs` is None, run every search fit (baseline and ladder
        rungs) at `FAST_SEARCH_TOLERANCES` instead of the final-fit tolerances.
        The final fit, and the baseline it is compared against, use exactly
        `fit_kwargs`. Measured at a 13-technology residential node, this picked
        the same lifetime and reached the same or a better final error in a
        third of the run time. Tolerances you set in `fit_kwargs` still apply
        to the final fit only; set `fast_search=False` to search at them too.
    **fit_kwargs
        Settings for the FINAL fit, once the lifetimes are chosen — `ridge`,
        `smooth`, tolerances, and so on. These shape the FICs you keep.

    Returns
    -------
    dict with 'lifetimes' (tech -> fitted lifetime, original where unchanged),
    'baseline' (search-settings error before any lifetime change), 'final'
    (fit_kwargs error after), 'final_baseline' (fit_kwargs error before, so the
    improvement is like-for-like), 'fit' (the final per-year FIC result),
    'trials' (every reduction tried and what it scored, at the search settings, each
    tagged with the pass it came from), 'rosters' (one table per pass — every
    technology in the competition with its overshoot, whether it was nominated
    and why not, as `verbose` prints them), 'figures' (every plotly figure made
    when `plot` is on, in render order), 'roster' (the first of those tables, the
    ranking against the untouched model), 'candidates' (its eligible subset) and
    'policy_driven' (technologies the policy check flagged in the final fit; see
    `optimize_total_market_share_fic`). Only the final fit runs that check.
    """
    import pickle as _pickle

    all_techs = node_info.list_techs(model.graph, nodeName)
    all_years = node_info.list_years(model.graph, nodeName)
    original = {t: model.get_param(PARAM.lifetime, nodeName, all_years[0], tech=t)
                for t in all_techs}

    snapshot = _pickle.dumps(model, -1)
    # Default: search with the SAME objective as the final fit (ridge, smooth,
    # solver...), at looser tolerances when fast_search is on. Passing a dict
    # overrides all of that.
    if search_kwargs is None:
        search_kwargs = dict(fit_kwargs)
        if fast_search:
            search_kwargs.update(FAST_SEARCH_TOLERANCES)
    else:
        search_kwargs = dict(search_kwargs)
    same_settings = search_kwargs == fit_kwargs
    figures = []

    def fit_with(lifetimes, target_model=None, kwargs=None, label=None, final=False):
        m = target_model if target_model is not None else _pickle.loads(snapshot)
        for tech, value in lifetimes.items():
            if value is not None and value != original[tech]:
                _set_lifetime(m, nodeName, tech, value, all_years)
        settings = dict(search_kwargs if kwargs is None else kwargs)
        if not final:
            # The policy check speaks once, about the fit that is kept.
            settings['policy_warning'] = False
        result = optimize_total_market_share_fic(m, nodeName, verbose=False, **settings)
        if plot and label:
            # `m` is the fitted model for this step, so the plot shows exactly
            # what the number beside it was computed from.
            _plot_step(m, nodeName, label, plot_kwargs, figures,
                       aggregate=plot_aggregate, verbose=verbose)
        return sum(r['end'] for r in result.values()), result

    if verbose:
        print(f"fitting the baseline (original lifetimes, "
              f"{fit_kwargs if same_settings else search_kwargs})...")
    baseline, baseline_fit = fit_with(
        {}, label='BEFORE: original lifetimes, '
                  + ('final settings' if same_settings else 'search settings'))
    if verbose:
        note = ('' if same_settings
                else '   (search settings; the final fit uses the arguments you passed)')
        print(f"baseline fit L1 = {baseline:.4f}{note}")

    # The search runs at `search_kwargs`; the answer is fitted at `fit_kwargs`, and
    # the "before" the improvement is measured against has to be the UNCHANGED
    # model at those same settings — otherwise the comparison mixes two different
    # objectives. It does not depend on the ladder, so it is computed here rather
    # than at the end: with `plot` on, that puts its figure beside the other
    # baseline instead of after every ladder figure, where a picture of the
    # untouched model reads as a step that undid all the progress.
    final_baseline = (baseline if same_settings else
                      fit_with({}, kwargs=fit_kwargs,
                               label='BEFORE: original lifetimes, final settings')[0])
    if verbose and not same_settings:
        print(f"baseline at the final settings {fit_kwargs} = {final_baseline:.4f}"
              f"   (the 'before' the improvement is measured against)")

    def roster_from(fit_result, exclude=()):
        # max_techs=1: each roster nominates only the worst remaining offender.
        return _lifetime_roster(fit_result, all_techs, model, nodeName,
                                lifetimes=original, max_techs=1,
                                min_decline_run=min_decline_run,
                                min_overshoot=min_overshoot,
                                peak_overshoot=peak_overshoot,
                                exclude=exclude)

    threshold = min_gain * baseline
    accepted = {}
    trials = []
    rosters = []
    walked = set()
    best, best_fit = baseline, baseline_fit

    def walk(entry, rnd):
        """Walk one technology's ladder; returns True if a reduction was kept."""
        nonlocal best, best_fit
        tech = entry['tech']
        walked.add(tech)
        if original[tech] is None:
            return False
        kept = None
        for mult in lifetime_ladder:
            value = max(original[tech] * mult, lifetime_min)
            if kept is not None and value >= kept:
                break                      # floor reached, no further reduction
            trial = dict(accepted)
            trial[tech] = value
            if verbose:
                print(f"   try {tech[:40]:<42} lifetime {original[tech]:g} -> {value:5.1f}"
                      f"   (kept so far: {_kept_note(accepted, original)})")
            score, result = fit_with(
                trial, label=f"pass {rnd} rung: {tech} lifetime "
                             f"{original[tech]:g} -> {value:g}"
                             f"  (kept so far: {_kept_note(accepted, original)})")
            gain = best - score
            trials.append({'tech': tech, 'lifetime': value, 'fit': score,
                           'gain': gain, 'stock_only': entry['stock_only'],
                           'round': rnd})
            if verbose:
                print(f"       -> fit {score:.4f}   gain {gain:+.4f}"
                      f"   {'keep' if gain >= threshold else 'stop'}")
            if gain < threshold:
                break                      # this step did not pay; stop shortening
            kept, best, best_fit = value, score, result
        if kept is not None:
            accepted[tech] = kept
            return True
        return False

    # One roster per technology, not one roster per batch. Each pass ranks what
    # is left against the CURRENT fit, takes the single worst offender, walks its
    # ladder, and re-ranks. Shortening a lifetime frees that technology's stock
    # into the competition, and whichever technologies absorb it can move a long
    # way — a batch of candidates chosen from one roster is scored against a fit
    # that stopped being true after the first ladder in the batch. Re-ranking
    # between ladders means every choice after the first is made on current
    # information, and a technology that only becomes an offender because of an
    # earlier reduction gets its turn.
    #
    # Technologies that have already walked a ladder are excluded from later
    # rosters: their ladder ended where it stopped paying, and re-opening it
    # against a fit their own reduction produced is how a search like this talks
    # itself into shortening everything at the node.
    for rnd in range(1, max_techs + 1):
        roster_n = roster_from(best_fit, exclude=walked)
        rosters.append(roster_n)
        candidate = next((r for r in roster_n if r['tested']), None)
        if verbose:
            if rnd == 1:
                _print_roster(roster_n, nodeName)
            else:
                print(f"\nroster check {rnd} — re-ranked against the current fit "
                      f"(technologies already walked are not re-opened):")
                _print_roster(roster_n, nodeName)
        if candidate is None:
            break
        if not walk(candidate, rnd) and verbose:
            print(f"   no reduction paid for {candidate['tech']}; "
                  f"the fit is unchanged, so re-ranking would repeat this roster")
            break
    else:
        if verbose:
            print(f"\nstopped after {max_techs} ladders (max_techs)")

    roster = rosters[0] if rosters else []
    lifetimes = {t: accepted.get(t, original[t]) for t in all_techs}

    if verbose:
        print(f"\nfinal fit with the arguments you passed: {fit_kwargs}"
              f"   ({len(accepted)} lifetime change(s))...")
    final, final_fit = fit_with(accepted, target_model=model, kwargs=fit_kwargs,
                                label='AFTER: fitted lifetimes, final settings', final=True)

    if verbose:
        print(f"final fit L1 = {final:.4f}  (baseline {final_baseline:.4f}, "
              f"{100 * (final_baseline - final) / final_baseline:.1f}% better)")
        for tech, value in accepted.items():
            print(f"   {tech:<46} lifetime {original[tech]:g} -> {value:g}")

    return {'lifetimes': lifetimes, 'changed': accepted, 'baseline': baseline,
            'final_baseline': final_baseline, 'final': final, 'fit': final_fit,
            'trials': trials, 'roster': roster, 'rosters': rosters,
            'figures': figures, 'policy_driven': list(final_fit.policy_driven),
            'candidates': [r for r in roster if r['eligible']]}


def optimize_on_slice(model, nodeName, fit=None, **kwargs):
    """
    Run a market-share fit at `nodeName` on a slice of `model`, then copy the
    fitted nodes back into `model`.

    The serial counterpart of what `run_stage1_nodes_parallel` does per
    worker: the fit runs on `Calibration.SubGraphs.node_slice.build_node_slice`
    (the node, its request targets, DCC from the rest frozen in), so the
    lifetime search snapshots and re-loads a model of a few MB instead of the
    whole sector on every ladder rung. Afterwards every node in the slice
    replaces its counterpart in `model`, so `model` ends up exactly as an
    in-place fit would have left it — the fit only ever writes to those nodes —
    and plotting or exporting from `model` works as before.

    `fit` defaults to `optimize_total_market_share_fic_lifetime`; pass
    `optimize_total_market_share_fic` (or `optimize_new_market_share_fic`) for
    a FIC-only fit. `**kwargs` go to `fit`. Returns whatever `fit` returns.

    `plot=True` is refused: plotting inside the lifetime search runs the
    aggregation traversal over the step model's whole graph, which a slice
    does not have. Fit here, then plot from `model`.

    Fits nodes one at a time: each slice is built from `model` as it stands,
    so a later node sees the request-target state an earlier fit left behind,
    as it would in place.
    """
    from CIMS.calibration.Calibration.SubGraphs.node_slice import build_node_slice
    from CIMS import declining_costs

    if kwargs.get('plot'):
        raise ValueError("plot=True is not supported on a slice; fit with "
                         "optimize_on_slice, then plot from the full model")
    if fit is None:
        fit = optimize_total_market_share_fic_lifetime

    sliced = build_node_slice(model, nodeName)
    result = fit(sliced, nodeName, **kwargs)

    for node in sliced.graph.nodes:
        data = model.graph.nodes[node]
        data.clear()
        data.update(sliced.graph.nodes[node])
    # Stock at nodeName changed, so any cumulative DCC stock cached on the full
    # model is stale.
    declining_costs.reset_dcc_caches(model)
    return result


# Share of currently-available memory the parallel runner will plan to use.
# The rest is headroom for the notebook, the OS, and estimate error.
MEMORY_BUDGET_FRACTION = 0.7

# Per-worker peak = WORKER_PEAK_FACTOR x uncompressed pickle bytes +
# WORKER_BASE_BYTES. Measured on the AB residential pickle (56.6 MB pickled):
# 682 MB after load, 1,228 MB peak during the lifetime search, ~230 MB of
# that being the interpreter and imports. Rounded up.
WORKER_PEAK_FACTOR = 20.0
WORKER_BASE_BYTES = 300 * 1024 ** 2


class _ByteCounter:
    """File-like sink that only counts what is written to it."""
    def __init__(self):
        self.n = 0

    def write(self, data):
        # Protocol 5 passes large buffers as PickleBuffer, which has no len().
        n = memoryview(data).nbytes
        self.n += n
        return n


class _TeeWriter:
    """Writes to `f` and counts the uncompressed bytes in `counter`."""
    def __init__(self, f, counter):
        self.f, self.counter = f, counter

    def write(self, data):
        self.counter.write(data)
        return self.f.write(data)


def _estimate_worker_peak_bytes(pickle_bytes):
    """Peak resident memory of one Stage 1 worker for a model of this pickled size."""
    return WORKER_PEAK_FACTOR * pickle_bytes + WORKER_BASE_BYTES


def _physical_cores():
    try:
        import psutil
        n = psutil.cpu_count(logical=False)
        if n:
            return n
    except Exception:
        pass
    # Without psutil, assume two hardware threads per core.
    return max(1, (os.cpu_count() or 2) // 2)


def _choose_worker_count(requested, n_nodes, pickle_bytes):
    """
    Worker count for the parallel runner, and a one-line reason.

    `pickle_bytes` None skips the memory check. Raises MemoryError when a
    single worker is not expected to fit in the memory available now.
    """
    gib = 1024 ** 3
    cpu_cap = max(1, _physical_cores() - 1)
    limits = {'nodes': n_nodes, 'cores': cpu_cap}
    if requested is not None:
        limits['requested'] = max(1, int(requested))

    note = ''
    if pickle_bytes is not None:
        import psutil
        available = psutil.virtual_memory().available
        per_worker = _estimate_worker_peak_bytes(pickle_bytes)
        budget = MEMORY_BUDGET_FRACTION * available
        fit = int(budget // per_worker)
        if fit < 1:
            raise MemoryError(
                f"one Stage 1 worker is expected to peak at ~{per_worker / gib:.1f} GB "
                f"(model pickles to {pickle_bytes / gib:.2f} GB), but only "
                f"{available / gib:.1f} GB is available now ({MEMORY_BUDGET_FRACTION:.0%} "
                f"budget = {budget / gib:.1f} GB). Run Stage 1 serially in this process "
                f"instead, free memory, or use a smaller pickle. Pass memory_check=False "
                f"to override.")
        limits['memory'] = fit
        note = (f"; ~{per_worker / gib:.1f} GB per worker, "
                f"{available / gib:.1f} GB available")

    binding = min(limits, key=limits.get)
    n = limits[binding]
    return n, f"limited by {binding} ({n}){note}"


def _stage1_worker_script():
    """Path of `_stage1_worker.py`, which lives at the calibration package root."""
    package_root = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))
    return package_root, os.path.join(package_root, '_stage1_worker.py')


def run_stage1_node_with_timeout(model, nodeName, calibration_output_dir, fit_kwargs,
                                  timeout_seconds=3600, mode='total', model_path=None,
                                  log_dir=None):
    """
    Run one node's Stage 1 fit in a separate `python _stage1_worker.py`
    subprocess, so a fit that runs past `timeout_seconds` can be killed outright
    rather than left to keep mutating `model` in the background — both fit
    functions below mutate in place, so a merely-abandoned thread would race
    the next node's fit over the same object.

    `mode` selects which fit runs in the subprocess:
        'total'     (default) -- `optimize_total_market_share_fic_lifetime` against
                     total share. Writes both lifetimes and fics.
        'new_share' -- `optimize_new_market_share_fic` against new share. No
                     lifetime lever applies to a new-share objective (see that
                     function's docstring), so only fics are written.

    `model_path`, when given, is a pickle of the model already on disk (plain or
    gzip); the worker loads it from there and `model` is not pickled again. The
    parallel runner below uses this so a batch of nodes shares one copy.

    `log_dir` is where the per-year solver output goes
    (`<log_dir>/<node>_stage1.log`); default `results/logs/calibration/<sector>/`
    (calibration_outputs.log_file_for).

    Deliberately `subprocess`, not `multiprocessing`: under an interactive
    notebook kernel (marimo, Jupyter) on Windows, `multiprocessing`'s `spawn`
    start method re-bootstraps through the kernel's own `__main__` module and
    its captured `sys.stdout`, which is fragile enough to fail silently rather
    than raise. `subprocess` launches a genuinely independent interpreter with
    pipes this function controls directly, sidestepping that entirely.

    Because the fit happens in a separate process, `model` in the caller is
    never updated by this call. The subprocess writes that node's output
    straight to `calibration_output_dir` before exiting, so the result reaches
    disk even though it never reaches the caller's `model`.

    Returns a `(status, payload)` pair:
        ('ok', {'final_baseline', 'final', 'changed', 'lifetimes', 'elapsed'})
        ('timeout', None)
        ('error', descriptive string, possibly including subprocess stderr)
    """
    import pickle
    import subprocess
    import sys
    import tempfile

    package_root, worker_script = _stage1_worker_script()

    # The worker runs with cwd at the package root, so relative paths would
    # land there rather than where the caller meant.
    calibration_output_dir = os.path.abspath(calibration_output_dir)
    if log_dir is not None:
        log_dir = os.path.abspath(log_dir)

    job = {
        'nodeName': nodeName,
        'calibration_output_dir': calibration_output_dir,
        'log_dir': log_dir,
        'fit_kwargs': fit_kwargs,
        'mode': mode,
    }
    if model_path is not None:
        job['model_path'] = os.path.abspath(model_path)
    else:
        job['model'] = model

    with tempfile.TemporaryDirectory() as tmp_dir:
        in_path = os.path.join(tmp_dir, 'job.pkl')
        out_path = os.path.join(tmp_dir, 'result.pkl')
        with open(in_path, 'wb') as f:
            pickle.dump(job, f, protocol=-1)

        try:
            proc = subprocess.run(
                [sys.executable, worker_script, in_path, out_path],
                cwd=package_root,
                timeout=timeout_seconds,
                capture_output=True,
                text=True,
            )
        except subprocess.TimeoutExpired:
            return ('timeout', None)

        if not os.path.exists(out_path):
            return ('error',
                     f'worker exited {proc.returncode} with no result.\n'
                     f'stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}')

        with open(out_path, 'rb') as f:
            return pickle.load(f)


def run_stage1_nodes_parallel(model, nodeNames, calibration_output_dir, fit_kwargs=None,
                              max_workers=None, timeout_seconds=3600, mode='total',
                              model_path=None, slice_model=True, memory_check=True,
                              verbose=True):
    """
    Stage 1 at several nodes at once — one `_stage1_worker.py` subprocess per
    node, `max_workers` of them running at a time.

    Nodes are independent (each fit works on its own copy of the model and
    writes its own rows into the calibration output files), so this is a plain
    N-way speed-up with no change to any result. The model is pickled to disk
    ONCE and every worker loads it from there; pass `model_path` to reuse a
    pickle you already have (the `results/<sector>/model.pkl` a Reference.py run
    writes, say) and skip that step.

    The output CSVs are written per region by `write_rows_by_region`, which reads
    the existing file, replaces the node's rows and writes the whole file back.
    Two workers finishing the same region at the same instant would race on
    that, so writes are serialised through a lock file next to the output
    (`<calibration_output_dir>/.write_lock`) — see `_stage1_worker.py`.

    `slice_model` (default True) sends each worker only what a fit at its node
    reads — the node plus the nodes it requests services from, with declining
    capital cost from the rest of the model frozen in — built by
    `Calibration.SubGraphs.node_slice.build_node_slice`. Fitting the slice was
    measured bit-identical to fitting the full model (FICs, L1, market shares,
    lifetimes, output rows) at twelve residential nodes, at a quarter of the
    per-worker memory against a 116-node model and far less against a
    full-sector one. `model_path` is ignored when slicing. `slice_model=False`
    sends the whole model, as before.

    Without slicing, memory is the real constraint: each worker loads a full copy of the model,
    and the lifetime search then keeps a pickled snapshot plus a working copy,
    so a worker peaks at roughly 20x the model's UNCOMPRESSED pickle size
    (measured: 57 MB pickle -> 1.24 GB peak per worker). A full-sector pickle
    can need well over 10 GB per worker. So the worker count is the smallest of:

      - `max_workers` if you pass it,
      - physical cores - 1 (logical cores overstate the useful parallelism and
        the old `os.cpu_count() - 1` default started 15 workers on a 16-thread
        laptop),
      - as many workers as fit in `MEMORY_BUDGET_FRACTION` of the memory
        available right now, at `_estimate_worker_peak_bytes` each,
      - the number of nodes.

    If not even one worker fits, it raises `MemoryError` rather than starting
    and driving the machine into swap; use the serial loop instead (it fits in
    the process that already holds the model) or a smaller pickle.
    `memory_check=False` skips the memory part — only do that if you have
    measured the per-worker peak yourself.

    Threads, not a process pool, drive the subprocesses: each thread only waits
    on `subprocess.run`, so the GIL is irrelevant and the notebook-kernel
    `multiprocessing` problem described above never arises.

    Returns {nodeName: (status, payload)} in the order given, same pairs as
    `run_stage1_node_with_timeout`. With `verbose`, prints one line per node as
    it finishes.
    """
    import gzip
    import pickle
    import tempfile
    import time
    from concurrent.futures import ThreadPoolExecutor, as_completed

    fit_kwargs = dict(fit_kwargs or {})
    nodeNames = list(nodeNames)
    if not nodeNames:
        return {}

    calibration_output_dir = os.path.abspath(calibration_output_dir)
    os.makedirs(calibration_output_dir, exist_ok=True)
    log_dir = None   # each node's log goes to results/logs/calibration/<sector>/ (log_file_for)

    # Pickle what the workers load — one slice per node, or the whole model
    # once — counting the uncompressed bytes as they are written, so the memory
    # estimate needs no second copy in memory.
    tmp_dir = None
    node_paths = {}
    pickle_bytes = 0
    if slice_model:
        if model is None:
            raise ValueError("slice_model=True needs the model object to slice")
        from CIMS.calibration.Calibration.SubGraphs.node_slice import build_node_slice
        tmp_dir = tempfile.TemporaryDirectory()
        for i, node in enumerate(nodeNames):
            sliced = build_node_slice(model, node)
            path = os.path.join(tmp_dir.name, f'slice_{i}.pkl.gz')
            counter = _ByteCounter()
            with gzip.open(path, 'wb', compresslevel=1) as f:
                pickle.dump(sliced, _TeeWriter(f, counter), protocol=-1)
            del sliced
            node_paths[node] = path
            pickle_bytes = max(pickle_bytes, counter.n)
    else:
        counter = _ByteCounter()
        if model_path is None:
            tmp_dir = tempfile.TemporaryDirectory()
            model_path = os.path.join(tmp_dir.name, 'model.pkl.gz')
            with gzip.open(model_path, 'wb') as f:
                pickle.dump(model, _TeeWriter(f, counter), protocol=-1)
        elif memory_check:
            pickle.dump(model, counter, protocol=-1)
        pickle_bytes = counter.n
        node_paths = {node: model_path for node in nodeNames}

    try:
        max_workers, reason = _choose_worker_count(
            requested=max_workers, n_nodes=len(nodeNames),
            pickle_bytes=pickle_bytes if memory_check else None)
    except MemoryError:
        if tmp_dir is not None:
            tmp_dir.cleanup()
        raise
    if verbose:
        what = 'per-node slices' if slice_model else 'the full model'
        print(f"running {len(nodeNames)} node(s) with {max_workers} worker(s) on {what}: {reason}")

    results = {}
    started = time.time()

    def one(node):
        t0 = time.time()
        status, payload = run_stage1_node_with_timeout(
            None, node, calibration_output_dir, fit_kwargs,
            timeout_seconds=timeout_seconds, mode=mode,
            model_path=node_paths[node], log_dir=log_dir)
        return node, status, payload, time.time() - t0

    try:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(one, node) for node in nodeNames]
            for k, fut in enumerate(as_completed(futures), start=1):
                node, status, payload, elapsed = fut.result()
                results[node] = (status, payload)
                if verbose:
                    short = node.split('.Residential.')[-1] if '.Residential.' in node else node
                    if status == 'ok':
                        for row in payload.get('policy_driven', ()):
                            print(f"      WARNING {_policy_driven_message(row)}")
                        if mode == 'total':
                            print(f"[{k}/{len(nodeNames)}] {elapsed:7.1f}s  "
                                  f"L1 {payload['final_baseline']:.4f} -> {payload['final']:.4f}  "
                                  f"({len(payload['changed'])} lifetime(s) changed)  {short}")
                        else:
                            print(f"[{k}/{len(nodeNames)}] {elapsed:7.1f}s  "
                                  f"L1 {payload['final']:.4f}  {short}")
                    elif status == 'timeout':
                        print(f"[{k}/{len(nodeNames)}] {elapsed:7.1f}s  TIMEOUT "
                              f"(> {timeout_seconds}s)  {short}")
                    else:
                        first = str(payload).strip().splitlines()
                        print(f"[{k}/{len(nodeNames)}] {elapsed:7.1f}s  FAILED  {short}\n"
                              f"      {first[-1] if first else payload}")
    finally:
        if tmp_dir is not None:
            tmp_dir.cleanup()

    if verbose:
        n_ok = sum(1 for s, _ in results.values() if s == 'ok')
        print(f"\n{n_ok}/{len(nodeNames)} node(s) fitted in {time.time() - started:.0f}s "
              f"with {max_workers} worker(s)")
    return {node: results[node] for node in nodeNames}
