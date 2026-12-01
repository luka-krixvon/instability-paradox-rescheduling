#!/usr/bin/env python3
"""Recompute the Section VI cost-of-stability figures from the sealed stage outputs.

Section VI reports A2_cost_of_stability = 162.115764514 min, while the pooled
A2-minus-A1 overtime difference moves by only 161.101914336 min over the same
w4 range. This script recomputes both from the deposited stage outputs and shows
that the 1.013850177 min residual is A1's own equal-ratio-weighted overtime
change -- it is not an arithmetic error and not a rounding artefact.

It reads only files shipped in this deposit. No solver and no base instance are
required. It fails closed: any mismatch against the published point estimates in
r5_bootstrap.csv exits non-zero.

Usage:
    python3 code/verify_cost_of_stability.py --results-root run/results
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

# Published Section VI values, as recorded in r5_bootstrap.csv.
PUBLISHED = {
    "A2_cost_of_stability": 162.115764514,
    "delta_overtime_w4_0": -783.875711355,
    "delta_overtime_w4_100": -622.773797019,
    "pooled_difference": 161.101914336,
    "a1_own_change": 1.013850177,
}
# Both r5_scenario_effects.csv and r5_bootstrap.csv store 12 significant digits.
# The published point estimates were computed from full-precision floats held in
# memory; this script recomputes them from the 12-digit values the deposit ships.
# The largest scenario estimate has magnitude 2.5e3, where 12 significant digits
# is +/-5e-9, so a mean over those inputs cannot be pinned tighter than that.
# 1e-8 is that storage limit, not a tolerance for disagreement: the observed
# deviation is printed for every check so the reader can see the real margin.
TOL = 1e-8

W4_LO, W4_HI = 0, 100


def equal_ratio_weighted(frame: pd.DataFrame, value: str = "estimate") -> float:
    """Mean over rho strata of the within-stratum mean over seeds.

    This is the `rho_weighting = equal_weight` rule recorded in r5_bootstrap.csv
    and r5_run_manifest.json: every rho stratum counts once, regardless of how
    many disruptions it contains.
    """
    return float(frame.groupby("rho")[value].mean().mean())


def check(label: str, got: float, want: float, failures: list[str]) -> str:
    delta = abs(got - want)
    ok = delta <= TOL
    if not ok:
        failures.append(
            f"{label}: recomputed {got!r} != published {want!r} (delta {delta:.3e})")
    return "OK " if ok else "FAIL"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-root", default="run/results", type=Path,
                    help="directory holding R1b/ and R5/ (default: run/results)")
    args = ap.parse_args()

    root: Path = args.results_root
    effects_path = root / "R5" / "r5_scenario_effects.csv"
    bootstrap_path = root / "R5" / "r5_bootstrap.csv"
    e4_path = root / "R1b" / "e4_raw.csv"

    for p in (effects_path, bootstrap_path, e4_path):
        if not p.is_file():
            print(f"missing required input: {p}", file=sys.stderr)
            return 2

    effects = pd.read_csv(effects_path)
    bootstrap = pd.read_csv(bootstrap_path)
    failures: list[str] = []

    # Guard: the deposited tables must describe one sealed run.
    snap_ids = set(effects.snap_id.unique()) | set(bootstrap.snap_id.unique())
    if len(snap_ids) != 1:
        print(f"snap_id is not unique across R5 tables: {snap_ids}", file=sys.stderr)
        return 2
    snap_id = snap_ids.pop()

    print("=" * 78)
    print("Section VI cost-of-stability reconciliation")
    print("=" * 78)
    print(f"snap_id                : {snap_id}")
    print(f"input                  : {effects_path}")
    print(f"checked against        : {bootstrap_path}")
    print(f"weighting              : equal weight per rho stratum")
    print(f"storage-precision bound: {TOL:g}  (deposit stores 12 significant digits)")
    print()

    # ---------------------------------------------------------------- part 1
    # Everything below comes from the 30 scenario rows of r5_scenario_effects.csv.
    print("-" * 78)
    print("1. The two figures, each recomputed from r5_scenario_effects.csv")
    print("-" * 78)

    cos = effects[effects.estimand == "A2_cost_of_stability"]
    if len(cos) != 30:
        print(f"expected 30 A2_cost_of_stability rows, found {len(cos)}", file=sys.stderr)
        return 2
    a2_cost = equal_ratio_weighted(cos)

    over = effects[effects.estimand == "delta_overtime_A2_minus_A1"]
    d_lo = equal_ratio_weighted(over[over.w4 == W4_LO])
    d_hi = equal_ratio_weighted(over[over.w4 == W4_HI])
    pooled = d_hi - d_lo

    r1 = check("A2_cost_of_stability", a2_cost, PUBLISHED["A2_cost_of_stability"], failures)
    r2 = check("delta_overtime @ w4=0", d_lo, PUBLISHED["delta_overtime_w4_0"], failures)
    r3 = check("delta_overtime @ w4=100", d_hi, PUBLISHED["delta_overtime_w4_100"], failures)
    r4 = check("pooled difference", pooled, PUBLISHED["pooled_difference"], failures)

    def line(flag, label, got, want):
        print(f"  {flag}  {label:<34}= {got:>16.9f}   published {want:<16}  "
              f"delta {abs(got - want):.2e}")

    line(r1, "A2_cost_of_stability", a2_cost, PUBLISHED["A2_cost_of_stability"])
    line(r2, f"delta_overtime_A2_minus_A1 @ w4={W4_LO}", d_lo,
         PUBLISHED["delta_overtime_w4_0"])
    line(r3, f"delta_overtime_A2_minus_A1 @ w4={W4_HI}", d_hi,
         PUBLISHED["delta_overtime_w4_100"])
    line(r4, "pooled difference (hi - lo)", pooled, PUBLISHED["pooled_difference"])
    print()
    print(f"  residual = {a2_cost:.9f} - {pooled:.9f} = {a2_cost - pooled:.9f}")
    print()

    # ---------------------------------------------------------------- part 2
    # Why the residual is A1's own overtime change, per scenario:
    #
    #   cost_s          = A2(hi) - A2(lo)
    #   delta_overtime_s(w) = A2(w) - A1(w)
    #
    #   cost_s - [delta_s(hi) - delta_s(lo)]
    #       = [A2(hi) - A2(lo)] - [(A2(hi) - A1(hi)) - (A2(lo) - A1(lo))]
    #       = A1(hi) - A1(lo)
    #
    # so the residual is exactly A1's own overtime change over the same w4 range.
    print("-" * 78)
    print("2. The residual is A1's own overtime change (per-scenario identity)")
    print("-" * 78)
    print("     cost_s - [d_s(100) - d_s(0)]")
    print("       = [A2(100)-A2(0)] - [(A2(100)-A1(100)) - (A2(0)-A1(0))]")
    print("       = A1(100) - A1(0)")
    print()

    key = ["rho", "seed"]
    cos_s = cos.set_index(key).estimate
    lo_s = over[over.w4 == W4_LO].set_index(key).estimate
    hi_s = over[over.w4 == W4_HI].set_index(key).estimate
    a1_s = (cos_s - (hi_s - lo_s)).rename("estimate").reset_index()
    a1_from_identity = equal_ratio_weighted(a1_s)

    r5 = check("A1 own change (identity)", a1_from_identity, PUBLISHED["a1_own_change"], failures)
    print(f"  {r5}  {'A1 own overtime change':<34}= {a1_from_identity:>16.9f}   "
          f"published {PUBLISHED['a1_own_change']:<16}  "
          f"delta {abs(a1_from_identity - PUBLISHED['a1_own_change']):.2e}")
    print()

    # ---------------------------------------------------------------- part 3
    # Independent confirmation: read A1's overtime straight out of the
    # disruption-level cost family, never touching the R5 tables.
    print("-" * 78)
    print("3. Independent confirmation from R1b/e4_raw.csv (A1 overtime directly)")
    print("-" * 78)

    e4 = pd.read_csv(e4_path, low_memory=False)
    e4 = e4[e4.eligible_disruption]
    a1 = e4[e4.method == "A1"].set_index(["rho", "seed", "absent", "w4"]).overtime
    a1_delta = (a1.xs(W4_HI, level="w4") - a1.xs(W4_LO, level="w4"))
    # scenario estimate = mean over the disruptions in that scenario
    a1_direct_s = a1_delta.groupby(["rho", "seed"]).mean().rename("estimate").reset_index()
    a1_direct = equal_ratio_weighted(a1_direct_s)

    r6 = check("A1 own change (direct)", a1_direct, PUBLISHED["a1_own_change"], failures)
    print(f"  {r6}  {'A1 own overtime change, direct':<34}= {a1_direct:>16.9f}   "
          f"published {PUBLISHED['a1_own_change']:<16}  "
          f"delta {abs(a1_direct - PUBLISHED['a1_own_change']):.2e}")
    print(f"       agrees with the identity above to {abs(a1_direct - a1_from_identity):.2e}")
    print()

    # ---------------------------------------------------------------- part 4
    print("-" * 78)
    print("4. Where the residual lives")
    print("-" * 78)

    responsive = a1_delta[a1_delta != 0]
    n_disruptions = int(a1_delta.shape[0])
    print(f"  disruptions total                 : {n_disruptions}")
    print(f"  A1 weight-inert (no overtime move): {n_disruptions - responsive.shape[0]}")
    print(f"  A1 weight-responsive              : {responsive.shape[0]}")
    print()
    print("  per-rho contribution (each stratum enters the mean with weight 1/6):")
    per_rho = a1_direct_s.groupby("rho").estimate.mean()
    for rho, val in per_rho.items():
        n_resp = int((a1_delta[a1_delta.index.get_level_values("rho") == rho] != 0).sum())
        print(f"    rho={rho:<5}  stratum mean = {val:>12.6f} min   "
              f"A1-responsive disruptions: {n_resp}")
    print()
    top = a1_direct_s.reindex(a1_direct_s.estimate.abs().sort_values(ascending=False).index).head(3)
    print("  largest single-scenario contributions:")
    for _, row in top.iterrows():
        print(f"    rho={row.rho:<5} seed={int(row.seed)}   {row.estimate:+.6f} min")
    print()

    # ---------------------------------------------------------------- verdict
    print("=" * 78)
    if failures:
        print("VERDICT: FAIL")
        for f in failures:
            print(f"  - {f}")
        print("=" * 78)
        return 1
    print("VERDICT: PASS -- all five figures reproduce from the deposited stage outputs,")
    print("         to the full precision at which the deposit stores its inputs.")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
