#!/usr/bin/env python3
"""
smoke_test.py
=============
Quick verification of code/ on a small bridge network with known reference values.

Runs the complete pipeline on the bridge SFN (reference example with fuzzy cost only) and
prints key numbers so you can eyeball correctness at a glance.

Expected outputs (reference values of the cost-only bridge example):
  - 5 d-MPs with crisp costs [48, 58, 62, 72, 76]
  - R* (exact, cost only, B=65, GMIR) = 0.8983
  - alpha-cut table matches Table V
  - defuzzification operators match Table X (GMIR / equal / COA)
  - budget sweep matches Table VI
  - MC estimates within 3 s.e. of the exact RSDP values

Usage:
    python code/smoke_test.py
"""

import sys, os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from network import TFN, build_bridge_sfn, build_bridge_sfn_multi, build_grid_sfn
from fuzzy import alpha_cut, defuzzify_gmir, defuzzify_coa, defuzzify_equal
from exact import (
    find_d_mps, rsdp_reliability, reliability_inclusion_exclusion,
    exact_single_attribute, exact_multi_attribute,
)
from mc import FeasibilityModel, mc_single_attribute, mc_multi_attribute


ALPHAS = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
SEP = "=" * 65


def section(title):
    print(f"\n{SEP}")
    print(f"  {title}")
    print(SEP)


# ------------------------------------------------------------------
#  Test 1: alpha-cut basic arithmetic
# ------------------------------------------------------------------
def test_alpha_cut():
    section("Test 1: alpha_cut  (TFN arithmetic)")

    tfn = TFN(4, 5, 6)
    cases = [(0.0, (4.0, 6.0)), (0.2, (4.2, 5.8)), (1.0, (5.0, 5.0))]
    all_ok = True
    for a, expected in cases:
        got = alpha_cut(tfn, a)
        ok = abs(got[0] - expected[0]) < 1e-9 and abs(got[1] - expected[1]) < 1e-9
        status = "OK" if ok else "FAIL"
        print(f"  alpha={a:.1f}  expected={expected}  got=({got[0]:.4f}, {got[1]:.4f})  [{status}]")
        if not ok:
            all_ok = False
    return all_ok


# ------------------------------------------------------------------
#  Test 2: d-MP enumeration  (bridge SFN, d=5)
# ------------------------------------------------------------------
def test_d_mps():
    section("Test 2: d-MP enumeration  (bridge SFN, d=5)")

    sfn = build_bridge_sfn()
    d_mps = find_d_mps(sfn, d=5)

    expected_d_mps = np.array([
        [3, 3, 0, 0, 2, 2],
        [4, 3, 1, 0, 1, 2],
        [3, 2, 1, 0, 2, 3],
        [4, 2, 2, 0, 1, 3],
        [3, 1, 2, 0, 2, 4],
    ])

    print(f"  Found {len(d_mps)} d-MPs  (expected 5)")

    # Compute crisp costs
    c_m = np.array([5, 3, 7, 6, 2, 10])
    costs = d_mps @ c_m
    expected_costs = np.array([48, 58, 62, 72, 76])

    print(f"  Crisp costs: {costs}")
    print(f"  Expected:    {expected_costs}")

    # Check: same SET of d-MPs (order may differ)
    found_set = set(tuple(row) for row in d_mps)
    expected_set = set(tuple(row) for row in expected_d_mps)
    match = found_set == expected_set
    print(f"  d-MP set match: {match}")
    return match and len(d_mps) == 5


# ------------------------------------------------------------------
#  Test 3: Exact single-attribute  (reference values)
# ------------------------------------------------------------------
def test_exact_single():
    section("Test 3: Exact single-attribute  (B=65)")

    sfn = build_bridge_sfn()
    res = exact_single_attribute(sfn, d=5, B=65, alphas=ALPHAS)

    print(f"\n  {'alpha':>5s}  {'n_best':>6s}  {'n_worst':>7s}  {'R_worst':>8s}  {'R_best':>8s}")
    print(f"  {'-'*5}  {'-'*6}  {'-'*7}  {'-'*8}  {'-'*8}")

    expected_table = {
        #  alpha: (n_worst, n_best, R_worst, R_best)
        0.0: (1, 5, 0.8759, 0.9109),
        0.2: (1, 4, 0.8759, 0.9023),
        0.4: (2, 4, 0.8845, 0.9023),
        0.6: (2, 3, 0.8845, 0.9022),
        0.8: (3, 3, 0.9022, 0.9022),
        1.0: (3, 3, 0.9022, 0.9022),
    }

    all_ok = True
    for idx, a in enumerate(ALPHAS):
        nw = res["n_worst"][idx]
        nb = res["n_best"][idx]
        rw = res["r_worst"][idx]
        rb = res["r_best"][idx]
        print(f"  {a:5.1f}  {nb:6d}  {nw:7d}  {rw:8.4f}  {rb:8.4f}", end="")

        exp = expected_table[a]
        ok_n = (nw == exp[0]) and (nb == exp[1])
        ok_r = abs(rw - exp[2]) < 0.0002 and abs(rb - exp[3]) < 0.0002
        if ok_n and ok_r:
            print("   OK")
        else:
            print(f"   FAIL  (expected nw={exp[0]} nb={exp[1]} Rw={exp[2]} Rb={exp[3]})")
            all_ok = False

    Rstar = res["R_star"]
    rstar_ok = abs(Rstar - 0.8983) < 0.0001
    print(f"\n  R* (GMIR) = {Rstar:.4f}   expected 0.8983   [{'OK' if rstar_ok else 'FAIL'}]")
    return all_ok and rstar_ok


# ------------------------------------------------------------------
#  Test 4: Exact multi-attribute  (bridge SFN with time)
# ------------------------------------------------------------------
def test_exact_multi():
    section("Test 4: Exact multi-attribute  (bridge SFN, B=65, G=50)")

    sfn = build_bridge_sfn_multi()
    res = exact_multi_attribute(sfn, d=5, B=65, G=50, alphas=ALPHAS)

    print(f"\n  {'alpha':>5s}  {'n_best':>6s}  {'n_worst':>7s}  {'R_worst':>8s}  {'R_best':>8s}")
    print(f"  {'-'*5}  {'-'*6}  {'-'*7}  {'-'*8}  {'-'*8}")
    for idx, a in enumerate(ALPHAS):
        print(f"  {a:5.1f}  {res['n_best'][idx]:6d}  {res['n_worst'][idx]:7d}"
              f"  {res['r_worst'][idx]:8.4f}  {res['r_best'][idx]:8.4f}")

    Rstar = res["R_star"]
    print(f"\n  R* (GMIR, multi) = {Rstar:.4f}")

    # Sanity checks
    checks = []

    # Multi-attribute should be <= single-attribute (more constraints -> fewer qualify)
    sfn_single = build_bridge_sfn()
    res_s = exact_single_attribute(sfn_single, d=5, B=65, alphas=ALPHAS)
    c1 = Rstar <= res_s["R_star"] + 1e-9
    print(f"  R*_multi ({Rstar:.4f}) <= R*_single ({res_s['R_star']:.4f}):  [{'OK' if c1 else 'FAIL'}]")
    checks.append(c1)

    # Monotonicity: n_worst[k] <= n_best[k] for all k
    c2 = np.all(res["n_worst"] <= res["n_best"])
    print(f"  n_worst <= n_best for all alpha:  [{'OK' if c2 else 'FAIL'}]")
    checks.append(c2)

    # R_worst <= R_best for all alpha
    c3 = np.all(res["r_worst"] <= res["r_best"] + 1e-9)
    print(f"  R_worst <= R_best for all alpha:  [{'OK' if c3 else 'FAIL'}]")
    checks.append(c3)

    return all(checks)


# ------------------------------------------------------------------
#  Tests 5-6: MC vs exact  (z-scores against the RSDP values)
# ------------------------------------------------------------------
Z_TOL = 3.0     # 12 simultaneous comparisons per test -> 3 s.e., not 2


def _compare_mc(res_exact, res_mc):
    print(f"\n  {'alpha':>5s}  {'Exact_Rw':>9s}  {'MC_Rw':>9s}  {'Exact_Rb':>9s}  {'MC_Rb':>9s}")
    print(f"  {'-'*5}  {'-'*9}  {'-'*9}  {'-'*9}  {'-'*9}")
    for idx, a in enumerate(ALPHAS):
        print(f"  {a:5.1f}  {res_exact['r_worst'][idx]:9.4f}  {res_mc['r_worst'][idx]:9.4f}"
              f"  {res_exact['r_best'][idx]:9.4f}  {res_mc['r_best'][idx]:9.4f}")
    z = np.r_[
        (res_mc["r_best"] - res_exact["r_best"]) / np.maximum(res_mc["se_best"], 1e-12),
        (res_mc["r_worst"] - res_exact["r_worst"]) / np.maximum(res_mc["se_worst"], 1e-12),
    ]
    max_z = float(np.abs(z).max())
    print(f"\n  R*_exact = {res_exact['R_star']:.4f}")
    print(f"  R*_MC    = {res_mc['R_star']:.4f}   (sd over runs {res_mc['R_star_runs'].std(ddof=1):.4f})")
    print(f"  max |z| across all (alpha, bound) = {max_z:.2f}")
    print(f"  MC elapsed = {res_mc['elapsed']:.2f}s")
    ok = max_z < Z_TOL
    print(f"  Within {Z_TOL:.0f} s.e.: [{'OK' if ok else 'FAIL'}]")
    return ok


def test_mc_single():
    section("Test 5: MC single-attribute vs Exact  (bridge SFN, K=10 x H=1000)")
    sfn = build_bridge_sfn()
    res_exact = exact_single_attribute(sfn, d=5, B=65, alphas=ALPHAS)
    res_mc = mc_single_attribute(sfn, d=5, B=65, alphas=ALPHAS,
                                 H=1000, K=10, seed=42)
    return _compare_mc(res_exact, res_mc)


def test_mc_multi():
    section("Test 6: MC multi-attribute vs Exact  (bridge SFN, K=10 x H=1000)")
    sfn = build_bridge_sfn_multi()
    res_exact = exact_multi_attribute(sfn, d=5, B=65, G=50, alphas=ALPHAS)
    res_mc = mc_multi_attribute(sfn, d=5, B=65, G=50, alphas=ALPHAS,
                                H=1000, K=10, seed=42)
    return _compare_mc(res_exact, res_mc)


# ------------------------------------------------------------------
#  Test 7: Grid SFN builder
# ------------------------------------------------------------------
def test_grid_sfn():
    section("Test 7: Grid SFN builder  (2x4 grid)")

    sfn = build_grid_sfn(2, 4, seed=42)
    print(f"  n_arcs  = {sfn.n_arcs}   (expected 10)")
    print(f"  n_paths = {sfn.n_paths}  (expected 4)")
    print(f"  max_cap = {sfn.max_capacities}")
    ok1 = sfn.n_arcs == 10 and sfn.n_paths == 4

    d = 2
    d_mps = find_d_mps(sfn, d)
    print(f"  d-MPs for d={d}: {len(d_mps)} found")
    ok2 = len(d_mps) > 0
    if ok2:
        costs = d_mps @ np.array([fc.m for fc in sfn.fuzzy_costs])
        emis = d_mps @ np.array([fe.m for fe in sfn.fuzzy_emissions])
        B_grid, G_grid = np.percentile(costs, 60), np.percentile(emis, 60)
        print(f"  B (60th pctl) = {B_grid:.1f},  G (60th pctl) = {G_grid:.1f}")
        res = exact_multi_attribute(sfn, d, B_grid, G_grid, ALPHAS)
        print(f"  R* (exact, multi) = {res['R_star']:.4f}")
    return ok1 and ok2


# ------------------------------------------------------------------
#  Test 8: Gurobi feasibility model sanity
# ------------------------------------------------------------------
def test_lp_solvers():
    section("Test 8: Feasibility model sanity checks")

    sfn = build_bridge_sfn()
    c_m = np.array([5, 3, 7, 6, 2, 10])
    x_full = sfn.max_capacities.copy()
    x_zero = np.zeros(sfn.n_arcs, dtype=int)

    cases = [
        ("full capacity, no budget", FeasibilityModel(sfn, 5), x_full, True),
        ("zero capacity",            FeasibilityModel(sfn, 5), x_zero, False),
        ("full capacity, B=200",     FeasibilityModel(sfn, 5, c_m, 200), x_full, True),
        ("full capacity, B=1",       FeasibilityModel(sfn, 5, c_m, 1), x_full, False),
        # cheapest d-MP (3,3,0,0,2,2) costs exactly 48 at modal costs
        ("cheapest d-MP, B=48",      FeasibilityModel(sfn, 5, c_m, 48), np.array([3, 3, 0, 0, 2, 2]), True),
        ("cheapest d-MP, B=47",      FeasibilityModel(sfn, 5, c_m, 47), np.array([3, 3, 0, 0, 2, 2]), False),
    ]
    all_ok = True
    for name, model, x, expected in cases:
        got = model.feasible(x)
        ok = got == expected
        print(f"  {name:26s} feasible={got!s:5s} expected={expected!s:5s} [{'OK' if ok else 'FAIL'}]")
        all_ok = all_ok and ok
    return all_ok


# ------------------------------------------------------------------
#  Test 9: defuzzification operators
# ------------------------------------------------------------------
def test_defuzzify():
    section("Test 9: Defuzzification operators")

    # values
    rw = np.array([0.8759, 0.8759, 0.8845, 0.8845, 0.9022, 0.9022])
    rb = np.array([0.9109, 0.9023, 0.9023, 0.9022, 0.9022, 0.9022])
    cases = [
        ("GMIR (adopted)", defuzzify_gmir, 0.8983),
        ("Equal weighting", defuzzify_equal, 0.8956),
        ("Center of area", defuzzify_coa, 0.8922),
    ]
    all_ok = True
    for name, fn, expected in cases:
        got = fn(rw, rb, ALPHAS)
        ok = abs(got - expected) < 0.0001
        print(f"  {name:16s} R* = {got:.4f}   expected {expected:.4f}  [{'OK' if ok else 'FAIL'}]")
        all_ok = all_ok and ok
    return all_ok


# ------------------------------------------------------------------
#  Test 10: RSDP vs inclusion-exclusion
# ------------------------------------------------------------------
def test_rsdp():
    section("Test 10: RSDP vs inclusion-exclusion")

    cases = [("bridge, d=5", build_bridge_sfn(), 5),
             ("2x4 grid, d=3", build_grid_sfn(2, 4, seed=42), 3),
             ("2x5 grid, d=3", build_grid_sfn(2, 5, seed=42), 3)]
    all_ok = True
    for name, sfn, d in cases:
        d_mps = find_d_mps(sfn, d)
        r1 = rsdp_reliability(d_mps, sfn)
        r2 = reliability_inclusion_exclusion(d_mps, sfn)
        ok = abs(r1 - r2) < 1e-12
        print(f"  {name:14s} q={len(d_mps):2d}  RSDP={r1:.10f}  IE={r2:.10f}  [{'OK' if ok else 'FAIL'}]")
        all_ok = all_ok and ok
    return all_ok


# ------------------------------------------------------------------
#  Test 11: budget sweepI)
# ------------------------------------------------------------------
def test_budget_sweep():
    section("Test 11: Budget sweepI)")

    expected = {45: (0, 0.0000, 0.1752), 50: (1, 0.8759, 0.7010),
                55: (1, 0.8759, 0.8490), 60: (2, 0.8845, 0.8875),
                65: (3, 0.9022, 0.8983), 70: (3, 0.9022, 0.9025),
                75: (4, 0.9023, 0.9051), 80: (5, 0.9109, 0.9092)}
    sfn = build_bridge_sfn()
    all_ok = True
    for B, (n_exp, rc_exp, rs_exp) in expected.items():
        res = exact_single_attribute(sfn, d=5, B=B, alphas=ALPHAS)
        crisp = exact_single_attribute(sfn, d=5, B=B, alphas=[1.0])
        n_c, r_c = int(crisp["n_best"][0]), crisp["r_best"][0]
        ok = n_c == n_exp and abs(r_c - rc_exp) < 1e-4 and abs(res["R_star"] - rs_exp) < 1e-4
        print(f"  B={B}  n_crisp={n_c}  R_crisp={r_c:.4f}  R*={res['R_star']:.4f}"
              f"   expected ({n_exp}, {rc_exp:.4f}, {rs_exp:.4f})  [{'OK' if ok else 'FAIL'}]")
        all_ok = all_ok and ok
    return all_ok


# ------------------------------------------------------------------
#  Tests 12-15: additions of the first revision (R1)
# ------------------------------------------------------------------
def test_arc_flow():
    """Arc-flow program gives the same indicators as the path-based one (same seeds)."""
    section("Test 12: arc-flow program = path-based program (demo and case networks)")
    from network import build_demo_sfn, build_case_sfn, DEMO_D, DEMO_B, DEMO_G
    from mc import mc_fuzzy
    ok = True
    sfn = build_demo_sfn()
    a = mc_fuzzy(sfn, DEMO_D, DEMO_B, ALPHAS, G=DEMO_G, H=500, K=2)
    b = mc_fuzzy(sfn, DEMO_D, DEMO_B, ALPHAS, G=DEMO_G, H=500, K=2, formulation="arc")
    c = mc_fuzzy(sfn, DEMO_D, DEMO_B, ALPHAS, G=DEMO_G, H=500, K=2, monotone=False)
    same = np.array_equal(a["S_best"], b["S_best"]) and np.array_equal(a["S_worst"], b["S_worst"])
    mono = np.array_equal(a["S_best"], c["S_best"]) and np.array_equal(a["S_worst"], c["S_worst"])
    print(f"  demo: arc = path [{'OK' if same else 'FAIL'}]   monotone = all programs [{'OK' if mono else 'FAIL'}]")
    ok &= same and mono
    case, _ = build_case_sfn()
    al = np.round(np.linspace(0, 1, 11), 10)
    a = mc_fuzzy(case, 10, 42541.2, al, G=26164.8, H=200, K=1, seed=7)
    b = mc_fuzzy(case, 10, 42541.2, al, G=26164.8, H=200, K=1, seed=7, formulation="arc")
    same = np.array_equal(a["S_best"], b["S_best"]) and np.array_equal(a["S_worst"], b["S_worst"])
    print(f"  case: arc = path [{'OK' if same else 'FAIL'}]")
    return bool(ok and same)


def test_dependent_sampling():
    """rho = 0 reproduces the independent stream; any rho keeps the marginal distributions."""
    section("Test 13: dependent capacities (common random number within a group)")
    from network import build_case_sfn
    from mc import roulette_wheel
    sfn, info = build_case_sfn()
    grp = [i for i, m in enumerate(info["info"]) if m["kind"] == "line-haul" and m["mode"] == "barge"]
    r1, r2, rd = np.random.default_rng(1), np.random.default_rng(1), np.random.default_rng([1, 1])
    same = all(np.array_equal(roulette_wheel(sfn, r1), roulette_wheel(sfn, r2, [grp], 0.0, rd)) for _ in range(200))
    print(f"  rho = 0 equals the independent sampler [{'OK' if same else 'FAIL'}]")
    ok = same
    for rho in (0.5, 1.0):
        rng, rd = np.random.default_rng(3), np.random.default_rng([3, 1])
        X = np.array([roulette_wheel(sfn, rng, [grp], rho, rd) for _ in range(40000)])
        worst = 0.0
        for i in grp:
            emp = np.bincount(X[:, i], minlength=len(sfn.cap_probs[i])) / len(X)
            worst = max(worst, float(np.abs(emp - sfn.cap_probs[i]).max()))
        low = [np.flatnonzero(np.cumsum(sfn.cap_probs[i]) > 0.0)[0] for i in grp]
        joint = float(np.mean(np.all(X[:, grp] < sfn.max_capacities[grp], axis=1)))
        good = worst < 0.01
        print(f"  rho = {rho}: max |empirical - pmf| on barge arcs = {worst:.4f}; "
              f"P(all three below full capacity) = {joint:.4f} [{'OK' if good else 'FAIL'}]")
        ok &= good
    return bool(ok)


def test_trapezoid():
    """Trapezoidal alpha-cuts; core 0 equals the triangle."""
    section("Test 14: trapezoidal fuzzy numbers")
    from network import TrFN, to_trapezoid
    t = TFN(4, 5, 6)
    ok = alpha_cut(TrFN(4, 4.5, 5.5, 6), 0.5) == (4.25, 5.75) and alpha_cut(TrFN(4, 4.5, 5.5, 6), 1.0) == (4.5, 5.5)
    ok &= all(np.allclose(alpha_cut(to_trapezoid(t, 0.0), a), alpha_cut(t, a)) for a in ALPHAS)
    ok &= np.allclose(alpha_cut(to_trapezoid(t, 0.5), 1.0), (4.5, 5.5))
    print(f"  alpha-cuts of trapezoids [{'OK' if ok else 'FAIL'}]")
    return bool(ok)


def test_gmir_general():
    """Eq. (11) with spacing weights: equals the equal-spacing formula on a uniform grid and
    integrates a linear midpoint function exactly in the limit."""
    section("Test 15: GMIR on general grids (spacing weights)")
    from fuzzy import spacing_weights
    lo, up = np.array([0.2, 0.3, 0.5, 0.6, 0.7, 0.8]), np.array([0.9, 0.9, 0.85, 0.8, 0.8, 0.8])
    mid = (lo + up) / 2
    uniform = abs(defuzzify_gmir(lo, up, ALPHAS) - ALPHAS @ mid / ALPHAS.sum()) < 1e-15
    w = spacing_weights(ALPHAS) * ALPHAS
    general = abs(w @ mid / w.sum() - ALPHAS @ mid / ALPHAS.sum()) < 1e-12
    a = np.sort(np.concatenate(([0.0, 1.0], np.random.default_rng(0).random(4000))))
    limit = abs(defuzzify_gmir(a, a, a) - 2.0 / 3.0) < 1e-3          # int a*a / int a = 2/3
    a5 = np.array([0.0, 0.5, 0.8, 0.9, 1.0])
    w5 = np.array([0.0, 0.5, 0.3, 0.1, 0.1]) * a5
    nonuni = abs(defuzzify_gmir(a5, a5, a5) - w5 @ a5 / w5.sum()) < 1e-12
    for name, v in (("uniform grid = equal-spacing formula", uniform), ("weights reduce on uniform grid", general),
                    ("fine irregular grid -> 2/3", limit), ("non-uniform grid by hand", nonuni)):
        print(f"  {name} [{'OK' if v else 'FAIL'}]")
    return bool(uniform and general and limit and nonuni)


# ==================================================================
#  MAIN
# ==================================================================
if __name__ == "__main__":
    print("\n" + "=" * 65)
    print("  SMOKE TEST — fuzzy+MC/code")
    print("  Multi-Attribute Fuzzy SFN Reliability")
    print("=" * 65)

    results = {}
    results["1_alpha_cut"]   = test_alpha_cut()
    results["2_d_mps"]       = test_d_mps()
    results["3_exact_single"] = test_exact_single()
    results["4_exact_multi"]  = test_exact_multi()
    results["5_mc_single"]    = test_mc_single()
    results["6_mc_multi"]     = test_mc_multi()
    results["7_grid_sfn"]     = test_grid_sfn()
    results["8_lp_solvers"]   = test_lp_solvers()
    results["9_defuzzify"]    = test_defuzzify()
    results["10_rsdp"]        = test_rsdp()
    results["11_budget_sweep"] = test_budget_sweep()
    results["12_arc_flow"]    = test_arc_flow()
    results["13_dependence"]  = test_dependent_sampling()
    results["14_trapezoid"]   = test_trapezoid()
    results["15_gmir_general"] = test_gmir_general()

    section("SUMMARY")
    n_pass = sum(results.values())
    n_total = len(results)
    for name, ok in results.items():
        print(f"  {name:25s}  {'PASS' if ok else '** FAIL **'}")
    print(f"\n  {n_pass}/{n_total} tests passed.")

    if n_pass == n_total:
        print("\n  All checks passed!  Code is consistent with the reference values.\n")
    else:
        print("\n  Some checks FAILED. Review output above.\n")
        sys.exit(1)
