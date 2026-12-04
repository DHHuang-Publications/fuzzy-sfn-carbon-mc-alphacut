#!/usr/bin/env python3
"""
revision_experiments.py
=======================
Experiments added in the first revision of the manuscript. Each
sub-command writes results/r1_<name>.csv (raw values); `collect` turns the
csv files into paper/tables/r1_*.tex and paper/tables/r1_macros.tex.

  remark   two-arc example of the remark after Proposition 2      (R1-M2, R5-3)
  e1demo   alpha-grid and defuzzification sensitivity, example    (R1-M3, R5-4)
  e1case   the same for the case study (Monte Carlo)              (R1-M3, R5-4)
  e2       path-based vs arc-flow program on every capacity state
           of the example                                         (R1-M4)
  e3       scalability: lengthened corridor, grid networks, run
           time against trials and levels, non-fuzzy comparison   (R1-M7, R1-M4)
  e4       dependent barge capacities (common water level)        (R1-M6, R5-5)
  e5demo   spreads and trapezoidal numbers, example (exact)       (R1-M5)
  e5case   spreads and trapezoidal numbers, case study (MC)       (R1-M5)

Usage:
    python code/revision_experiments.py <name> [<name> ...]
    python code/revision_experiments.py all
"""

import csv
import itertools
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import network as nw
from network import (TFN, SFN, build_demo_sfn, build_case_sfn, build_grid_sfn, to_trapezoid,
                     scale_spread, DEMO_D, DEMO_B, DEMO_G, CASE_D)
from fuzzy import (alpha_cut, defuzzify_gmir, defuzzify_gmir_trapezoid, defuzzify_coa,
                   defuzzify_equal)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")

DEMO_ALPHAS = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
CASE_ALPHAS = np.round(np.linspace(0.0, 1.0, 11), 10)
KB, KG = 1.30, 1.15                  # caps relative to C*, Gamma* (as in case_study.py)
CASE_SEED, CASE_H, CASE_K = 7, 5000, 10
DEMO_SEED, DEMO_H, DEMO_K = 42, 2000, 10
WORKERS = 6


def write_csv(name, header, rows):
    with open(os.path.join(RES, name), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"  wrote results/{name} ({len(rows)} rows)", flush=True)


def one_thread():
    """Gurobi on one thread: fair run times when several processes run at once."""
    from mc import _env
    _env().setParam("Threads", 1)


def bounds(tfns, a):
    lu = np.array([alpha_cut(t, a) for t in tfns])
    return lu[:, 0], lu[:, 1]


def min_attribute_arc(sfn, d, coef):
    """Minimum of sum(coef_i y_i) over integer arc flows of d at full capacity."""
    import gurobipy as gp
    from gurobipy import GRB
    from mc import _env
    m = gp.Model(env=_env())
    y = m.addVars(sfn.n_arcs, vtype=GRB.INTEGER, lb=0, ub=[float(w) for w in sfn.max_capacities])
    for v in {v for arc in sfn.arcs for v in arc}:
        rhs = d if v == sfn.source else (-d if v == sfn.sink else 0)
        m.addConstr(gp.quicksum(y[i] for i, (a, b) in enumerate(sfn.arcs) if a == v)
                    - gp.quicksum(y[i] for i, (a, b) in enumerate(sfn.arcs) if b == v) == rhs)
    m.setObjective(gp.quicksum(float(coef[i]) * y[i] for i in range(sfn.n_arcs)), GRB.MINIMIZE)
    m.optimize()
    if m.Status != GRB.OPTIMAL:
        return None
    return m.ObjVal


def reference_caps(sfn, d):
    c_m = np.array([t.m for t in sfn.fuzzy_costs])
    g_m = np.array([t.m for t in sfn.fuzzy_emissions])
    return KB * min_attribute_arc(sfn, d, c_m), KG * min_attribute_arc(sfn, d, g_m)


# ------------------------------------------------------------------
# remark: two-arc example (restricted joint alpha-cut)
# ------------------------------------------------------------------
def exp_remark():
    """
    Two parallel arcs a1, a2 from s to t, d = 2. Modal (cost, emission):
    a1 (10, 8), a2 (20, 3); symmetric triangular numbers with spread 20%;
    B = 35, G = 14.5. Capacity pmf on {0, 1, 2}: a1 (0.1, 0.2, 0.7),
    a2 (0.1, 0.3, 0.6).
    Compared at alpha = 0: the bounds of Proposition 2 (box of the marginal
    alpha-cuts) and the range of R when the costs are known to satisfy
    c1 + c2 = 30 (a restricted joint alpha-cut).
    """
    pmf = [np.array([0.1, 0.2, 0.7]), np.array([0.1, 0.3, 0.6])]
    d, B, G, spread = 2, 35.0, 14.5, 0.20
    c_m, g_m = np.array([10.0, 20.0]), np.array([8.0, 3.0])
    flows = [(2, 0), (1, 1), (0, 2)]

    def rel(c, g):
        ok = [f for f in flows if c @ f <= B + 1e-9 and g @ f <= G + 1e-9]
        r = 0.0
        for x1, x2 in itertools.product(range(3), range(3)):
            if any(f[0] <= x1 and f[1] <= x2 for f in ok):
                r += pmf[0][x1] * pmf[1][x2]
        return r

    lo_c, up_c = c_m * (1 - spread), c_m * (1 + spread)
    lo_g, up_g = g_m * (1 - spread), g_m * (1 + spread)
    r_crisp = rel(c_m, g_m)
    r_upper, r_lower = rel(lo_c, lo_g), rel(up_c, up_g)
    # restricted joint alpha-cut at alpha = 0: c1 + c2 = 30, emissions free in their cuts
    n = 401
    vals = []
    for c1 in np.linspace(lo_c[0], up_c[0], n):
        c2 = c_m.sum() - c1
        if not (lo_c[1] - 1e-9 <= c2 <= up_c[1] + 1e-9):
            continue
        for g1 in np.linspace(lo_g[0], up_g[0], 81):
            for g2 in (lo_g[1], up_g[1]):
                vals.append(rel(np.array([c1, c2]), np.array([g1, g2])))
    # R is monotone in g2 for fixed (c, g1), so the two end values of g2 suffice
    rows = [["R_crisp", r_crisp], ["R_lower_box", r_lower], ["R_upper_box", r_upper],
            ["R_min_joint", min(vals)], ["R_max_joint", max(vals)],
            ["d", d], ["B", B], ["G", G], ["spread", spread],
            ["c1", c_m[0]], ["c2", c_m[1]], ["g1", g_m[0]], ["g2", g_m[1]], ["cost_sum", c_m.sum()],
            ["p1", " ".join(map(str, pmf[0]))], ["p2", " ".join(map(str, pmf[1]))]]
    write_csv("r1_remark.csv", ["quantity", "value"], rows)


# ------------------------------------------------------------------
# E1: alpha grid and defuzzification
# ------------------------------------------------------------------
GRIDS = [("uniform", np.round(np.linspace(0, 1, n), 10)) for n in (3, 6, 11, 21, 101)] + \
        [("nonuniform", np.array([0.0, 0.5, 0.8, 0.9, 1.0]))]


def naive_gmir(lo, up, a):
    """Equal-spacing formula applied regardless of the spacing (for comparison)."""
    mid = (np.asarray(lo) + np.asarray(up)) / 2
    return float(a @ mid / a.sum())


def defuzz_row(lo, up, a):
    return [defuzzify_gmir(lo, up, a), naive_gmir(lo, up, a), defuzzify_gmir_trapezoid(lo, up, a),
            defuzzify_equal(lo, up, a), defuzzify_coa(lo, up, a)]


def exp_e1demo():
    from exact import exact_fuzzy
    sfn = build_demo_sfn()
    rows = []
    for kind, a in GRIDS:
        r = exact_fuzzy(sfn, DEMO_D, DEMO_B, a, G=DEMO_G)
        rows.append([kind, len(a)] + defuzz_row(r["r_worst"], r["r_best"], a))
    a = np.linspace(0, 1, 2001)
    r = exact_fuzzy(sfn, DEMO_D, DEMO_B, a, G=DEMO_G)
    rows.append(["limit", len(a)] + defuzz_row(r["r_worst"], r["r_best"], a))
    write_csv("r1_e1_demo.csv", ["grid", "tau", "gmir", "gmir_equal_spacing_formula", "gmir_trapezoid_weights",
                                 "equal_weights", "coa"], rows)


def _mc_job(job):
    one_thread()
    from mc import mc_fuzzy, mc_crisp
    sfn = job["build"]()
    if job.get("crisp"):
        r = mc_crisp(sfn, job["d"], job["B"], job["G"], H=job["H"], K=job["K"], seed=job["seed"],
                     formulation=job.get("formulation", "path"),
                     groups=job.get("groups"), rho=job.get("rho", 0.0))
        r["name"] = job["name"]
        return r
    r = mc_fuzzy(sfn, job["d"], job["B"], job["alphas"], G=job["G"], H=job["H"], K=job["K"],
                 seed=job["seed"], formulation=job.get("formulation", "path"),
                 monotone=job.get("monotone", True), groups=job.get("groups"), rho=job.get("rho", 0.0),
                 keep_indicators=job.get("keep", False))
    r["name"] = job["name"]
    return r


def case_caps():
    sfn, _ = build_case_sfn()
    return reference_caps(sfn, CASE_D)


def _case():
    return build_case_sfn()[0]


def exp_e1case():
    B, G = case_caps()
    a21 = np.round(np.linspace(0, 1, 21), 10)
    r = _mc_job(dict(name="tau21", build=_case, d=CASE_D, B=B, G=G, alphas=a21, H=CASE_H, K=CASE_K,
                     seed=CASE_SEED))
    lo_runs, up_runs = r["r_worst_runs"], r["r_best_runs"]
    rows = []
    for tau, step in ((21, 1), (11, 2), (6, 4), (3, 10)):
        a = a21[::step]
        per_run = np.array([defuzz_row(lo_runs[k][::step], up_runs[k][::step], a) for k in range(CASE_K)])
        mean, se = per_run.mean(axis=0), per_run.std(axis=0, ddof=1) / np.sqrt(CASE_K)
        rows.append(["uniform", tau] + [v for pair in zip(mean, se) for v in pair])
    idx = [0, 10, 16, 18, 20]                                   # {0, 0.5, 0.8, 0.9, 1}
    a = a21[idx]
    per_run = np.array([defuzz_row(lo_runs[k][idx], up_runs[k][idx], a) for k in range(CASE_K)])
    mean, se = per_run.mean(axis=0), per_run.std(axis=0, ddof=1) / np.sqrt(CASE_K)
    rows.append(["nonuniform", len(a)] + [v for pair in zip(mean, se) for v in pair])
    names = ["gmir", "gmir_equal_spacing_formula", "gmir_trapezoid_weights", "equal_weights", "coa"]
    write_csv("r1_e1_case.csv", ["grid", "tau"] + [x for n in names for x in (n, "se_" + n)], rows)
    write_csv("r1_e1_case_bounds.csv", ["alpha", "R_lower", "R_upper"],
              [[a21[k], r["r_worst"][k], r["r_best"][k]] for k in range(21)])
    write_csv("r1_e1_case_info.csv", ["quantity", "value"],
              [["elapsed_s", r["elapsed"]], ["solves_per_trial", r["solves_per_trial"]]])


# ------------------------------------------------------------------
# E2: path-based vs arc-flow program on every capacity state of the example
# ------------------------------------------------------------------
def _e2_chunk(chunk):
    one_thread()
    from mc import FeasibilityModel, ArcFlowModel
    sfn = build_demo_sfn()
    models = []
    for a in DEMO_ALPHAS:
        cL, cU = bounds(sfn.fuzzy_costs, a)
        gL, gU = bounds(sfn.fuzzy_emissions, a)
        for c, g in ((cL, gL), (cU, gU)):
            models.append((FeasibilityModel(sfn, DEMO_D, c, DEMO_B, g, DEMO_G),
                           ArcFlowModel(sfn, DEMO_D, c, DEMO_B, g, DEMO_G)))
    differ = feasible = 0
    t_path = t_arc = 0.0
    for x in chunk:
        x = np.array(x)
        for mp, ma in models:
            t = time.perf_counter(); fp = mp.feasible(x); t_path += time.perf_counter() - t
            t = time.perf_counter(); fa = ma.feasible(x); t_arc += time.perf_counter() - t
            differ += fp != fa
            feasible += fp
    return differ, feasible, len(chunk) * len(models), t_path, t_arc


def exp_e2():
    sfn = build_demo_sfn()
    states = list(itertools.product(*[range(w + 1) for w in sfn.max_capacities]))
    n = 12
    chunks = [states[i::n] for i in range(n)]
    with ProcessPoolExecutor(max_workers=n) as ex:
        out = list(ex.map(_e2_chunk, chunks))
    differ, feasible, pairs, tp, ta = map(sum, zip(*out))
    write_csv("r1_e2.csv", ["quantity", "value"],
              [["states", len(states)], ["programs_per_state", 2 * len(DEMO_ALPHAS)],
               ["state_program_pairs", pairs], ["disagreements", differ], ["feasible_pairs", feasible],
               ["ms_per_solve_path", tp / pairs * 1000], ["ms_per_solve_arc", ta / pairs * 1000]])


# ------------------------------------------------------------------
# E3: scalability
# ------------------------------------------------------------------
E3_H, E3_K = 1000, 5                 # trials used for the run-time measurements
PATH_LIMIT = 3000                    # path-based program built only up to this many paths
                                     # (corridor with 8 legs, 6561 paths: about 0.6 s per trial, not run)


def _timed_build(make_sfn, d, B, G, alphas, formulation):
    from mc import FORMULATIONS
    sfn = make_sfn()
    t = time.perf_counter()
    for a in alphas:
        cL, cU = bounds(sfn.fuzzy_costs, a)
        gL, gU = bounds(sfn.fuzzy_emissions, a)
        FORMULATIONS[formulation](sfn, d, cL, B, gL, G)
        FORMULATIONS[formulation](sfn, d, cU, B, gU, G)
    return time.perf_counter() - t


def _scal_instance(label, make_sfn, n_paths, d, seed, alphas=CASE_ALPHAS):
    """One row: sizes, R*, run times of the path-based and the arc-flow program, non-fuzzy run."""
    from mc import mc_fuzzy, mc_crisp
    t = time.perf_counter()
    sfn_arc = make_sfn(False)
    B, G = reference_caps(sfn_arc, d)
    row = dict(instance=label, arcs=sfn_arc.n_arcs, nodes=len({v for a in sfn_arc.arcs for v in a}),
               paths=n_paths, d=d, B=B, G=G)
    ra = mc_fuzzy(sfn_arc, d, B, alphas, G=G, H=E3_H, K=E3_K, seed=seed, formulation="arc")
    se = ra["R_star_runs"].std(ddof=1) / np.sqrt(E3_K)
    row.update(R_star=ra["R_star"], se_R_star=se, R_lower0=ra["r_worst"][0], R_upper0=ra["r_best"][0],
               R_crisp_from_fuzzy=ra["r_best"][-1], solves_per_trial=ra["solves_per_trial"],
               ms_trial_arc=ra["elapsed"] / (E3_H * E3_K) * 1000,
               build_s_arc=_timed_build(lambda: make_sfn(False), d, B, G, alphas, "arc"))
    rc = mc_crisp(sfn_arc, d, B, G, H=E3_H, K=E3_K, seed=seed, formulation="arc")
    row.update(R_nonfuzzy=rc["R"], se_nonfuzzy=rc["se"],
               ms_trial_nonfuzzy_arc=rc["elapsed"] / (E3_H * E3_K) * 1000)
    if n_paths <= PATH_LIMIT:
        t = time.perf_counter()
        sfn_path = make_sfn(True)
        enum_s = time.perf_counter() - t
        assert sfn_path.n_paths == n_paths, (sfn_path.n_paths, n_paths)
        rp = mc_fuzzy(sfn_path, d, B, alphas, G=G, H=E3_H, K=E3_K, seed=seed, formulation="path")
        same = np.array_equal(rp["S_best"], ra["S_best"]) and np.array_equal(rp["S_worst"], ra["S_worst"])
        rcp = mc_crisp(sfn_path, d, B, G, H=E3_H, K=E3_K, seed=seed, formulation="path")
        row.update(ms_trial_nonfuzzy_path=rcp["elapsed"] / (E3_H * E3_K) * 1000)
        row.update(ms_trial_path=rp["elapsed"] / (E3_H * E3_K) * 1000, path_enumeration_s=enum_s,
                   build_s_path=_timed_build(lambda: make_sfn(True), d, B, G, alphas, "path"),
                   same_indicators=int(same))
    print(f"  {label}: {row}", flush=True)
    return row


def _grid_maker(n):
    def make(with_paths):
        return build_grid_sfn(n, n, seed=42)       # the builder always enumerates the paths
    return make


def _corridor_maker(L):
    def make(with_paths):
        return build_case_sfn(n_legs=L, with_paths=with_paths)[0]
    return make


def exp_e3():
    one_thread()
    from math import comb
    from mc import mc_fuzzy
    import json
    from mc import mc_crisp
    rows = []
    partial = os.path.join(RES, "r1_e3_partial.json")      # rows of an interrupted run (same settings)
    done = {r["instance"]: r for r in json.load(open(partial))} if os.path.exists(partial) else {}
    for L in (3, 4, 5, 6, 7, 8, 10, 12):
        label = f"corridor {L} legs"
        if label in done:
            row = done[label]
            if "ms_trial_path" in row and "ms_trial_nonfuzzy_path" not in row:
                rcp = mc_crisp(_corridor_maker(L)(True), CASE_D, row["B"], row["G"], H=E3_H, K=E3_K,
                               seed=CASE_SEED, formulation="path")
                row["ms_trial_nonfuzzy_path"] = rcp["elapsed"] / (E3_H * E3_K) * 1000
            rows.append(row)
            continue
        rows.append(_scal_instance(label, _corridor_maker(L), 3 ** L, CASE_D, CASE_SEED))
    for n in (3, 4, 5, 6, 7):
        rows.append(_scal_instance(f"grid {n}x{n}", _grid_maker(n), comb(2 * n - 2, n - 1), 3, CASE_SEED))
    keys = ["instance", "nodes", "arcs", "paths", "d", "B", "G", "R_lower0", "R_upper0", "R_star", "se_R_star",
            "R_crisp_from_fuzzy", "R_nonfuzzy", "se_nonfuzzy", "solves_per_trial", "ms_trial_path",
            "ms_trial_arc", "ms_trial_nonfuzzy_path", "ms_trial_nonfuzzy_arc", "path_enumeration_s", "build_s_path", "build_s_arc",
            "same_indicators"]
    write_csv("r1_e3_instances.csv", keys, [[r.get(k, "") for k in keys] for r in rows])

    # run time against the number of trials and of levels (case study, path-based as in the paper)
    sfn = _case()
    B, G = reference_caps(sfn, CASE_D)
    rows = []
    for H in (500, 1000, 2000, 4000):
        r = mc_fuzzy(sfn, CASE_D, B, CASE_ALPHAS, G=G, H=H, K=5, seed=CASE_SEED, keep_indicators=False)
        rows.append(["trials", H * 5, len(CASE_ALPHAS), "monotone", r["elapsed"], r["solves_per_trial"],
                     r["R_star"]])
    for tau in (3, 6, 11, 21, 41):
        a = np.round(np.linspace(0, 1, tau), 10)
        for mono in (True, False):
            r = mc_fuzzy(sfn, CASE_D, B, a, G=G, H=E3_H, K=E3_K, seed=CASE_SEED, monotone=mono,
                         keep_indicators=False)
            rows.append(["levels", E3_H * E3_K, tau, "monotone" if mono else "all programs", r["elapsed"],
                         r["solves_per_trial"], r["R_star"]])
    write_csv("r1_e3_time.csv", ["series", "trials", "tau", "evaluation", "elapsed_s", "solves_per_trial",
                                 "R_star"], rows)

    # non-fuzzy comparison on the example (exact and Monte Carlo) and on the case study
    from exact import exact_fuzzy
    from mc import mc_crisp
    demo = build_demo_sfn()
    t = time.perf_counter(); ef = exact_fuzzy(demo, DEMO_D, DEMO_B, DEMO_ALPHAS, G=DEMO_G)
    t_fuzzy = time.perf_counter() - t
    t = time.perf_counter(); ec = exact_fuzzy(demo, DEMO_D, DEMO_B, [1.0], G=DEMO_G)
    t_crisp = time.perf_counter() - t
    mf = mc_fuzzy(demo, DEMO_D, DEMO_B, DEMO_ALPHAS, G=DEMO_G, H=DEMO_H, K=DEMO_K, seed=DEMO_SEED,
                  keep_indicators=False)
    mcr = mc_crisp(demo, DEMO_D, DEMO_B, DEMO_G, H=DEMO_H, K=DEMO_K, seed=DEMO_SEED)
    cf = mc_fuzzy(sfn, CASE_D, B, CASE_ALPHAS, G=G, H=E3_H, K=E3_K, seed=CASE_SEED, keep_indicators=False)
    cc = mc_crisp(sfn, CASE_D, B, G, H=CASE_H, K=CASE_K, seed=CASE_SEED)
    write_csv("r1_e3_nonfuzzy.csv", ["quantity", "value"], [
        ["demo_exact_nonfuzzy_R", ec["r_best"][0]], ["demo_exact_nonfuzzy_s", t_crisp],
        ["demo_exact_fuzzy_lower0", ef["r_worst"][0]], ["demo_exact_fuzzy_upper0", ef["r_best"][0]],
        ["demo_exact_fuzzy_Rstar", ef["R_star"]], ["demo_exact_fuzzy_s", t_fuzzy],
        ["demo_mc_nonfuzzy_R", mcr["R"]], ["demo_mc_nonfuzzy_se", mcr["se"]],
        ["demo_mc_nonfuzzy_ms_trial", mcr["elapsed"] / (DEMO_H * DEMO_K) * 1000],
        ["demo_mc_fuzzy_Rstar", mf["R_star"]],
        ["demo_mc_fuzzy_ms_trial", mf["elapsed"] / (DEMO_H * DEMO_K) * 1000],
        ["demo_mc_fuzzy_solves", mf["solves_per_trial"]],
        ["case_mc_nonfuzzy_R", cc["R"]], ["case_mc_nonfuzzy_se", cc["se"]],
        ["case_mc_nonfuzzy_ms_trial", cc["elapsed"] / (CASE_H * CASE_K) * 1000],
        ["case_mc_fuzzy_ms_trial", cf["elapsed"] / (E3_H * E3_K) * 1000],
        ["case_mc_fuzzy_solves", cf["solves_per_trial"]],
    ])


# ------------------------------------------------------------------
# E4: dependent barge capacities (common water level)
# ------------------------------------------------------------------
def _barge_arcs():
    _, info = build_case_sfn()
    return [i for i, m in enumerate(info["info"]) if m["kind"] == "line-haul" and m["mode"] == "barge"]


def _case_options():
    import copy
    cap2 = copy.deepcopy(nw.CASE_CAPACITY); cap2["rail"] = list(cap2["rail"])
    cap2["rail"][1] = (5, nw._binomial_pmf(5, 0.90))
    cap3 = copy.deepcopy(nw.CASE_CAPACITY); cap3["barge"] = list(cap3["barge"])
    cap3["barge"][1] = nw.CASE_CAPACITY["barge"][0]
    cap4 = copy.deepcopy(nw.CASE_CAPACITY); cap4["road"] = [(8, nw._binomial_pmf(8, 0.95))] * 3
    return {"base": {}, "O1": dict(capacity=cap2), "O2": dict(capacity=cap3), "O3": dict(capacity=cap4),
            "O4": dict(transfer_capacity=(6, nw._binomial_pmf(6, 0.90)))}


class _CaseBuilder:
    def __init__(self, kw):
        self.kw = kw

    def __call__(self):
        return build_case_sfn(**self.kw)[0]


RHOS = (0.0, 0.25, 0.5, 0.75, 1.0)


def exp_e4():
    B, G = case_caps()
    barge = _barge_arcs()
    jobs = []
    for rho in RHOS:
        for name, kw in _case_options().items():
            jobs.append(dict(name=(rho, name), build=_CaseBuilder(kw), d=CASE_D, B=B, G=G, alphas=CASE_ALPHAS,
                             H=CASE_H, K=CASE_K, seed=CASE_SEED, groups=[barge], rho=rho))
        jobs.append(dict(name=(rho, "no caps"), build=_CaseBuilder({}), d=CASE_D, B=1e12, G=1e12,
                         alphas=CASE_ALPHAS, H=CASE_H, K=CASE_K, seed=CASE_SEED, groups=[barge], rho=rho))
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        res = {r["name"]: r for r in ex.map(_mc_job, jobs)}
    rows = []
    for rho in RHOS:
        base = res[(rho, "base")]
        for name in ("base", "O1", "O2", "O3", "O4", "no caps"):
            r = res[(rho, name)]
            se = r["R_star_runs"].std(ddof=1) / np.sqrt(CASE_K)
            diff = r["R_star_runs"] - base["R_star_runs"]
            rows.append([rho, name, r["r_worst"][0], r["r_best"][0], r["r_best"][-1], r["R_star"], se,
                         diff.mean(), diff.std(ddof=1) / np.sqrt(CASE_K)])
    write_csv("r1_e4.csv", ["rho", "scenario", "R_lower_alpha0", "R_upper_alpha0", "R_crisp", "R_star",
                            "se_R_star", "delta_R_star", "se_delta"], rows)
    rows = [[rho, a, res[(rho, "base")]["r_worst"][k], res[(rho, "base")]["r_best"][k]]
            for rho in RHOS for k, a in enumerate(CASE_ALPHAS)]
    write_csv("r1_e4_bounds.csv", ["rho", "alpha", "R_lower", "R_upper"], rows)


# ------------------------------------------------------------------
# E5: spreads and trapezoidal fuzzy numbers
# ------------------------------------------------------------------
def exp_e5demo():
    from exact import exact_fuzzy
    rows = []
    for spread in (0.05, 0.10, 0.20, 0.30):
        for core in ((0.0, 0.25, 0.5) if spread == 0.10 else (0.0,)):
            sfn = build_demo_sfn(spread)
            if core:
                sfn.fuzzy_costs = [to_trapezoid(t, core) for t in sfn.fuzzy_costs]
                sfn.fuzzy_emissions = [to_trapezoid(t, core) for t in sfn.fuzzy_emissions]
            r = exact_fuzzy(sfn, DEMO_D, DEMO_B, DEMO_ALPHAS, G=DEMO_G)
            rows.append(["triangular" if not core else "trapezoidal", spread, core, r["r_worst"][0],
                         r["r_best"][0], r["r_worst"][-1], r["r_best"][-1],
                         defuzzify_gmir(r["r_worst"], r["r_best"], DEMO_ALPHAS)])
    write_csv("r1_e5_demo.csv", ["shape", "spread", "core", "R_lower_alpha0", "R_upper_alpha0",
                                 "R_lower_alpha1", "R_upper_alpha1", "R_star"], rows)


class _ShapedCase:
    def __init__(self, factor, core):
        self.factor, self.core = factor, core

    def __call__(self):
        sfn = build_case_sfn()[0]
        for attr in ("fuzzy_costs", "fuzzy_emissions"):
            tf = [scale_spread(t, self.factor) for t in getattr(sfn, attr)]
            assert all(t.l >= 0 for t in tf), "negative lower end"
            if self.core:
                tf = [to_trapezoid(t, self.core) for t in tf]
            setattr(sfn, attr, tf)
        return sfn


def exp_e5case():
    B, G = case_caps()
    settings = [(0.5, 0.0), (0.75, 0.0), (1.0, 0.0), (1.25, 0.0), (1.0, 0.25), (1.0, 0.5)]
    jobs = [dict(name=s, build=_ShapedCase(*s), d=CASE_D, B=B, G=G, alphas=CASE_ALPHAS, H=CASE_H, K=CASE_K,
                 seed=CASE_SEED) for s in settings]
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        res = {r["name"]: r for r in ex.map(_mc_job, jobs)}
    rows = []
    for s in settings:
        r = res[s]
        se = r["R_star_runs"].std(ddof=1) / np.sqrt(CASE_K)
        rows.append(["triangular" if not s[1] else "trapezoidal", s[0], s[1], r["r_worst"][0], r["r_best"][0],
                     r["r_worst"][-1], r["r_best"][-1], r["R_star"], se])
    write_csv("r1_e5_case.csv", ["shape", "spread_factor", "core", "R_lower_alpha0", "R_upper_alpha0",
                                 "R_lower_alpha1", "R_upper_alpha1", "R_star", "se_R_star"], rows)


EXPERIMENTS = dict(remark=exp_remark, e1demo=exp_e1demo, e1case=exp_e1case, e2=exp_e2, e3=exp_e3,
                   e4=exp_e4, e5demo=exp_e5demo, e5case=exp_e5case)


if __name__ == "__main__":
    names = sys.argv[1:] or ["all"]
    if names == ["all"]:
        names = list(EXPERIMENTS)
    for n in names:
        print(f"[{n}]", flush=True)
        t0 = time.perf_counter()
        EXPERIMENTS[n]()
        print(f"[{n}] done in {time.perf_counter() - t0:.0f} s", flush=True)
