#!/usr/bin/env python3
"""
check_consistency.py
====================
Independent checks of the demonstrated example (paper Section 5) and the case study (Section 6).

The numbers in results/demo_*.csv, paper/tables/demo_*.tex and
paper/tables/demo_macros.tex are recomputed here by routes that do not
reuse the RSDP or the Gurobi code paths:

  1. alpha-cuts           closed form of Eq. (9) from the arc data csv
  2. exact bounds         brute-force enumeration of all capacity states with
                          the (d, B, G)-MP criterion of Proposition 1
                          (instead of RSDP)
  3. GMIR                 Eq. (11) from the brute-force bounds
  4. single trial         roulette wheel of Eq. (13) applied by hand to the
                          printed random numbers; every reported flow is
                          checked against Eqs. (15)-(18) directly
  5. tables / macros      every value in the .tex tables and macros equals
                          the csv value it was generated from
  6. hand-typed numbers   decimal numbers in sections/demo.tex that are not
                          macros are listed for manual review

Usage:
    python code/check_consistency.py
"""

import csv
import itertools
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
TAB = os.path.join(ROOT, "paper", "tables")
SEC = os.path.join(ROOT, "paper", "sections")
ALPHAS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
TOL = 5e-5          # tables print 4 decimals

failures = []


def check(cond, msg):
    print(f"  [{'OK' if cond else 'FAIL'}] {msg}")
    if not cond:
        failures.append(msg)


def read_csv(name):
    with open(os.path.join(RES, name)) as f:
        return list(csv.DictReader(f))


def macros():
    out = {}
    for line in open(os.path.join(TAB, "demo_macros.tex")):
        m = re.match(r"\\newcommand\{\\(\w+)\}\{(.*)\}\s*$", line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def tex_rows(name):
    rows = []
    for line in open(os.path.join(TAB, name)):
        if line.startswith("%") or not line.strip():
            continue
        rows.append([c.strip() for c in line.strip().rstrip("\\").split("&")])
    return rows


def main():
    mac = macros()
    d, B, G = int(mac["DemoD"]), float(mac["DemoB"]), float(mac["DemoG"])

    # ------------------------------------------------------------------
    print("1. Network data and alpha-cuts")
    net = read_csv("demo_network.csv")
    n = len(net)
    W = np.array([int(r["W"]) for r in net])
    cl, cm, cu = (np.array([float(r[k]) for r in net]) for k in ("c_l", "c_m", "c_u"))
    gl, gm, gu = (np.array([float(r[k]) for r in net]) for k in ("g_l", "g_m", "g_u"))
    pmf = [np.array([float(r[f"p{k}"]) for k in range(W[i] + 1)]) for i, r in enumerate(net)]
    check(all(abs(p.sum() - 1) < 1e-12 for p in pmf), "every arc pmf sums to 1")
    spread = float(mac["DemoSpread"]) / 100
    check(np.allclose(cl, cm * (1 - spread)) and np.allclose(cu, cm * (1 + spread))
          and np.allclose(gl, gm * (1 - spread)) and np.allclose(gu, gm * (1 + spread)),
          f"TFNs are symmetric with relative spread {spread:.2f}")

    a = float(mac["DemoAlphaStep"])
    ac = read_csv("demo_alphacut.csv")
    exp = np.c_[cl + a * (cm - cl), cu - a * (cu - cm), gl + a * (gm - gl), gu - a * (gu - gm)]
    got = np.array([[float(r[k]) for k in ("cL", "cU", "gL", "gU")] for r in ac])
    check(np.allclose(exp, got), f"alpha-cut csv equals Eq. (9) at alpha = {a}")
    rows = tex_rows("demo_alphacut.tex")
    tex_vals = np.array([[float(x) for x in re.findall(r"[-\d.]+", " ".join(r[1:]))] for r in rows])
    check(np.allclose(tex_vals, got, atol=0.005), "alpha-cut table equals csv (2 decimals)")

    # ------------------------------------------------------------------
    print("2. Exact bounds by brute-force enumeration (no RSDP)")
    paths = [[0, 3], [0, 4, 7], [0, 1, 5], [0, 1, 6, 7], [2, 5], [2, 6, 7]]   # P1..P6, 0-based
    delta = np.zeros((n, len(paths)), dtype=int)
    for j, p in enumerate(paths):
        delta[p, j] = 1
    kappa = [min(W[i] for i in p) for p in paths]
    loads = set()
    for z in itertools.product(*[range(k + 1) for k in kappa]):
        if sum(z) == d:
            y = delta @ np.array(z)
            if np.all(y <= W):
                loads.add(tuple(y))
    loads = np.array(sorted(loads))
    minimal = np.array([y for y in loads
                        if not np.any(np.all(loads <= y, axis=1) & np.any(loads < y, axis=1))])
    check(len(minimal) == int(mac["DemoQ"]), f"q = {len(minimal)} d-MPs (macro {mac['DemoQ']})")
    dmps_csv = np.array([[int(r[f"x{i+1}"]) for i in range(n)] for r in read_csv("demo_dmps.csv")])
    check({tuple(r) for r in minimal} == {tuple(r) for r in dmps_csv}, "d-MP set equals demo_dmps.csv")

    states = np.array(list(itertools.product(*[range(w + 1) for w in W])), dtype=np.int8)
    prob = np.ones(len(states))
    for i in range(n):
        prob *= pmf[i][states[:, i]]
    check(abs(prob.sum() - 1) < 1e-9, f"{len(states)} states, total probability 1")

    def rel(c, g):
        keep = minimal[(minimal @ c <= B + 1e-9) & (minimal @ g <= G + 1e-9)]
        ok = np.zeros(len(states), dtype=bool)
        for y in keep:
            ok |= np.all(states >= y, axis=1)
        return prob[ok].sum(), len(keep)

    iv = read_csv("demo_intervals.csv")
    lo, up = [], []
    for k, al in enumerate(ALPHAS):
        r_up, n_l = rel(cl + al * (cm - cl), gl + al * (gm - gl))
        r_lo, n_u = rel(cu - al * (cu - cm), gu - al * (gu - gm))
        lo.append(r_lo); up.append(r_up)
        row = iv[k]
        check(abs(r_lo - float(row["R_lower_exact"])) < 1e-12 and abs(r_up - float(row["R_upper_exact"])) < 1e-12
              and n_l == int(row["n_L"]) and n_u == int(row["n_U"]),
              f"alpha={al}: brute force [{r_lo:.6f}, {r_up:.6f}], n=({n_u},{n_l}) equals RSDP csv")
        z_lo = abs(float(row["R_lower_mc"]) - r_lo) / max(float(row["se_lower"]), 1e-12)
        z_up = abs(float(row["R_upper_mc"]) - r_up) / max(float(row["se_upper"]), 1e-12)
        check(max(z_lo, z_up) <= float(mac["DemoMaxZ"]) + 0.005, f"alpha={al}: MC within macro max|z|")
    check(all(np.diff(up) <= 1e-12) and all(np.diff(lo) >= -1e-12) and abs(lo[-1] - up[-1]) < 1e-12,
          "Proposition 2(ii): upper nonincreasing, lower nondecreasing, equal at alpha = 1")
    r_free = prob[np.any([np.all(states >= y, axis=1) for y in minimal], axis=0)].sum()
    check(abs(r_free - float(mac["DemoRd"])) < TOL, f"reliability without caps {r_free:.4f} = macro")
    check(abs(lo[-1] - float(mac["DemoRcrisp"])) < TOL, "crisp reliability macro")

    pt = read_csv("demo_paths.csv")
    ok = all(int(r["kappa"]) == kappa[j] and abs(float(r["cost_mode"]) - delta[:, j] @ cm) < 1e-9
             and abs(float(r["emission_mode"]) - delta[:, j] @ gm) < 1e-9 for j, r in enumerate(pt))
    check(ok, "path table: kappa, modal path cost and emission")
    pc, pe = delta.T @ cm, delta.T @ gm
    check(np.argmax(pc) == 0 and np.argmin(pe) == 0 and np.argmin(pc) == 4
          and np.argmax(gm) == 5 and np.argmax(pe) == 2 and delta[5, 2] == 1 and delta[5, 4] == 1,
          "text claim: P1 most expensive/cleanest, P5 cheapest, a6 max arc emission, P3 max path emission, P3 and P5 use a6")
    check(mac["DemoAlphas"] == ", ".join(f"{x:g}" for x in ALPHAS), "Delta macro equals the alpha grid")

    # ------------------------------------------------------------------
    print("3. GMIR")
    al = np.array(ALPHAS)
    rstar = float(al @ ((np.array(lo) + np.array(up)) / 2) / al.sum())
    check(abs(rstar - float(mac["DemoRstarExact"])) < TOL, f"R* = {rstar:.4f} equals macro")
    c_min, c_max = (minimal @ cm).min(), (minimal @ cm).max()
    e_min, e_max = (minimal @ gm).min(), (minimal @ gm).max()
    check([c_min, c_max, e_min, e_max] == [float(mac[k]) for k in
          ("DemoCostMin", "DemoCostMax", "DemoEmisMin", "DemoEmisMax")], "modal cost/emission ranges")

    # ------------------------------------------------------------------
    print("4. Single trial")
    u = np.array([float(v) for v in mac["DemoSampleU"].split(",")])
    x = []
    for i in range(n):
        F = np.cumsum(pmf[i])
        x.append(min(int(np.sum(u[i] >= F)), W[i]))
    x_mac = [int(v) for v in re.findall(r"\d+", mac["DemoSampleX"])]
    check(x == x_mac, f"roulette wheel on printed u gives X = {tuple(x)}")
    # (u is printed to 4 decimals; check that rounding cannot flip a state)
    for i in range(n):
        F = np.concatenate([[0], np.cumsum(pmf[i])])
        assert np.min(np.abs(F - u[i])) > 5e-5, "printed u too close to a CDF step"
    sample = read_csv("demo_sample.csv")
    X = np.array(x)
    for r in sample:
        al_, side = float(r["alpha"]), r["bound"]
        c = cl + al_ * (cm - cl) if side == "L" else cu - al_ * (cu - cm)
        g = gl + al_ * (gm - gl) if side == "L" else gu - al_ * (gu - gm)
        truth = bool(np.any([np.all(X >= y) for y in minimal[(minimal @ c <= B + 1e-9) & (minimal @ g <= G + 1e-9)]]))
        feas = r["feasible"] == "1"
        msg = f"alpha={al_} {side}: feasible={feas} equals d-MP criterion"
        if feas:
            z = np.array([int(v) for v in re.findall(r"\d+", r["z"])])
            y = delta @ z
            ok = z.sum() == d and np.all(y <= X) and abs(c @ y - float(r["cost"])) < 1e-9 \
                and abs(g @ y - float(r["emission"])) < 1e-9 and c @ y <= B + 1e-9 and g @ y <= G + 1e-9
            check(ok and truth, msg + "; flow satisfies Eqs. (15)-(18), cost/emission reproduced")
        else:
            check(not truth, msg)

    fl = [r["feasible"] == "1" for r in sample if r["bound"] == "L"]
    fu = [r["feasible"] == "1" for r in sample if r["bound"] == "U"]
    k_u = fu.index(True)
    check(all(fl) and not any(fu[:k_u]) and all(fu[k_u:])
          and mac["DemoSampleUFirst"] == f"{ALPHAS[k_u]:g}"
          and mac["DemoSampleUInfeasible"] == ", ".join(f"{x:g}" for x in ALPHAS[:k_u]),
          "single-trial feasibility pattern matches the text macros")
    gl_, gu_ = int(mac["DemoRelaxGapL"].replace("{,}", "")), int(mac["DemoRelaxGapU"].replace("{,}", ""))
    check(gl_ + gu_ == int(mac["DemoRelaxGap"].replace("{,}", ""))
          and int(mac["DemoRelaxChecks"].replace("{,}", "")) == int(mac["DemoRelaxStates"].replace("{,}", "")) * 2 * len(ALPHAS),
          "Remark 1 counts: gaps L + U = total; checks = states x 2*tau")

    # ------------------------------------------------------------------
    print("5. Tables and macros against csv")
    rows = tex_rows("demo_intervals.tex")
    for k, r in enumerate(rows):
        nums = [float(v) for v in re.findall(r"\d+\.\d+|\d+", " & ".join(r))]
        c = iv[k]
        expv = [float(c["alpha"]), int(c["n_U"]), int(c["n_L"]), float(c["R_lower_exact"]), float(c["R_upper_exact"]),
                float(c["R_lower_mc"]), float(c["se_lower"]), float(c["R_upper_mc"]), float(c["se_upper"])]
        check(np.allclose(nums, expv, atol=TOL), f"interval table row alpha={c['alpha']}")
    att = read_csv("demo_attributes.csv")
    for r, c in zip(tex_rows("demo_attributes.tex"), att):
        nums = [float(v) for v in r[1:]]
        check(np.allclose(nums, [float(c[k]) for k in ("R_lower_alpha0", "R_upper_alpha0", "R_crisp", "R_star")],
                          atol=TOL), f"attribute table row {c['case']}")
    both = att[-1]
    check(abs(float(both["R_star"]) - rstar) < 1e-12, "attribute table 'both' row equals brute-force R*")
    others = att[:-1]
    check(all(float(both[k]) <= float(o[k]) + 1e-12 for o in others
              for k in ("R_lower_alpha0", "R_upper_alpha0", "R_crisp", "R_star")),
          "no value under both caps exceeds a single-cap value (text claim)")
    mac_csv = {r["name"]: r["value"] for r in read_csv("demo_macros.csv")}
    check(mac_csv == mac, "demo_macros.tex equals demo_macros.csv")

    # ------------------------------------------------------------------
    print("6. Hand-typed decimals in sections/demo.tex (review manually)")
    if os.path.exists(os.path.join(SEC, "demo.tex")):      # manuscript source, not part of this repository
        text = open(os.path.join(SEC, "demo.tex")).read()
        text = re.sub(r"%.*", "", text)
        text = re.sub(r"\\(label|ref|input|tabinput|includegraphics|cite)\{[^}]*\}", "", text)
        text = re.sub(r"\\(begin|end)\{[^}]*\}(\{[^}]*\})?", "", text)
        text = re.sub(r"\[width=[^\]]*\]|\{(c|l|r| )+\}|\\cmidrule\([^)]*\)\{[^}]*\}", "", text)
        for m in sorted(set(re.findall(r"(?<![\w\\{])\d+(?:\.\d+)?", text)), key=lambda s: float(s)):
            print(f"    {m}")

    else:
        print("    (skipped: the manuscript source is not included)")

    check_case()

    print()
    if failures:
        print(f"{len(failures)} check(s) FAILED")
        sys.exit(1)
    print("All consistency checks passed.")


def check_case():
    """Section 6: recompute the case-study inputs and check tables, macros and text claims."""
    print("7. Case study")
    path = os.path.join(TAB, "case_macros.tex")
    mac = {}
    for line in open(path):
        m = re.match(r"\\newcommand\{\\(\w+)\}\{(.*)\}\s*$", line)
        if m:
            mac[m.group(1)] = m.group(2)
    num_ = lambda v: float(v.replace("{,}", ""))
    data = read_csv("case_data.csv")
    t = num_(mac["CaseTonnes"])
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import network as nw
    sfn, info = nw.build_case_sfn()
    ok = True
    for r in data:
        legn = ["Rotterdam--Duisburg", "Duisburg--Mannheim", "Mannheim--Basel"].index(r["leg"])
        i = next(k for k, m in enumerate(info["info"]) if m["kind"] == "line-haul"
                 and m["mode"] == r["mode"] and m["leg"] == legn + 1)
        km = float(r["km"])
        c, g = sfn.fuzzy_costs[i], sfn.fuzzy_emissions[i]
        ok &= np.allclose([c.l, c.m, c.u], [float(r[k]) * t * km for k in ("c_l", "c_m", "c_u")])
        ok &= np.allclose([g.l, g.m, g.u], [float(r[k]) * t * km / 1000 for k in ("g_l", "g_m", "g_u")])
        ok &= int(r["W"]) == sfn.max_capacities[i]
    check(ok, "line-haul coefficients = per-tkm data x tonnes x km (csv vs network builder)")
    check(sfn.n_arcs == int(mac["CaseArcs"]) == 27 and sfn.n_paths == int(mac["CasePaths"]) == 27,
          "27 arcs and 27 minimal paths")
    cost = {(r["mode"], r["leg"]): float(r["c_m"]) * t * float(r["km"]) for r in data}
    emis = {(r["mode"], r["leg"]): float(r["g_m"]) * t * float(r["km"]) / 1000 for r in data}
    legs = ["Rotterdam--Duisburg", "Duisburg--Mannheim", "Mannheim--Basel"]
    nr, nb = int(mac["CasePlanRail"]), int(mac["CasePlanBarge"])
    c_star = sum(nr * cost[("rail", l)] + nb * cost[("barge", l)] for l in legs)
    g_star = sum(nr * emis[("rail", l)] + nb * emis[("barge", l)] for l in legs)
    check(nr + nb == int(mac["CaseD"]) and abs(c_star - num_(mac["CaseCstar"])) < 0.5
          and abs(g_star - num_(mac["CaseGstar"])) < 0.5,
          f"C* = {c_star:.0f} and Gamma* = {g_star:.0f} reproduced by hand from the rail/barge plan")
    cu_ = {(r["mode"], r["leg"]): float(r["c_u"]) * t * float(r["km"]) for r in data}
    gu_ = {(r["mode"], r["leg"]): float(r["g_u"]) * t * float(r["km"]) / 1000 for r in data}
    c_pes = sum(nr * cu_[("rail", l)] + nb * cu_[("barge", l)] for l in legs)
    g_pes = sum(nr * gu_[("rail", l)] + nb * gu_[("barge", l)] for l in legs)
    check(abs(c_pes - num_(mac["CasePessPlanCost"])) < 0.5 and abs(g_pes - num_(mac["CasePessPlanEmis"])) < 0.5
          and c_pes <= num_(mac["CaseB"]) and g_pes <= num_(mac["CaseG"]) and g_pes > 0.99 * num_(mac["CaseG"]),
          f"text claim: pessimistic rail/barge plan ({c_pes:.0f} EUR, {g_pes:.0f} kg) just within both caps")
    check(abs(num_(mac["CaseB"]) - float(mac["CaseKB"]) * c_star) < 1 and
          abs(num_(mac["CaseG"]) - float(mac["CaseKG"]) * g_star) < 1, "B and G macros")

    base = read_csv("case_base.csv")
    al = np.array([float(r["alpha"]) for r in base])     # the case study has its own alpha grid
    check(len(al) == int(mac["CaseTau"]) and np.allclose(np.diff(al), float(mac["CaseAlphaStep"])),
          "case-study alpha grid matches CaseTau and CaseAlphaStep")
    lo = np.array([float(r["R_lower"]) for r in base]); up = np.array([float(r["R_upper"]) for r in base])
    check(abs(float(al @ ((lo + up) / 2) / al.sum()) - float(mac["CaseRstar"])) < 5e-5,
          "R* macro equals GMIR of the base-case bounds")
    rows = tex_rows("case_base.tex")
    check(all(np.allclose([float(x) for x in re.findall(r"\d+\.\d+", " ".join(r))],
                          [float(b["alpha"]), float(b["R_lower"]), float(b["se_lower"]), float(b["R_upper"]),
                           float(b["se_upper"]), (float(b["R_lower"]) + float(b["R_upper"])) / 2], atol=5e-5)
              for r, b in zip(rows, base)), "base-case table equals csv")
    caps = read_csv("case_caps.csv")
    rd = float(caps[0]["R_star"])
    check(abs(rd - float(mac["CaseRd"])) < 5e-5 and 0.30 <= 1 - float(mac["CaseRstar"]) / rd <= 0.37,
          "text claim: caps reduce reliability by about one third")
    single = [float(c["R_star"]) for c in caps[1:3]]
    check(abs(single[0] - float(mac["CaseRstarBudget"])) < 5e-5 and abs(single[1] - float(mac["CaseRstarEmis"])) < 5e-5
          and float(caps[3]["R_star"]) < min(single), "text claim: single-cap R* macros; both caps lower than either")
    opts = read_csv("case_options.csv")
    gains = {o["option"]: float(o["delta_R_star"]) for o in opts}
    order = sorted(gains, key=lambda k: -gains[k])
    check(", ".join(order) == mac["CaseOptionOrder"] and order[0] == "O2" and order[1] == "O1"
          and gains["O3"] < 0.005 and gains["O4"] < 0.005, f"text claim: option ranking {order}, O3/O4 small")
    sweep = read_csv("case_sweep.csv")
    tight = [float(r["R_star"]) for r in sweep if r["kG"] == "1.05"]
    loose_range = max(float(r["R_star"]) for r in sweep if r["kG"] == "none") - min(
        float(r["R_star"]) for r in sweep if r["kG"] == "none")
    check(abs(tight[0] - float(mac["CaseSweepTightest"])) < 5e-5 and abs(tight[-1] - float(mac["CaseSweepTightNoBudget"])) < 5e-5
          and max(tight) - min(tight) < 0.1 * loose_range,
          "text claim: at the tightest cap the budget changes R* little (range < 10% of the no-cap range)")
    loose = [float(r["R_star"]) for r in sweep if r["kG"] == "1.3"]
    check(all(np.diff(loose) > 0.05), "text claim: at a loose cap the budget separates the curves")
    check(abs(gains["O1"] - float(mac["CaseGainOne"])) < 5e-5 and abs(gains["O4"] - float(mac["CaseGainFour"])) < 5e-5,
          "O1 and O4 gain macros equal the options csv")
    sw = {(r["kB"], r["kG"]): float(r["R_star"]) for r in sweep}
    kgs = [k for k in dict.fromkeys(r["kG"] for r in sweep) if k != "none"]
    kbs = list(dict.fromkeys(r["kB"] for r in sweep))
    spread = {k: max(sw[(b, k)] for b in kbs) - min(sw[(b, k)] for b in kbs) for k in kgs}
    kc = float(mac["CaseSweepCloseKG"])
    check(all(spread[k] < 0.05 for k in kgs if float(k) <= kc + 1e-9)
          and all(spread[k] >= 0.05 for k in kgs if float(k) > kc + 1e-9),
          f"text claim: curves within 0.05 of one another exactly up to G = {kc} Gamma*")
    kb0, kf = kbs[0], float(mac["CaseSweepFlatKG"])
    low_tail = [sw[(kb0, k)] for k in kgs if float(k) >= kf - 1e-9] + [sw[(kb0, "none")]]
    before = [sw[(kb0, k)] for k in kgs if float(k) < kf - 1e-9]
    check(max(low_tail) - min(low_tail) < 1e-12 and all(v < low_tail[0] for v in before),
          f"text claim: with the smallest budget R* takes the same value at every tested cap G >= {kf} Gamma*")
    check(abs(sw[(kb0, kgs[-1])] - float(mac["CaseSweepLooseLow"])) < 5e-5
          and abs(sw[("none", kgs[-1])] - float(mac["CaseSweepLooseNoBudget"])) < 5e-5,
          "loose-cap R* macros equal the sweep csv")


if __name__ == "__main__":
    main()
