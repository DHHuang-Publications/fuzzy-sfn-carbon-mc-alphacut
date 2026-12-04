"""
mc.py
=====
MC-alpha-cut engine.

  Step 1  Initialization: cumulative probability tables TP (SFN.TP, Eq. 23)
  Step 2  Simulation loop, h = 1..H:
            2.1-2.2  roulette wheel  M_i^sim = r  iff  TP[i, r-1] <= r_i < TP[i, r]
            2.3      update the arc-capacity RHS of the prebuilt integer feasibility programs
            2.4      solve and record S_h = 1 if feasible, else 0
  Step 3  R_hat = sum_h S_h / H, repeated over K replications

Flows are integer (batches), as in the d-MP model: with two side constraints
a fractional flow can mix a cheap/high-emission route with an expensive/low-
emission one and meet both caps when no integer flow does, so a continuous
LP would overstate reliability relative to the exact (d, B, G)-MP model.

Fuzzy extension: one feasibility model per (alpha-level, bound), built once
with the alpha-cut cost (and emission) coefficients; per iteration only the
arc-capacity RHS changes, as described in the manuscript. Monotonicity in alpha
(the monotonicity result for one fuzzy attribute) lets most models be skipped:
  - best  (lower bounds, tighten as alpha grows): scan high -> low alpha,
    the first feasible level implies all lower levels are feasible;
  - worst (upper bounds, relax as alpha grows):   scan low -> high alpha,
    the first feasible level implies all higher levels are feasible;
  - if the loosest model (alpha = 0, lower bounds) is infeasible, the
    sample fails at every level.

The random stream is seeded (seed + k for run k) so
that every reported number can be reproduced.
"""

from __future__ import annotations

import time as _time
from typing import Dict, List, Optional

import numpy as np
import gurobipy as gp
from gurobipy import GRB

from fuzzy import alpha_cut, defuzzify_gmir
from network import SFN


_ENV: Optional[gp.Env] = None


def _env() -> gp.Env:
    """Shared silent Gurobi environment."""
    global _ENV
    if _ENV is None:
        _ENV = gp.Env(empty=True)
        _ENV.setParam("OutputFlag", 0)
        _ENV.start()
    return _ENV


# ================================================================
#  Step 2.1-2.2 : roulette wheel
# ================================================================

def roulette_wheel(sfn: SFN, rng: np.random.Generator, groups=None, rho: float = 0.0,
                   rng_dep: Optional[np.random.Generator] = None) -> np.ndarray:
    """
    Simulated capacity vector M^sim .

    For each arc draw r_i ~ U(0,1) and take the smallest r with
    r_i < TP[i, r]; if none (round-off at the top), take M_i.

    Dependent capacities (revision R1, comments R1-M6 and R5-5): `groups` is
    a list of arc-index lists. With probability `rho` (decided per trial and
    per group with the separate stream `rng_dep`) all arcs of a group use the
    random number of the group's first arc, so their capacities move together
    (comonotone coupling); otherwise they are sampled independently. Every arc
    keeps its marginal distribution for any rho, and the main stream `rng`
    is consumed exactly as in the independent case, so rho = 0 reproduces the
    independent results trial by trial.
    """
    u = rng.random(sfn.n_arcs)
    if groups and rho > 0.0:
        for g in groups:
            if rng_dep.random() < rho:
                u[g] = u[g[0]]
    m_sim = (u[:, None] >= sfn.TP).sum(axis=1)
    return np.minimum(m_sim, sfn.max_capacities)


# ================================================================
#  Step 2.3-2.4 : integer feasibility program (built once, RHS updated)
# ================================================================

class FeasibilityModel:
    """
    Path-based feasibility program M(X; c, g) (manuscript, Section 4.2):

        sum_j z_j                              =  d     demand
        sum_j delta_ij z_j                    <=  x_i   arc capacity (RHS updated)
        sum_j (sum_{a_i in P_j} c_i) z_j      <=  B     budget       (optional)
        sum_j (sum_{a_i in P_j} g_i) z_j      <=  G     emission cap (optional)
        z_j in Z_{>=0}                                  integer path flows

    Objective 0 with SolutionLimit = 1, i.e. a pure feasibility check.
    integer=False gives the continuous relaxation (for comparison only).
    """

    def __init__(
        self,
        sfn: SFN,
        d: float,
        arc_costs: Optional[np.ndarray] = None,
        B: Optional[float] = None,
        arc_emissions: Optional[np.ndarray] = None,
        G: Optional[float] = None,
        integer: bool = True,
    ):
        P = sfn.path_arc_matrix
        m = gp.Model("Monte_Carlo_MP", env=_env())
        m.setParam("SolutionLimit", 1)
        flows = m.addVars(sfn.n_paths, lb=0, vtype=GRB.INTEGER if integer else GRB.CONTINUOUS,
                          name="z")
        m.setObjective(0, GRB.MAXIMIZE)

        m.addConstr(flows.sum() == d, name="demand")
        self.arc_constrs = [
            m.addConstr(
                gp.quicksum(flows[j] for j in range(sfn.n_paths) if P[j, i]) <= sfn.max_capacities[i],
                name=f"arc_capacity_{i}",
            )
            for i in range(sfn.n_arcs)
        ]
        if arc_costs is not None and B is not None:
            path_costs = P @ arc_costs
            m.addConstr(gp.quicksum(path_costs[j] * flows[j] for j in range(sfn.n_paths)) <= B,
                        name="budget")
        if arc_emissions is not None and G is not None:
            path_emis = P @ arc_emissions
            m.addConstr(gp.quicksum(path_emis[j] * flows[j] for j in range(sfn.n_paths)) <= G,
                        name="carbon_emission")
        m.update()
        self.model = m
        self.n_solves = 0

    def feasible(self, m_sim: np.ndarray) -> bool:
        self.n_solves += 1
        for constr, cap in zip(self.arc_constrs, m_sim):
            constr.RHS = float(cap)
        self.model.optimize()
        return self.model.Status in (GRB.OPTIMAL, GRB.SOLUTION_LIMIT)


class ArcFlowModel:
    """
    Arc-flow feasibility program (revision R1, comment R1-M4); no path
    enumeration is needed:

        sum_{out of v} y_i - sum_{into v} y_i  =  d (v = s), -d (v = t), 0 (else)
        0 <= y_i <= x_i                                   arc capacity (bound updated)
        sum_i c_i y_i  <=  B                              budget       (optional)
        sum_i g_i y_i  <=  G                              emission cap (optional)
        y_i integer

    It has the same answer as FeasibilityModel for every capacity vector: an
    integer arc flow decomposes into integer flows on simple s-t paths plus
    flows on directed cycles, and deleting the cycle flows keeps the capacity
    constraints and, because c_i, g_i >= 0, does not increase cost or emission.
    """

    def __init__(
        self,
        sfn: SFN,
        d: float,
        arc_costs: Optional[np.ndarray] = None,
        B: Optional[float] = None,
        arc_emissions: Optional[np.ndarray] = None,
        G: Optional[float] = None,
        integer: bool = True,
    ):
        assert sfn.arcs is not None, "the arc-flow program needs SFN.arcs, source and sink"
        m = gp.Model("Monte_Carlo_arc", env=_env())
        m.setParam("SolutionLimit", 1)
        y = m.addVars(sfn.n_arcs, lb=0, vtype=GRB.INTEGER if integer else GRB.CONTINUOUS, name="y")
        m.setObjective(0, GRB.MAXIMIZE)
        nodes = {v for arc in sfn.arcs for v in arc}
        for v in nodes:
            rhs = d if v == sfn.source else (-d if v == sfn.sink else 0)
            m.addConstr(gp.quicksum(y[i] for i, (a, b) in enumerate(sfn.arcs) if a == v)
                        - gp.quicksum(y[i] for i, (a, b) in enumerate(sfn.arcs) if b == v) == rhs,
                        name=f"conservation_{v}")
        if arc_costs is not None and B is not None:
            m.addConstr(gp.quicksum(float(arc_costs[i]) * y[i] for i in range(sfn.n_arcs)) <= B,
                        name="budget")
        if arc_emissions is not None and G is not None:
            m.addConstr(gp.quicksum(float(arc_emissions[i]) * y[i] for i in range(sfn.n_arcs)) <= G,
                        name="carbon_emission")
        m.update()
        self.model = m
        self.y = [y[i] for i in range(sfn.n_arcs)]
        self.n_solves = 0

    def feasible(self, m_sim: np.ndarray) -> bool:
        self.n_solves += 1
        for var, cap in zip(self.y, m_sim):
            var.UB = float(cap)
        self.model.optimize()
        return self.model.Status in (GRB.OPTIMAL, GRB.SOLUTION_LIMIT)


FORMULATIONS = {"path": FeasibilityModel, "arc": ArcFlowModel}


# ================================================================
#  MC-alpha-cut  (Steps 1-3)
# ================================================================

def mc_fuzzy(
    sfn: SFN,
    d: int,
    B: float,
    alphas,
    G: Optional[float] = None,
    H: int = 1000,
    K: int = 10,
    seed: int = 42,
    verbose: bool = False,
    formulation: str = "path",
    monotone: bool = True,
    groups=None,
    rho: float = 0.0,
    keep_indicators: bool = True,
) -> Dict:
    """
    MC estimate of the fuzzy reliability intervals and R* (GMIR).

    Parameters
    ----------
    sfn     : SFN   (fuzzy_costs; fuzzy_emissions if G is given)
    d, B, G : demand, budget, carbon-emission cap (G=None: cost only)
    alphas  : alpha-levels, strictly increasing, e.g. [0, 0.2, ..., 1.0]
    H       : simulation trials per replication
    K       : independent replications, seeds seed, seed+1, ...
    formulation : "path" (FeasibilityModel) or "arc" (ArcFlowModel)
    monotone    : True  = monotone evaluation across the levels (paper Sec. 4.3);
                  False = solve all 2*|Delta| programs in every trial (comparison only)
    groups, rho : dependent capacities, see roulette_wheel
    keep_indicators : False drops S_best / S_worst from the result

    Returns
    -------
    dict:
      r_best, r_worst        ndarray (n_alpha,)  mean over runs
      R_star                 float               mean of per-run R*
      r_best_runs, r_worst_runs  ndarray (runs, n_alpha)
      R_star_runs            ndarray (runs,)
      se_best, se_worst      ndarray (n_alpha,)  binomial s.e. of the pooled estimate
      S_best, S_worst        ndarray (K, H, n_alpha) indicators of all runs
                             (for convergence plots)
      solves_per_trial       float  mean number of program solves per trial
      H, K, elapsed, alphas
    """
    assert sfn.fuzzy_costs is not None
    if G is not None:
        assert sfn.fuzzy_emissions is not None
    alphas = np.asarray(alphas, dtype=float)
    assert np.all(np.diff(alphas) > 0), "alphas must be strictly increasing"
    na = len(alphas)

    # --- build the 2*|Delta| models once ---
    def bounds(tfns, a):
        lu = np.array([alpha_cut(t, a) for t in tfns])
        return lu[:, 0], lu[:, 1]

    Model = FORMULATIONS[formulation]
    best_models: List = []
    worst_models: List = []
    for a in alphas:
        cL, cU = bounds(sfn.fuzzy_costs, a)
        eL = eU = None
        if G is not None:
            eL, eU = bounds(sfn.fuzzy_emissions, a)
        best_models.append(Model(sfn, d, cL, B, eL, G))
        worst_models.append(Model(sfn, d, cU, B, eU, G))
    i_loose = 0                     # alpha = min level, lower bounds: loosest model

    rb_runs = np.zeros((K, na))
    S_best_all = np.zeros((K, H, na), dtype=bool)
    S_worst_all = np.zeros((K, H, na), dtype=bool)
    rw_runs = np.zeros((K, na))
    t0 = _time.perf_counter()

    for k in range(K):
        rng = np.random.default_rng(seed + k)
        rng_dep = np.random.default_rng([seed + k, 1]) if groups else None
        S_best, S_worst = S_best_all[k], S_worst_all[k]

        for h in range(H):
            m_sim = roulette_wheel(sfn, rng, groups, rho, rng_dep)
            if not monotone:                           # all programs (comparison only)
                for idx in range(na):
                    S_best[h, idx] = best_models[idx].feasible(m_sim)
                    S_worst[h, idx] = worst_models[idx].feasible(m_sim)
                continue
            if not best_models[i_loose].feasible(m_sim):
                continue

            for idx in range(na - 1, -1, -1):          # best: high -> low alpha
                if idx == i_loose or best_models[idx].feasible(m_sim):
                    S_best[h, :idx + 1] = True
                    break
            for idx in range(na):                      # worst: low -> high alpha
                if worst_models[idx].feasible(m_sim):
                    S_worst[h, idx:] = True
                    break

        rb_runs[k] = S_best.mean(axis=0)
        rw_runs[k] = S_worst.mean(axis=0)
        if verbose:
            print(f"  k={k}  R*={defuzzify_gmir(rw_runs[k], rb_runs[k], alphas):.4f}")

    elapsed = _time.perf_counter() - t0
    n_solves = sum(m.n_solves for m in best_models + worst_models)
    r_best, r_worst = rb_runs.mean(axis=0), rw_runs.mean(axis=0)
    n_total = H * K
    R_star_runs = np.array([defuzzify_gmir(rw_runs[k], rb_runs[k], alphas)
                            for k in range(K)])
    return dict(
        r_best=r_best, r_worst=r_worst, R_star=float(R_star_runs.mean()),
        r_best_runs=rb_runs, r_worst_runs=rw_runs, R_star_runs=R_star_runs,
        se_best=np.sqrt(r_best * (1 - r_best) / n_total),
        se_worst=np.sqrt(r_worst * (1 - r_worst) / n_total),
        S_best=S_best_all if keep_indicators else None,
        S_worst=S_worst_all if keep_indicators else None,
        solves_per_trial=n_solves / (H * K),
        H=H, K=K, elapsed=elapsed, alphas=alphas,
    )


def mc_crisp(sfn: SFN, d: int, B: float, G: Optional[float] = None, H: int = 1000, K: int = 10,
             seed: int = 42, formulation: str = "path", groups=None, rho: float = 0.0) -> Dict:
    """
    Non-fuzzy Monte Carlo: the attributes are fixed at their modal values, so
    one feasibility program is solved per trial. Same random streams as
    mc_fuzzy, hence the estimate equals the alpha = 1 column of mc_fuzzy for
    triangular numbers. Used as the comparison of revision R1 (comment R1-M7).
    """
    c = np.array([t.m for t in sfn.fuzzy_costs])
    g = np.array([t.m for t in sfn.fuzzy_emissions]) if G is not None else None
    model = FORMULATIONS[formulation](sfn, d, c, B, g, G)
    runs = np.zeros(K)
    t0 = _time.perf_counter()
    for k in range(K):
        rng = np.random.default_rng(seed + k)
        rng_dep = np.random.default_rng([seed + k, 1]) if groups else None
        runs[k] = np.mean([model.feasible(roulette_wheel(sfn, rng, groups, rho, rng_dep))
                           for _ in range(H)])
    elapsed = _time.perf_counter() - t0
    r = float(runs.mean())
    return dict(R=r, R_runs=runs, se=float(np.sqrt(r * (1 - r) / (H * K))), H=H, K=K,
                elapsed=elapsed, solves_per_trial=1.0)


def mc_single_attribute(sfn: SFN, d: int, B: float, alphas, **kw) -> Dict:
    """MC-alpha-cut, fuzzy cost only (single-attribute setting)."""
    return mc_fuzzy(sfn, d, B, alphas, **kw)


def mc_multi_attribute(sfn: SFN, d: int, B: float, G: float, alphas, **kw) -> Dict:
    """MC-alpha-cut, fuzzy cost AND fuzzy carbon emission."""
    return mc_fuzzy(sfn, d, B, alphas, G=G, **kw)


def plot_convergence(S: np.ndarray, label: str, path: str) -> None:
    """Running estimate sum_{r<=h} S_r / h against h."""
    import matplotlib.pyplot as plt

    curve = np.cumsum(S) / np.arange(1, len(S) + 1)
    plt.figure(figsize=(10, 6))
    plt.plot(curve, linewidth=1.5)
    plt.axhline(curve[-1], color="r", linestyle="--", label=f"Final = {curve[-1]:.4f}")
    plt.xlabel("Number of trials h")
    plt.ylabel("Estimated Reliability")
    plt.title(label)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
