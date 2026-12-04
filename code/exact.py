"""
exact.py
========
Exact fuzzy reliability (baseline for the MC engine).

  Step 2   enumerate_flow_vectors, flow_to_capacity, find_d_mps
  Step 3   rsdp_reliability          RSDP (Bai et al., 2015)
           reliability_inclusion_exclusion  O(2^q) cross-check, q <= ~16 only
  Step 3-4 exact_fuzzy, exact_single_attribute, exact_multi_attribute
"""

from __future__ import annotations

from itertools import combinations
from typing import Dict, List, Optional

import numpy as np

from fuzzy import alpha_cut, defuzzify_gmir
from network import SFN


def enumerate_flow_vectors(sfn: SFN, d: int) -> List[np.ndarray]:
    """
    Enumerate all feasible integer flow vectors F = (f_1, ..., f_m).

    Constraints (Paper Step 2.1):
        sum_j f_j  = d
        0 <= f_j  <= ml_j     for all j

    Parameters
    ----------
    sfn : SFN
    d   : int   Required demand level.

    Returns
    -------
    list of ndarray, each shape (n_paths,), dtype int.
    """
    m = sfn.n_paths
    ml = sfn.path_max_flows
    results: List[np.ndarray] = []

    def _recurse(j: int, remaining: int, current: list):
        if j == m - 1:
            if remaining <= ml[j]:
                results.append(np.array(current + [remaining], dtype=int))
            return
        upper = min(remaining, int(ml[j]))
        for f_j in range(upper + 1):
            _recurse(j + 1, remaining - f_j, current + [f_j])

    _recurse(0, d, [])
    return results


def flow_to_capacity(
    F: np.ndarray, path_arc_matrix: np.ndarray
) -> np.ndarray:
    """
    Convert flow vector F to capacity vector X.

        x_i = sum_{j : a_i in mp_j} f_j     <=>   X = P^T @ F

    Paper Step 2.2.

    Parameters
    ----------
    F               : ndarray (n_paths,)
    path_arc_matrix : ndarray (n_paths, n_arcs)

    Returns
    -------
    X : ndarray (n_arcs,), dtype int
    """
    return (path_arc_matrix.T @ F).astype(int)


def find_d_mps(sfn: SFN, d: int) -> np.ndarray:
    """
    Find all d-minimal path vectors (d-MPs).

    Paper Steps 2.1 -- 2.3 + Algorithm 1:
      1. Enumerate feasible flow vectors for demand d.
      2. Map each to a capacity vector  X = P^T F.
      3. De-duplicate.
      4. Dominance filtering: keep X only if no other X' <= X
         component-wise with X' != X.

    Parameters
    ----------
    sfn : SFN
    d   : int

    Returns
    -------
    d_mps : ndarray, shape (q, n_arcs), dtype int
        Each row is one d-MP.
    """
    flows = enumerate_flow_vectors(sfn, d)
    if not flows:
        return np.empty((0, sfn.n_arcs), dtype=int)

    seen: set = set()
    caps: List[np.ndarray] = []
    for F in flows:
        X = flow_to_capacity(F, sfn.path_arc_matrix)
        # Step 2.2 feasibility: x_i <= M_i for all arcs
        if np.any(X > sfn.max_capacities):
            continue
        key = tuple(X.tolist())
        if key not in seen:
            seen.add(key)
            caps.append(X)
    caps_arr = np.array(caps, dtype=int)

    # Algorithm 1: dominance filtering
    n = len(caps_arr)
    is_min = np.ones(n, dtype=bool)
    for i in range(n):
        if not is_min[i]:
            continue
        for j in range(n):
            if i == j or not is_min[j]:
                continue
            if np.all(caps_arr[j] <= caps_arr[i]) and np.any(
                caps_arr[j] < caps_arr[i]
            ):
                is_min[i] = False
                break
    return caps_arr[is_min]


def prob_x_geq(sfn: SFN, threshold: np.ndarray) -> float:
    """
    P(X_actual >= threshold), independent arcs.

        P(X >= Y) = prod_i P(x_i >= y_i)

    Parameters
    ----------
    sfn       : SFN
    threshold : ndarray (n_arcs,)

    Returns
    -------
    prob : float
    """
    p = 1.0
    for i in range(sfn.n_arcs):
        k = int(threshold[i])
        if k <= 0:
            continue
        if k > sfn.max_capacities[i]:
            return 0.0
        p *= sfn._cdf_tails[i][k]
    return p


def reliability_inclusion_exclusion(
    d_mps: np.ndarray, sfn: SFN
) -> float:
    """
    Network reliability via inclusion-exclusion on d-MPs.

        R = P( exists theta : X >= X_theta )
          = sum_{S != empty} (-1)^{|S|+1} P(X >= max_{S} X_theta)

    Cross-check for rsdp_reliability only.

    Parameters
    ----------
    d_mps : ndarray (q, n_arcs)
    sfn   : SFN

    Returns
    -------
    R : float

    Complexity: O(2^q), suitable for q <= ~20.
    """
    q = len(d_mps)
    if q == 0:
        return 0.0
    R = 0.0
    for size in range(1, q + 1):
        sign = (-1) ** (size + 1)
        for combo in combinations(range(q), size):
            X_max = np.max(d_mps[list(combo)], axis=0)
            R += sign * prob_x_geq(sfn, X_max)
    return R


# ================================================================
#  RSDP  (ported from MP_main.py; same recursion and simplification)
# ================================================================

def dominate_filter(X):
    """
    Keep the minimal vectors of X (dominate.m; MP_main.dominate_filter).

    Duplicates are removed first; then a vector dominated componentwise
    (<=) by another one is dropped. Works on tuples for speed, as in the
    original pure-Python implementation.
    """
    unique = list(set(tuple(row) for row in X))
    n = len(unique)
    dominated = [False] * n
    for i in range(n):
        if dominated[i]:
            continue
        ui = unique[i]
        for j in range(i + 1, n):
            if dominated[j]:
                continue
            uj = unique[j]
            if all(a <= b for a, b in zip(uj, ui)):
                dominated[i] = True
                break
            elif all(a <= b for a, b in zip(ui, uj)):
                dominated[j] = True
    return [unique[i] for i in range(n) if not dominated[i]]


def _prob_geq(survival, x) -> float:
    """P(X >= x) = prod_i survival[i][x_i]  (independent arcs)."""
    p = 1.0
    for row, k in zip(survival, x):
        p *= row[k]
    return p


def _rsdp(solutions, survival) -> float:
    """
    RSDP_new.m:  R = sum_i TM_i,
        TM_1 = P(X >= X_1),
        TM_i = P(X >= X_i) - R({max(X_j, X_i) : j < i} after dominate_filter).
    """
    rel = _prob_geq(survival, solutions[0])
    for i in range(1, len(solutions)):
        si = solutions[i]
        Yij = dominate_filter(
            tuple(max(a, b) for a, b in zip(solutions[j], si)) for j in range(i)
        )
        p_i = _prob_geq(survival, si)
        if len(Yij) == 1:
            rel += p_i - _prob_geq(survival, Yij[0])
        else:
            rel += p_i - _rsdp(Yij, survival)
    return rel


def rsdp_reliability(d_mps: np.ndarray, sfn: SFN) -> float:
    """
    Network reliability R = P(exists theta : X >= X_theta) via RSDP.

    Paper Equation (5). Equivalent to RSDP_main.m / calculate_reliability().
    """
    if len(d_mps) == 0:
        return 0.0
    solutions = [tuple(int(v) for v in row) for row in d_mps]
    return _rsdp(solutions, sfn.survival.tolist())


# ================================================================
#  Fuzzy reliability  (Paper Steps 3-4)
# ================================================================

def _bounds(tfns, alpha: float):
    lu = np.array([alpha_cut(t, alpha) for t in tfns])
    return lu[:, 0], lu[:, 1]


def exact_fuzzy(
    sfn: SFN,
    d: int,
    B: float,
    alphas,
    G: Optional[float] = None,
) -> Dict:
    """
    Exact fuzzy reliability with fuzzy unit costs under the crisp budget B
    and, if G is given, fuzzy unit emissions under the crisp cap G.

    For each alpha-level a d-MP qualifies for the best (worst) case if
        sum(cost_L x) <= B  [and sum(emis_L x) <= G]
        (resp. cost_U, emis_U).
    By Proposition 2 of the manuscript, the
    all-lower / all-upper bounds give the best / worst case for any number
    of attributes.

    Returns
    -------
    dict: d_mps, crisp_costs, crisp_emissions (if G), r_best, r_worst,
          n_best, n_worst, R_star (GMIR), alphas
    """
    assert sfn.fuzzy_costs is not None
    multi = G is not None
    if multi:
        assert sfn.fuzzy_emissions is not None
    alphas = np.asarray(alphas, dtype=float)
    d_mps = find_d_mps(sfn, d)

    c_m = np.array([t.m for t in sfn.fuzzy_costs])
    out = dict(d_mps=d_mps, crisp_costs=d_mps @ c_m)
    if multi:
        e_m = np.array([t.m for t in sfn.fuzzy_emissions])
        out["crisp_emissions"] = d_mps @ e_m

    na = len(alphas)
    r_best, r_worst = np.zeros(na), np.zeros(na)
    n_best, n_worst = np.zeros(na, dtype=int), np.zeros(na, dtype=int)

    for idx, a in enumerate(alphas):
        cL, cU = _bounds(sfn.fuzzy_costs, a)
        bm = d_mps @ cL <= B + 1e-9
        wm = d_mps @ cU <= B + 1e-9
        if multi:
            eL, eU = _bounds(sfn.fuzzy_emissions, a)
            bm &= d_mps @ eL <= G + 1e-9
            wm &= d_mps @ eU <= G + 1e-9
        n_best[idx], n_worst[idx] = int(bm.sum()), int(wm.sum())
        r_best[idx] = rsdp_reliability(d_mps[bm], sfn)
        r_worst[idx] = rsdp_reliability(d_mps[wm], sfn)

    out.update(
        r_best=r_best, r_worst=r_worst, n_best=n_best, n_worst=n_worst,
        R_star=defuzzify_gmir(r_worst, r_best, alphas), alphas=alphas,
    )
    return out


def exact_single_attribute(sfn: SFN, d: int, B: float, alphas) -> Dict:
    """Single-attribute case: fuzzy cost only."""
    return exact_fuzzy(sfn, d, B, alphas)


def exact_multi_attribute(
    sfn: SFN, d: int, B: float, G: float, alphas
) -> Dict:
    """fuzzy cost AND fuzzy carbon emission."""
    return exact_fuzzy(sfn, d, B, alphas, G=G)
