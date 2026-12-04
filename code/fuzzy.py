"""Fuzzy operations: alpha-cuts and defuzzification of reliability intervals.

The single-attribute model adopts the graded mean
integration representation (GMIR) and compares it with the center of area
(COA) and equal weighting. All three operators reduce the family of
alpha-cut intervals [R_worst, R_best] to one scalar via their mid-points;
they differ only in the weight given to each level.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

from network import TFN, TrFN


def alpha_cut(tfn: TFN, alpha: float) -> Tuple[float, float]:
    """
    Compute the alpha-cut interval [L, U] of a triangular fuzzy number.

        L = l + alpha * (m - l)
        U = u - alpha * (u - m)

    Parameters
    ----------
    tfn   : TFN
    alpha : float in [0, 1]

    Returns
    -------
    (L, U) : tuple of float

    Example
    -------
    >>> alpha_cut(TFN(4, 5, 6), 0.2)
    (4.2, 5.8)
    """
    if isinstance(tfn, TrFN):          # trapezoid: core [m1, m2] (revision R1)
        return (tfn.l + alpha * (tfn.m1 - tfn.l), tfn.u - alpha * (tfn.u - tfn.m2))
    lower = tfn.l + alpha * (tfn.m - tfn.l)
    upper = tfn.u - alpha * (tfn.u - tfn.m)
    return (lower, upper)


def spacing_weights(alphas) -> np.ndarray:
    """
    Weights w_k = alpha_k - alpha_{k-1} with alpha_0 := 0 (paper Eq. (11),
    revised form): the right-endpoint rule for the integrals of GMIR.
    """
    a = np.asarray(alphas, dtype=float)
    return np.diff(np.concatenate(([0.0], a)))


def trapezoid_weights(alphas) -> np.ndarray:
    """Composite trapezoidal-rule weights on the grid (sensitivity analysis only)."""
    a = np.asarray(alphas, dtype=float)
    w = np.zeros(len(a))
    w[1:] += np.diff(a) / 2.0
    w[:-1] += np.diff(a) / 2.0
    return w


def _weighted_midpoint(r_worst, r_best, weights) -> float:
    mid = (np.asarray(r_worst) + np.asarray(r_best)) / 2.0
    w = np.asarray(weights, dtype=float)
    if w.sum() <= 0:
        return float(mid[0])
    return float(np.dot(w, mid) / w.sum())


def defuzzify_gmir(
    r_worst: np.ndarray,
    r_best: np.ndarray,
    alphas: np.ndarray,
) -> float:
    """
    Graded mean integration representation (GMIR), paper Eq. (11).

    General grid (revision R1, comment R1-M3):

        R* = sum_k w_k alpha_k mu_k / sum_k w_k alpha_k,
        w_k = alpha_k - alpha_{k-1}  (alpha_0 := 0),
        mu_k = (R_worst_k + R_best_k) / 2.

    On an equally spaced grid starting at 0 the weights w_k are equal and the
    formula is the one of the submitted version,
    R* = sum_k alpha_k mu_k / sum_k alpha_k; that branch is evaluated in the
    original form so that all published values are reproduced bit by bit.
    The level alpha = 0 receives zero weight.
    """
    a = np.asarray(alphas, dtype=float)
    d = np.diff(a)
    if len(a) < 2 or (abs(a[0]) < 1e-12 and np.allclose(d, d[0])):
        return _weighted_midpoint(r_worst, r_best, a)
    return _weighted_midpoint(r_worst, r_best, spacing_weights(a) * a)


def defuzzify_gmir_trapezoid(r_worst, r_best, alphas) -> float:
    """GMIR with composite trapezoidal weights (sensitivity analysis only)."""
    a = np.asarray(alphas, dtype=float)
    return _weighted_midpoint(r_worst, r_best, trapezoid_weights(a) * a)


def defuzzify_coa(
    r_worst: np.ndarray,
    r_best: np.ndarray,
    alphas: np.ndarray,
) -> float:
    """
    Center of area (COA): each mid-point weighted by its interval width
    R_best_k - R_worst_k.

    Degenerate intervals receive zero weight. `alphas` is unused and kept
    for a uniform signature across operators.
    """
    width = np.asarray(r_best) - np.asarray(r_worst)
    return _weighted_midpoint(r_worst, r_best, width)


def defuzzify_equal(
    r_worst: np.ndarray,
    r_best: np.ndarray,
    alphas: np.ndarray,
) -> float:
    """Equal weighting of all levels."""
    return _weighted_midpoint(r_worst, r_best, np.ones(len(r_worst)))
