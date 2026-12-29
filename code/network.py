"""
network.py
==========
Data structures and network builders.

  TFN, SFN                manuscript, Secs. 3.1 and 3.3 (arc capacities; fuzzy cost and emission)
  build_bridge_sfn        bridge example with fuzzy cost only
  build_bridge_sfn_multi  same network with fuzzy carbon emission added
  build_grid_sfn          random right/down grid SFN for scalability tests
"""

from __future__ import annotations

from typing import List, NamedTuple, Optional, Tuple

import numpy as np


class TFN(NamedTuple):
    """
    Triangular Fuzzy Number (l, m, u).

    Attributes
    ----------
    l : float   Lower bound  (optimistic endpoint).
    m : float   Modal value  (most likely).
    u : float   Upper bound  (pessimistic endpoint).

    Invariant: l <= m <= u.
    """
    l: float
    m: float
    u: float


class TrFN(NamedTuple):
    """
    Trapezoidal fuzzy number (l, m1, m2, u) with core [m1, m2]
    (revision R1, comment R1-M5). Invariant: l <= m1 <= m2 <= u.
    `m` is the centre of the core, used wherever a single modal value is needed.
    """
    l: float
    m1: float
    m2: float
    u: float

    @property
    def m(self) -> float:
        return 0.5 * (self.m1 + self.m2)


def to_trapezoid(tfn: "TFN", core: float) -> "TrFN":
    """
    Trapezoid with the support of `tfn` and the core
    [m - core (m - l), m + core (u - m)], 0 <= core <= 1 (core = 0: the triangle).
    """
    return TrFN(tfn.l, tfn.m - core * (tfn.m - tfn.l), tfn.m + core * (tfn.u - tfn.m), tfn.u)


def scale_spread(tfn: "TFN", factor: float) -> "TFN":
    """Triangle with the same mode and both spreads multiplied by `factor`."""
    return TFN(tfn.m - factor * (tfn.m - tfn.l), tfn.m, tfn.m + factor * (tfn.u - tfn.m))


class SFN:
    """
    Stochastic Flow Network  BN = (A, M, N).

    Each arc has a discrete random capacity and optional fuzzy
    cost / carbon-emission attributes.

    Parameters
    ----------
    max_capacities : array-like, shape (n_arcs,)
        Maximum capacity M_i for each arc a_i.
    cap_probs : list of array-like
        cap_probs[i] has length (M_i + 1).
        cap_probs[i][k] = P(capacity of arc i == k).
    path_arc_matrix : array-like, shape (n_paths, n_arcs)
        Binary incidence matrix.
        path_arc_matrix[j][i] = 1  iff  arc a_i is on minimal path mp_j.
    fuzzy_costs : list of TFN or None
        Fuzzy unit shipping cost for each arc.
    fuzzy_emissions : list of TFN or None
        Fuzzy unit carbon emission for each arc (emission per unit of flow).

    Derived Attributes
    ------------------
    n_arcs, n_paths : int
    path_max_flows  : ndarray (n_paths,)
        ml_j = min{M_i : a_i in mp_j}.
    _cdf_tails      : list of ndarray
        _cdf_tails[i][k] = P(x_i >= k).
    survival        : ndarray (n_arcs, M_max + 2)
        Padded P(x_i >= k); used by RSDP.
    TP              : ndarray (n_arcs, M_max + 1)
        Cumulative probability table P(x_i <= r);
        used by the roulette-wheel sampler.
    """

    def __init__(
        self,
        max_capacities,
        cap_probs,
        path_arc_matrix,
        fuzzy_costs=None,
        fuzzy_emissions=None,
        arcs=None,
        source=None,
        sink=None,
    ):
        # arc list [(tail, head), ...] and terminals: needed only by the
        # arc-flow feasibility program (mc.ArcFlowModel)
        self.arcs = list(arcs) if arcs is not None else None
        self.source, self.sink = source, sink
        self.max_capacities = np.asarray(max_capacities, dtype=int)
        self.n_arcs: int = len(self.max_capacities)

        # --- validate & store PMFs ---
        self.cap_probs: List[np.ndarray] = []
        for i, p in enumerate(cap_probs):
            p = np.asarray(p, dtype=float)
            assert len(p) == self.max_capacities[i] + 1, (
                f"Arc {i}: expected {self.max_capacities[i]+1} probs, got {len(p)}"
            )
            assert abs(p.sum() - 1.0) < 1e-9, (
                f"Arc {i}: probs sum to {p.sum():.6f}, not 1.0"
            )
            self.cap_probs.append(p)

        self.path_arc_matrix = np.asarray(path_arc_matrix, dtype=int)
        self.n_paths: int = self.path_arc_matrix.shape[0]
        self.fuzzy_costs: Optional[List[TFN]] = fuzzy_costs
        self.fuzzy_emissions: Optional[List[TFN]] = fuzzy_emissions

        # --- precompute: path max flow  ml_j = min{M_i : a_i in mp_j} ---
        self.path_max_flows = np.array(
            [
                min(
                    self.max_capacities[i]
                    for i in range(self.n_arcs)
                    if self.path_arc_matrix[j, i] > 0
                )
                for j in range(self.n_paths)
            ],
            dtype=int,
        )

        # --- precompute: CDF tail  P(x_i >= k) ---
        self._cdf_tails: List[np.ndarray] = []
        for i in range(self.n_arcs):
            Mi = int(self.max_capacities[i])
            tail = np.zeros(Mi + 2)        # indices 0 .. Mi+1
            tail[0] = 1.0
            for k in range(1, Mi + 1):
                tail[k] = tail[k - 1] - self.cap_probs[i][k - 1]
            # tail[Mi+1] = 0.0 by default
            self._cdf_tails.append(np.clip(tail, 0.0, 1.0))

        # --- precompute: padded tables (rows = arcs, cols = capacity 0..M_max+1) ---
        # survival[i, k] = P(x_i >= k), zero beyond M_i        (RSDP input)
        # TP[i, r]       = P(x_i <= r), one beyond M_i         (roulette wheel)
        M_max = int(self.max_capacities.max())
        self.survival = np.zeros((self.n_arcs, M_max + 2))
        self.TP = np.ones((self.n_arcs, M_max + 1))
        for i in range(self.n_arcs):
            Mi = int(self.max_capacities[i])
            self.survival[i, :Mi + 2] = self._cdf_tails[i]
            self.TP[i, :Mi + 1] = np.cumsum(self.cap_probs[i])


# ================================================================
#  Network Builders
# ================================================================


def build_bridge_sfn() -> SFN:
    """
    Bridge SFN  (4 nodes, 6 arcs, 4 minimal paths).

    Topology: classic bridge network  s -> t.
    M = (4, 3, 2, 1, 2, 5),  d = 5,  B = 65.
    Fuzzy costs only (no emission).  Returns SFN with fuzzy_costs set.

    Minimal paths:
        mp1 = {a1, a2},  mp2 = {a1, a3, a6},
        mp3 = {a2, a4, a5},  mp4 = {a5, a6}
    """
    max_cap = np.array([4, 3, 2, 1, 2, 5])

    cap_probs = [
        np.array([0.01, 0.02, 0.02, 0.03, 0.92]),         # a1: 0..4
        np.array([0.01, 0.01, 0.02, 0.96]),                # a2: 0..3
        np.array([0.01, 0.01, 0.98]),                       # a3: 0..2
        np.array([0.01, 0.99]),                              # a4: 0..1 (inferred: 1-0.01)
        np.array([0.01, 0.01, 0.98]),                       # a5: 0..2
        np.array([0.01, 0.01, 0.02, 0.02, 0.02, 0.92]),   # a6: 0..5
    ]

    # path-arc incidence:  rows = paths,  cols = arcs a1..a6
    #         a1 a2 a3 a4 a5 a6
    P = np.array([
        [1, 1, 0, 0, 0, 0],   # mp1 = {a1, a2}
        [1, 0, 1, 0, 0, 1],   # mp2 = {a1, a3, a6}
        [0, 1, 0, 1, 1, 0],   # mp3 = {a2, a4, a5}
        [0, 0, 0, 0, 1, 1],   # mp4 = {a5, a6}
    ])

    fuzzy_costs = [
        TFN(4, 5, 6),    # a1
        TFN(2, 3, 4),    # a2
        TFN(6, 7, 8),    # a3
        TFN(5, 6, 7),    # a4
        TFN(1, 2, 3),    # a5
        TFN(9, 10, 11),  # a6
    ]

    return SFN(max_cap, cap_probs, P, fuzzy_costs=fuzzy_costs)


def build_bridge_sfn_multi() -> SFN:
    """
    Bridge SFN with BOTH fuzzy cost AND fuzzy carbon emission .

    Same topology and cost data as build_bridge_sfn().
    Adds a fuzzy unit emission for each arc with ~15-20% spread.

    Returns
    -------
    SFN with fuzzy_costs and fuzzy_emissions.
    """
    sfn = build_bridge_sfn()

    fuzzy_emissions = [
        TFN(3, 4, 5),    # a1
        TFN(2, 3, 4),    # a2
        TFN(4, 5, 6),    # a3
        TFN(3, 4, 5),    # a4
        TFN(1, 2, 3),    # a5
        TFN(5, 6, 7),    # a6
    ]
    sfn.fuzzy_emissions = fuzzy_emissions
    return sfn


def build_grid_sfn(
    rows: int,
    cols: int,
    seed: int = 42,
    cap_range: Tuple[int, int] = (2, 5),
    cost_spread: float = 0.20,
    emission_spread: float = 0.15,
) -> SFN:
    """
    Generate a random grid SFN (rows x cols) with fuzzy cost + emission.

    Topology: rectangular grid, arcs go RIGHT and DOWN only.
    Source = node (0,0),  Sink = node (rows-1, cols-1).
    Number of arcs   = rows*(cols-1) + (rows-1)*cols.
    Number of paths  = C(rows+cols-2, rows-1).

    Arc capacities are sampled uniformly from cap_range.
    PMFs are high-reliability (dominant mass at max capacity).
    Fuzzy costs: modal from Uniform[5,15]; emissions: Uniform[3,10];
    symmetric spread.

    Parameters
    ----------
    rows, cols   : int   Grid dimensions.
    seed         : int
    cap_range    : (int, int)
    cost_spread  : float   e.g. 0.20 means +-20% around modal.
    emission_spread  : float

    Returns
    -------
    SFN  with fuzzy_costs and fuzzy_emissions.
    """
    rng = np.random.default_rng(seed)

    # --- enumerate arcs ---
    # Node (r, c) -> index r*cols + c
    arcs = []  # list of (from_node, to_node)
    # Horizontal arcs (right)
    for r in range(rows):
        for c in range(cols - 1):
            arcs.append((r * cols + c, r * cols + c + 1))
    # Vertical arcs (down)
    for r in range(rows - 1):
        for c in range(cols):
            arcs.append((r * cols + c, (r + 1) * cols + c))
    n_arcs = len(arcs)

    # --- enumerate minimal paths (all right-down monotone paths) ---
    source = 0
    sink = (rows - 1) * cols + (cols - 1)

    def _enum_paths(node, path_arcs):
        r, c = divmod(node, cols)
        if node == sink:
            all_paths.append(list(path_arcs))
            return
        # go right
        if c + 1 < cols:
            nxt = r * cols + (c + 1)
            arc_idx = arcs.index((node, nxt))
            _enum_paths(nxt, path_arcs + [arc_idx])
        # go down
        if r + 1 < rows:
            nxt = (r + 1) * cols + c
            arc_idx = arcs.index((node, nxt))
            _enum_paths(nxt, path_arcs + [arc_idx])

    all_paths: List[list] = []
    _enum_paths(source, [])

    n_paths = len(all_paths)
    P = np.zeros((n_paths, n_arcs), dtype=int)
    for j, arc_list in enumerate(all_paths):
        for ai in arc_list:
            P[j, ai] = 1

    # --- random arc data ---
    max_cap = rng.integers(cap_range[0], cap_range[1] + 1, size=n_arcs)

    cap_probs = []
    for i in range(n_arcs):
        Mi = int(max_cap[i])
        probs = np.zeros(Mi + 1)
        # high reliability: ~92-98% at max, rest spread
        p_max = rng.uniform(0.90, 0.98)
        remainder = 1.0 - p_max
        low_probs = rng.dirichlet(np.ones(Mi)) * remainder
        probs[:Mi] = low_probs
        probs[Mi] = p_max
        cap_probs.append(probs)

    # --- fuzzy cost & emission ---
    cost_modal = rng.uniform(5, 15, size=n_arcs)
    emission_modal = rng.uniform(3, 10, size=n_arcs)

    fuzzy_costs = [
        TFN(
            round(cm * (1 - cost_spread), 2),
            round(cm, 2),
            round(cm * (1 + cost_spread), 2),
        )
        for cm in cost_modal
    ]
    fuzzy_emissions = [
        TFN(
            round(em * (1 - emission_spread), 2),
            round(em, 2),
            round(em * (1 + emission_spread), 2),
        )
        for em in emission_modal
    ]

    return SFN(max_cap, cap_probs, P,
               fuzzy_costs=fuzzy_costs, fuzzy_emissions=fuzzy_emissions,
               arcs=arcs, source=source, sink=sink)


# ----------------------------------------------------------------
#  Demonstrated example (manuscript, Section 5)
# ----------------------------------------------------------------

# Topology and capacity data of Lin (2003). Nodes: s, v1, v2, v3, t.
#   a1: s->v1   a2: v1->v2  a3: s->v2   a4: v1->t
#   a5: v1->v3  a6: v2->t   a7: v2->v3  a8: v3->t
DEMO_ARCS = [("s", "v1"), ("v1", "v2"), ("s", "v2"), ("v1", "t"),
             ("v1", "v3"), ("v2", "t"), ("v2", "v3"), ("v3", "t")]
DEMO_PATHS = [            # a1 a2 a3 a4 a5 a6 a7 a8
    [1, 0, 0, 1, 0, 0, 0, 0],   # P1 = {a1, a4}
    [1, 0, 0, 0, 1, 0, 0, 1],   # P2 = {a1, a5, a8}
    [1, 1, 0, 0, 0, 1, 0, 0],   # P3 = {a1, a2, a6}
    [1, 1, 0, 0, 0, 0, 1, 1],   # P4 = {a1, a2, a7, a8}
    [0, 0, 1, 0, 0, 1, 0, 0],   # P5 = {a3, a6}
    [0, 0, 1, 0, 0, 0, 1, 1],   # P6 = {a3, a7, a8}
]
DEMO_MAX_CAP = [4, 4, 3, 5, 4, 3, 3, 4]
DEMO_PROBS = [
    [0.05, 0.10, 0.20, 0.30, 0.35],
    [0.05, 0.10, 0.20, 0.30, 0.35],
    [0.08, 0.15, 0.27, 0.50],
    [0.03, 0.07, 0.15, 0.25, 0.30, 0.20],
    [0.05, 0.10, 0.20, 0.30, 0.35],
    [0.10, 0.20, 0.30, 0.40],
    [0.10, 0.20, 0.30, 0.40],
    [0.05, 0.10, 0.20, 0.30, 0.35],
]
# Modal unit cost and unit emission. Routes trade cost against emission:
# P1 is the most expensive and the cleanest route, P5 the cheapest; a6 has the
# highest unit emission, and P3 (via a6) the highest path emission.
DEMO_COST_MODE = [4, 2, 5, 8, 3, 4, 2, 3]
DEMO_EMIS_MODE = [2, 1, 2, 1, 2, 5, 2, 2]
DEMO_SPREAD = 0.10          # symmetric relative spread of both TFNs
DEMO_D, DEMO_B, DEMO_G = 4, 44, 26


def _symmetric_tfns(modes, spread):
    return [TFN(round(v * (1 - spread), 4), float(v), round(v * (1 + spread), 4))
            for v in modes]


def build_demo_sfn(spread: float = DEMO_SPREAD) -> SFN:
    """
    Demonstrated example: Lin (2003) network (5 nodes, 8 arcs, 6 minimal
    paths) with fuzzy unit costs and fuzzy unit emissions
    (mode * (1 -/+ spread)). Default d = 4, B = 44, G = 26.
    """
    return SFN(DEMO_MAX_CAP, DEMO_PROBS, DEMO_PATHS,
               fuzzy_costs=_symmetric_tfns(DEMO_COST_MODE, spread),
               fuzzy_emissions=_symmetric_tfns(DEMO_EMIS_MODE, spread),
               arcs=DEMO_ARCS, source="s", sink="t")


# ----------------------------------------------------------------
#  Case study (manuscript, Section 6): Rhine-Alpine container corridor
# ----------------------------------------------------------------
#
# Rotterdam (s) -> Duisburg -> Mannheim -> Basel (t); each leg can be run by
# road, rail or inland barge, and the mode may change at the two hubs.
# Hub h is split into an arrival node a_h(m) and a departure node d_h(m) for
# every mode m; the transfer arc a_h(m) -> d_h(m') is a terminal transshipment
# if m != m' and a pass-through if m == m'. One flow unit is a batch of
# CASE_TEU_PER_UNIT TEU carrying CASE_TONNES_PER_UNIT tonnes of cargo.
#
# Data sources (paper Tables 9 and 10):
#   unit costs (EUR per tonne-km, container cargo, price level 2021):
#     van der Meulen et al. (2023), Cost Figures for Freight Transport, KiM /
#     Panteia: road LZV 0.099, tractor-trailer 0.125, tractor-trailer break
#     bulk 0.153 (Tables 4.4-4.5); rail container shuttle 0.045 (Table 6.2);
#     inland ship large 0.025, medium 0.036 (Tables 3.4-3.5); the upper value
#     0.047 is the symmetric counterpart of the large-ship value (small
#     ships, 0.092, are not used on the Rhine container corridor).
#   unit emissions (g CO2 per tonne-km): Cefic & ECTA (2011), Guidelines for
#     Measuring and Managing CO2 Emission from Freight Transport Operations,
#     based on McKinnon (2010): road default 62, range 51.7-74.2 for 15-25 t
#     payload with 25% empty running (Table 2); rail 22, range 7.3-26.3 across
#     sources (Table 3); inland waterway 31, range 28-35 (Table 4).
#   SCENARIO ASSUMPTIONS (not from a published source; stated as such in the
#     paper): leg distances (rounded), 10 t of cargo per TEU, rail cost spread
#     +-20%, symmetric upper barge cost, terminal
#     handling cost and emission per transfer, capacities, availabilities and
#     the low-water distribution of barge capacity.

CASE_MODES = ("road", "rail", "barge")
CASE_HUBS = ("Rotterdam", "Duisburg", "Mannheim", "Basel")
CASE_TEU_PER_UNIT = 10
CASE_TONNES_PER_UNIT = 100.0
# leg distances in km, per mode (scenario assumption, rounded to 10 km)
CASE_DIST = {
    "road":  (230, 290, 270),
    "rail":  (240, 300, 270),
    "barge": (230, 350, 260),
}
CASE_COST_TKM = {           # (l, m, u) EUR per tonne-km
    "road":  (0.099, 0.125, 0.153),
    "rail":  (0.036, 0.045, 0.054),
    "barge": (0.025, 0.036, 0.047),
}
CASE_EMIS_TKM = {           # (l, m, u) g CO2 per tonne-km
    "road":  (51.7, 62.0, 74.2),
    "rail":  (7.3, 22.0, 26.3),
    "barge": (28.0, 31.0, 35.0),
}
CASE_TRANSFER_COST_TEU = (25.0, 35.0, 50.0)   # EUR per TEU lift (assumption)
CASE_TRANSFER_EMIS_TEU = (2.0, 3.0, 5.0)      # kg CO2 per TEU lift (assumption)


def _binomial_pmf(W, p):
    from math import comb
    return [comb(W, k) * p ** k * (1 - p) ** (W - k) for k in range(W + 1)]


def _barge_pmf(p6, p4, p2):
    """Capacity 6 / 4 / 2 / 0 units under normal and low water levels."""
    return [1.0 - p6 - p4 - p2, 0.0, p2, 0.0, p4, 0.0, p6]


CASE_CAPACITY = {           # per leg: (W, pmf) -- scenario assumptions
    "road":  [(6, _binomial_pmf(6, 0.95))] * 3,
    "rail":  [(4, _binomial_pmf(4, 0.90))] * 3,
    "barge": [(6, _barge_pmf(0.90, 0.06, 0.03)),     # Rotterdam-Duisburg
              (6, _barge_pmf(0.70, 0.15, 0.10)),     # Duisburg-Mannheim (Middle Rhine, low-water bottleneck)
              (6, _barge_pmf(0.85, 0.09, 0.05))],    # Mannheim-Basel
}
CASE_TRANSFER_CAPACITY = (4, _binomial_pmf(4, 0.90))  # per terminal transfer arc
CASE_PASS_CAPACITY = 20                               # pass-through arcs: deterministic
CASE_D = 10                                           # demand: 10 units = 100 TEU per day


def enumerate_paths(arcs, source, sink):
    """All simple source-sink paths of a directed graph given as an arc list."""
    out = {}
    for i, (u, v) in enumerate(arcs):
        out.setdefault(u, []).append((i, v))
    paths = []

    def dfs(node, seen, path):
        if node == sink:
            paths.append(list(path))
            return
        for i, v in out.get(node, []):
            if v not in seen:
                dfs(v, seen | {v}, path + [i])

    dfs(source, {source}, [])
    return paths


def build_case_sfn(capacity=None, transfer_capacity=None, n_legs=3, with_paths=True):
    """
    Rhine-Alpine corridor case (27 arcs, 27 minimal paths).

    Returns (sfn, info) where info lists, per arc, its name, kind
    ('line-haul', 'transfer', 'pass'), mode(s), leg/hub and distance.
    `capacity` / `transfer_capacity` override CASE_CAPACITY /
    CASE_TRANSFER_CAPACITY (used for the improvement scenarios).

    n_legs > 3 gives the lengthened corridor of the scalability experiment
    (revision R1): leg k uses the data of leg k mod 3 and the intermediate hubs
    are named H1, H2, ...; the network has 12 n_legs - 9 arcs
    (3 line-haul arcs per leg, 9 transfer arcs per intermediate hub) and
    3 ** n_legs paths. with_paths=False skips the path enumeration (the
    path-arc matrix is then empty and only the arc-flow program can be used).
    """
    capacity = capacity or CASE_CAPACITY
    transfer_capacity = transfer_capacity or CASE_TRANSFER_CAPACITY
    t = CASE_TONNES_PER_UNIT
    arcs, info, W, probs, cost, emis = [], [], [], [], [], []

    def add(u, v, meta, w_pmf, c_tfn, g_tfn):
        arcs.append((u, v))
        info.append(meta)
        W.append(w_pmf[0])
        probs.append(w_pmf[1])
        cost.append(TFN(*[round(x, 6) for x in c_tfn]))
        emis.append(TFN(*[round(x, 6) for x in g_tfn]))

    hubs = list(CASE_HUBS) if n_legs == 3 else (
        ["Rotterdam"] + [f"H{k}" for k in range(1, n_legs)] + ["Basel"])
    tails = {m: "s" for m in CASE_MODES}
    for leg in range(n_legs):
        src = leg % 3                                                 # data of the original leg
        head_hub = hubs[leg + 1]
        last = leg == n_legs - 1
        for m in CASE_MODES:
            km = CASE_DIST[m][src]
            head = "t" if last else f"a:{head_hub}:{m}"
            add(tails[m], head,
                dict(kind="line-haul", mode=m, leg=leg + 1, km=km,
                     name=f"{hubs[leg]}-{head_hub} {m}"),
                capacity[m][src],
                [x * t * km for x in CASE_COST_TKM[m]],
                [x * t * km / 1000.0 for x in CASE_EMIS_TKM[m]])      # kg CO2
        if last:
            break
        for m in CASE_MODES:                                          # transfers at head_hub
            for m2 in CASE_MODES:
                if m == m2:
                    add(f"a:{head_hub}:{m}", f"d:{head_hub}:{m2}",
                        dict(kind="pass", mode=m, hub=head_hub, name=f"{head_hub} {m} pass"),
                        (CASE_PASS_CAPACITY, [0.0] * CASE_PASS_CAPACITY + [1.0]),
                        (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
                else:
                    add(f"a:{head_hub}:{m}", f"d:{head_hub}:{m2}",
                        dict(kind="transfer", mode=f"{m}->{m2}", hub=head_hub,
                             name=f"{head_hub} {m}->{m2}"),
                        transfer_capacity,
                        [x * CASE_TEU_PER_UNIT for x in CASE_TRANSFER_COST_TEU],
                        [x * CASE_TEU_PER_UNIT for x in CASE_TRANSFER_EMIS_TEU])
        tails = {m: f"d:{head_hub}:{m}" for m in CASE_MODES}

    paths = enumerate_paths(arcs, "s", "t") if with_paths else []
    P = np.zeros((len(paths), len(arcs)), dtype=int)
    for j, p in enumerate(paths):
        P[j, p] = 1
    probs = [np.asarray(p) / np.sum(p) for p in probs]
    sfn = SFN(W, probs, P, fuzzy_costs=cost, fuzzy_emissions=emis,
              arcs=arcs, source="s", sink="t")
    return sfn, dict(arcs=arcs, info=info)
