"""Synthetic VRPTW instance generation. NumPy only.

Two data profiles (GenConfig.profile):

  "pilot"    the report's Section 3.2 pilot: H = 3.0, service 0.05,
             window widths 0.25 / 0.60 / 1.20.
  "solomon"  ratios taken from Solomon's type-1 classes, rescaled to the unit
             square (Solomon coordinates span about 100 units). Each instance
             draws one of two time regimes:
               R-like (R1/RC1: H = 230-240, service 10)  -> H = 2.4,  service 0.10
               C-like (C1:     H = 1236,    service 90)  -> H = 12.0, service 0.90
             Routes are limited by time in the R regime and by capacity in the
             C regime, as in the benchmark.
  "solomon2" the solomon profile plus three features of the benchmark:
             - clustered instances have about n/10 small clusters (std 0.04)
               instead of 3 wide ones;
             - a third spatial pattern "mixed" (half clustered, half uniform),
               like the RC classes;
             - in each instance about 0 / 25 / 50 / 75 % of the customers have
               no time window (ready 0, due H), like C101-C104.
  "solomon3" the solomon2 profile plus two more features:
             - type-2 time regimes with long routes (ratios quoted from memory of
               the benchmark files):
                 R2-like (R2/RC2: H = 960-1000, service 10, Q = 1000) -> H = 10.0,
                         service 0.10, capacity x 5
                 C2-like (C2:     H = 3390,     service 90, Q = 700)  -> H = 33.9,
                         service 0.90, capacity x 3.5
             - "random" time windows: in the R and R2 regimes, half of the
               uniform and mixed instances get windows whose centre is drawn
               uniformly over the day, independent of the customer's position
               (as in Solomon's R and RC classes). All other instances keep
               windows built around a reference route, eq. (16).
             GenConfig.regimes can restrict the profile to some regimes,
             e.g. ("R", "C") for type 1 only.

A dataset is a dict of arrays; node 0 is always the depot.

    coords    [N, n+1, 2]  native coordinates
    demand    [N, n+1]     depot demand = 0
    ready     [N, n+1]     e_i  (depot: 0)
    due       [N, n+1]     l_i  (depot: H)
    service   [N, n+1]     s_i  (depot: 0)
    capacity  [N]          Q
    horizon   [N]          H
    pattern   [N]          index into PATTERNS
    width     [N]          index into WIDTH_NAMES
    window_mode [N]        index into WINDOW_MODES
    ref_distance, ref_vehicles [N]   reference solution used ONLY to guarantee
                                      feasibility (never a label or a baseline)

Travel time equals Euclidean distance (unit speed).
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

from .validator import validate_solution

PATTERNS = ("uniform", "clustered", "mixed")         # index stored in dataset["pattern"]
WIDTH_NAMES = ("tight", "medium", "loose")
WIDTH_VALUES = {"tight": 0.25, "medium": 0.60, "loose": 1.20}     # pilot profile

TIME_REGIMES = ("pilot", "R", "C", "R2", "C2")                    # index stored in dataset["regime"]
REGIMES = {
    "R": dict(horizon=2.4, service=0.10, widths=(0.10, 0.30, 0.60), capacity_scale=1.0),
    "C": dict(horizon=12.0, service=0.90, widths=(0.60, 1.20, 1.80), capacity_scale=1.0),
    "R2": dict(horizon=10.0, service=0.10, widths=(1.20, 2.40, 3.60), capacity_scale=5.0),
    "C2": dict(horizon=33.9, service=0.90, widths=(1.60, 3.20, 6.40), capacity_scale=3.5),
}
WINDOW_MODES = ("reference", "random")                            # index stored in dataset["window_mode"]
RANDOM_WINDOW_REGIMES = ("R", "R2")
RANDOM_WINDOW_PATTERNS = ("uniform", "mixed")
PROFILE_REGIMES = {"pilot": ("pilot",), "solomon": ("R", "C"), "solomon2": ("R", "C"),
                   "solomon3": ("R", "C", "R2", "C2")}
PROFILE_PATTERNS = {"pilot": ("uniform", "clustered"), "solomon": ("uniform", "clustered"),
                    "solomon2": ("uniform", "clustered", "mixed"),
                    "solomon3": ("uniform", "clustered", "mixed")}
PROFILE_NO_WINDOW = {"pilot": (0.0,), "solomon": (0.0,), "solomon2": (0.0, 0.25, 0.50, 0.75),
                     "solomon3": (0.0, 0.25, 0.50, 0.75)}
PROFILE_RANDOM_WINDOWS = {"pilot": False, "solomon": False, "solomon2": False, "solomon3": True}
PROFILES = tuple(PROFILE_REGIMES)

# ---- data splits -----------------------------------------------------------
# Every split draws from its own random stream: the seed is the triple
# (split id, base seed, index). Two different triples can never produce the
# same stream, so train / validation / pool / test cannot share instances,
# whatever --seed or number of epochs is used.
SPLITS = {"train": 1, "val": 2, "pool": 3, "test": 4}


def split_seed(split, base_seed=0, index=0):
    """Seed for one split. index = epoch (train) or pool round (pool)."""
    return np.random.SeedSequence([SPLITS[split], int(base_seed), int(index)])


def instance_ids(dataset):
    """A hashable fingerprint per instance (coordinates + demands + windows)."""
    n = len(dataset["capacity"])
    return {np.concatenate([dataset["coords"][i].ravel(), dataset["demand"][i],
                            dataset["ready"][i], dataset["due"][i]]).tobytes()
            for i in range(n)}


def count_overlap(a, b):
    """Number of instances that appear in both datasets."""
    return len(instance_ids(a) & instance_ids(b))


INSTANCE_KEYS = ("coords", "demand", "ready", "due", "service", "capacity", "horizon")


@dataclass
class GenConfig:
    n_customers: int = 20
    depot: tuple = (0.5, 0.5)
    capacity: float = 30.0
    demand_low: int = 1
    demand_high: int = 9          # inclusive
    service_time: float = 0.05
    horizon: float = 3.0
    n_clusters: int = 3
    cluster_std: float = 0.08     # not fixed by the report; documented choice
    k_nearest: int = 3
    max_rejections: int = 100
    profile: str = "pilot"        # "pilot", "solomon", "solomon2" or "solomon3";
                                  # horizon/service_time above apply to the pilot profile only
    regimes: tuple = None         # subset of the profile's time regimes (None: all of them)

    def cluster_params(self):
        """(number of clusters, std, lowest and highest centre coordinate)."""
        if self.profile in ("solomon2", "solomon3"):
            return max(3, int(round(self.n_customers / 10))), 0.04, 0.10, 0.90
        return self.n_clusters, self.cluster_std, 0.15, 0.85

    def combos(self, patterns=None, widths=None):
        """All (pattern, width, time regime, no-window fraction, window mode) combinations."""
        regimes = PROFILE_REGIMES[self.profile]
        if self.regimes:
            unknown = [r for r in self.regimes if r not in regimes]
            if unknown:
                raise ValueError(f"regimes {unknown} are not part of profile {self.profile!r}")
            regimes = tuple(r for r in regimes if r in self.regimes)
        out = []
        for c in product(patterns or PROFILE_PATTERNS[self.profile], widths or WIDTH_NAMES,
                         regimes, PROFILE_NO_WINDOW[self.profile]):
            out.append(c + ("reference",))
            if (PROFILE_RANDOM_WINDOWS[self.profile] and c[2] in RANDOM_WINDOW_REGIMES
                    and c[0] in RANDOM_WINDOW_PATTERNS):
                out.append(c + ("random",))
        return out

    def capacity_for(self, name):
        """Vehicle capacity in a time regime."""
        if name == "pilot":
            return float(self.capacity)
        return float(self.capacity) * REGIMES[name]["capacity_scale"]

    def regime(self, name, width):
        """(H, service time, window width) for a time regime and a width label."""
        if name == "pilot":
            return self.horizon, self.service_time, WIDTH_VALUES[width]
        r = REGIMES[name]
        return r["horizon"], r["service"], r["widths"][WIDTH_NAMES.index(width)]


def _sample_coords(rng, pattern, cfg):
    n = cfg.n_customers
    if pattern == "uniform":
        return rng.uniform(0.0, 1.0, size=(n, 2))
    if pattern in ("clustered", "mixed"):
        n_clusters, std, lo, hi = cfg.cluster_params()
        centers = rng.uniform(lo, hi, size=(n_clusters, 2))
        which = rng.integers(0, n_clusters, size=n)
        pts = np.clip(centers[which] + rng.normal(0.0, std, size=(n, 2)), 0.0, 1.0)
        if pattern == "mixed":                       # second half of the customers: uniform
            pts[n // 2:] = rng.uniform(0.0, 1.0, size=(n - n // 2, 2))
        return pts
    raise ValueError(f"unknown pattern {pattern!r}")


def _reference_solution(rng, dist, demand, cfg, horizon, service_time, capacity=None):
    """Randomised nearest-neighbour routes WITHOUT customer windows.

    At each step choose uniformly among the k nearest unserved customers that
    fit the remaining capacity and still allow a depot return before H.
    Returns (routes, start) where start[j] is the service-start time b*_j.
    """
    n = cfg.n_customers
    unserved = np.ones(n + 1, dtype=bool)
    unserved[0] = False
    start = np.zeros(n + 1)
    routes, route = [], []
    capacity = cfg.capacity if capacity is None else capacity
    cur, t, cap = 0, 0.0, capacity
    while unserved.any():
        arrival = t + dist[cur]
        ok = (unserved & (demand <= cap)
              & (arrival + service_time + dist[:, 0] <= horizon))
        cand = np.flatnonzero(ok)
        if cand.size == 0:
            if cur == 0:
                return None, None          # a customer unreachable even alone
            routes.append(route)
            route, cur, t, cap = [], 0, 0.0, capacity
            continue
        nearest = cand[np.argsort(dist[cur, cand], kind="stable")[:cfg.k_nearest]]
        j = int(rng.choice(nearest))
        start[j] = arrival[j]
        t = arrival[j] + service_time
        cap -= demand[j]
        unserved[j] = False
        route.append(j)
        cur = j
    routes.append(route)
    return routes, start


def _random_windows(u, to_depot, H, service_time, w):
    """Windows whose centre does not depend on the position of the customer.

    The centre is uniform over the times at which a vehicle coming straight
    from the depot can start service and still return before H, so every
    customer can be served by a vehicle of its own and the instance is
    feasible. u: uniform [0, 1) numbers, one per customer.
    """
    latest = H - service_time - to_depot                 # latest feasible service start
    centre = to_depot + u * (latest - to_depot)
    return np.maximum(0.0, centre - w / 2), np.minimum(latest, centre + w / 2)


def generate_instance(rng, pattern="uniform", width="medium", cfg=None, regime="pilot",
                      no_window=0.0, window_mode="reference"):
    """One feasible instance. Windows follow eq. (16), or are placed at random
    (window_mode="random"); invalid samples are rejected."""
    cfg = cfg or GenConfig()
    n = cfg.n_customers
    H, service_time, w = cfg.regime(regime, width)
    Q = cfg.capacity_for(regime)
    if window_mode == "random":
        return _generate_random_window_instance(rng, pattern, cfg, H, service_time, w, Q,
                                                no_window)
    for _ in range(cfg.max_rejections):
        coords = np.vstack([np.asarray(cfg.depot, dtype=float)[None],
                            _sample_coords(rng, pattern, cfg)])
        demand = np.zeros(n + 1)
        demand[1:] = rng.integers(cfg.demand_low, cfg.demand_high + 1, size=n)
        dist = np.linalg.norm(coords[:, None] - coords[None], axis=-1)

        routes, start = _reference_solution(rng, dist, demand, cfg, H, service_time, Q)
        if routes is None:
            continue
        u = rng.uniform(0.0, w, size=n)
        ready = np.zeros(n + 1)
        due = np.full(n + 1, H)
        ready[1:] = np.maximum(0.0, start[1:] - u)          # eq. (16)
        due[1:] = np.minimum(H, start[1:] + w - u)
        if no_window > 0:                                    # customers without a window
            free = np.flatnonzero(rng.random(n) < no_window) + 1
            ready[free], due[free] = 0.0, H
        service = np.zeros(n + 1)
        service[1:] = service_time

        inst = dict(coords=coords, demand=demand, ready=ready, due=due,
                    service=service, capacity=float(Q), horizon=float(H))
        check = validate_solution(inst, routes)
        if check["feasible"]:
            inst["ref_distance"] = check["distance"]
            inst["ref_vehicles"] = check["n_vehicles"]
            inst["ref_routes"] = routes
            return inst
    raise RuntimeError("could not generate a feasible instance")


def _generate_random_window_instance(rng, pattern, cfg, H, service_time, w, Q, no_window):
    """Instance with position-independent windows. Its reference solution is the
    deterministic nearest feasible neighbour (there is no hidden reference route)."""
    from .heuristics import nearest_neighbour
    n = cfg.n_customers
    for _ in range(cfg.max_rejections):
        coords = np.vstack([np.asarray(cfg.depot, dtype=float)[None],
                            _sample_coords(rng, pattern, cfg)])
        demand = np.zeros(n + 1)
        demand[1:] = rng.integers(cfg.demand_low, cfg.demand_high + 1, size=n)
        to_depot = np.linalg.norm(coords[1:] - coords[0], axis=-1)
        if (2 * to_depot + service_time > H).any():
            continue
        ready, due = np.zeros(n + 1), np.full(n + 1, float(H))
        ready[1:], due[1:] = _random_windows(rng.random(n), to_depot, H, service_time, w)
        if no_window > 0:
            free = np.flatnonzero(rng.random(n) < no_window) + 1
            ready[free], due[free] = 0.0, H
        service = np.zeros(n + 1)
        service[1:] = service_time
        inst = dict(coords=coords, demand=demand, ready=ready, due=due,
                    service=service, capacity=float(Q), horizon=float(H))
        routes = nearest_neighbour(inst)
        check = validate_solution(inst, routes)
        if check["feasible"]:
            inst["ref_distance"] = check["distance"]
            inst["ref_vehicles"] = check["n_vehicles"]
            inst["ref_routes"] = routes
            return inst
    raise RuntimeError("could not generate a feasible instance")


def generate_dataset(n_instances, seed, cfg=None, patterns=None,
                     widths=None, keep_routes=False):
    """Balanced dataset: instance i uses combination i mod (number of combinations)
    of (spatial pattern, window width, time regime, no-window fraction)."""
    cfg = cfg or GenConfig()
    rng = np.random.default_rng(seed)
    combos = cfg.combos(patterns, widths)
    n = cfg.n_customers
    out = dict(
        coords=np.zeros((n_instances, n + 1, 2)),
        demand=np.zeros((n_instances, n + 1)),
        ready=np.zeros((n_instances, n + 1)),
        due=np.zeros((n_instances, n + 1)),
        service=np.zeros((n_instances, n + 1)),
        capacity=np.zeros(n_instances),
        horizon=np.zeros(n_instances),
        pattern=np.zeros(n_instances, dtype=np.int8),
        width=np.zeros(n_instances, dtype=np.int8),
        regime=np.zeros(n_instances, dtype=np.int8),
        no_window=np.zeros(n_instances),
        window_mode=np.zeros(n_instances, dtype=np.int8),
        ref_distance=np.zeros(n_instances),
        ref_vehicles=np.zeros(n_instances, dtype=np.int32),
    )
    ref_routes = []
    for i in range(n_instances):
        pattern, width, regime, no_window, mode = combos[i % len(combos)]
        inst = generate_instance(rng, pattern, width, cfg, regime, no_window, mode)
        for k in INSTANCE_KEYS + ("ref_distance", "ref_vehicles"):
            out[k][i] = inst[k]
        out["pattern"][i] = PATTERNS.index(pattern)
        out["width"][i] = WIDTH_NAMES.index(width)
        out["regime"][i] = TIME_REGIMES.index(regime)
        out["no_window"][i] = no_window
        out["window_mode"][i] = WINDOW_MODES.index(mode)
        ref_routes.append(inst["ref_routes"])
    if keep_routes:
        out["ref_routes"] = ref_routes
    return out


def _fast_chunk(rng, m, offset, cfg, combos, keep_routes):
    """m instances at once: the same procedure as generate_instance, but every
    step of the reference construction is applied to all instances together."""
    n, k = cfg.n_customers, cfg.k_nearest
    rows = np.arange(m)
    combo = [combos[(offset + i) % len(combos)] for i in range(m)]
    pattern = np.array([PATTERNS.index(c[0]) for c in combo], dtype=np.int8)
    width = np.array([WIDTH_NAMES.index(c[1]) for c in combo], dtype=np.int8)
    regime = np.array([TIME_REGIMES.index(c[2]) for c in combo], dtype=np.int8)
    no_window = np.array([c[3] for c in combo])
    random_mode = np.array([c[4] == "random" for c in combo])
    Q = np.array([cfg.capacity_for(c[2]) for c in combo])
    par = np.array([cfg.regime(c[2], c[1]) for c in combo])        # H, service, window width
    H, service_time, w = par[:, 0], par[:, 1], par[:, 2]
    n_clusters, std, lo, hi = cfg.cluster_params()

    uniform = rng.uniform(0.0, 1.0, size=(m, n, 2))
    centers = rng.uniform(lo, hi, size=(m, n_clusters, 2))
    which = rng.integers(0, n_clusters, size=(m, n))
    clustered = np.clip(centers[rows[:, None], which]
                        + rng.normal(0.0, std, size=(m, n, 2)), 0.0, 1.0)
    use_uniform = (pattern == PATTERNS.index("uniform"))[:, None] | (
        (pattern == PATTERNS.index("mixed"))[:, None] & (np.arange(n) >= n // 2)[None])
    coords = np.empty((m, n + 1, 2))
    coords[:, 0] = cfg.depot
    coords[:, 1:] = np.where(use_uniform[:, :, None], uniform, clustered)
    demand = np.zeros((m, n + 1))
    demand[:, 1:] = rng.integers(cfg.demand_low, cfg.demand_high + 1, size=(m, n))
    dist = np.sqrt(((coords[:, :, None] - coords[:, None]) ** 2).sum(-1))
    to_depot = dist[:, :, 0]

    unserved = np.ones((m, n + 1), dtype=bool)
    unserved[:, 0] = False
    cur = np.zeros(m, dtype=np.int64)
    t, cap = np.zeros(m), Q.copy()
    start = np.zeros((m, n + 1))
    ref_distance, ref_vehicles = np.zeros(m), np.zeros(m, dtype=np.int32)
    bad = np.zeros(m, dtype=bool)
    order = []
    active = np.ones(m, dtype=bool)
    while active.any():
        d_cur = dist[rows, cur]
        arrival = t[:, None] + d_cur
        ok = (unserved & (demand <= cap[:, None])
              & (arrival + service_time[:, None] + to_depot <= H[:, None]))
        has = ok.any(axis=1)
        bad |= active & ~has & (cur == 0)                  # a customer unreachable even alone
        back = active & ~has & (cur != 0)                  # close the route
        ref_distance[back] += to_depot[back, cur[back]]
        cur[back], t[back], cap[back] = 0, 0.0, Q[back]

        go = active & has                                  # uniform choice among the k nearest
        masked = np.where(ok, d_cur, np.inf)
        near = np.argpartition(masked, k - 1, axis=1)[:, :k]
        near = np.take_along_axis(near, np.argsort(np.take_along_axis(masked, near, 1), 1), 1)
        pick = (rng.random(m) * np.minimum(ok.sum(axis=1), k)).astype(np.int64)
        j = near[rows, np.minimum(pick, k - 1)]
        g, jg = rows[go], j[go]
        start[g, jg] = arrival[g, jg]
        ref_distance[g] += d_cur[g, jg]
        ref_vehicles[g] += cur[g] == 0
        t[g] = arrival[g, jg] + service_time[g]
        cap[g] -= demand[g, jg]
        unserved[g, jg] = False
        cur[g] = jg
        if keep_routes:
            order.append(np.where(go, j, 0))
        active = unserved.any(axis=1) & ~bad
    ref_distance += to_depot[rows, cur]

    u = rng.uniform(0.0, 1.0, size=(m, n)) * w[:, None]
    ready, due = np.zeros((m, n + 1)), np.repeat(H[:, None], n + 1, axis=1)
    ready[:, 1:] = np.maximum(0.0, start[:, 1:] - u)                         # eq. (16)
    due[:, 1:] = np.minimum(H[:, None], start[:, 1:] + w[:, None] - u)
    rnd = np.flatnonzero(random_mode & ~bad)
    if rnd.size:                                                             # random windows
        ready[rnd, 1:], due[rnd, 1:] = _random_windows(
            rng.random((rnd.size, n)), to_depot[rnd, 1:], H[rnd, None],
            service_time[rnd, None], w[rnd, None])
    free = rng.random((m, n)) < no_window[:, None]                           # no time window
    ready[:, 1:] = np.where(free, 0.0, ready[:, 1:])
    due[:, 1:] = np.where(free, H[:, None], due[:, 1:])
    service = np.zeros((m, n + 1))
    service[:, 1:] = service_time[:, None]
    rnd_routes = None
    if rnd.size:            # reference of a random-window instance: nearest feasible neighbour
        ref_distance[rnd], ref_vehicles[rnd], rnd_routes = _nearest_neighbour_batch(
            dist[rnd], demand[rnd], ready[rnd], due[rnd], service_time[rnd], H[rnd], Q[rnd],
            keep_routes)
    out = dict(coords=coords, demand=demand, ready=ready, due=due, service=service,
               capacity=Q.copy(), horizon=H.copy(), pattern=pattern,
               width=width, regime=regime, no_window=no_window,
               window_mode=random_mode.astype(np.int8), ref_distance=ref_distance,
               ref_vehicles=ref_vehicles)
    routes = None
    if keep_routes:
        seq = np.stack(order, axis=1)
        routes = []
        for row in seq:
            rs, r = [], []
            for x in row:
                if x == 0:
                    if r:
                        rs.append(r)
                        r = []
                else:
                    r.append(int(x))
            if r:
                rs.append(r)
            routes.append(rs)
        for i, rs in zip(rnd, rnd_routes or []):
            routes[i] = rs
    for i in np.flatnonzero(bad):                          # practically never happens
        inst = generate_instance(rng, *combo[i][:2], cfg, *combo[i][2:])
        for key in INSTANCE_KEYS + ("ref_distance", "ref_vehicles"):
            out[key][i] = inst[key]
        if keep_routes:
            routes[i] = inst["ref_routes"]
    return out, routes


def _nearest_neighbour_batch(dist, demand, ready, due, service_time, H, Q, keep_routes):
    """heuristics.nearest_neighbour applied to m instances at once.
    Returns (distance [m], vehicles [m], routes or None)."""
    m, n1 = demand.shape
    rows = np.arange(m)
    to_depot = dist[:, :, 0]
    unserved = np.ones((m, n1), dtype=bool)
    unserved[:, 0] = False
    cur = np.zeros(m, dtype=np.int64)
    t, cap = np.zeros(m), Q.astype(float).copy()
    total, vehicles = np.zeros(m), np.zeros(m, dtype=np.int32)
    order = []
    active = unserved.any(axis=1)
    while active.any():
        d_cur = dist[rows, cur]
        begin = np.maximum(t[:, None] + d_cur, ready)
        ok = (unserved & (demand <= cap[:, None]) & (begin <= due)
              & (begin + service_time[:, None] + to_depot <= H[:, None]))
        has = ok.any(axis=1)
        if (active & ~has & (cur == 0)).any():
            raise RuntimeError("customer not serviceable from the depot")
        back = active & ~has
        total[back] += to_depot[back, cur[back]]
        cur[back], t[back], cap[back] = 0, 0.0, Q[back]
        go = active & has
        j = np.where(ok, d_cur, np.inf).argmin(axis=1)
        g, jg = rows[go], j[go]
        total[g] += d_cur[g, jg]
        vehicles[g] += cur[g] == 0
        t[g] = begin[g, jg] + service_time[g]
        cap[g] -= demand[g, jg]
        unserved[g, jg] = False
        cur[g] = jg
        if keep_routes:
            order.append(np.where(go, j, 0))
        active = unserved.any(axis=1)
    total += to_depot[rows, cur]
    routes = None
    if keep_routes:
        routes = []
        for row in np.stack(order, axis=1):
            rs, r = [], []
            for x in row:
                if x == 0:
                    if r:
                        rs.append(r)
                        r = []
                else:
                    r.append(int(x))
            if r:
                rs.append(r)
            routes.append(rs)
    return total, vehicles, routes


def generate_dataset_fast(n_instances, seed, cfg=None, patterns=None, widths=None,
                          keep_routes=False):
    """Batched version of generate_dataset: same procedure and distribution,
    much faster. It consumes random numbers in a different order, so for a
    given seed it does NOT return the same instances as generate_dataset."""
    cfg = cfg or GenConfig()
    rng = np.random.default_rng(seed)
    combos = cfg.combos(patterns, widths)
    chunk = max(64, int(4e6 / (cfg.n_customers + 1) ** 2))         # bounds the distance tensor
    parts, routes = [], []
    for offset in range(0, n_instances, chunk):
        part, r = _fast_chunk(rng, min(chunk, n_instances - offset), offset, cfg, combos,
                              keep_routes)
        parts.append(part)
        routes.extend(r or [])
    out = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    if keep_routes:
        out["ref_routes"] = routes
    return out


def get_instance(dataset, i):
    """Single instance (dict of unbatched arrays/scalars) from a dataset."""
    return {k: (dataset[k][i] if np.ndim(dataset[k]) > 1 else float(dataset[k][i]))
            for k in INSTANCE_KEYS}


def subset(dataset, idx):
    return {k: v[idx] for k, v in dataset.items() if isinstance(v, np.ndarray)}


def save_dataset(path, dataset):
    np.savez_compressed(path, **{k: v for k, v in dataset.items()
                                 if isinstance(v, np.ndarray)})


def load_dataset(path):
    with np.load(path) as f:
        return {k: f[k] for k in f.files}
