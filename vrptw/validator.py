"""Independent solution validator (double precision, plain Python/NumPy).

It shares no code with the training environment, so it is an independent check
of every route produced by the policy, the heuristics or OR-Tools.
"""
from __future__ import annotations

import numpy as np

TOL = 1e-6   # documented numerical tolerance for boundary comparisons


def actions_to_routes(actions):
    """Split a flat action sequence (0 = depot) into routes of customer ids."""
    routes, route = [], []
    for a in actions:
        a = int(a)
        if a == 0:
            if route:
                routes.append(route)
                route = []
        else:
            route.append(a)
    if route:
        routes.append(route)
    return routes


def validate_solution(inst, routes, tol=TOL):
    """Check a full solution against the native instance.

    inst: dict with coords [n+1,2], demand, ready, due, service [n+1],
          capacity, horizon (scalars). Node 0 is the depot.
    routes: list of lists of customer indices (no depot inside).
    Returns dict(feasible, distance, n_vehicles, violations).
    """
    coords = np.asarray(inst["coords"], dtype=np.float64)
    demand = np.asarray(inst["demand"], dtype=np.float64)
    ready = np.asarray(inst["ready"], dtype=np.float64)
    due = np.asarray(inst["due"], dtype=np.float64)
    service = np.asarray(inst["service"], dtype=np.float64)
    Q, H = float(inst["capacity"]), float(inst["horizon"])
    n = coords.shape[0] - 1
    violations = []

    def d(i, j):
        return float(np.hypot(coords[i, 0] - coords[j, 0], coords[i, 1] - coords[j, 1]))

    seen = np.zeros(n + 1, dtype=int)
    total = 0.0
    for r, route in enumerate(routes):
        if len(route) == 0:
            violations.append(f"route {r}: empty")
            continue
        load, t, prev = 0.0, 0.0, 0
        for j in route:
            if not (1 <= j <= n):
                violations.append(f"route {r}: invalid node {j}")
                continue
            seen[j] += 1
            total += d(prev, j)
            begin = max(t + d(prev, j), ready[j])       # waiting allowed
            if begin > due[j] + tol:
                violations.append(f"route {r}: customer {j} starts {begin:.6f} > due {due[j]:.6f}")
            t = begin + service[j]
            load += demand[j]
            prev = j
        total += d(prev, 0)
        if t + d(prev, 0) > H + tol:
            violations.append(f"route {r}: returns {t + d(prev, 0):.6f} > horizon {H:.6f}")
        if load > Q + tol:
            violations.append(f"route {r}: load {load:.3f} > capacity {Q:.3f}")
    for j in range(1, n + 1):
        if seen[j] != 1:
            violations.append(f"customer {j} served {seen[j]} times")
    return dict(feasible=not violations, distance=total,
                n_vehicles=len(routes), violations=violations)


def score_solution(inst, routes, vehicle_cost):
    """Score a candidate in the instance's native units."""
    if routes is None:
        return dict(feasible=False, distance=None, n_vehicles=None, objective=None,
                    violations=[])
    result = validate_solution(inst, routes)
    result["objective"] = result["distance"] + vehicle_cost * result["n_vehicles"]
    return result
