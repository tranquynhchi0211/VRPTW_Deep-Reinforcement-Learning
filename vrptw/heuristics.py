"""Simple non-learned reference: deterministic nearest feasible neighbour.

Uses the same feasibility rule as eq. (13) but is written independently in
NumPy. It gives a sanity reference that any trained policy should beat.
"""
from __future__ import annotations

import numpy as np


def nearest_neighbour(inst):
    coords = np.asarray(inst["coords"], dtype=np.float64)
    demand, ready, due, service = (np.asarray(inst[k], dtype=np.float64)
                                   for k in ("demand", "ready", "due", "service"))
    Q, H = float(inst["capacity"]), float(inst["horizon"])
    dist = np.linalg.norm(coords[:, None] - coords[None], axis=-1)
    n = len(demand) - 1
    unserved = np.ones(n + 1, dtype=bool)
    unserved[0] = False
    routes, route = [], []
    cur, t, cap = 0, 0.0, Q
    while unserved.any():
        begin = np.maximum(t + dist[cur], ready)
        ok = unserved & (demand <= cap) & (begin <= due) & (begin + service + dist[:, 0] <= H)
        cand = np.flatnonzero(ok)
        if cand.size == 0:
            if cur == 0:
                raise RuntimeError("customer not serviceable from the depot")
            routes.append(route)
            route, cur, t, cap = [], 0, 0.0, Q
            continue
        j = int(cand[np.argmin(dist[cur, cand])])
        t = begin[j] + service[j]
        cap -= demand[j]
        unserved[j] = False
        route.append(j)
        cur = j
    routes.append(route)
    return routes
