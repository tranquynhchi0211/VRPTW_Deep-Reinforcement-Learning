"""Local search that improves a feasible VRPTW solution. Plain Python/NumPy.

Moves (first improvement, repeated until none improves or the time limit):
    relocate   move one customer to another position (same or other route)
    swap       exchange two customers of different routes
    2-opt      reverse a segment inside a route
    2-opt*     exchange the tails of two routes
    close      reinsert every customer of a short route into other routes

Every accepted move keeps capacity, time windows and the depot deadline
satisfied and lowers   distance + vehicle_cost * number of routes.
A route that becomes empty is removed, which saves vehicle_cost.
"""
from __future__ import annotations

import time

import numpy as np
from .validator import validate_solution

EPS = 1e-9


def local_search(inst, routes, vehicle_cost=0.0, time_limit=10.0):
    """Returns an improved list of routes (the input is not modified)."""
    deadline = time.perf_counter() + time_limit
    coords = np.asarray(inst["coords"], dtype=np.float64)
    D = np.linalg.norm(coords[:, None] - coords[None], axis=-1).tolist()
    q = np.asarray(inst["demand"], dtype=np.float64).tolist()
    e = np.asarray(inst["ready"], dtype=np.float64).tolist()
    l = np.asarray(inst["due"], dtype=np.float64).tolist()
    s = np.asarray(inst["service"], dtype=np.float64).tolist()
    Q, H, F = float(inst["capacity"]), float(inst["horizon"]), float(vehicle_cost)
    routes = [list(map(int, r)) for r in routes if len(r)]

    def feasible(route):
        load, t, prev = 0.0, 0.0, 0
        for j in route:
            load += q[j]
            if load > Q + EPS:
                return False
            t = max(t + D[prev][j], e[j])
            if t > l[j] + EPS:
                return False
            t += s[j]
            prev = j
        return t + D[prev][0] <= H + EPS

    def nb(route, k):                 # node at position k, depot outside the route
        return route[k] if 0 <= k < len(route) else 0

    def try_relocate():
        for a, ra in enumerate(routes):
            for p, i in enumerate(ra):
                if time.perf_counter() >= deadline:
                    return False
                pa, na = nb(ra, p - 1), nb(ra, p + 1)
                gain_out = D[pa][i] + D[i][na] - D[pa][na]
                rest = ra[:p] + ra[p + 1:]
                for b, rb in enumerate(routes):
                    target = rest if b == a else rb
                    bonus = F if (b != a and not rest) else 0.0
                    for k in range(len(target) + 1):
                        if b == a and k == p:
                            continue
                        u, v = nb(target, k - 1), nb(target, k)
                        delta = D[u][i] + D[i][v] - D[u][v] - gain_out - bonus
                        if delta < -EPS:
                            new_b = target[:k] + [i] + target[k:]
                            if feasible(new_b):
                                if b == a:
                                    routes[a] = new_b
                                else:
                                    routes[b] = new_b
                                    routes[a] = rest
                                return True
        return False

    def try_swap():
        for a in range(len(routes)):
            for b in range(a + 1, len(routes)):
                ra, rb = routes[a], routes[b]
                for p, i in enumerate(ra):
                    if time.perf_counter() >= deadline:
                        return False
                    pa, na = nb(ra, p - 1), nb(ra, p + 1)
                    for k, j in enumerate(rb):
                        pb, nbb = nb(rb, k - 1), nb(rb, k + 1)
                        delta = (D[pa][j] + D[j][na] - D[pa][i] - D[i][na]
                                 + D[pb][i] + D[i][nbb] - D[pb][j] - D[j][nbb])
                        if delta < -EPS:
                            new_a, new_b = ra[:p] + [j] + ra[p + 1:], rb[:k] + [i] + rb[k + 1:]
                            if feasible(new_a) and feasible(new_b):
                                routes[a], routes[b] = new_a, new_b
                                return True
        return False

    def try_two_opt():
        for a, ra in enumerate(routes):
            for i in range(len(ra) - 1):
                if time.perf_counter() >= deadline:
                    return False
                for j in range(i + 1, len(ra)):
                    u, v = nb(ra, i - 1), nb(ra, j + 1)
                    delta = D[u][ra[j]] + D[ra[i]][v] - D[u][ra[i]] - D[ra[j]][v]
                    if delta < -EPS:
                        new_a = ra[:i] + ra[i:j + 1][::-1] + ra[j + 1:]
                        if feasible(new_a):
                            routes[a] = new_a
                            return True
        return False

    def try_two_opt_star():
        for a in range(len(routes)):
            for b in range(a + 1, len(routes)):
                ra, rb = routes[a], routes[b]
                for i in range(len(ra) + 1):
                    if time.perf_counter() >= deadline:
                        return False
                    for j in range(len(rb) + 1):
                        if (i == 0 and j == 0) or (i == len(ra) and j == len(rb)):
                            continue                     # only renames the routes
                        delta = (D[nb(ra, i - 1)][nb(rb, j)] + D[nb(rb, j - 1)][nb(ra, i)]
                                 - D[nb(ra, i - 1)][nb(ra, i)] - D[nb(rb, j - 1)][nb(rb, j)])
                        new_a, new_b = ra[:i] + rb[j:], rb[:j] + ra[i:]
                        if not new_a or not new_b:
                            delta -= F
                        if delta < -EPS and feasible(new_a) and feasible(new_b):
                            routes[a], routes[b] = new_a, new_b
                            return True
        return False

    def try_close():
        if len(routes) < 2:
            return False
        before = validate_solution(inst, routes)["distance"] + F * len(routes)
        for source in sorted(range(len(routes)), key=lambda a: len(routes[a])):
            if len(routes[source]) > 4:
                break
            candidate = [r for a, r in enumerate(routes) if a != source]
            for customer in sorted(routes[source], key=lambda j: (l[j] - e[j], -q[j])):
                best = None
                best_delta = float("inf")
                for b, target in enumerate(candidate):
                    if time.perf_counter() >= deadline:
                        return False
                    for k in range(len(target) + 1):
                        u, v = nb(target, k - 1), nb(target, k)
                        delta = D[u][customer] + D[customer][v] - D[u][v]
                        inserted = target[:k] + [customer] + target[k:]
                        if delta < best_delta and feasible(inserted):
                            best_delta, best = delta, (b, inserted)
                if best is None:
                    break
                b, inserted = best
                candidate[b] = inserted
            else:
                checked = validate_solution(inst, candidate)
                if checked["feasible"] and checked["distance"] + F * len(candidate) < before - EPS:
                    routes[:] = candidate
                    return True
        return False

    moves = (try_relocate, try_two_opt_star, try_swap, try_two_opt, try_close)
    improved = True
    while improved and time.perf_counter() < deadline:
        improved = False
        for move in moves:
            while time.perf_counter() < deadline and move():
                improved = True
                routes[:] = [r for r in routes if r]
    return [r for r in routes if r]
