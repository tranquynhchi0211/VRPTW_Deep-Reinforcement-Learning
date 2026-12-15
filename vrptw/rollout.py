"""Inference helpers shared by training and evaluation."""
from __future__ import annotations

import numpy as np
import torch

from .env import repeat_batch, to_batch
from .generator import INSTANCE_KEYS, get_instance
from .validator import actions_to_routes, validate_solution


@torch.no_grad()
def greedy_rollout(model, dataset, batch_size=1024, device="cpu", return_actions=False):
    """Greedy decoding over a NumPy dataset. Returns cost, vehicles (and actions)."""
    model.eval()
    n = len(dataset["capacity"])
    costs, vehicles, actions = [], [], []
    for s in range(0, n, batch_size):
        batch = to_batch(dataset, slice(s, s + batch_size), device)
        cost, _, info = model(batch, decode="greedy")
        costs.append(cost.cpu().numpy())
        vehicles.append(info["vehicles"].cpu().numpy())
        if return_actions:
            actions.extend(info["actions"].cpu().numpy())
    out = (np.concatenate(costs), np.concatenate(vehicles))
    return out + (actions,) if return_actions else out


@torch.no_grad()
def sampling_rollout(model, dataset, n_samples=100, batch_size=16, device="cpu",
                     vehicle_cost=0.0):
    """Sample n_samples solutions per instance from the frozen policy and keep
    the one with the lowest objective = distance + vehicle_cost * vehicles."""
    model.eval()
    n = len(dataset["capacity"])
    costs, vehicles, actions = [], [], []
    for s in range(0, n, batch_size):
        batch = repeat_batch(to_batch(dataset, slice(s, s + batch_size), device), n_samples)
        cost, _, info = model(batch, decode="sample")
        b = cost.shape[0] // n_samples
        cost = cost.reshape(b, n_samples)
        veh = info["vehicles"].reshape(b, n_samples)
        best = (cost + vehicle_cost * veh.to(cost.dtype)).argmin(dim=1)
        rows = torch.arange(b, device=cost.device)
        costs.append(cost[rows, best].cpu().numpy())
        vehicles.append(veh[rows, best].cpu().numpy())
        acts = info["actions"].reshape(b, n_samples, -1)[rows, best]
        actions.extend(acts.cpu().numpy())
    return np.concatenate(costs), np.concatenate(vehicles), actions


def symmetric_copies(dataset):
    """The 8 rotations / reflections of every instance about its depot.

    Distances, demands and time windows are unchanged, so a route found on any
    copy is a valid route of the original instance; the network just sees 8
    different inputs.
    """
    coords = dataset["coords"]
    depot, rel = coords[:, :1], coords - coords[:, :1]
    copies = []
    for swap in (False, True):
        r = rel[..., ::-1] if swap else rel
        for sx in (1.0, -1.0):
            for sy in (1.0, -1.0):
                copy = {k: v for k, v in dataset.items() if isinstance(v, np.ndarray)}
                copy["coords"] = depot + r * np.array([sx, sy])
                copies.append(copy)
    return copies


def symmetric_batch(dataset, idx):
    """Instances idx and their 8 symmetric copies as one NumPy batch of 8*len(idx)
    rows, copy-major: row c * len(idx) + i is copy c of instance idx[i]."""
    sub = {k: dataset[k][idx] for k in INSTANCE_KEYS}
    copies = symmetric_copies(sub)
    return {k: np.concatenate([c[k] for c in copies]) for k in INSTANCE_KEYS}


def augmented_greedy_rollout(model, dataset, batch_size=1024, device="cpu", vehicle_cost=0.0):
    """Greedy decoding on the 8 symmetric copies; per instance keep the solution
    with the lowest objective = distance + vehicle_cost * vehicles."""
    best = None
    for copy in symmetric_copies(dataset):
        cost, veh, actions = greedy_rollout(model, copy, batch_size, device, return_actions=True)
        if best is None:
            best = [cost.copy(), veh.copy(), list(actions)]
            continue
        better = cost + vehicle_cost * veh < best[0] + vehicle_cost * best[1] - 1e-12
        for i in np.flatnonzero(better):
            best[0][i], best[1][i], best[2][i] = cost[i], veh[i], actions[i]
    return best[0], best[1], best[2]


def validate_actions(dataset, actions, reported_costs=None):
    """Independent double-precision check of every decoded solution.

    Returns (feasibility rate, validated distances, vehicle counts).
    """
    n = len(actions)
    ok = np.zeros(n, dtype=bool)
    dist = np.zeros(n)
    veh = np.zeros(n, dtype=int)
    for i in range(n):
        res = validate_solution(get_instance(dataset, i), actions_to_routes(actions[i]))
        ok[i], dist[i], veh[i] = res["feasible"], res["distance"], res["n_vehicles"]
        if reported_costs is not None and abs(dist[i] - reported_costs[i]) > 1e-6 * max(1.0, dist[i]):
            ok[i] = False        # environment and validator disagree on the distance
    return float(ok.mean()), dist, veh
