"""Per-instance comparison of two checkpoints and an optional Gurobi solver."""
from __future__ import annotations

import math
from pathlib import Path
import time

import torch

from .env import repeat_batch, to_batch
from .generator import get_instance, subset
from .local_search import local_search
from .rollout import symmetric_copies
from .validator import actions_to_routes, score_solution

MAX_SAMPLE_BATCH_SIZE = 32


@torch.inference_mode()
def search_policy(model, data, inst, vehicle_cost, device, batch_size, deadline,
                  samples=None, augment=False):
    """Validate candidates in native units and retain the best feasible routes."""
    model.eval()
    best_routes, best_objective = None, math.inf
    batch = to_batch(data, device=device)

    def decode(inputs, mode):
        nonlocal best_routes, best_objective
        _, _, info = model(inputs, decode=mode)
        for actions in info["actions"].cpu().numpy():
            routes = actions_to_routes(actions)
            result = score_solution(inst, routes, vehicle_cost)
            if time.perf_counter() > deadline:
                break
            if result["feasible"] and result["objective"] < best_objective:
                best_routes, best_objective = routes, result["objective"]

    decode(batch, "greedy")
    if augment:
        for copy in symmetric_copies(data)[1:]:
            decode(to_batch(copy, device=device), "greedy")

    remaining_samples = math.inf if samples is None else samples
    batch_duration = 0.0
    while remaining_samples > 0:
        started = time.perf_counter()
        if started + batch_duration >= deadline:
            break
        count = min(batch_size, remaining_samples)
        decode(repeat_batch(batch, count), "sample")
        batch_duration = max(batch_duration, time.perf_counter() - started)
        remaining_samples -= count
    return best_routes


def compare_dataset(name, data, models, vehicle_cost, args):
    timed = args.benchmark
    if timed:
        from solve_gurobi import solve_instance

    def row(method, routes, seconds, status=None):
        return dict(method=method, seconds=seconds, status=status,
                    **score_solution(inst, routes, vehicle_cost))

    results = []
    for index in range(len(data["capacity"])):
        inst = get_instance(data, index)
        one = subset(data, slice(index, index + 1))
        rows = []
        solutions = []
        if timed:
            started = time.perf_counter()
            try:
                routes, status, _ = solve_instance(inst, vehicle_cost, args.time_limit)
            except RuntimeError as exc:
                routes, status = None, "UNAVAILABLE"
                print(f"Gurobi: {exc}", flush=True)
            rows.append(row("Gurobi", routes, time.perf_counter() - started, status))
            solutions.append((rows[-1], routes))

        base_solutions = {}
        for use_ls in ((False, True) if timed or args.local_search else (False,)):
            for label, model in models:
                started = time.perf_counter()
                deadline = started + args.time_limit if timed else math.inf
                generation_deadline = started + args.drl_seed_time if timed and use_ls else deadline
                inference_seconds = 0.0
                if use_ls and not timed:
                    routes, inference_seconds = base_solutions[label]
                else:
                    torch.manual_seed(args.test_seed + index)
                    routes = search_policy(
                        model, one, inst, vehicle_cost, args.device,
                        min(MAX_SAMPLE_BATCH_SIZE, args.batch_size), generation_deadline,
                        samples=None if timed else args.samples, augment=args.augment and not timed)
                    if not timed:
                        base_solutions[label] = routes, time.perf_counter() - started
                if use_ls and routes is not None:
                    remaining = deadline - time.perf_counter()
                    if remaining > 0:
                        improved = local_search(inst, routes, vehicle_cost, remaining)
                        checked = score_solution(inst, improved, vehicle_cost)
                        original = score_solution(inst, routes, vehicle_cost)
                        if checked["feasible"] and checked["objective"] < original["objective"]:
                            routes = improved
                method = f"{label} + LS" if use_ls else label
                rows.append(row(method, routes, inference_seconds + time.perf_counter() - started))
                solutions.append((rows[-1], routes))

        best = min((r["objective"] for r in rows if r["feasible"]), default=math.inf)
        winners = [r["method"] for r in rows
                   if r["feasible"] and math.isclose(r["objective"], best, rel_tol=0, abs_tol=1e-8)]
        results.append(dict(instance=index, vehicle_cost=vehicle_cost, winners=winners, methods=rows))
        print(f"\n== {name} | instance {index} | vehicle cost {vehicle_cost:g}")
        print(f"{'method':24s} {'distance':>12s} {'vehicles':>8s} {'objective':>12s} "
              f"{'feasible':>8s} {'seconds':>9s}  status")
        for r in rows:
            distance = f"{r['distance']:.4f}" if r["distance"] is not None else "-"
            objective = f"{r['objective']:.4f}" if r["objective"] is not None else "-"
            vehicles = str(r["n_vehicles"]) if r["n_vehicles"] is not None else "-"
            print(f"{r['method']:24s} {distance:>12s} {vehicles:>8s} "
                  f"{objective:>12s} {('yes' if r['feasible'] else 'no'):>8s} "
                  f"{r['seconds']:9.4f}  {r['status'] or '-'}")
        print("Winner(s): " + (", ".join(winners) if winners else "no feasible solution"), flush=True)
        if args.plot_dir is not None or args.show_plots:
            from .route_plot import plot_routes

            label = Path(name).stem if args.solomon or args.data else "synthetic"
            path = args.plot_dir / f"{label}_{index:04d}_routes.png" if args.plot_dir else None
            plot_routes(path, inst["coords"], label, solutions, show=args.show_plots)
    return results
