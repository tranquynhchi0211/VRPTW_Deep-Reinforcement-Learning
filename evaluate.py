"""Evaluate a trained checkpoint (every solution is re-validated independently).

    python evaluate.py --checkpoint runs/tw/best.pt
    python evaluate.py --checkpoint runs/tw/best.pt --augment --samples 100 --local_search
    python evaluate.py --checkpoint runs/tw/best.pt --data data/test_n50.npz
    python evaluate.py --checkpoint runs/tw/best.pt --solomon data/C101.txt --solomon_n 50 \\
                       --augment --samples 100 --local_search

Solutions are compared by the training objective  distance + F * vehicles.
F was learned in the unit square, so on Solomon files it is multiplied by the
side of the instance's coordinate bounding box.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from solve_gurobi import DEFAULT_TIME_LIMIT
from vrptw.generator import (PATTERNS, TIME_REGIMES, WIDTH_NAMES, WINDOW_MODES, GenConfig, generate_dataset,
                             get_instance, load_dataset, split_seed)
from vrptw.heuristics import nearest_neighbour
from vrptw.local_search import local_search
from vrptw.model import load_checkpoint
from vrptw.rollout import (augmented_greedy_rollout, greedy_rollout, sampling_rollout,
                           validate_actions)
from vrptw.solomon import load_solomon
from vrptw.validator import actions_to_routes, validate_solution


def summarise(name, dist, veh, feas, seconds, n):
    return dict(method=name, mean_distance=float(np.mean(dist)), mean_vehicles=float(np.mean(veh)),
                feasibility_rate=float(np.mean(feas)), seconds_per_instance=seconds / n)


def improve(data, solutions, vehicle_cost, time_limit):
    """Local search on a list of route lists; returns distances, vehicles, feasibility."""
    dist, veh, ok = [], [], []
    for i, routes in enumerate(solutions):
        inst = get_instance(data, i)
        res = validate_solution(inst, local_search(inst, routes, vehicle_cost, time_limit))
        dist.append(res["distance"]); veh.append(res["n_vehicles"]); ok.append(res["feasible"])
    return np.array(dist), np.array(veh), np.array(ok)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", help="single checkpoint for standalone evaluation")
    p.add_argument("--standard_checkpoint", help="checkpoint trained with --decoder standard")
    p.add_argument("--tw_checkpoint", help="checkpoint trained with --decoder tw")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--benchmark", action="store_true",
                       help="compare both decoders and Gurobi under equal per-instance budgets")
    modes.add_argument("--compare_solomon", action="store_true",
                       help="compare both decoders on Solomon with no time limit")
    p.add_argument("--time_limit", type=float, default=DEFAULT_TIME_LIMIT,
                   help="benchmark seconds per method (default: %(default)g)")
    p.add_argument("--drl_seed_time", type=float, default=10.0,
                   help="benchmark seconds to generate the seed solution for local search")
    p.add_argument("--allow_epoch_mismatch", action="store_true",
                   help="allow different planned epoch counts for a provisional comparison")
    p.add_argument("--data", default=None, help=".npz dataset; default: generate the test split")
    p.add_argument("--test_size", type=int, default=1000)
    p.add_argument("--test_seed", type=int, default=0,
                   help="base seed of the held-out test stream (same for every model)")
    p.add_argument("--solomon", nargs="*", default=None, help="Solomon .txt files")
    p.add_argument("--solomon_n", type=int, default=None, help="keep first n customers (25/50/100)")
    p.add_argument("--samples", type=int, default=0, help=">0: also sample this many solutions")
    p.add_argument("--augment", action="store_true",
                   help="also decode greedily on the 8 rotations/reflections of each instance")
    p.add_argument("--local_search", action="store_true",
                   help="also improve the best DRL solution and nearest neighbour by local search")
    p.add_argument("--ls_time", type=float, default=10.0, help="local search seconds per instance")
    p.add_argument("--batch_size", type=int, default=1024)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default=None, help="write results as JSON")
    p.add_argument("--plot_dir", type=Path, help="save route maps for each comparison instance")
    p.add_argument("--show_plots", action="store_true", help="open route maps in plot windows")
    args = p.parse_args()

    comparison = args.benchmark or args.compare_solomon
    if (args.plot_dir is not None or args.show_plots) and not comparison:
        p.error("--plot_dir and --show_plots require --compare_solomon or --benchmark")
    if args.batch_size < 1 or args.samples < 0:
        p.error("--batch_size must be positive and --samples must be nonnegative")
    if args.solomon and args.data:
        p.error("choose either --solomon or --data")
    if args.compare_solomon and not args.solomon:
        p.error("--compare_solomon requires --solomon FILE [FILE ...]")
    if args.benchmark and not (np.isfinite(args.time_limit)
                               and 0 < args.drl_seed_time < args.time_limit):
        p.error("benchmark requires 0 < --drl_seed_time < finite --time_limit")
    if args.benchmark and (args.samples or args.augment):
        p.error("--benchmark runs greedy plus timed sampling; omit --samples and --augment")
    if comparison:
        from vrptw.comparison import MAX_SAMPLE_BATCH_SIZE, compare_dataset

        if args.checkpoint or not (args.standard_checkpoint and args.tw_checkpoint):
            p.error("comparison requires --standard_checkpoint and --tw_checkpoint")
        standard, train_args, standard_ckpt = load_checkpoint(args.standard_checkpoint, args.device)
        tw, tw_args, tw_ckpt = load_checkpoint(args.tw_checkpoint, args.device)
        if train_args.get("decoder", "standard") != "standard" or tw_args.get("decoder") != "tw":
            p.error("checkpoint decoder does not match --standard_checkpoint or --tw_checkpoint")
        ignored = {"decoder", "out_dir", "resume", "device"}
        if args.allow_epoch_mismatch and train_args.get("epochs") != tw_args.get("epochs"):
            ignored.add("epochs")
            print(f"Provisional comparison: planned epochs differ "
                  f"(standard={train_args.get('epochs')}, tw={tw_args.get('epochs')}).")
        differences = sorted(k for k in train_args.keys() | tw_args.keys()
                             if k not in ignored and train_args.get(k) != tw_args.get(k))
        if differences:
            p.error("checkpoint training configurations differ: " + ", ".join(differences))
        print(f"DRL–Standard: {args.standard_checkpoint} (saved epoch {standard_ckpt.get('epoch')})")
        print(f"DRL–TW: {args.tw_checkpoint} (saved epoch {tw_ckpt.get('epoch')})")
        del standard_ckpt, tw_ckpt
    else:
        if not args.checkpoint or args.standard_checkpoint or args.tw_checkpoint:
            p.error("standalone evaluation requires --checkpoint")
        model, train_args, _ = load_checkpoint(args.checkpoint, args.device)
    F = train_args.get("vehicle_cost", 0.0)
    if not comparison:
        print(f"checkpoint: n={train_args['n_customers']}  decoder={train_args.get('decoder', 'standard')}  "
              f"glimpse={train_args.get('glimpse', False)}  vehicle_cost={F}")

    if args.solomon:
        datasets = [(path, load_solomon(path, args.solomon_n)) for path in args.solomon]
    elif args.data:
        datasets = [(args.data, load_dataset(args.data))]
    else:
        cfg = GenConfig(n_customers=train_args["n_customers"],
                        capacity=train_args.get("capacity", 30.0),
                        horizon=train_args.get("horizon", 3.0),
                        service_time=train_args.get("service_time", 0.05),
                        profile=train_args.get("data_profile", "pilot"),
                        regimes=tuple(train_args["regimes"]) if train_args.get("regimes") else None)
        datasets = [(f"synthetic test, {cfg.profile} profile, n={cfg.n_customers}, "
                     f"Q={cfg.capacity:g} (test stream {args.test_seed})",
                     generate_dataset(args.test_size, split_seed("test", args.test_seed), cfg))]

    all_results = {}
    for name, data in datasets:
        n = len(data["capacity"])
        # vehicle cost in the units of this dataset (unit square: unchanged)
        if args.solomon:
            c = data["coords"][0]
            f_native = F * float((c.max(axis=0) - c.min(axis=0)).max())
        else:
            f_native = F
        if comparison:
            all_results[name] = compare_dataset(
                name, data, [("DRL–Standard", standard), ("DRL–TW", tw)], f_native, args)
            continue
        results = []

        def record(label, cost, veh, actions, seconds):
            feas, dist, veh = validate_actions(data, actions, cost)
            results.append(summarise(label, dist, veh, feas, seconds, n))
            return dist, veh, [actions_to_routes(a) for a in actions]

        t0 = time.time()
        cost, veh, actions = greedy_rollout(model, data, args.batch_size, args.device,
                                            return_actions=True)
        greedy_dist, greedy_veh, routes = record("DRL greedy", cost, veh, actions, time.time() - t0)
        best_obj, best_routes = greedy_dist + f_native * greedy_veh, routes

        def keep_best(dist, veh, routes):
            nonlocal best_obj, best_routes
            obj = dist + f_native * veh
            best_routes = [r if o < b else br for r, o, b, br in zip(routes, obj, best_obj, best_routes)]
            best_obj = np.minimum(best_obj, obj)

        if args.augment:
            t0 = time.time()
            cost, veh, actions = augmented_greedy_rollout(model, data, args.batch_size,
                                                          args.device, f_native)
            keep_best(*record("DRL greedy, 8 augmentations", cost, veh, actions, time.time() - t0))
        if args.samples > 0:
            t0 = time.time()
            cost, veh, actions = sampling_rollout(
                model, data, args.samples, max(1, args.batch_size // args.samples), args.device,
                vehicle_cost=f_native)
            keep_best(*record(f"DRL sampling x{args.samples}", cost, veh, actions, time.time() - t0))

        t0 = time.time()
        nn_routes = [nearest_neighbour(get_instance(data, i)) for i in range(n)]
        nn = [validate_solution(get_instance(data, i), nn_routes[i]) for i in range(n)]
        results.append(summarise("Nearest neighbour", [r["distance"] for r in nn],
                                 [r["n_vehicles"] for r in nn], [r["feasible"] for r in nn],
                                 time.time() - t0, n))
        if args.local_search:
            t0 = time.time()
            d, v, ok = improve(data, best_routes, f_native, args.ls_time)
            results.append(summarise("Best DRL + local search", d, v, ok, time.time() - t0, n))
            t0 = time.time()
            d, v, ok = improve(data, nn_routes, f_native, args.ls_time)
            results.append(summarise("Nearest neighbour + local search", d, v, ok,
                                     time.time() - t0, n))
        if "ref_distance" in data:
            results.append(dict(method="Generator reference (not a benchmark)",
                                mean_distance=float(data["ref_distance"].mean()),
                                mean_vehicles=float(data["ref_vehicles"].mean()),
                                feasibility_rate=1.0, seconds_per_instance=float("nan")))

        print(f"\n== {name}  ({n} instances; vehicle cost in these units: {f_native:g})")
        print(f"{'method':38s} {'distance':>10s} {'vehicles':>9s} {'objective':>10s} "
              f"{'feasible':>9s} {'s/inst':>9s}")
        for r in results:
            r["mean_objective"] = r["mean_distance"] + f_native * r["mean_vehicles"]
            print(f"{r['method']:38s} {r['mean_distance']:10.4f} {r['mean_vehicles']:9.3f} "
                  f"{r['mean_objective']:10.4f} {r['feasibility_rate']:9.3f} "
                  f"{r['seconds_per_instance']:9.4f}")

        if "pattern" in data and "width" in data:
            regimes = data["regime"] if "regime" in data else np.zeros(n, dtype=int)
            modes = data["window_mode"] if "window_mode" in data else np.zeros(n, dtype=int)
            print("  DRL greedy by group (time regime, window placement, spatial pattern, "
                  "window width):")
            for ri in np.unique(regimes):
                for mi in np.unique(modes):
                    for pi, pn in enumerate(PATTERNS):
                        for wi, wn in enumerate(WIDTH_NAMES):
                            sel = ((regimes == ri) & (modes == mi) & (data["pattern"] == pi)
                                   & (data["width"] == wi))
                            if sel.any():
                                print(f"    {TIME_REGIMES[ri]:5s} {WINDOW_MODES[mi]:9s} {pn:10s} "
                                      f"{wn:7s} distance {greedy_dist[sel].mean():8.4f}  "
                                      f"vehicles {greedy_veh[sel].mean():6.2f}")
        all_results[name] = results

    if args.out:
        output = all_results
        if comparison:
            output = {
                "mode": "benchmark" if args.benchmark else "compare_solomon",
                "checkpoints": {
                    "standard": {"path": args.standard_checkpoint, "epochs": train_args.get("epochs")},
                    "tw": {"path": args.tw_checkpoint, "epochs": tw_args.get("epochs")},
                },
                "epoch_mismatch": train_args.get("epochs") != tw_args.get("epochs"),
                "time_limit": args.time_limit if args.benchmark else None,
                "inference": {
                    "device": args.device,
                    "seed": args.test_seed,
                    "sample_batch_size": min(MAX_SAMPLE_BATCH_SIZE, args.batch_size),
                    "samples_per_instance": None if args.benchmark else args.samples,
                    "greedy_views": 8 if args.augment else 1,
                    "sampling_view": "original",
                    "reuse_inference_for_local_search": args.compare_solomon and args.local_search,
                },
                "datasets": all_results,
            }
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2)

    if args.show_plots:
        import matplotlib.pyplot as plt

        plt.show()


if __name__ == "__main__":
    main()
