"""Exploratory statistics of the synthetic pilot (report Section 3.3). NumPy only.

    python eda.py                      # 300 instances, seed 20261206
"""
import argparse

import numpy as np

from vrptw.generator import PATTERNS, WIDTH_NAMES, GenConfig, generate_dataset, get_instance
from vrptw.heuristics import nearest_neighbour
from vrptw.validator import validate_solution

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--seed", type=int, default=20261206)
    args = p.parse_args()

    data = generate_dataset(args.n, args.seed, GenConfig(), keep_routes=True)
    cust = slice(1, None)
    H = data["horizon"][:, None]
    width = (data["due"][:, cust] - data["ready"][:, cust]) / H
    util = data["demand"].sum(1) / (data["ref_vehicles"] * data["capacity"])
    replay = [validate_solution(get_instance(data, i), data["ref_routes"][i])["feasible"]
              for i in range(args.n)]
    nn = [validate_solution(get_instance(data, i), nearest_neighbour(get_instance(data, i)))
          for i in range(args.n)]

    print(f"instances / customer records      : {args.n} / {data['demand'][:, cust].size}")
    for i, name in enumerate(PATTERNS):
        print(f"  {name:9s} instances             : {(data['pattern'] == i).sum()}")
    print(f"mean customer demand              : {data['demand'][:, cust].mean():.3f}")
    print(f"mean reference routes / instance  : {data['ref_vehicles'].mean():.3f}")
    print(f"mean reference capacity utilisation: {100 * util.mean():.2f}%")
    print("mean normalised window width      : " + " / ".join(
        f"{width[data['width'] == i].mean():.4f}" for i in range(len(WIDTH_NAMES)))
        + "  (tight / medium / loose)")
    print(f"reference replay feasibility      : {sum(replay)} / {args.n}")
    print(f"mean reference distance           : {data['ref_distance'].mean():.4f}")
    print(f"nearest-neighbour heuristic       : distance {np.mean([r['distance'] for r in nn]):.4f}, "
          f"vehicles {np.mean([r['n_vehicles'] for r in nn]):.3f}, "
          f"feasible {sum(r['feasible'] for r in nn)} / {args.n}")
