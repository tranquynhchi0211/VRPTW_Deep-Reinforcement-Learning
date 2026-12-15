"""Save a fixed dataset to disk (train.py and evaluate.py generate theirs on the fly).

    python generate_data.py --split test --out data/test_n50.npz
    python generate_data.py --split val --seed 1234 --out data/val_n50.npz

Each split has its own random stream, so files made with different --split
values never share an instance. Use --split test for anything you evaluate on.
"""
import argparse
import os

from vrptw.generator import SPLITS, GenConfig, generate_dataset, save_dataset, split_seed

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--split", choices=sorted(SPLITS), default="test")
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0, help="base seed of the split's stream")
    p.add_argument("--index", type=int, default=0, help="epoch (train) or round (pool)")
    p.add_argument("--n_customers", type=int, default=50)
    p.add_argument("--data_profile", choices=["solomon3", "solomon2", "solomon", "pilot"],
                   default="solomon2")
    p.add_argument("--regimes", default=None, help="comma-separated subset, e.g. R,C")
    p.add_argument("--capacity", type=float, default=50.0)
    p.add_argument("--horizon", type=float, default=3.0, help="pilot profile only")
    p.add_argument("--service_time", type=float, default=0.05, help="pilot profile only")
    args = p.parse_args()
    cfg = GenConfig(n_customers=args.n_customers, capacity=args.capacity, horizon=args.horizon,
                    service_time=args.service_time, profile=args.data_profile,
                    regimes=tuple(args.regimes.split(",")) if args.regimes else None)
    data = generate_dataset(args.n, split_seed(args.split, args.seed, args.index), cfg)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    save_dataset(args.out, data)
    print(f"saved {args.n} {args.split} instances to {args.out}; "
          f"mean reference routes {data['ref_vehicles'].mean():.3f}")
