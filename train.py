"""Train the policy with REINFORCE (report Section 5).

    python train.py                                   # defaults below
    python train.py --decoder tw --out_dir runs/tw    # proposed decoder (Section 6)
    python train.py --vehicle_cost 0.5 --capacity 40  # fewer vehicles, larger capacity
    python train.py --no_glimpse                      # plain pointer decoder
    python train.py --baseline rollout                # greedy rollout baseline (report Sec. 5)
    python train.py --baseline none                   # vanilla REINFORCE (objective O2)
    python train.py --resume --out_dir runs/baseline  # continue an interrupted run
    python train.py --decoder tw --n_customers 100 --data_profile solomon3 \
        --init_from runs/v2/best.pt --out_dir runs/v3_n100   # start from trained weights

Training objective per instance:  distance + vehicle_cost * number of vehicles.
With --vehicle_cost 0 (default) this is the pure distance objective, eq. (1).

Outputs in --out_dir: best.pt, last.pt, log.csv, args.json
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import time

import numpy as np
import torch
from scipy import stats

from vrptw.env import to_batch
from vrptw.generator import GenConfig, generate_dataset, generate_dataset_fast, split_seed
from vrptw.model import build_model, count_parameters
from vrptw.rollout import greedy_rollout, symmetric_batch, validate_actions

# Data splits use independent random streams (see vrptw/generator.py):
#   train: split_seed("train", seed, epoch)     fresh instances every epoch
#   val:   split_seed("val", seed)              checkpoint selection
#   pool:  split_seed("pool", seed, round)      baseline replacement test
#   test:  split_seed("test", 0)                never touched by train.py
# Solomon files are used by evaluate.py only.

# Arguments that must not change between the original run and a --resume.
RESUME_KEYS = ("n_customers", "data_profile", "regimes", "capacity", "horizon", "service_time", "context", "embed_dim", "n_heads",
               "n_layers", "ff_dim", "clip", "decoder", "glimpse", "vehicle_cost",
               "epoch_size", "batch_size", "baseline", "seed")


# Network settings that must match the checkpoint given to --init_from, with the
# values assumed for checkpoints written before a setting existed.
MODEL_DEFAULTS = dict(embed_dim=128, n_heads=8, n_layers=3, ff_dim=256, clip=10.0,
                      decoder="standard", glimpse=False, context="basic")
MODEL_KEYS = tuple(MODEL_DEFAULTS)


def parse_args():
    p = argparse.ArgumentParser()
    # problem
    p.add_argument("--n_customers", type=int, default=50)
    p.add_argument("--data_profile", choices=["solomon3", "solomon2", "solomon", "pilot"],
                   default="solomon2",
                   help="solomon3: solomon2 plus type-2 regimes (long horizon, large capacity) "
                        "and position-independent time windows; solomon2: Solomon-like time "
                        "regimes, about n/10 tight clusters, mixed pattern, customers without "
                        "windows; solomon: time regimes only; pilot: the report's Section 3.2")
    p.add_argument("--regimes", default=None,
                   help="comma-separated subset of the profile's time regimes, e.g. R,C "
                        "(type 1 only) or R2,C2 (type 2 only); default: all")
    p.add_argument("--capacity", type=float, default=50.0)
    p.add_argument("--horizon", type=float, default=3.0, help="pilot profile only")
    p.add_argument("--service_time", type=float, default=0.05, help="pilot profile only")
    p.add_argument("--vehicle_cost", type=float, default=2.0,
                   help="fixed cost F per vehicle added to the training objective")
    # model
    p.add_argument("--embed_dim", type=int, default=128)
    p.add_argument("--n_heads", type=int, default=8)
    p.add_argument("--n_layers", type=int, default=3)
    p.add_argument("--ff_dim", type=int, default=512)
    p.add_argument("--clip", type=float, default=10.0)
    p.add_argument("--decoder", choices=["standard", "tw"], default="standard",
                   help="standard: control decoder; tw: time-window-aware dynamic decoder")
    p.add_argument("--context", choices=["extended", "basic"], default="extended",
                   help="extended: decoder context also gets 5 plan-level scalars")
    p.add_argument("--no_glimpse", dest="glimpse", action="store_false",
                   help="disable the multi-head glimpse in the decoder (default: enabled)")
    # training
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--epoch_size", type=int, default=None,
                   help="instances per epoch (default: 16000 with the symmetric baseline, "
                        "128000 otherwise)")
    p.add_argument("--batch_size", type=int, default=None,
                   help="instances per step (default: 64 with the symmetric baseline, i.e. "
                        "512 trajectories; 512 otherwise)")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--fixed_train_set", action="store_true",
                   help="reuse the same epoch_size instances every epoch "
                        "(default: fresh instances each epoch)")
    p.add_argument("--sequential_datagen", action="store_true",
                   help="generate training data one instance at a time (slower; default: batched)")
    p.add_argument("--resume", action="store_true",
                   help="continue from last.pt in --out_dir")
    p.add_argument("--init_from", default=None,
                   help="checkpoint whose model weights initialise this run (it may have been "
                        "trained with another n_customers or data profile; the network "
                        "settings must be the same). Ignored with --resume.")
    # baseline
    p.add_argument("--baseline", choices=["symmetric", "rollout", "exponential", "none"],
                   default="symmetric",
                   help="symmetric: 8 rotated/reflected copies of every instance are sampled "
                        "and their mean objective is the baseline; rollout: greedy rollout of "
                        "a frozen copy")
    p.add_argument("--bl_warmup_epochs", type=int, default=1,
                   help="epochs using the exponential baseline before the greedy rollout")
    p.add_argument("--exp_beta", type=float, default=0.8)
    p.add_argument("--bl_alpha", type=float, default=0.05,
                   help="significance level of the paired t-test for baseline replacement")
    p.add_argument("--pool_size", type=int, default=1000)
    # misc
    p.add_argument("--val_size", type=int, default=1000)
    p.add_argument("--eval_batch_size", type=int, default=1024)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out_dir", default="runs/baseline")
    args = p.parse_args()
    if args.regimes:
        args.regimes = [r.strip() for r in args.regimes.split(",") if r.strip()]
    symmetric = args.baseline == "symmetric"
    if args.epoch_size is None:
        args.epoch_size = 16_000 if symmetric else 128_000
    if args.batch_size is None:
        args.batch_size = 64 if symmetric else 512
    return args


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = args.device
    F = args.vehicle_cost
    gen_cfg = GenConfig(n_customers=args.n_customers, capacity=args.capacity,
                        horizon=args.horizon, service_time=args.service_time,
                        profile=args.data_profile,
                        regimes=tuple(args.regimes) if args.regimes else None)
    gen_cfg.combos()                                    # fails early on an unknown regime

    def objective(cost, vehicles):                      # works for NumPy arrays
        return cost + F * vehicles

    def greedy_objective(net, data):
        cost, veh = greedy_rollout(net, data, args.eval_batch_size, device)
        return objective(cost, veh)

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = build_model(vars(args)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    bl_model = copy.deepcopy(model)                     # frozen copy theta_BL
    for p in bl_model.parameters():
        p.requires_grad_(False)
    bl_model.eval()

    log_path = os.path.join(args.out_dir, "log.csv")
    last_path = os.path.join(args.out_dir, "last.pt")
    fields = ["epoch", "train_objective", "baseline_objective", "train_cost", "train_vehicles",
              "loss", "grad_norm_mean", "grad_norm_std", "val_cost", "val_vehicles",
              "val_objective", "val_feasible", "baseline_replaced", "epoch_seconds"]

    start_epoch, best_val, pool_round, ema = 0, float("inf"), 0, None
    if args.resume:
        if not os.path.exists(last_path):
            raise SystemExit(f"--resume: {last_path} not found")
        ckpt = torch.load(last_path, map_location=device)
        if "optimizer" not in ckpt:
            raise SystemExit("--resume: this checkpoint was written by an older train.py "
                             "and cannot be resumed")
        changed = [k for k in RESUME_KEYS if ckpt["args"].get(k) != getattr(args, k)]
        if changed:
            raise SystemExit(f"--resume: arguments differ from the original run: {changed}")
        model.load_state_dict(ckpt["model"])
        bl_model.load_state_dict(ckpt["baseline"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch, best_val = ckpt["epoch"] + 1, ckpt["best_val"]
        pool_round = ckpt["pool_round"]
        ema = None if ckpt["ema"] is None else torch.tensor(ckpt["ema"], dtype=torch.float64,
                                                            device=device)
        torch.manual_seed(args.seed + start_epoch)      # sampling stream differs from an
        rng = np.random.default_rng(args.seed + start_epoch)   # uninterrupted run
        print(f"resumed from epoch {ckpt['epoch']} (best validation objective {best_val:.4f})")
    else:
        if args.init_from:
            init = torch.load(args.init_from, map_location=device)
            differ = [k for k in MODEL_KEYS if init["args"].get(k, MODEL_DEFAULTS[k]) != getattr(args, k)]
            if differ:
                raise SystemExit(f"--init_from: network settings differ from the checkpoint: "
                                 + ", ".join(f"{k}={init['args'].get(k, MODEL_DEFAULTS[k])}"
                                             for k in differ))
            model.load_state_dict(init["model"])
            bl_model.load_state_dict(init["model"])
            print(f"initialised from {args.init_from} (trained with "
                  f"n={init['args'].get('n_customers')}, data={init['args'].get('data_profile')})")
        with open(os.path.join(args.out_dir, "args.json"), "w") as f:
            json.dump(vars(args), f, indent=2)
        with open(log_path, "w", newline="") as f:
            csv.DictWriter(f, fields).writeheader()

    print(f"baseline={args.baseline}  epoch_size={args.epoch_size}  batch_size={args.batch_size}  "
          f"ff_dim={args.ff_dim}  context={args.context}")
    print(f"device={device}  n={args.n_customers}  data={args.data_profile}{'[' + ','.join(args.regimes) + ']' if args.regimes else ''}  Q={args.capacity:g}  decoder={args.decoder}  "
          f"glimpse={args.glimpse}  vehicle_cost={F}  parameters={count_parameters(model):,}")

    val_set = generate_dataset(args.val_size, split_seed("val", args.seed), gen_cfg)
    pool = generate_dataset(args.pool_size, split_seed("pool", args.seed, pool_round), gen_cfg)
    pool_bl_obj = greedy_objective(bl_model, pool)
    # Training data: batched generator (same distribution, several times faster).
    # Validation, pool and test always use the sequential generator, so those
    # sets are identical to the ones of earlier runs.
    make_train = generate_dataset if args.sequential_datagen else generate_dataset_fast
    fixed_train = (make_train(args.epoch_size, split_seed("train", args.seed), gen_cfg)
                   if args.fixed_train_set else None)

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        train_set = fixed_train if fixed_train is not None else make_train(
            args.epoch_size, split_seed("train", args.seed, epoch + 1), gen_cfg)
        gen_seconds = time.time() - t0

        use_rollout = args.baseline == "rollout" and epoch >= args.bl_warmup_epochs
        use_exp = args.baseline == "exponential" or (
            args.baseline == "rollout" and not use_rollout)
        if use_rollout:
            # theta_BL is frozen within an epoch, so its greedy objectives are precomputed.
            bl_vals = torch.as_tensor(greedy_objective(bl_model, train_set),
                                      dtype=torch.float64, device=device)

        model.train()
        perm = rng.permutation(args.epoch_size)
        st = {k: [] for k in ("obj", "bl", "cost", "veh", "loss", "gn")}
        for s in range(0, args.epoch_size, args.batch_size):
            idx = np.sort(perm[s:s + args.batch_size])
            if args.baseline == "symmetric":                      # 8 copies of every instance
                batch = to_batch(symmetric_batch(train_set, idx), None, device)
            else:
                batch = to_batch(train_set, idx, device)

            cost, logp, info = model(batch, decode="sample")      # sampled rollout, theta
            obj = cost + F * info["vehicles"].to(cost.dtype)      # distance + F * vehicles
            if args.baseline == "symmetric":
                per_copy = obj.reshape(8, -1)                     # [copy, instance]
                b = per_copy.mean(dim=0, keepdim=True).expand_as(per_copy).reshape(-1)
            elif use_rollout:
                b = bl_vals[torch.as_tensor(idx, device=device)]  # greedy rollout, theta_BL
            elif use_exp:
                m = obj.mean().detach()
                ema = m if ema is None else args.exp_beta * ema + (1 - args.exp_beta) * m
                b = ema.expand_as(obj)
            else:
                b = torch.zeros_like(obj)

            advantage = (obj - b).detach().float()                # stopgrad(D - D_BL)
            loss = (advantage * logp).mean()                      # eq. (27)

            optimizer.zero_grad()
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()                                      # eq. (28)

            st["obj"].append(obj.mean().item())
            st["bl"].append(b.mean().item())
            st["cost"].append(cost.mean().item())
            st["veh"].append(info["vehicles"].float().mean().item())
            st["loss"].append(loss.item())
            st["gn"].append(float(grad_norm))

        # ---- validation (greedy) with independent feasibility check
        val_cost, val_veh, val_actions = greedy_rollout(
            model, val_set, args.eval_batch_size, device, return_actions=True)
        feas, _, _ = validate_actions(val_set, val_actions, val_cost)
        val_obj = float(objective(val_cost, val_veh).mean())

        # ---- baseline replacement: paired one-sided t-test on a fresh pool
        replaced = False
        if args.baseline == "rollout":
            cand_obj = greedy_objective(model, pool)
            if cand_obj.mean() < pool_bl_obj.mean():
                t_stat, p_two = stats.ttest_rel(cand_obj, pool_bl_obj)
                if t_stat < 0 and p_two / 2 < args.bl_alpha:
                    bl_model.load_state_dict(model.state_dict())
                    pool_round += 1
                    pool = generate_dataset(args.pool_size,
                                            split_seed("pool", args.seed, pool_round), gen_cfg)
                    pool_bl_obj = greedy_objective(bl_model, pool)
                    replaced = True

        row = dict(epoch=epoch, train_objective=np.mean(st["obj"]),
                   baseline_objective=np.mean(st["bl"]), train_cost=np.mean(st["cost"]),
                   train_vehicles=np.mean(st["veh"]), loss=np.mean(st["loss"]),
                   grad_norm_mean=np.mean(st["gn"]), grad_norm_std=np.std(st["gn"]),
                   val_cost=val_cost.mean(), val_vehicles=val_veh.mean(), val_objective=val_obj,
                   val_feasible=feas, baseline_replaced=int(replaced),
                   epoch_seconds=time.time() - t0)
        with open(log_path, "a", newline="") as f:
            csv.DictWriter(f, fields).writerow(row)
        print(f"epoch {epoch:3d} | train {row['train_objective']:.4f} "
              f"| bl {row['baseline_objective']:.4f} | val dist {row['val_cost']:.4f} "
              f"| veh {row['val_vehicles']:.2f} | val obj {val_obj:.4f} | feas {feas:.3f} "
              f"| |g| {row['grad_norm_mean']:.3f} "
              f"| {'BL updated ' if replaced else ''}{row['epoch_seconds']:.0f}s "
              f"(data {gen_seconds:.0f}s)", flush=True)

        is_best = val_obj < best_val
        best_val = min(best_val, val_obj)
        ckpt = dict(model=model.state_dict(), baseline=bl_model.state_dict(),
                    optimizer=optimizer.state_dict(), args=vars(args), epoch=epoch,
                    val_cost=float(val_cost.mean()), val_objective=val_obj, best_val=best_val,
                    pool_round=pool_round, ema=None if ema is None else float(ema))
        torch.save(ckpt, last_path)
        if is_best:
            torch.save(ckpt, os.path.join(args.out_dir, "best.pt"))
    print(f"best validation objective: {best_val:.4f}")


if __name__ == "__main__":
    main()
