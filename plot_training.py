"""Plot training curves from one or more runs (e.g. standard vs tw decoder).

    python plot_training.py runs/standard runs/tw --out curves.png
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--out", default="training_curves.png")
    args = p.parse_args()
    fig, axes = plt.subplots(1, 4, figsize=(20, 4))
    for run in args.runs:
        df = pd.read_csv(os.path.join(run, "log.csv"))
        label = os.path.basename(os.path.normpath(run))
        # logs written before the vehicle-cost option have no objective columns
        train = df["train_objective"] if "train_objective" in df else df["train_cost"]
        base = df["baseline_objective"] if "baseline_objective" in df else df["baseline_cost"]
        axes[0].plot(df["epoch"], df["val_cost"], label=label)
        axes[1].plot(df["epoch"], df["val_vehicles"], label=label)
        axes[2].plot(df["epoch"], train, label=f"{label} sampled")
        axes[2].plot(df["epoch"], base, "--", label=f"{label} baseline")
        axes[3].plot(df["epoch"], df["grad_norm_mean"], label=label)
        axes[3].fill_between(df["epoch"], df["grad_norm_mean"] - df["grad_norm_std"],
                             df["grad_norm_mean"] + df["grad_norm_std"], alpha=0.2)
    titles = ["Validation distance (greedy)", "Validation vehicles (greedy)",
              "Training objective", "Gradient norm before clipping (mean ± std)"]
    for ax, title in zip(axes, titles):
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print("saved", args.out)
