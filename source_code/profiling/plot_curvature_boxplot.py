"""
Box plot of per-worm mean absolute curvature for two groups of worms
(e.g. curly vs straight), with each worm overlaid as a data point.

Reads the ``*_curvature_profile.csv`` files written by
``plot_curvature_profile.py``. Each worm contributes one point: the mean of
``abs_curvature`` over the body, excluding the trimmed ends
(``in_trimmed_end == 1``), matching ``mean_abs_curvature`` in that script.

Usage
-----
    python profiling/plot_curvature_boxplot.py \
        --curly-dir    path/to/curly/curvature_profile \
        --straight-dir path/to/straight/curvature_profile \
        --output       abs_curvature_boxplot.png
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def mean_abs_curvature(csv_path: Path) -> float:
    df = pd.read_csv(csv_path)
    return float(df.loc[df["in_trimmed_end"] == 0, "abs_curvature"].mean())


def load_group(directory: Path) -> np.ndarray:
    files = sorted(directory.glob("*_curvature_profile.csv"))
    if not files:
        raise FileNotFoundError(f"No *_curvature_profile.csv files in {directory}")
    return np.array([mean_abs_curvature(p) for p in files])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--curly-dir", type=Path, required=True)
    parser.add_argument("--straight-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("abs_curvature_boxplot.png"))
    parser.add_argument("--ylabel", default="Mean absolute curvature (1/px)",
                        help="Y-axis label (change to 1/um if the CSVs came from --um-per-px).")
    args = parser.parse_args()

    groups = {
        "Curly": (load_group(args.curly_dir), "tab:orange"),
        "Straight": (load_group(args.straight_dir), "tab:blue"),
    }

    fig, ax = plt.subplots(figsize=(5, 5.5))
    bp = ax.boxplot([v for v, _ in groups.values()], positions=range(len(groups)),
                    widths=0.5, showfliers=False, patch_artist=True,
                    medianprops=dict(color="k", lw=1.5))
    rng = np.random.default_rng(0)
    for i, (values, color) in enumerate(groups.values()):
        bp["boxes"][i].set(facecolor=color, alpha=0.25, edgecolor="k")
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(values)), values, s=22, color=color,
                   edgecolor="k", linewidth=0.5, zorder=3)

    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([f"{n}\n(n = {len(v)})" for n, (v, _) in groups.items()])
    ax.set_ylabel(args.ylabel)
    fig.tight_layout()
    fig.savefig(args.output, dpi=150)
    print(f"Saved {args.output}")
    for name, (values, _) in groups.items():
        print(f"{name}: n={len(values)}, median={np.median(values):.4g}, mean={values.mean():.4g}")


if __name__ == "__main__":
    main()
