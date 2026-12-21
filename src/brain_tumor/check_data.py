"""Check the dataset before training.

    python -m brain_tumor.check_data --data-dir data

Prints image and scan counts, the class balance, multi-tumor slices and every problem
found in the label files, and saves a class-balance chart. Nothing on disk is changed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .data import scan_dataset


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--chart", default="assets/class_balance.png")
    args = p.parse_args(argv)

    df, problems = scan_dataset(args.data_dir)
    tumor, no_tumor = int((df.tumor == 1).sum()), int((df.tumor == 0).sum())
    print(f"Usable images: {len(df)} from {df.scan_id.nunique()} scans")
    print(f"  tumor: {tumor} ({tumor / len(df):.0%})   no tumor: {no_tumor} ({no_tumor / len(df):.0%})")
    print(f"  slices with more than one tumor box: {int((df.n_boxes > 1).sum())} (the largest box is used)")
    print(f"Problems: {len(problems)}")
    for line in problems:
        print("  -", line)

    Path(args.chart).parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 3.6), dpi=130)
    bars = ax.bar(["No tumor", "Tumor"], [no_tumor, tumor], color=["#a5b4fc", "#7c3aed"])
    ax.bar_label(bars)
    ax.set_ylabel("Images")
    ax.set_title("Class balance", loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(args.chart)
    print(f"Chart saved to {args.chart}")


if __name__ == "__main__":
    main()
