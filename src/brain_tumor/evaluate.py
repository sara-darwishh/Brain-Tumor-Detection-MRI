"""Score a trained model once on the held-out test scans.

    python -m brain_tumor.evaluate --run runs/resnet18

Uses the split and the decision threshold saved by training, so the test set is never
used to make any choice. Writes test_metrics.json, test_predictions.csv and
test_examples.png (predicted box in green, true box in red) to the run folder.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader

from .data import TumorDataset, scan_dataset
from .metrics import predict, score
from .model import TumorResNet


def draw_examples(test_df: pd.DataFrame, out: dict, threshold: float, path: Path, n: int = 8) -> None:
    """Grid of test tumors: green = model's box, red = true box, title = tumor probability."""
    tumors = [i for i in range(len(test_df)) if out["tumor"][i] == 1][:n]
    if not tumors:
        return
    cols = min(4, len(tumors))
    rows = (len(tumors) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.4 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, i in zip(axes.ravel(), tumors):
        image = Image.open(test_df.iloc[i]["image_path"]).convert("L")
        w, h = image.size
        ax.imshow(image, cmap="gray")
        for box, colour in ((out["true_box"][i], "#ef4444"), (out["box"][i], "#22c55e")):
            xc, yc, bw, bh = box
            ax.add_patch(patches.Rectangle(((xc - bw / 2) * w, (yc - bh / 2) * h), bw * w, bh * h,
                                           fill=False, edgecolor=colour, linewidth=2))
        found = "found" if out["prob"][i] >= threshold else "missed"
        ax.set_title(f"p(tumor) = {out['prob'][i]:.2f} · {found}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default="runs/resnet18", help="folder written by brain_tumor.train")
    args = p.parse_args(argv)
    run = Path(args.run)
    config = json.loads((run / "config.json").read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df, _ = scan_dataset(config["data_dir"])
    split = pd.read_csv(run / "split.csv")[["image_id", "split"]]
    test_df = df.merge(split, on="image_id")
    test_df = test_df[test_df.split == "test"].reset_index(drop=True)

    model = TumorResNet(pretrained=False, dropout=config["dropout"]).to(device)
    model.load_state_dict(torch.load(run / "model.pt", map_location=device))
    loader = DataLoader(TumorDataset(test_df, config["image_size"]), batch_size=config["batch_size"])
    out = predict(model, loader, device)
    metrics = score(out, config["threshold"])

    (run / "test_metrics.json").write_text(json.dumps(metrics, indent=2))
    pd.DataFrame({"image_id": test_df.image_id, "tumor": out["tumor"], "prob": out["prob"],
                  "predicted": (out["prob"] >= config["threshold"]).astype(int)}).to_csv(
        run / "test_predictions.csv", index=False)
    draw_examples(test_df, out, config["threshold"], run / "test_examples.png")

    print(f"Test set: {len(test_df)} images from {test_df.scan_id.nunique()} scans")
    for key in ("accuracy", "precision", "recall", "f1", "mean_iou"):
        print(f"  {key:9s} {metrics[key]:.3f}")
    print(f"  confusion: TP {metrics['tp']}  FN {metrics['fn']}  FP {metrics['fp']}  TN {metrics['tn']}")
    return metrics


if __name__ == "__main__":
    main()
