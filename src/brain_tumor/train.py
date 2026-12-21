"""Train the model.

    python -m brain_tumor.train --data-dir data --out runs/resnet18

Writes to the output folder:
    split.csv      which images went to train / val / test (by scan)
    model.pt       the best weights, chosen on validation F2 (recall counts double)
    config.json    the settings used, including the decision threshold picked on validation
    history.csv    losses and validation scores after every epoch
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .data import TumorDataset, scan_dataset, split_by_scan
from .metrics import pick_threshold, predict, score
from .model import TumorResNet, detection_loss


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out", default="runs/resnet18")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--image-size", type=int, default=512)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--box-weight", type=float, default=5.0)
    p.add_argument("--min-recall", type=float, default=0.95, help="recall the decision threshold must reach on validation")
    p.add_argument("--patience", type=int, default=4, help="stop after this many epochs without improvement")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--no-pretrained", action="store_true", help="start from random weights (for quick tests)")
    p.add_argument("--limit", type=int, default=0, help="use only this many images (for quick tests)")
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    set_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df, problems = scan_dataset(args.data_dir)
    if problems:
        print(f"{len(problems)} data problems found; run `python -m brain_tumor.check_data` for details.")
    if args.limit:
        # Keep whole scans so the quick-test subset still respects the by-scan split.
        scans = df["scan_id"].drop_duplicates().sample(frac=1, random_state=args.seed)
        keep = scans[df.groupby("scan_id").size()[scans].cumsum().values <= args.limit]
        df = df[df["scan_id"].isin(keep)].reset_index(drop=True)
    df = split_by_scan(df, seed=args.seed)
    df.drop(columns=["box"]).to_csv(out / "split.csv", index=False)
    counts = df.groupby(["split", "tumor"]).size().unstack(fill_value=0)
    print("Images per split (columns: no tumor, tumor):\n", counts, sep="")

    train_df, val_df = df[df.split == "train"], df[df.split == "val"]
    train_loader = DataLoader(TumorDataset(train_df, args.image_size, augment=True), batch_size=args.batch_size,
                              shuffle=True, num_workers=args.workers)
    val_loader = DataLoader(TumorDataset(val_df, args.image_size), batch_size=args.batch_size, num_workers=args.workers)

    model = TumorResNet(pretrained=not args.no_pretrained, dropout=args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    # Weight tumor images by how rare they are, so the model is not pushed toward "no tumor".
    pos_weight = float((train_df.tumor == 0).sum() / max(1, (train_df.tumor == 1).sum()))

    history, best_f2, stale = [], -1.0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        totals = np.zeros(3)
        for images, tumor, box in train_loader:
            images, tumor, box = images.to(device), tumor.to(device), box.to(device)
            loss, cls_loss, box_loss = detection_loss(*model(images), tumor, box, args.box_weight, pos_weight)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            totals += [loss.item(), cls_loss.item(), box_loss.item()]
        scheduler.step()

        val = score(predict(model, val_loader, device), threshold=0.5)
        row = {"epoch": epoch, **dict(zip(["loss", "cls_loss", "box_loss"], totals / len(train_loader))), **val}
        history.append(row)
        print(f"epoch {epoch:2d}  loss {row['loss']:.3f}  val recall {val['recall']:.3f}  "
              f"f1 {val['f1']:.3f}  f2 {val['f2']:.3f}  box IoU {val['mean_iou']:.3f}")

        if val["f2"] > best_f2:
            best_f2, stale = val["f2"], 0
            torch.save(model.state_dict(), out / "model.pt")
        else:
            stale += 1
            if stale >= args.patience:
                print(f"No improvement for {args.patience} epochs, stopping early.")
                break

    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    model.load_state_dict(torch.load(out / "model.pt", map_location=device))
    val_out = predict(model, val_loader, device)
    threshold = pick_threshold(val_out, args.min_recall)
    val_scores = score(val_out, threshold)
    config = {**vars(args), "threshold": threshold, "pos_weight": pos_weight, "val": val_scores}
    (out / "config.json").write_text(json.dumps(config, indent=2))
    print(f"Saved the best model to {out / 'model.pt'}; decision threshold {threshold:.3f} "
          f"gives validation recall {val_scores['recall']:.3f} and precision {val_scores['precision']:.3f}.")
    return config


if __name__ == "__main__":
    main()
