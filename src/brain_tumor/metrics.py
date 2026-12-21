"""Evaluation: run the model over a dataset and score it."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, fbeta_score, precision_score, recall_score

from .boxes import box_iou


@torch.no_grad()
def predict(model, loader, device) -> dict[str, np.ndarray]:
    """Tumor probabilities, predicted boxes and the true labels for every image in `loader`."""
    model.eval()
    probs, boxes, tumors, true_boxes = [], [], [], []
    for images, tumor, box in loader:
        logits, pred_box = model(images.to(device))
        probs.append(torch.sigmoid(logits).cpu())
        boxes.append(pred_box.cpu())
        tumors.append(tumor)
        true_boxes.append(box)
    return {
        "prob": torch.cat(probs).numpy(),
        "box": torch.cat(boxes).numpy(),
        "tumor": torch.cat(tumors).numpy().astype(int),
        "true_box": torch.cat(true_boxes).numpy(),
    }


def score(out: dict[str, np.ndarray], threshold: float = 0.5) -> dict[str, float]:
    """Classification metrics at `threshold`, plus box quality on tumors the model found."""
    y, pred = out["tumor"], (out["prob"] >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    found = (y == 1) & (pred == 1)
    iou = box_iou(torch.from_numpy(out["box"][found]), torch.from_numpy(out["true_box"][found]))
    return {
        "threshold": float(threshold),
        "accuracy": float((tp + tn) / len(y)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(fbeta_score(y, pred, beta=1, zero_division=0)),
        "f2": float(fbeta_score(y, pred, beta=2, zero_division=0)),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "mean_iou": float(iou.mean()) if len(iou) else 0.0,
        "boxes_iou_over_0.5": float((iou > 0.5).float().mean()) if len(iou) else 0.0,
    }


def pick_threshold(out: dict[str, np.ndarray], min_recall: float = 0.95) -> float:
    """The highest threshold that still finds at least `min_recall` of the tumors.

    Missing a tumor costs far more than a false alarm, so recall comes first. Among the
    thresholds that reach the recall target, the highest one gives the fewest false alarms.
    If no threshold reaches the target, the one with the best recall-weighted F2 is used.
    """
    candidates = np.unique(np.round(out["prob"], 4))
    meeting = [t for t in candidates if score(out, t)["recall"] >= min_recall]
    if meeting:
        return float(max(meeting))
    return float(max(candidates, key=lambda t: score(out, t)["f2"]))
