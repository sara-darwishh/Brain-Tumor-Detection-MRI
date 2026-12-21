"""Bounding-box helpers.

Labels use the YOLO format: every value is a fraction of the image size,
and a box is written as (x_center, y_center, width, height).
"""

from __future__ import annotations

import torch


def yolo_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    """Convert (x_center, y_center, w, h) boxes to corner form (x1, y1, x2, y2).

    Works on a single box of shape (4,) or a batch of shape (N, 4).
    """
    xc, yc, w, h = boxes.unbind(-1)
    return torch.stack((xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2), dim=-1)


def box_iou(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Intersection over union of matching pairs of YOLO boxes.

    `pred` and `target` have the same shape, (4,) or (N, 4). Returns one IoU per pair,
    between 0 (no overlap) and 1 (identical boxes).
    """
    p, t = yolo_to_xyxy(pred), yolo_to_xyxy(target)
    left = torch.maximum(p[..., 0], t[..., 0])
    top = torch.maximum(p[..., 1], t[..., 1])
    right = torch.minimum(p[..., 2], t[..., 2])
    bottom = torch.minimum(p[..., 3], t[..., 3])
    inter = (right - left).clamp(min=0) * (bottom - top).clamp(min=0)
    area_p = (p[..., 2] - p[..., 0]).clamp(min=0) * (p[..., 3] - p[..., 1]).clamp(min=0)
    area_t = (t[..., 2] - t[..., 0]).clamp(min=0) * (t[..., 3] - t[..., 1]).clamp(min=0)
    return inter / (area_p + area_t - inter).clamp(min=1e-8)
