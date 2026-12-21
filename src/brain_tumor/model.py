"""The network: a ResNet-18 body with two small heads.

- Classification head: one logit for "is there a tumor?".
- Box head: four numbers (x_center, y_center, width, height), each between 0 and 1.
"""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


class TumorResNet(nn.Module):
    def __init__(self, pretrained: bool = True, dropout: float = 0.0):
        super().__init__()
        backbone = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)

        # MRI slices have one channel, the pretrained network expects three. Averaging the
        # first layer's RGB filters keeps what ImageNet taught it while accepting grayscale.
        first = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        with torch.no_grad():
            first.weight.copy_(backbone.conv1.weight.mean(dim=1, keepdim=True))
        backbone.conv1 = first
        backbone.fc = nn.Identity()        # keep the 512 pooled features
        self.backbone = backbone

        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(512, 1))
        self.box_head = nn.Sequential(
            nn.Linear(512, 128), nn.ReLU(), nn.Dropout(dropout), nn.Linear(128, 4), nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.backbone(x)
        # Return a raw logit, not a probability: BCEWithLogitsLoss is more stable, and
        # callers apply torch.sigmoid exactly once when they need a probability.
        return self.classifier(features).squeeze(1), self.box_head(features)


def detection_loss(logits, boxes_pred, tumor, boxes_true, box_weight: float = 5.0,
                   pos_weight: float | None = None):
    """Classification loss on every image, box loss only on images that contain a tumor.

    "No tumor" images have an all-zero box. Training the box head on them would teach it
    to shrink every box toward the corner, so they are masked out of the box loss.
    """
    weight = None if pos_weight is None else torch.tensor(pos_weight, device=logits.device)
    cls_loss = nn.functional.binary_cross_entropy_with_logits(logits, tumor, pos_weight=weight)
    has_tumor = tumor > 0.5
    if has_tumor.any():
        box_loss = nn.functional.smooth_l1_loss(boxes_pred[has_tumor], boxes_true[has_tumor])
    else:
        box_loss = logits.new_zeros(())
    return cls_loss + box_weight * box_loss, cls_loss.detach(), box_loss.detach()
