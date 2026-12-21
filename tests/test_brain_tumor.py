"""Unit tests. Run with:  pytest"""

from pathlib import Path

import pandas as pd
import pytest
import torch

from brain_tumor.boxes import box_iou, yolo_to_xyxy
from brain_tumor.data import TumorDataset, parse_label, scan_dataset, split_by_scan
from brain_tumor.metrics import pick_threshold, score
from brain_tumor.model import TumorResNet, detection_loss

DATA = Path(__file__).resolve().parents[1] / "data"


# ---------- boxes ----------
def test_yolo_to_xyxy():
    box = torch.tensor([0.5, 0.5, 0.2, 0.4])
    assert torch.allclose(yolo_to_xyxy(box), torch.tensor([0.4, 0.3, 0.6, 0.7]))


def test_iou_identical_and_disjoint():
    a = torch.tensor([[0.5, 0.5, 0.2, 0.2]])
    b = torch.tensor([[0.1, 0.1, 0.1, 0.1]])
    assert box_iou(a, a).item() == pytest.approx(1.0)
    assert box_iou(a, b).item() == pytest.approx(0.0)


def test_iou_half_overlap():
    a = torch.tensor([0.5, 0.5, 0.2, 0.2])
    b = torch.tensor([0.6, 0.5, 0.2, 0.2])     # shifted right by half its width
    assert box_iou(a, b).item() == pytest.approx(1 / 3, abs=1e-6)


# ---------- labels ----------
def test_parse_label_tumor_and_largest_box(tmp_path):
    f = tmp_path / "x.txt"
    f.write_text("1 0.5 0.5 0.1 0.1\n1 0.3 0.3 0.4 0.4\n")
    label = parse_label(f)
    assert label.tumor == 1 and not label.problems
    assert label.main_box == [0.3, 0.3, 0.4, 0.4]


def test_parse_label_reports_problems(tmp_path):
    f = tmp_path / "x.txt"
    f.write_text("1 0.5 0.5 1.4 0.1\n2 0.1 0.1 0.1 0.1\n1 0.5\n")
    problems = parse_label(f).problems
    assert len(problems) == 3


def test_no_tumor_box_is_zero(tmp_path):
    f = tmp_path / "x.txt"
    f.write_text("0 0.4 0.4 0.2 0.2\n")
    assert parse_label(f).main_box == [0.0, 0.0, 0.0, 0.0]


# ---------- split ----------
@pytest.fixture(scope="module")
def dataset():
    df, _ = scan_dataset(DATA)
    return split_by_scan(df)


def test_every_scan_in_one_split(dataset):
    assert (dataset.groupby("scan_id")["split"].nunique() == 1).all()


def test_split_sizes_and_balance(dataset):
    share = dataset["split"].value_counts(normalize=True)
    assert 0.12 < share["test"] < 0.28 and 0.08 < share["val"] < 0.22
    for _, part in dataset.groupby("split"):
        assert 0.3 < part["tumor"].mean() < 0.7


# ---------- dataset and model ----------
def test_dataset_item_shapes(dataset):
    image, tumor, box = TumorDataset(dataset.head(2), image_size=64, augment=True)[0]
    assert image.shape == (1, 64, 64) and tumor.shape == () and box.shape == (4,)


def test_model_outputs():
    model = TumorResNet(pretrained=False)
    logits, boxes = model(torch.randn(2, 1, 64, 64))
    assert logits.shape == (2,) and boxes.shape == (2, 4)
    assert ((boxes >= 0) & (boxes <= 1)).all()


def test_box_loss_ignores_no_tumor_images():
    logits = torch.zeros(2)
    pred = torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.9, 0.9, 0.9, 0.9]])
    true = torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.0, 0.0, 0.0, 0.0]])
    _, _, box_loss = detection_loss(logits, pred, torch.tensor([1.0, 0.0]), true)
    assert box_loss.item() == pytest.approx(0.0)


# ---------- metrics ----------
def test_threshold_reaches_recall_target():
    out = {"prob": torch.tensor([0.9, 0.8, 0.3, 0.2, 0.1]).numpy(),
           "tumor": torch.tensor([1, 1, 1, 0, 0]).numpy(),
           "box": torch.zeros(5, 4).numpy(), "true_box": torch.zeros(5, 4).numpy()}
    t = pick_threshold(out, min_recall=1.0)
    assert t == pytest.approx(0.3)
    assert score(out, t)["recall"] == 1.0 and score(out, t)["fp"] == 0
