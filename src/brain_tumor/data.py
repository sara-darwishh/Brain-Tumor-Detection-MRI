"""Reading, checking, splitting and loading the MRI dataset.

Folder layout expected under `data/`:

    images/<scan>_<slice>.jpg     one MRI slice
    labels/<scan>_<slice>.txt     one line per box: class x_center y_center width height

Class 1 means a tumor is present, class 0 means no tumor (its box is all zeros).
The file name prefix before the underscore identifies the scan, so all slices of one
patient's scan can be kept together when the data is split.
"""

from __future__ import annotations

import io
import random
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import torch
from PIL import Image, ImageEnhance
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# ImageNet statistics averaged over the three colour channels, because the
# pretrained ResNet expects normalised input and our scans are grayscale.
GRAY_MEAN, GRAY_STD = 0.449, 0.226


@dataclass
class Label:
    """One parsed label file."""

    tumor: int                                   # 1 = tumor, 0 = no tumor
    boxes: list[list[float]] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    @property
    def main_box(self) -> list[float]:
        """The largest box, used as the training target. All zeros when there is no tumor."""
        if not self.tumor or not self.boxes:
            return [0.0, 0.0, 0.0, 0.0]
        return max(self.boxes, key=lambda b: b[2] * b[3])


def parse_label(path: Path) -> Label:
    """Read a YOLO label file and record anything wrong with it instead of failing."""
    problems, classes, boxes = [], set(), []
    lines = [ln.split() for ln in path.read_text().splitlines() if ln.strip()]
    if not lines:
        return Label(tumor=0, problems=["empty file"])

    for number, parts in enumerate(lines, start=1):
        if len(parts) != 5:
            problems.append(f"line {number}: expected 5 values, found {len(parts)}")
            continue
        try:
            cls = int(float(parts[0]))
            box = [float(v) for v in parts[1:]]
        except ValueError:
            problems.append(f"line {number}: values are not numbers")
            continue
        if cls not in (0, 1):
            problems.append(f"line {number}: class {cls} is not 0 or 1")
            continue
        if any(not 0.0 <= v <= 1.0 for v in box):
            problems.append(f"line {number}: box values outside 0–1")
            continue
        classes.add(cls)
        if cls == 1:
            boxes.append(box)

    if len(classes) > 1:
        problems.append("mixes tumor and no-tumor lines")
    tumor = 1 if 1 in classes else 0
    return Label(tumor=tumor, boxes=boxes, problems=problems)


def scan_dataset(data_dir: str | Path) -> tuple[pd.DataFrame, list[str]]:
    """Pair every image with its label file.

    Returns a table with one row per valid image, and a list of human-readable
    problems (unmatched files, bad label lines). Nothing on disk is changed or deleted.
    """
    data_dir = Path(data_dir)
    images = {p.stem: p for p in (data_dir / "images").iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS}
    labels = {p.stem: p for p in (data_dir / "labels").glob("*.txt")}
    problems = [f"image without label: {images[k].name}" for k in sorted(images.keys() - labels.keys())]
    problems += [f"label without image: {labels[k].name}" for k in sorted(labels.keys() - images.keys())]

    rows = []
    for image_id in sorted(images.keys() & labels.keys()):
        label = parse_label(labels[image_id])
        problems += [f"{labels[image_id].name}: {p}" for p in label.problems]
        if label.tumor == 1 and not label.boxes:
            continue  # a tumor with no usable box cannot be used to train the box head
        rows.append(
            {
                "image_id": image_id,
                "scan_id": image_id.split("_")[0],
                "image_path": str(images[image_id]),
                "label_path": str(labels[image_id]),
                "tumor": label.tumor,
                "n_boxes": len(label.boxes),
                "box": label.main_box,
            }
        )
    return pd.DataFrame(rows), problems


def split_by_scan(df: pd.DataFrame, test_fraction: float = 0.2, val_fraction: float = 0.15,
                  seed: int = 42) -> pd.DataFrame:
    """Add a `split` column (train / val / test) that keeps every scan in exactly one split.

    Slices from the same scan look almost identical, so letting them fall on both sides of a
    split would let the model be tested on images it has effectively already seen. Splits are
    also stratified, so each one keeps roughly the same share of tumor images.
    """
    df = df.copy()
    df["split"] = "train"

    def one_fold(frame: pd.DataFrame, fraction: float, salt: int) -> pd.Index:
        n_splits = max(2, round(1 / fraction))
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + salt)
        _, held_out = next(splitter.split(frame, frame["tumor"], groups=frame["scan_id"]))
        return frame.index[held_out]

    df.loc[one_fold(df, test_fraction, 0), "split"] = "test"
    remaining = df[df["split"] == "train"]
    df.loc[one_fold(remaining, val_fraction / (1 - test_fraction), 1), "split"] = "val"
    return df


class TumorDataset(Dataset):
    """Loads a grayscale slice, its tumor flag and its main box.

    With `augment=True` (training only), each time an image is loaded it gets a random
    brightness change and a random JPEG compression level. Augmenting on the fly gives
    endless variety without writing copies to disk, and copies can never leak into the
    validation or test sets.
    """

    def __init__(self, df: pd.DataFrame, image_size: int = 512, augment: bool = False):
        self.df = df.reset_index(drop=True)
        self.image_size = image_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.df)

    def _augment(self, image: Image.Image) -> Image.Image:
        if random.random() < 0.8:
            image = ImageEnhance.Brightness(image).enhance(random.uniform(0.6, 1.5))
        if random.random() < 0.5:
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=random.randint(30, 90))
            image = Image.open(buffer).convert("L")
        return image

    def __getitem__(self, index: int):
        row = self.df.iloc[index]
        image = Image.open(row["image_path"]).convert("L")
        if self.augment:
            image = self._augment(image)
        # Resizing does not move YOLO boxes, because they are stored as fractions of the image.
        image = image.resize((self.image_size, self.image_size), Image.BILINEAR)
        tensor = TF.normalize(TF.to_tensor(image), [GRAY_MEAN], [GRAY_STD])
        return (
            tensor,
            torch.tensor(float(row["tumor"])),
            torch.tensor(row["box"], dtype=torch.float32),
        )
