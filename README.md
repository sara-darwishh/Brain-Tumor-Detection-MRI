# Brain Tumor Detection in MRI

**Team project**

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/ResNet--18-transfer%20learning-6366f1?style=flat-square" alt="ResNet-18">
  <img src="https://img.shields.io/badge/tests-12%20passing-22c55e?style=flat-square" alt="12 tests passing">
</p>

<p>
  <a href="https://colab.research.google.com/github/sara-darwishh/Brain-Tumor-Detection-MRI/blob/main/notebooks/train_on_colab.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"></a>
</p>

<table>
  <tr>
    <td width="33%"><img src="assets/mri-1.jpg" alt="Predicted tumor box against the ground truth"></td>
    <td width="33%"><img src="assets/mri-2.jpg" alt="Tumor detected on a test scan"></td>
    <td width="33%"><img src="assets/mri-3.jpg" alt="Correct tumor prediction on an axial slice"></td>
  </tr>
</table>
<sub>Predictions from the first version of the model: predicted box against the true tumor box.</sub>

A ResNet-18 that looks at one MRI slice, decides whether it contains a tumor and draws a box around it. In a medical setting a **missed tumor costs far more than a false alarm**, so the whole pipeline is built around recall: the model is chosen and its decision threshold is set to find at least 95% of tumors on validation data.

## How it works

```mermaid
flowchart LR
    A[878 MRI slices<br/>436 scans] --> B[check_data<br/>validate labels]
    B --> C[split by scan<br/>train / val / test]
    C --> D[train<br/>ResNet-18 + 2 heads<br/>on-the-fly augmentation]
    D --> E[pick threshold<br/>≥ 95% val recall]
    E --> F[evaluate once<br/>on test scans]
```

**Model.** An ImageNet-pretrained ResNet-18 adapted to one grayscale channel (the first layer's RGB filters are averaged), with two heads on its 512 features: one tumor logit, and a box `(x_center, y_center, width, height)` squashed into 0–1 by a sigmoid.

**Loss.** Binary cross-entropy for the tumor decision, weighted by class balance, plus a Smooth-L1 box loss **only on images that contain a tumor**, since "no tumor" images have no box to learn.

## Design decisions

| Decision | Why |
|---|---|
| **Split by scan, not by image** | 878 slices come from only 436 scans, and slices of one scan look almost identical. Splitting image by image would put the same patient in training and test and overstate the results. `StratifiedGroupKFold` keeps every scan in one split and the tumor share equal across splits. |
| **Augment on the fly, training set only** | Random brightness (0.6–1.5×) and JPEG quality (30–90) are applied each time an image loads. No copies are written to disk, so an augmented copy can never end up in validation or test. No flips or rotations, which would move the tumor boxes. |
| **Threshold picked on validation** | Instead of a fixed 0.5, training picks the highest threshold that still reaches 95% recall on validation, and the test set uses it unchanged. |
| **Test set used once** | Every choice (best epoch, threshold) is made on validation. `evaluate.py` only reads the saved split and threshold. |
| **Logits, not probabilities** | The model returns raw logits for a numerically stable loss, and `torch.sigmoid` is applied exactly once when probabilities are needed. |
| **Checks instead of deletions** | `check_data` reports unmatched files and invalid label lines without changing anything on disk. |

## Results

**First version (notebook pipeline):** the selected ResNet reached **94.38% recall**, 82.76% F1 and 80.11% accuracy, against 87.64% recall and 84.66% accuracy for the version with dropout. YOLOv5 and a 5-fold CNN were also tried and dropped: YOLOv5 ignored the "no tumor" class, and the CNN plateaued around 70–74%.

**This rebuilt pipeline** uses the stricter by-scan split above, so its numbers are expected to be more honest and may be lower. To produce them, open the Colab notebook and run it on a free GPU (about 15 minutes). It writes `runs/resnet18/test_metrics.json` and a picture of predictions.

## Run it

```bash
pip install -e .                                   # installs the brain_tumor package
python -m brain_tumor.check_data                   # dataset report and class-balance chart
python -m brain_tumor.train --out runs/resnet18    # train; best model and threshold saved
python -m brain_tumor.evaluate --run runs/resnet18 # one final score on the test scans
pytest                                             # 12 unit tests
```

Useful options for `train`: `--epochs`, `--image-size`, `--dropout`, `--min-recall`, and `--limit 150 --no-pretrained` for a quick test on a laptop CPU.

## Project structure

```
├── src/brain_tumor/
│   ├── data.py         label parsing, dataset scan, by-scan split, Dataset with augmentation
│   ├── model.py        TumorResNet and the masked detection loss
│   ├── boxes.py        YOLO ↔ corner conversion and IoU
│   ├── metrics.py      predictions, scores and recall-first threshold choice
│   ├── check_data.py   command: dataset report
│   ├── train.py        command: training
│   └── evaluate.py     command: final test evaluation
├── tests/              12 unit tests (pytest)
├── notebooks/train_on_colab.ipynb   one-click training on a free GPU
├── data/images, data/labels         878 MRI slices and YOLO-format labels
└── assets/             figures used in this README
```

---

Team project · [Sara Darwish](https://github.com/sara-darwishh) · Computer Engineering, Lebanese American University
