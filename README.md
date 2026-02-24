# 🛰️ LandVisor — Point-Supervised Semantic Segmentation for Remote Sensing

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange?logo=pytorch)](https://pytorch.org)
[![Colab](https://img.shields.io/badge/Run%20in-Google%20Colab-yellow?logo=googlecolab)](https://colab.research.google.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

A deep learning framework for **semantic segmentation of aerial/satellite imagery using sparse point annotations** instead of expensive full mask labels. Built on the ISPRS Vaihingen dataset with PyTorch and Segmentation Models PyTorch.

---

## 📌 Problem Overview

Full pixel-wise annotation of remote sensing imagery is extremely time-consuming and expensive. This project demonstrates that competitive segmentation performance can be achieved with **only a handful of point clicks per class** using:

1. **Partial Cross-Entropy Loss (pfCE)** — custom loss that computes gradients only on labeled pixels
2. **Transfer Learning** — ImageNet-pretrained ResNet34 encoder via U-Net
3. **Histogram Matching** — radiometric normalization across different tiles/dates
4. **Test-Time Augmentation (TTA)** — improved inference via prediction averaging
5. **Ensemble Learning** — multi-model diversity for stronger predictions

---

## 📁 Project Structure

```
LandVisor/
├── land_visor.ipynb        # Main Jupyter notebook (42 cells)
├── walkthrough.md          # Quick-reference guide to the notebook
└── README.md               # This file
```

---

## 🧠 Notebook Phases

| Phase | Description | Key Components |
|-------|-------------|----------------|
| **Phase 0** | Environment Setup | Drive mount, package installs, `Config` class |
| **Phase 1** | Data Architecture | Dataset loading, RGB→class mapping, Point Generator, `VaihingenDataset`, augmentations |
| **Phase 2** | Partial Cross-Entropy Loss | `PartialCrossEntropyLoss` with Focal Loss, numerical stability, unit test |
| **Phase 3** | Model & Transfer Learning | U-Net + ResNet34 (ImageNet pretrained), histogram matching |
| **Phase 4** | Training Pipeline | Training loop, DataLoaders, `tta_predict()`, ensemble creation |
| **Phase 5** | Experiments & Analysis | mIoU metrics, point density experiment, ensemble experiment, visualizations |
| **Report** | Technical Summary | Inline markdown report cell |

---

## 🔑 Key Technical Details

### pfCE Loss (Partial Cross-Entropy)

The core innovation allowing training with sparse annotations:

$$pfCE = \frac{\sum \left( FL(pred, GT) \times MASK_{labeled} \right)}{\sum MASK_{labeled}}$$

Where Focal Loss addresses class imbalance:

$$FL(p_t) = -\alpha_t (1 - p_t)^\gamma \log(p_t)$$

- Only labeled pixels (non-`ignore_index`) contribute to gradients
- `ignore_index = 255` for all unlabeled pixels
- Focal weighting with `γ = 2.0` to focus on hard examples
- `ε = 1e-7` for numerical stability

### Point Label Simulation

Converts dense ground-truth masks to sparse point supervision:
- Sample `k` random pixels per class (default `k = 100`)
- All other pixels set to `ignore_index = 255`
- Configurable density for ablation experiments

### Dataset: ISPRS Vaihingen

| Class | RGB Color | Index |
|-------|-----------|-------|
| Impervious surfaces | (255, 255, 255) | 0 |
| Buildings | (0, 0, 255) | 1 |
| Low vegetation | (0, 255, 255) | 2 |
| Trees | (0, 255, 0) | 3 |
| Cars | (255, 255, 0) | 4 |
| Clutter/Background | (255, 0, 0) | 5 |

---

## ⚙️ Configuration

Key hyperparameters defined in the `Config` class:

```python
class Config:
    ENCODER         = "resnet34"      # Backbone architecture
    ENCODER_WEIGHTS = "imagenet"      # Pretrained weights
    NUM_CLASSES     = 6               # Vaihingen classes
    BATCH_SIZE      = 4
    LEARNING_RATE   = 1e-4
    EPOCHS          = 20
    TILE_SIZE       = 512             # Patch size (px)
    POINTS_PER_CLASS = 100            # Point supervision density
    IGNORE_INDEX    = 255             # Unlabeled pixel marker
    GAMMA           = 2.0             # Focal loss parameter
```

---

## 🚀 Getting Started

### Prerequisites

- Google Colab account (free GPU tier works)
- ISPRS Vaihingen dataset uploaded to Google Drive:
  - `3_Ortho_IRRG/` — IRRG aerial images
  - `5_Labels_for_participants/` — RGB label files

### Running the Notebook

1. Upload `land_visor.ipynb` to **Google Colab**
2. Set runtime to **GPU**: Runtime → Change runtime type → T4 GPU
3. Update paths in the `Config` class to match your Drive folder structure
4. Run all cells sequentially — Drive will auto-mount on the first cell
5. To run experiments (Phase 5), uncomment the experiment function calls at the bottom of each experiment cell

### Dependencies

Installed automatically in the notebook:

```bash
pip install segmentation-models-pytorch albumentations
```

Standard dependencies: `torch`, `numpy`, `PIL`, `matplotlib`, `tqdm`, `skimage`

---

## 📊 Experiments

### Experiment 1: Point Density vs Performance
Ablation study comparing mIoU across different values of `k` (points per class): `[10, 50, 100, 500]`

### Experiment 2: Ensemble Diversity
Compares single-model vs ensemble prediction averaging with TTA across multiple training runs.

---

## 📖 Walkthrough

See [`walkthrough.md`](walkthrough.md) for a concise reference guide to the notebook structure and key implementation details.

---

## 📄 License

This project is licensed under the MIT License.
