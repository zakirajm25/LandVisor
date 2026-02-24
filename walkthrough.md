# Landvisor Assessment - Walkthrough

## What Was Built

A **42-cell Jupyter notebook** (`land_visor.ipynb`) implementing point-supervised semantic segmentation for remote sensing.

## Notebook Structure

| Phase | Cells | Key Components |
|-------|-------|----------------|
| **Phase 0** | 4 | Drive mount, installs, imports, `Config` class |
| **Phase 1** | 7 | Dataset loading, RGB→class mapping, Point Generator, `VaihingenDataset`, augmentations |
| **Phase 2** | 3 | `PartialCrossEntropyLoss` with Focal Loss, numerical stability, unit test |
| **Phase 3** | 4 | U-Net + ResNet34 (ImageNet), model verification, histogram matching |
| **Phase 4** | 7 | Training loop, data loaders, `tta_predict()`, ensemble creation |
| **Phase 5** | 8 | mIoU metrics, point density experiment, ensemble experiment, visualization |
| **Report** | 1 | Technical summary markdown cell |

## Key Implementation Details

### pfCE Loss ([land_visor.ipynb](file:///d:/Environments/LandVisor/land_visor.ipynb))
- Focal Loss with γ=2.0 for class imbalance
- Spatial masking: only labeled pixels contribute to gradient
- ε=1e-7 for division-by-zero protection
- Verified with synthetic data test cell

### Point Generator
- Samples `k` random pixels per class from dense masks
- Unlabeled pixels set to `ignore_index=255`
- Configurable density for experiments

## How to Run

1. Upload `land_visor.ipynb` to **Google Colab**
2. Set runtime to **GPU** (Runtime → Change runtime type → T4 GPU)
3. Run cells sequentially — Drive will auto-mount
4. For experiments (Phase 5), uncomment the experiment function calls at the bottom of each experiment cell
