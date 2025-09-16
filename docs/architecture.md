# Architecture Overview

This repository implements a modular PyTorch pipeline for Sign Language Digits (0–9) recognition.

## High-level components

- Data ingestion and EDA (`data_loader.py`)
- Preprocessing and augmentation (`preprocessing.py`)
- CNN models (baseline/enhanced; `models.py` and AdvancedCNN in `load_and_evaluate.py`)
- Training loop with early stopping and AMP (`training.py`)
- Evaluation and plots (`evaluation.py`, `visualization.py`)
- Experiment scripts (GPU training, figure generation, sweeps)

## Proposed modular layout

```
src/
  config/
    config.py               # central configuration
  data/
    (future) loaders, EDA
  models/
    (future) baseline, enhanced, advanced
  training/
    (future) loops, schedulers, callbacks
  evaluation/
    (future) metrics, reports
  visualization/
    (future) plots, dashboards
models/
  weights/                  # *.pth, *.pt, *.onnx (Git LFS if large)
apps/                       # runnable entrypoints (scripts)
scripts/                    # CLI/admin/dev scripts
results/                    # generated artifacts (plots, reports, logs)
obsolete/2025-09-16/        # archived legacy items
```

## Data flow (Mermaid)

```mermaid
flowchart LR
  A[Dataset images] --> B[Data loader]
  B --> C[Transforms/Augment]
  C --> D[Model]
  D --> E[Training loop]
  E --> F[Metrics/Logs]
  D --> G[Evaluation]
  G --> H[Plots/Reports]
```

## Device & performance
- NVIDIA RTX 4060 GPU with AMP (Tensor Cores) enabled
- cuDNN benchmark and TF32 for speed

## Reproducibility
- Fixed seeds, deterministic splits
- Results saved to `results/`


