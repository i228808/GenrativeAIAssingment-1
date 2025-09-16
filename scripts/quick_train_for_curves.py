#!/usr/bin/env python3

import os
from pathlib import Path
import random
import numpy as np
import torch

from config import Config
from src.data.data_loader import load_data_from_folders, create_data_splits
from src.data.preprocessing import create_data_loaders
from src.models.models import build_model
from src.training.training import train_model, save_training_results


def set_seeds(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this quick training run.")

    set_seeds(42)
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True, parents=True)

    # Base config and quick overrides
    cfg = Config().to_dict()
    cfg.update({
        'DEVICE': 'cuda',
        'EPOCHS': 5,
        'BATCH_SIZE': 64,
        'USE_MIXED_PRECISION': True,
        'EARLY_STOPPING': False,
        'USE_SCHEDULER': True,
        'SCHEDULER_TYPE': 'ReduceLROnPlateau',
        'LEARNING_RATE': 1e-3,
        'MODEL_TYPE': 'enhanced',
        'L2_LAMBDA': 1e-4,
        'GRAYSCALE': True,
        'NORMALIZATION': 'minmax',
    })

    # Load data and create splits
    image_paths, labels, _ = load_data_from_folders(cfg['DATA_DIR'], seed=cfg['SEED'])
    train_paths, train_labels, val_paths, val_labels, test_paths, test_labels = create_data_splits(
        image_paths, labels, train_ratio=cfg['TRAIN_RATIO'], val_ratio=cfg['VAL_RATIO'], test_ratio=cfg['TEST_RATIO'], seed=cfg['SEED']
    )

    # Smaller fraction to be fast
    train_loader, val_loader, test_loader, _ = create_data_loaders(
        train_paths, train_labels, val_paths, val_labels, test_paths, test_labels, cfg, training_fraction=0.25
    )

    # Build model
    model = build_model(cfg)

    # Train
    best_path = results_dir / "quick_best.pth"
    model, metrics, training_info = train_model(model, train_loader, val_loader, cfg, save_path=str(best_path))

    # Save metrics and curves
    save_training_results(metrics, training_info, save_dir=str(results_dir), run_name="quick")
    print("Quick training complete. Metrics saved to results/quick_metrics.json")


if __name__ == "__main__":
    main()



