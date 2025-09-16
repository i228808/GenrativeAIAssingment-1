#!/usr/bin/env python3

import os
from pathlib import Path
import random
import numpy as np
import torch
import torchvision.transforms as T
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.data.data_loader import load_data_from_folders, create_data_splits, SignLanguageDataset
from src.training.training import train_model, save_training_results
from apps.load_and_evaluate import AdvancedCNN


def set_seeds(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required. GPU not available.")
    device = 'cuda'
    set_seeds(42)

    results_dir = Path('results')
    results_dir.mkdir(parents=True, exist_ok=True)

    # Data: RGB 96x96 + ImageNet normalization to match AdvancedCNN pipeline
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    train_tf = T.Compose([
        T.Resize((96, 96)),
        T.ToTensor(),
        T.RandomRotation(15),
        T.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        T.ColorJitter(brightness=0.2, contrast=0.2),
        T.Normalize(mean, std),
    ])
    eval_tf = T.Compose([
        T.Resize((96, 96)),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])

    # Load and split
    image_paths, labels, _ = load_data_from_folders('Dataset', seed=42)
    X_train, y_train, X_val, y_val, X_test, y_test = create_data_splits(
        image_paths, labels, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42
    )

    # Datasets
    ds_train = SignLanguageDataset(X_train, y_train, transform=train_tf, grayscale=False)
    ds_val = SignLanguageDataset(X_val, y_val, transform=eval_tf, grayscale=False)
    ds_test = SignLanguageDataset(X_test, y_test, transform=eval_tf, grayscale=False)

    # Loaders
    batch_size = 64
    train_loader = torch.utils.data.DataLoader(ds_train, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = torch.utils.data.DataLoader(ds_val, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = torch.utils.data.DataLoader(ds_test, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    # Model (match best model architecture)
    model = AdvancedCNN(num_classes=10, dropout_rate=0.3).to(device)

    # Config for training module
    config = {
        'DEVICE': device,
        'EPOCHS': 30,
        'BATCH_SIZE': batch_size,
        'LEARNING_RATE': 1e-3,
        'OPTIMIZER': 'Adam',
        'L1_LAMBDA': 0.0,
        'L2_LAMBDA': 1e-4,
        'USE_SCHEDULER': True,
        'SCHEDULER_TYPE': 'ReduceLROnPlateau',
        'SCHEDULER_PATIENCE': 5,
        'SCHEDULER_FACTOR': 0.5,
        'EARLY_STOPPING': True,
        'EARLY_STOPPING_PATIENCE': 8,
        'EARLY_STOPPING_MIN_DELTA': 1e-4,
        'USE_MIXED_PRECISION': True,
    }

    # Train with logging
    best_path = results_dir / 'advanced_full_logged.pth'
    _, metrics, info = train_model(model, train_loader, val_loader, config, save_path=str(best_path))

    # Save metrics under run_name 'training' to match LaTeX figure names
    save_training_results(metrics, info, save_dir=str(results_dir), run_name='training')

    # Also export a dedicated LR vs epoch
    epochs = list(range(1, len(metrics.learning_rates) + 1))
    fig_lr = plt.figure(figsize=(8, 5))
    plt.plot(epochs, metrics.learning_rates, 'g-')
    plt.yscale('log')
    plt.title('Learning Rate vs Epoch')
    plt.xlabel('Epoch')
    plt.ylabel('Learning Rate (log)')
    fig_lr.savefig(results_dir / 'lr_vs_epoch.png', dpi=300, bbox_inches='tight')
    plt.close(fig_lr)

    print('AdvancedCNN full training with logs completed. Curves saved in results/.')


if __name__ == '__main__':
    main()




