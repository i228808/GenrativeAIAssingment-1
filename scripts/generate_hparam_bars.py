#!/usr/bin/env python3

import os
from pathlib import Path
import random
import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.data.data_loader import load_data_from_folders, create_data_splits, SignLanguageDataset
from src.training.training import train_model
from apps.load_and_evaluate import AdvancedCNN
from src.evaluation.evaluation import ModelEvaluator


def set_seeds(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_loaders(image_paths, labels, seed=42, batch_size=64):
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

    X_train, y_train, X_val, y_val, X_test, y_test = create_data_splits(
        image_paths, labels, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=seed
    )

    ds_train = SignLanguageDataset(X_train, y_train, transform=train_tf, grayscale=False)
    ds_val = SignLanguageDataset(X_val, y_val, transform=eval_tf, grayscale=False)
    ds_test = SignLanguageDataset(X_test, y_test, transform=eval_tf, grayscale=False)

    train_loader = torch.utils.data.DataLoader(ds_train, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = torch.utils.data.DataLoader(ds_val, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = torch.utils.data.DataLoader(ds_test, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    return train_loader, val_loader, test_loader


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the hyperparameter sweep.")

    set_seeds(42)
    results_dir = Path('results')
    results_dir.mkdir(parents=True, exist_ok=True)

    image_paths, labels, _ = load_data_from_folders('Dataset', seed=42)

    # Small, fast sweep (kept tight for runtime); adjust as needed
    sweep = []
    for bs in [32, 64]:
        for lr in [1e-3, 5e-4]:
            for dr in [0.2, 0.3]:
                sweep.append({'batch_size': bs, 'learning_rate': lr, 'dropout': dr})

    rows = []
    device = 'cuda'
    run_idx = 0
    for cfg in sweep:
        run_idx += 1
        bs = cfg['batch_size']
        lr = cfg['learning_rate']
        dr = cfg['dropout']

        print(f"\n=== Sweep Run {run_idx}: bs={bs}, lr={lr}, dropout={dr} ===")

        train_loader, val_loader, test_loader = build_loaders(image_paths, labels, seed=42, batch_size=bs)

        model = AdvancedCNN(num_classes=10, dropout_rate=dr).to(device)

        config = {
            'DEVICE': device,
            'EPOCHS': 8,
            'BATCH_SIZE': bs,
            'LEARNING_RATE': lr,
            'OPTIMIZER': 'Adam',
            'L1_LAMBDA': 0.0,
            'L2_LAMBDA': 1e-4,
            'USE_SCHEDULER': True,
            'SCHEDULER_TYPE': 'ReduceLROnPlateau',
            'SCHEDULER_PATIENCE': 3,
            'SCHEDULER_FACTOR': 0.5,
            'EARLY_STOPPING': True,
            'EARLY_STOPPING_PATIENCE': 4,
            'EARLY_STOPPING_MIN_DELTA': 1e-4,
            'USE_MIXED_PRECISION': True,
        }

        save_path = results_dir / f"sweep_{run_idx}_best.pth"
        _, metrics, info = train_model(model, train_loader, val_loader, config, save_path=str(save_path))

        # Evaluate on test
        evaluator = ModelEvaluator(num_classes=10)
        model.eval()
        with torch.no_grad():
            results = evaluator.evaluate_model(model, test_loader, device, return_predictions=False)

        rows.append({
            'run': run_idx,
            'batch_size': bs,
            'learning_rate': lr,
            'dropout': dr,
            'val_acc_best': info.get('best_metrics', {}).get('val_acc', None),
            'test_acc': results['accuracy'],
            'f1_macro': results['f1_macro'],
            'roc_auc_macro': results['roc_auc_macro'],
        })

    df = pd.DataFrame(rows)
    df.to_csv(results_dir / 'runs.csv', index=False)
    print(f"Saved sweep results to {results_dir / 'runs.csv'}")

    # Plot bar chart for test accuracy by run (with labels)
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(df))
    bars = ax.bar(x, df['test_acc'], color='steelblue', alpha=0.8, edgecolor='black')
    for i, bar in enumerate(bars):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
                f"{df.loc[i, 'test_acc']*100:.1f}%\nbs={int(df.loc[i,'batch_size'])}, lr={df.loc[i,'learning_rate']}, dr={df.loc[i,'dropout']}",
                ha='center', va='bottom', fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Run {int(r)}" for r in df['run']])
    ax.set_ylabel('Test Accuracy')
    ax.set_title('Hyperparameter Sweep: Test Accuracy by Run')
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    fig.savefig(results_dir / 'hparam_bars.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {results_dir / 'hparam_bars.png'}")


if __name__ == '__main__':
    main()




