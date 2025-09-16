#!/usr/bin/env python3

import os
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch

# Local imports
from src.config.config import Config
from src.data.data_loader import load_data_from_folders, plot_sample_images
from src.data.preprocessing import show_augmentation_examples
from src.evaluation.evaluation import ModelEvaluator
from src.visualization.visualization import plot_sample_predictions

# Reuse the exact architecture and loader that matches saved weights
from load_and_evaluate import AdvancedCNN, create_test_loader


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def make_dataset_samples(results_dir: Path, data_dir: Path):
    image_paths, labels, _ = load_data_from_folders(str(data_dir), seed=42)
    out_path = results_dir / "dataset_samples.png"
    fig = plot_sample_images(image_paths, labels, num_samples=12,
                             title="Sample Images from Dataset",
                             save_path=str(out_path), grayscale=True)
    if fig:
        plt.close(fig)
    print(f"Saved: {out_path}")


def make_augmentation_samples(results_dir: Path, data_dir: Path):
    image_paths, labels, _ = load_data_from_folders(str(data_dir), seed=42)
    cfg = Config().to_dict()
    cfg.update({
        'AUGMENT_TRAIN': True,
        'ROTATION_DEGREES': 15.0,
        'TRANSLATE_RANGE': 0.1,
        'SCALE_RANGE': (0.9, 1.1),
        'BRIGHTNESS_FACTOR': 0.2,
        'CONTRAST_FACTOR': 0.2,
        'HORIZONTAL_FLIP': False,
        'GRAYSCALE': True,
    })
    out_path = results_dir / "augmentation_samples.png"
    fig = show_augmentation_examples(image_paths, labels, cfg, num_examples=6,
                                     save_path=str(out_path))
    if fig:
        plt.close(fig)
    print(f"Saved: {out_path}")


def make_roc_curves_and_predictions(results_dir: Path, device: str):
    # Prefer the latest full-training checkpoint; fallback to best_model_enhanced
    preferred = results_dir / "advanced_full_logged.pth"
    fallback = results_dir / "best_model_enhanced.pth"
    model_path = preferred if preferred.exists() else fallback
    if not model_path.exists():
        raise FileNotFoundError(f"Missing model checkpoint: {preferred} or {fallback}")

    model = AdvancedCNN(num_classes=10, dropout_rate=0.3).to(device)
    ckpt = torch.load(model_path, map_location=device)
    state_dict = ckpt['model_state_dict'] if isinstance(ckpt, dict) and 'model_state_dict' in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.eval()

    test_loader = create_test_loader()

    evaluator = ModelEvaluator(num_classes=10)
    results = evaluator.evaluate_model(model, test_loader, device, return_predictions=True)

    # ROC curves
    roc_path = results_dir / "roc_curves.png"
    fig_roc = evaluator.plot_roc_curves(results['roc_curves'], save_path=str(roc_path),
                                        title="ROC Curves - Best Enhanced Model")
    if fig_roc:
        plt.close(fig_roc)
    print(f"Saved: {roc_path}")

    # Sample predictions grid
    preds_path = results_dir / "sample_predictions.png"
    fig_preds = plot_sample_predictions(model, test_loader, device,
                                        num_samples=16, save_path=str(preds_path),
                                        title="Sample Predictions - Best Enhanced Model")
    if fig_preds:
        plt.close(fig_preds)
    print(f"Saved: {preds_path}")


def make_training_curves_placeholders(results_dir: Path):
    # Try to find metrics json produced by training runs
    metrics_json = None
    for f in results_dir.glob("*_metrics.json"):
        metrics_json = f
        break

    if metrics_json is None:
        # Create placeholder images with text
        for name in ["training_curves.png", "lr_vs_epoch.png"]:
            fig = plt.figure(figsize=(8, 5))
            plt.axis('off')
            plt.text(0.5, 0.5, f"No training logs found to generate {name}",
                     ha='center', va='center', fontsize=14)
            out_path = results_dir / name
            fig.savefig(out_path, dpi=200, bbox_inches='tight')
            plt.close(fig)
            print(f"Saved placeholder: {out_path}")
        return

    # If found, plot learning curves from the metrics json
    try:
        from training import TrainingMetrics, plot_training_curves
        with open(metrics_json, 'r') as f:
            data = json.load(f)
        tm = TrainingMetrics()
        tm.train_losses = data.get('train_losses', [])
        tm.train_accuracies = data.get('train_accuracies', [])
        tm.val_losses = data.get('val_losses', [])
        tm.val_accuracies = data.get('val_accuracies', [])
        tm.learning_rates = data.get('learning_rates', [])
        tm.epoch_times = data.get('epoch_times', [])

        fig = plot_training_curves(tm, title="Training Curves")
        fig.savefig(results_dir / "training_curves.png", dpi=300, bbox_inches='tight')
        plt.close(fig)
        # Also export LR vs epoch separately
        fig_lr = plt.figure(figsize=(8, 5))
        plt.plot(range(1, len(tm.learning_rates)+1), tm.learning_rates, 'g-')
        plt.yscale('log')
        plt.title('Learning Rate vs Epoch')
        plt.xlabel('Epoch')
        plt.ylabel('Learning Rate (log)')
        fig_lr.savefig(results_dir / "lr_vs_epoch.png", dpi=300, bbox_inches='tight')
        plt.close(fig_lr)
        print("Saved: training_curves.png and lr_vs_epoch.png")
    except Exception as e:
        print(f"Could not plot real training curves: {e}")
        # Fallback to placeholders
        for name in ["training_curves.png", "lr_vs_epoch.png"]:
            fig = plt.figure(figsize=(8, 5))
            plt.axis('off')
            plt.text(0.5, 0.5, f"Training metrics unavailable to generate {name}",
                     ha='center', va='center', fontsize=14)
            out_path = results_dir / name
            fig.savefig(out_path, dpi=200, bbox_inches='tight')
            plt.close(fig)
            print(f"Saved placeholder: {out_path}")


def make_hparam_bars_placeholder(results_dir: Path):
    # If sweeps exist, they would be stored (e.g., runs.csv). We create a placeholder when absent.
    found = any(results_dir.glob("runs.csv")) or any(results_dir.glob("*sweep*.csv"))
    if not found:
        fig = plt.figure(figsize=(8, 5))
        plt.axis('off')
        plt.text(0.5, 0.5, "No hyperparameter sweep logs found\n(hparam_bars.png)",
                 ha='center', va='center', fontsize=14)
        out_path = results_dir / "hparam_bars.png"
        fig.savefig(out_path, dpi=200, bbox_inches='tight')
        plt.close(fig)
        print(f"Saved placeholder: {out_path}")
        return


def main():
    data_dir = Path("Dataset")
    results_dir = Path("results")
    ensure_dir(results_dir)

    # Enforce GPU-only as requested
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required. GPU not available.")
    device = "cuda"

    # 1) Dataset samples
    make_dataset_samples(results_dir, data_dir)

    # 2) Augmentation samples
    make_augmentation_samples(results_dir, data_dir)

    # 3) ROC curves + sample predictions using saved enhanced model
    make_roc_curves_and_predictions(results_dir, device)

    # 4) Training curves and LR schedule (or placeholders if logs absent)
    make_training_curves_placeholders(results_dir)

    # 5) Hyperparameter comparison bars placeholder if no sweep logs
    make_hparam_bars_placeholder(results_dir)

    print("\nAll requested report figures prepared in ./results/")


if __name__ == "__main__":
    main()



