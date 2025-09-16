#!/usr/bin/env python3
"""
Load existing trained model and generate confusion matrix
No fucking retraining - just use what we already have
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
import torchvision.transforms as transforms
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from PIL import Image
import json
from sklearn.metrics import (classification_report, confusion_matrix, 
                           roc_auc_score, roc_curve, accuracy_score, 
                           precision_score, recall_score, f1_score)
from sklearn.preprocessing import label_binarize
import warnings
warnings.filterwarnings('ignore')

plt.switch_backend('Agg')

class AdvancedCNN(nn.Module):
    """Advanced CNN architecture from enhanced training"""
    def __init__(self, num_classes=10, dropout_rate=0.3):
        super(AdvancedCNN, self).__init__()
        
        # Feature extraction with residual connections
        self.features = nn.Sequential(
            # Block 1 - Initial feature extraction
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.1),
            
            # Block 2 - Enhanced feature extraction
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.15),
            
            # Block 3 - Deep feature extraction
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.2),
            
            # Block 4 - High-level features
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Dropout2d(0.25),
        )
        
        # Enhanced classifier with multiple layers
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512 * 2 * 2, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate * 0.7),
            
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate * 0.5),
            
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

class SignLanguageDataset(torch.utils.data.Dataset):
    def __init__(self, data_dir, transform=None):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.images = []
        self.labels = []
        
        for digit in range(10):
            digit_dir = self.data_dir / str(digit)
            if digit_dir.exists():
                digit_images = list(digit_dir.glob("*.jpg")) + list(digit_dir.glob("*.JPG"))
                for img_path in digit_images:
                    self.images.append(str(img_path))
                    self.labels.append(digit)
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label

def create_test_loader():
    """Create test data loader using same split as training"""
    transform = transforms.Compose([
        transforms.Resize((96, 96)),  # Same size as enhanced training
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    dataset = SignLanguageDataset("Dataset", transform)
    
    # Use same stratified split as in enhanced training
    from sklearn.model_selection import train_test_split
    
    # Get indices for each class
    class_indices = {i: [] for i in range(10)}
    for idx, label in enumerate(dataset.labels):
        class_indices[label].append(idx)
    
    train_indices, temp_indices = [], []
    val_indices, test_indices = [], []
    
    # Split each class proportionally (same as enhanced training)
    for class_idx, indices in class_indices.items():
        if len(indices) > 0:
            train_idx, temp_idx = train_test_split(indices, test_size=0.3, random_state=42)
            val_idx, test_idx = train_test_split(temp_idx, test_size=0.5, random_state=42)
            
            test_indices.extend(test_idx)
    
    test_dataset = Subset(dataset, test_indices)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=0)
    
    return test_loader

def _print_simple_confusion_matrix(cm: np.ndarray):
    """Print a simple, readable confusion matrix to console."""
    print("\nSIMPLE CONFUSION MATRIX (rows=true, cols=pred):")
    header = "     " + " ".join([f"D{j:2d}" for j in range(cm.shape[1])])
    print(header)
    for i in range(cm.shape[0]):
        row_vals = " ".join([f"{cm[i, j]:3d}" for j in range(cm.shape[1])])
        print(f"D{i:2d}  {row_vals}")

def _generate_additional_report_assets(model: nn.Module, device: str, test_loader, results_dir: Path):
    """Generate additional report figures: dataset/augmentation samples, ROC, predictions,
    and placeholders for training curves and hyperparameter bars."""
    from data_loader import load_data_from_folders, plot_sample_images
    from preprocessing import show_augmentation_examples
    from evaluation import ModelEvaluator
    from visualization import plot_sample_predictions

    # 1) Dataset samples
    try:
        image_paths, labels, _ = load_data_from_folders("Dataset", seed=42)
        fig_ds = plot_sample_images(image_paths, labels, num_samples=12,
                                    title="Sample Images from Dataset",
                                    save_path=str(results_dir / "dataset_samples.png"),
                                    grayscale=True)
        if fig_ds:
            plt.close(fig_ds)
        print(f"Saved: {results_dir / 'dataset_samples.png'}")
    except Exception as e:
        print(f"Warning: could not create dataset_samples.png: {e}")

    # 2) Augmentation samples
    try:
        cfg = {
            'AUGMENT_TRAIN': True,
            'ROTATION_DEGREES': 15.0,
            'TRANSLATE_RANGE': 0.1,
            'SCALE_RANGE': (0.9, 1.1),
            'BRIGHTNESS_FACTOR': 0.2,
            'CONTRAST_FACTOR': 0.2,
            'HORIZONTAL_FLIP': False,
            'GRAYSCALE': True,
        }
        fig_aug = show_augmentation_examples(image_paths, labels, cfg, num_examples=6,
                                             save_path=str(results_dir / "augmentation_samples.png"))
        if fig_aug:
            plt.close(fig_aug)
        print(f"Saved: {results_dir / 'augmentation_samples.png'}")
    except Exception as e:
        print(f"Warning: could not create augmentation_samples.png: {e}")

    # 3) ROC curves using evaluator (re-run eval on test_loader for convenience)
    try:
        evaluator = ModelEvaluator(num_classes=10)
        results_eval = evaluator.evaluate_model(model, test_loader, device, return_predictions=True)
        fig_roc = evaluator.plot_roc_curves(results_eval['roc_curves'],
                                            save_path=str(results_dir / "roc_curves.png"),
                                            title="ROC Curves - Best Enhanced Model")
        if fig_roc:
            plt.close(fig_roc)
        print(f"Saved: {results_dir / 'roc_curves.png'}")
    except Exception as e:
        print(f"Warning: could not create roc_curves.png: {e}")

    # 4) Sample predictions grid
    try:
        fig_preds = plot_sample_predictions(model, test_loader, device,
                                            num_samples=16,
                                            save_path=str(results_dir / "sample_predictions.png"),
                                            title="Sample Predictions - Best Enhanced Model")
        if fig_preds:
            plt.close(fig_preds)
        print(f"Saved: {results_dir / 'sample_predictions.png'}")
    except Exception as e:
        print(f"Warning: could not create sample_predictions.png: {e}")

    # 5) Training curves and LR schedule placeholders if no logs
    try:
        any_metrics = list(results_dir.glob("*_metrics.json"))
        if not any_metrics:
            for name in ["training_curves.png", "lr_vs_epoch.png"]:
                fig = plt.figure(figsize=(8, 5))
                plt.axis('off')
                plt.text(0.5, 0.5, f"No training logs found to generate {name}",
                         ha='center', va='center', fontsize=14)
                fig.savefig(results_dir / name, dpi=200, bbox_inches='tight')
                plt.close(fig)
                print(f"Saved placeholder: {results_dir / name}")
    except Exception as e:
        print(f"Warning: could not create training curve placeholders: {e}")

    # 6) Hyperparameter bars placeholder if no sweep logs
    try:
        found = any(results_dir.glob("runs.csv")) or any(results_dir.glob("*sweep*.csv"))
        if not found:
            fig = plt.figure(figsize=(8, 5))
            plt.axis('off')
            plt.text(0.5, 0.5, "No hyperparameter sweep logs found\n(hparam_bars.png)",
                     ha='center', va='center', fontsize=14)
            fig.savefig(results_dir / "hparam_bars.png", dpi=200, bbox_inches='tight')
            plt.close(fig)
            print(f"Saved placeholder: {results_dir / 'hparam_bars.png'}")
    except Exception as e:
        print(f"Warning: could not create hparam_bars.png placeholder: {e}")

def evaluate_trained_model():
    """Load and evaluate the existing trained model"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load the existing trained model
    model_path = Path("results/best_model_enhanced.pth")
    if not model_path.exists():
        print("ERROR: best_model_enhanced.pth not found!")
        print("Available model files:")
        results_dir = Path("results")
        for file in results_dir.glob("*.pth"):
            print(f"  {file.name}")
        return None, None, None
    
    print(f"Loading trained model from: {model_path}")
    
    # Create model and load weights
    model = AdvancedCNN(num_classes=10, dropout_rate=0.3).to(device)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print("Model loaded successfully!")
    
    # Create test loader
    test_loader = create_test_loader()
    print(f"Test set: {len(test_loader.dataset)} samples")
    
    # Evaluate
    all_preds = []
    all_targets = []
    all_probs = []
    
    print("Evaluating model...")
    with torch.no_grad():
        for data, targets in test_loader:
            data, targets = data.to(device), targets.to(device)
            
            with torch.amp.autocast('cuda'):
                outputs = model(data)
            
            probs = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    return np.array(all_preds), np.array(all_targets), np.array(all_probs)

def create_confusion_matrix_visualization(predictions, targets, probabilities):
    """Create the fucking confusion matrix finally"""
    
    class_names = [f'Digit {i}' for i in range(10)]
    
    # Calculate metrics
    accuracy = accuracy_score(targets, predictions)
    precision = precision_score(targets, predictions, average='macro')
    recall = recall_score(targets, predictions, average='macro')
    f1 = f1_score(targets, predictions, average='macro')
    
    # ROC AUC
    targets_bin = label_binarize(targets, classes=range(10))
    roc_auc = roc_auc_score(targets_bin, probabilities, average='macro')
    
    # Confusion matrix
    cm = confusion_matrix(targets, predictions)

    # Print a simple confusion matrix alongside the comprehensive figure
    _print_simple_confusion_matrix(cm)
    
    # Create visualization
    fig = plt.figure(figsize=(20, 12))
    
    # 1. Main Confusion Matrix
    plt.subplot(2, 3, 1)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('CONFUSION MATRIX', fontweight='bold', fontsize=16)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    # 2. Normalized Confusion Matrix
    plt.subplot(2, 3, 2)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('NORMALIZED CONFUSION MATRIX', fontweight='bold', fontsize=16)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    # 3. Per-class Accuracy
    plt.subplot(2, 3, 3)
    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    bars = plt.bar(range(10), per_class_acc, color='skyblue', alpha=0.8)
    plt.title('PER-CLASS ACCURACY', fontweight='bold', fontsize=16)
    plt.ylabel('Accuracy')
    plt.xlabel('Digit Class')
    plt.xticks(range(10))
    
    for i, (bar, acc) in enumerate(zip(bars, per_class_acc)):
        plt.text(i, acc + 0.02, f'{acc:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # 4. Performance Metrics
    plt.subplot(2, 3, 4)
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
    values = [accuracy, precision, recall, f1, roc_auc]
    
    bars = plt.bar(metrics, values, color=['gold', 'lightcoral', 'lightgreen', 'skyblue', 'plum'])
    plt.title('PERFORMANCE METRICS', fontweight='bold', fontsize=16)
    plt.ylabel('Score')
    plt.xticks(rotation=45)
    
    for bar, value in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # 5. ROC Curves (first 5 classes)
    plt.subplot(2, 3, 5)
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    
    for i in range(5):  # First 5 classes
        fpr, tpr, _ = roc_curve(targets_bin[:, i], probabilities[:, i])
        auc = roc_auc_score(targets_bin[:, i], probabilities[:, i])
        plt.plot(fpr, tpr, color=colors[i], lw=2,
                label=f'Digit {i} (AUC = {auc:.3f})')
    
    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC CURVES (Digits 0-4)', fontweight='bold', fontsize=16)
    plt.legend()
    
    # 6. Sample Images
    plt.subplot(2, 3, 6)
    display_sample_images()
    plt.title('SAMPLE DATASET IMAGES', fontweight='bold', fontsize=16)
    
    plt.tight_layout()
    plt.savefig('results/FINAL_CONFUSION_MATRIX_ANALYSIS.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Save detailed results
    results = {
        'test_accuracy': float(accuracy),
        'precision_macro': float(precision),
        'recall_macro': float(recall),
        'f1_macro': float(f1),
        'roc_auc_macro': float(roc_auc),
        'confusion_matrix': cm.tolist(),
        'confusion_matrix_normalized': cm_norm.tolist(),
        'per_class_accuracy': per_class_acc.tolist()
    }
    
    with open('results/FINAL_CONFUSION_MATRIX_RESULTS.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    # Generate report
    report = classification_report(targets, predictions, target_names=class_names)
    
    with open('results/FINAL_CONFUSION_MATRIX_REPORT.txt', 'w', encoding='utf-8') as f:
        f.write("COMPREHENSIVE CONFUSION MATRIX ANALYSIS - FINAL RESULTS\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"TEST ACCURACY: {accuracy:.4f} ({accuracy*100:.2f}%)\n")
        f.write(f"PRECISION (Macro): {precision:.4f}\n")
        f.write(f"RECALL (Macro): {recall:.4f}\n")
        f.write(f"F1-SCORE (Macro): {f1:.4f}\n")
        f.write(f"ROC-AUC (Macro): {roc_auc:.4f}\n\n")
        f.write("DETAILED CLASSIFICATION REPORT:\n")
        f.write("-" * 50 + "\n")
        f.write(report)
        f.write("\n\nCONFUSION MATRIX (Raw Counts):\n")
        f.write("-" * 40 + "\n")
        f.write("     " + " ".join([f"D{i:2d}" for i in range(10)]) + "\n")
        for i in range(10):
            f.write(f"D{i:2d}  " + " ".join([f"{cm[i,j]:3d}" for j in range(10)]) + "\n")
    
    return results

def display_sample_images():
    """Display sample images"""
    data_dir = Path("Dataset")
    samples = {}
    
    for digit in range(10):
        digit_dir = data_dir / str(digit)
        if digit_dir.exists():
            images = list(digit_dir.glob("*.jpg"))
            if images:
                samples[digit] = images[0]
    
    for i, (digit, img_path) in enumerate(sorted(samples.items())):
        plt.subplot(2, 5, i+1)
        image = Image.open(img_path).convert('RGB')
        image = image.resize((64, 64))
        plt.imshow(image)
        plt.title(f'Digit {digit}', fontsize=10)
        plt.axis('off')

def main():
    print("=" * 70)
    print("LOADING EXISTING TRAINED MODEL AND GENERATING CONFUSION MATRIX")
    print("=" * 70)
    
    # Load and evaluate existing model
    predictions, targets, probabilities = evaluate_trained_model()
    
    if predictions is None:
        print("FAILED to load model!")
        return
    
    # Create confusion matrix analysis
    results = create_confusion_matrix_visualization(predictions, targets, probabilities)

    # Generate additional report assets
    results_dir = Path('results')
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # Reuse the model and loader from evaluation for generating assets
        # Build model and load weights again (ensures we have the same architecture here)
        model = AdvancedCNN(num_classes=10, dropout_rate=0.3).to(device)
        ckpt = torch.load(results_dir / 'best_model_enhanced.pth', map_location=device)
        state_dict = ckpt['model_state_dict'] if isinstance(ckpt, dict) and 'model_state_dict' in ckpt else ckpt
        model.load_state_dict(state_dict)
        model.eval()
        test_loader = create_test_loader()

        _generate_additional_report_assets(model, str(device), test_loader, results_dir)
    except Exception as e:
        print(f"Warning: could not generate additional report assets: {e}")
    
    print("\n" + "=" * 70)
    print("CONFUSION MATRIX ANALYSIS COMPLETE!")
    print("=" * 70)
    print(f"TEST ACCURACY: {results['test_accuracy']:.4f} ({results['test_accuracy']*100:.2f}%)")
    print(f"PRECISION: {results['precision_macro']:.4f}")
    print(f"RECALL: {results['recall_macro']:.4f}")
    print(f"F1-SCORE: {results['f1_macro']:.4f}")
    print(f"ROC-AUC: {results['roc_auc_macro']:.4f}")
    print("\nGenerated Files:")
    print("- FINAL_CONFUSION_MATRIX_ANALYSIS.png")
    print("- FINAL_CONFUSION_MATRIX_RESULTS.json")
    print("- FINAL_CONFUSION_MATRIX_REPORT.txt")
    print("- dataset_samples.png")
    print("- augmentation_samples.png")
    print("- roc_curves.png")
    print("- sample_predictions.png")
    print("- training_curves.png (or placeholder)")
    print("- lr_vs_epoch.png (or placeholder)")
    print("- hparam_bars.png (or placeholder)")

if __name__ == "__main__":
    main()
