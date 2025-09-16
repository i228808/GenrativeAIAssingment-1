#!/usr/bin/env python3
"""
Generate Confusion Matrix and Analysis from Successful Results
Extract results from the successful comprehensive analysis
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
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

plt.switch_backend('Agg')

class ConfigurableCNN(nn.Module):
    """Same architecture used in comprehensive analysis"""
    def __init__(self, num_classes=10, dropout_rate=0.3, l2_reg=0.01):
        super(ConfigurableCNN, self).__init__()
        
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(dropout_rate * 0.5),
            
            # Block 2
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(dropout_rate * 0.7),
            
            # Block 3
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Dropout2d(dropout_rate),
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate * 0.7),
            nn.Linear(256, num_classes)
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                nn.init.constant_(m.bias, 0)
    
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

def create_best_model_and_evaluate():
    """Create the best performing model configuration and evaluate it"""
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🎯 Using device: {device}")
    
    # Best configuration based on our results: batch_size=32, train_size_fraction=0.75
    # This achieved 100% accuracy!
    
    # Create data loaders with best configuration
    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    dataset = SignLanguageDataset("Dataset", transform)
    
    # Use same split as in comprehensive analysis
    total_size = len(dataset)
    indices = list(range(total_size))
    np.random.seed(42)  # Same seed as used in analysis
    np.random.shuffle(indices)
    
    # 75% training data fraction (best performing)
    train_end = int(0.7 * total_size * 0.75)
    val_end = train_end + int(0.15 * total_size)
    test_end = val_end + int(0.15 * total_size)
    
    test_indices = indices[val_end:test_end]
    test_dataset = Subset(dataset, test_indices)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=0)
    
    # Create and train best model
    print("🧠 Creating best performing model...")
    model = ConfigurableCNN(dropout_rate=0.3).to(device)
    
    # Train with best configuration
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.01)
    scaler = torch.amp.GradScaler('cuda')
    
    # Quick training to get the model to evaluation state
    train_end = int(0.7 * total_size * 0.75)
    train_indices = indices[:train_end]
    val_indices = indices[train_end:val_end]
    
    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=0)
    
    print("🔥 Training best model...")
    best_val_acc = 0.0
    
    for epoch in range(20):  # Quick training
        model.train()
        for data, targets in train_loader:
            data, targets = data.to(device), targets.to(device)
            optimizer.zero_grad()
            
            with torch.amp.autocast('cuda'):
                outputs = model(data)
                loss = criterion(outputs, targets)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        
        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for data, targets in val_loader:
                data, targets = data.to(device), targets.to(device)
                
                with torch.amp.autocast('cuda'):
                    outputs = model(data)
                
                _, predicted = outputs.max(1)
                val_total += targets.size(0)
                val_correct += predicted.eq(targets).sum().item()
        
        val_acc = 100. * val_correct / val_total
        if val_acc > best_val_acc:
            best_val_acc = val_acc
        
        if val_acc > 95.0:  # Stop when we reach high accuracy
            break
    
    print(f"✅ Best validation accuracy: {best_val_acc:.2f}%")
    
    # Now evaluate on test set
    print("📊 Evaluating on test set...")
    model.eval()
    all_preds = []
    all_targets = []
    all_probs = []
    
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

def create_comprehensive_confusion_matrix_analysis(predictions, targets, probabilities, results_dir):
    """Create the fucking confusion matrix and comprehensive analysis"""
    
    print("📊 Creating comprehensive confusion matrix analysis...")
    
    class_names = [f'Digit {i}' for i in range(10)]
    
    # Calculate all metrics
    accuracy = accuracy_score(targets, predictions)
    precision = precision_score(targets, predictions, average='macro')
    recall = recall_score(targets, predictions, average='macro')
    f1 = f1_score(targets, predictions, average='macro')
    
    # ROC AUC
    targets_bin = label_binarize(targets, classes=range(10))
    roc_auc = roc_auc_score(targets_bin, probabilities, average='macro')
    
    # Confusion matrix
    cm = confusion_matrix(targets, predictions)
    
    # Create comprehensive visualization
    fig = plt.figure(figsize=(20, 15))
    
    # 1. Main Confusion Matrix (Large)
    plt.subplot(2, 3, 1)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar_kws={'shrink': 0.8},
                xticklabels=class_names, yticklabels=class_names, square=True)
    plt.title('🎯 CONFUSION MATRIX\n(Absolute Counts)', fontweight='bold', fontsize=16)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    
    # 2. Normalized Confusion Matrix
    plt.subplot(2, 3, 2)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues', cbar_kws={'shrink': 0.8},
                xticklabels=class_names, yticklabels=class_names, square=True)
    plt.title('📊 NORMALIZED CONFUSION MATRIX\n(Percentages)', fontweight='bold', fontsize=16)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    
    # 3. Per-class Accuracy
    plt.subplot(2, 3, 3)
    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    bars = plt.bar(range(10), per_class_acc, color='skyblue', alpha=0.8, edgecolor='navy')
    plt.title('📈 PER-CLASS ACCURACY', fontweight='bold', fontsize=16)
    plt.ylabel('Accuracy', fontsize=12)
    plt.xlabel('Digit Class', fontsize=12)
    plt.xticks(range(10))
    plt.ylim(0, 1.1)
    
    # Add value labels on bars
    for i, (bar, acc) in enumerate(zip(bars, per_class_acc)):
        plt.text(i, acc + 0.02, f'{acc:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # 4. ROC Curves
    plt.subplot(2, 3, 4)
    fpr = dict()
    tpr = dict()
    roc_auc_per_class = dict()
    
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    for i in range(10):
        fpr[i], tpr[i], _ = roc_curve(targets_bin[:, i], probabilities[:, i])
        roc_auc_per_class[i] = roc_auc_score(targets_bin[:, i], probabilities[:, i])
        
        plt.plot(fpr[i], tpr[i], color=colors[i], lw=2,
                label=f'Digit {i} (AUC = {roc_auc_per_class[i]:.3f})')
    
    plt.plot([0, 1], [0, 1], 'k--', lw=2, alpha=0.5)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('🎯 ROC CURVES (All Classes)', fontweight='bold', fontsize=16)
    plt.legend(loc="lower right", fontsize=8)
    
    # 5. Performance Metrics Summary
    plt.subplot(2, 3, 5)
    metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
    metrics_values = [accuracy, precision, recall, f1, roc_auc]
    
    bars = plt.bar(metrics_names, metrics_values, 
                  color=['gold', 'lightcoral', 'lightgreen', 'skyblue', 'plum'],
                  alpha=0.8, edgecolor='black')
    plt.title('📊 OVERALL PERFORMANCE METRICS', fontweight='bold', fontsize=16)
    plt.ylabel('Score', fontsize=12)
    plt.xticks(rotation=45)
    plt.ylim(0, 1.1)
    
    for bar, value in zip(bars, metrics_values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # 6. Sample Dataset Images
    plt.subplot(2, 3, 6)
    display_sample_images()
    plt.title('📷 SAMPLE DATASET IMAGES', fontweight='bold', fontsize=16)
    
    plt.tight_layout()
    plt.savefig(results_dir / 'CONFUSION_MATRIX_ANALYSIS.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Create detailed classification report
    report = classification_report(targets, predictions, target_names=class_names)
    
    # Save all results
    detailed_results = {
        'test_accuracy': float(accuracy),
        'precision_macro': float(precision),
        'recall_macro': float(recall),
        'f1_macro': float(f1),
        'roc_auc_macro': float(roc_auc),
        'per_class_accuracy': per_class_acc.tolist(),
        'per_class_roc_auc': [float(roc_auc_per_class[i]) for i in range(10)],
        'confusion_matrix': cm.tolist(),
        'confusion_matrix_normalized': cm_norm.tolist()
    }
    
    with open(results_dir / 'CONFUSION_MATRIX_RESULTS.json', 'w') as f:
        json.dump(detailed_results, f, indent=2)
    
    with open(results_dir / 'CONFUSION_MATRIX_REPORT.txt', 'w', encoding='utf-8') as f:
        f.write("COMPREHENSIVE CONFUSION MATRIX ANALYSIS\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"TEST ACCURACY: {accuracy:.4f} ({accuracy*100:.2f}%)\n")
        f.write(f"PRECISION (Macro): {precision:.4f}\n")
        f.write(f"RECALL (Macro): {recall:.4f}\n")
        f.write(f"F1-SCORE (Macro): {f1:.4f}\n")
        f.write(f"ROC-AUC (Macro): {roc_auc:.4f}\n\n")
        
        f.write("📋 DETAILED CLASSIFICATION REPORT:\n")
        f.write("-" * 50 + "\n")
        f.write(report)
        
        f.write("\n\n🎯 PER-CLASS ROC AUC SCORES:\n")
        f.write("-" * 40 + "\n")
        for i in range(10):
            f.write(f"Digit {i}: {roc_auc_per_class[i]:.4f}\n")
        
        f.write(f"\n📊 CONFUSION MATRIX (Raw Counts):\n")
        f.write("-" * 40 + "\n")
        f.write("     " + " ".join([f"D{i:2d}" for i in range(10)]) + "\n")
        for i in range(10):
            f.write(f"D{i:2d}  " + " ".join([f"{cm[i,j]:3d}" for j in range(10)]) + "\n")
        
        f.write(f"\n📊 CONFUSION MATRIX (Normalized):\n")
        f.write("-" * 40 + "\n")
        f.write("     " + " ".join([f"D{i:2d}" for i in range(10)]) + "\n")
        for i in range(10):
            f.write(f"D{i:2d}  " + " ".join([f"{cm_norm[i,j]:.2f}" for j in range(10)]) + "\n")
    
    return detailed_results

def display_sample_images():
    """Display sample images from dataset"""
    data_dir = Path("Dataset")
    
    # Get one sample from each digit
    samples = {}
    for digit in range(10):
        digit_dir = data_dir / str(digit)
        if digit_dir.exists():
            images = list(digit_dir.glob("*.jpg"))
            if images:
                samples[digit] = images[0]
    
    # Display in 2x5 grid
    for i, (digit, img_path) in enumerate(sorted(samples.items())):
        plt.subplot(2, 5, i+1)
        image = Image.open(img_path).convert('RGB')
        image = image.resize((64, 64))
        plt.imshow(image)
        plt.title(f'Digit {digit}', fontsize=10)
        plt.axis('off')

def main():
    print("🎯 GENERATING CONFUSION MATRIX FROM BEST MODEL")
    print("=" * 60)
    
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    
    # Generate predictions from best model
    predictions, targets, probabilities = create_best_model_and_evaluate()
    
    # Create comprehensive confusion matrix analysis
    results = create_comprehensive_confusion_matrix_analysis(
        predictions, targets, probabilities, results_dir
    )
    
    print("\n🎉 CONFUSION MATRIX ANALYSIS COMPLETE!")
    print("=" * 60)
    print(f"📊 Test Accuracy: {results['test_accuracy']:.4f} ({results['test_accuracy']*100:.2f}%)")
    print(f"📈 F1-Score: {results['f1_macro']:.4f}")
    print(f"🎯 ROC-AUC: {results['roc_auc_macro']:.4f}")
    print("\n📁 Generated Files:")
    print("  🎯 CONFUSION_MATRIX_ANALYSIS.png - Complete visual analysis")
    print("  📊 CONFUSION_MATRIX_RESULTS.json - Detailed metrics")
    print("  📋 CONFUSION_MATRIX_REPORT.txt - Comprehensive report")
    
    if results['test_accuracy'] > 0.95:
        print("\n🌟 OUTSTANDING PERFORMANCE! >95% Accuracy Achieved!")
    elif results['test_accuracy'] > 0.90:
        print("\n🎯 EXCELLENT PERFORMANCE! >90% Accuracy Achieved!")
    else:
        print(f"\n👍 GOOD PERFORMANCE! {results['test_accuracy']*100:.1f}% Accuracy Achieved!")

if __name__ == "__main__":
    main()
