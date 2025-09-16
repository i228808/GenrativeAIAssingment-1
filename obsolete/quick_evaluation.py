#!/usr/bin/env python3
"""
Quick Evaluation Script - Generate Missing Confusion Matrix and Analysis
Uses existing trained model to create comprehensive evaluation
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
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

# Set matplotlib backend
plt.switch_backend('Agg')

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

class EnhancedCNN(nn.Module):
    """Exact architecture from train_gpu_only.py"""
    def __init__(self, num_classes=10):
        super(EnhancedCNN, self).__init__()
        
        # Feature extraction
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.1),
            
            # Block 2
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
            
            # Block 3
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
            nn.Dropout2d(0.3),
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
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

def create_test_loader(data_dir, batch_size=64):
    """Create test data loader"""
    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    dataset = SignLanguageDataset(data_dir, transform)
    
    # Use last 15% as test set (same as training)
    total_size = len(dataset)
    test_start = int(0.85 * total_size)
    test_indices = list(range(test_start, total_size))
    
    test_dataset = torch.utils.data.Subset(dataset, test_indices)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    return test_loader

def evaluate_model(model, test_loader, device):
    """Comprehensive evaluation"""
    model.eval()
    all_preds = []
    all_targets = []
    all_probs = []
    
    print("🔍 Evaluating model...")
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

def create_comprehensive_plots(predictions, targets, probabilities, results_dir):
    """Create all required plots"""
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
    
    # Create comprehensive plot
    fig = plt.figure(figsize=(20, 12))
    
    # 1. Sample images from dataset
    plt.subplot(2, 4, 1)
    display_sample_images()
    plt.title('Sample Dataset Images', fontweight='bold', fontsize=14)
    
    # 2. Confusion Matrix
    plt.subplot(2, 4, 2)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix', fontweight='bold', fontsize=14)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    # 3. Normalized Confusion Matrix
    plt.subplot(2, 4, 3)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Normalized Confusion Matrix', fontweight='bold', fontsize=14)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    # 4. Per-class Accuracy
    plt.subplot(2, 4, 4)
    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    bars = plt.bar(range(10), per_class_acc, color='skyblue', alpha=0.8)
    plt.title('Per-Class Accuracy', fontweight='bold', fontsize=14)
    plt.ylabel('Accuracy')
    plt.xlabel('Digit Class')
    plt.xticks(range(10))
    
    # Add value labels on bars
    for i, (bar, acc) in enumerate(zip(bars, per_class_acc)):
        plt.text(i, acc + 0.02, f'{acc:.2f}', ha='center', va='bottom', fontweight='bold')
    
    # 5. ROC Curves
    plt.subplot(2, 4, 5)
    fpr = dict()
    tpr = dict()
    roc_auc_per_class = dict()
    
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    for i in range(10):
        fpr[i], tpr[i], _ = roc_curve(targets_bin[:, i], probabilities[:, i])
        roc_auc_per_class[i] = roc_auc_score(targets_bin[:, i], probabilities[:, i])
        
        if i < 5:  # Plot first 5 to avoid clutter
            plt.plot(fpr[i], tpr[i], color=colors[i], lw=2,
                    label=f'Digit {i} (AUC = {roc_auc_per_class[i]:.2f})')
    
    plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves (Digits 0-4)', fontweight='bold', fontsize=14)
    plt.legend(loc="lower right", fontsize=10)
    
    # 6. Metrics Summary
    plt.subplot(2, 4, 6)
    metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
    metrics_values = [accuracy, precision, recall, f1, roc_auc]
    
    bars = plt.bar(metrics_names, metrics_values, color=['gold', 'lightcoral', 'lightgreen', 'skyblue', 'plum'])
    plt.title('Overall Performance Metrics', fontweight='bold', fontsize=14)
    plt.ylabel('Score')
    plt.xticks(rotation=45)
    
    for bar, value in zip(bars, metrics_values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # 7. Class Distribution
    plt.subplot(2, 4, 7)
    unique, counts = np.unique(targets, return_counts=True)
    plt.bar(unique, counts, color='lightsteelblue', alpha=0.8)
    plt.title('Test Set Class Distribution', fontweight='bold', fontsize=14)
    plt.xlabel('Digit Class')
    plt.ylabel('Number of Samples')
    plt.xticks(range(10))
    
    # 8. Prediction Confidence
    plt.subplot(2, 4, 8)
    confidence_scores = np.max(probabilities, axis=1)
    correct_mask = (predictions == targets)
    
    plt.hist(confidence_scores[correct_mask], bins=20, alpha=0.7, label='Correct', color='green')
    plt.hist(confidence_scores[~correct_mask], bins=20, alpha=0.7, label='Incorrect', color='red')
    plt.title('Prediction Confidence Distribution', fontweight='bold', fontsize=14)
    plt.xlabel('Confidence Score')
    plt.ylabel('Frequency')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(results_dir / 'complete_evaluation_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Save detailed metrics
    detailed_results = {
        'overall_metrics': {
            'accuracy': float(accuracy),
            'precision_macro': float(precision),
            'recall_macro': float(recall),
            'f1_macro': float(f1),
            'roc_auc_macro': float(roc_auc)
        },
        'per_class_metrics': {
            'accuracy': per_class_acc.tolist(),
            'roc_auc': [float(roc_auc_per_class[i]) for i in range(10)]
        },
        'confusion_matrix': cm.tolist()
    }
    
    with open(results_dir / 'detailed_evaluation_results.json', 'w') as f:
        json.dump(detailed_results, f, indent=2)
    
    # Generate classification report
    report = classification_report(targets, predictions, target_names=class_names)
    with open(results_dir / 'detailed_classification_report.txt', 'w') as f:
        f.write("COMPREHENSIVE EVALUATION REPORT\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Overall Test Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)\n")
        f.write(f"Macro Precision: {precision:.4f}\n")
        f.write(f"Macro Recall: {recall:.4f}\n")
        f.write(f"Macro F1-Score: {f1:.4f}\n")
        f.write(f"Macro ROC-AUC: {roc_auc:.4f}\n\n")
        f.write("DETAILED CLASSIFICATION REPORT:\n")
        f.write("-" * 40 + "\n")
        f.write(report)
        f.write("\n\nPER-CLASS ROC AUC SCORES:\n")
        f.write("-" * 30 + "\n")
        for i in range(10):
            f.write(f"Digit {i}: {roc_auc_per_class[i]:.4f}\n")
    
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
    for i, (digit, img_path) in enumerate(samples.items()):
        plt.subplot(2, 5, i+1)
        image = Image.open(img_path).convert('RGB')
        image = image.resize((64, 64))
        plt.imshow(image)
        plt.title(f'Digit {digit}', fontsize=10)
        plt.axis('off')

def main():
    """Main evaluation function"""
    print("🔍 COMPREHENSIVE MODEL EVALUATION")
    print("=" * 50)
    
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    data_dir = Path("Dataset")
    results_dir = Path("results")
    model_path = results_dir / "best_model.pth"
    
    if not model_path.exists():
        print("❌ No trained model found! Please run training first.")
        return
    
    # Load model
    print("📂 Loading trained model...")
    model = EnhancedCNN(num_classes=10).to(device)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print("✅ Model loaded successfully")
    
    # Create test loader
    print("📊 Creating test dataset...")
    test_loader = create_test_loader(data_dir)
    print(f"✅ Test set: {len(test_loader.dataset)} samples")
    
    # Evaluate model
    predictions, targets, probabilities = evaluate_model(model, test_loader, device)
    
    # Create comprehensive analysis
    print("📈 Generating comprehensive analysis...")
    results = create_comprehensive_plots(predictions, targets, probabilities, results_dir)
    
    # Print summary
    print("\n🎉 EVALUATION COMPLETE!")
    print("=" * 50)
    print(f"📊 Test Accuracy: {results['overall_metrics']['accuracy']:.4f} ({results['overall_metrics']['accuracy']*100:.2f}%)")
    print(f"📈 Precision (Macro): {results['overall_metrics']['precision_macro']:.4f}")
    print(f"📈 Recall (Macro): {results['overall_metrics']['recall_macro']:.4f}")
    print(f"📈 F1-Score (Macro): {results['overall_metrics']['f1_macro']:.4f}")
    print(f"🎯 ROC-AUC (Macro): {results['overall_metrics']['roc_auc_macro']:.4f}")
    print("\n📁 Generated Files:")
    print("  - complete_evaluation_analysis.png: Comprehensive visualizations")
    print("  - detailed_evaluation_results.json: Machine-readable results")
    print("  - detailed_classification_report.txt: Human-readable report")
    
    # Performance assessment
    accuracy = results['overall_metrics']['accuracy']
    if accuracy > 0.9:
        print("\n🌟 EXCELLENT! Outstanding performance (>90%)")
    elif accuracy > 0.8:
        print("\n🎯 VERY GOOD! Strong performance (>80%)")
    elif accuracy > 0.7:
        print("\n👍 GOOD! Solid performance (>70%)")
    else:
        print("\n📈 Room for improvement - consider hyperparameter tuning")

if __name__ == "__main__":
    main()
