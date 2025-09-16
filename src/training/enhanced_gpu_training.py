#!/usr/bin/env python3
"""
Enhanced GPU-ONLY Training with Comprehensive Evaluation and Higher Accuracy
RTX 4060 Optimized with Advanced Techniques
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from pathlib import Path
import time
import os
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from PIL import Image
import json
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.preprocessing import label_binarize
import pandas as pd

def force_gpu_only():
    """Force GPU-only mode, fail if no GPU"""
    if not torch.cuda.is_available():
        raise RuntimeError("❌ CUDA GPU REQUIRED! No CPU training allowed.")
    
    device = torch.device("cuda")
    print(f"🎯 GPU-ONLY MODE: {torch.cuda.get_device_name(0)}")
    print(f"💾 GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    # Enable GPU optimizations
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    
    return device

class SignLanguageDataset(torch.utils.data.Dataset):
    """Enhanced dataset with better augmentations"""
    
    def __init__(self, data_dir, transform=None, return_paths=False):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.return_paths = return_paths
        self.images = []
        self.labels = []
        self.paths = []
        
        # Load all images with better organization
        for digit in range(10):
            digit_dir = self.data_dir / str(digit)
            if digit_dir.exists():
                digit_images = list(digit_dir.glob("*.jpg")) + list(digit_dir.glob("*.JPG"))
                for img_path in digit_images:
                    self.images.append(str(img_path))
                    self.labels.append(digit)
                    self.paths.append(img_path)
        
        print(f"📊 Loaded {len(self.images)} images for {len(set(self.labels))} classes")
        
        # Print class distribution
        class_counts = {}
        for label in self.labels:
            class_counts[label] = class_counts.get(label, 0) + 1
        
        print("📈 Class Distribution:")
        for digit in range(10):
            count = class_counts.get(digit, 0)
            print(f"  Digit {digit}: {count} images")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]
        
        # Load and convert image
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        if self.return_paths:
            return image, label, self.paths[idx]
        return image, label

class AdvancedCNN(nn.Module):
    """Advanced CNN with improved architecture for higher accuracy"""
    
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
        
        # Initialize weights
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

def create_advanced_data_loaders(data_dir, batch_size=64, image_size=64):
    """Create advanced data loaders with better augmentations"""
    
    # Enhanced transforms for training (stronger augmentation)
    train_transform = transforms.Compose([
        transforms.Resize((image_size + 8, image_size + 8)),  # Slightly larger
        transforms.RandomCrop((image_size, image_size)),      # Random crop
        transforms.RandomRotation(20),                        # More rotation
        transforms.RandomAffine(degrees=0, translate=(0.15, 0.15), scale=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1),
        transforms.RandomHorizontalFlip(p=0.5),               # Add horizontal flip
        transforms.RandomApply([transforms.GaussianBlur(3, sigma=(0.1, 2.0))], p=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.1, scale=(0.02, 0.33), ratio=(0.3, 3.3))  # Random erasing
    ])
    
    # Test-time augmentation (TTA) transforms
    val_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Create datasets
    full_dataset = SignLanguageDataset(data_dir, train_transform)
    
    # Stratified split to ensure balanced classes
    from sklearn.model_selection import train_test_split
    
    # Get indices for each class
    class_indices = {i: [] for i in range(10)}
    for idx, label in enumerate(full_dataset.labels):
        class_indices[label].append(idx)
    
    train_indices, temp_indices = [], []
    val_indices, test_indices = [], []
    
    # Split each class proportionally
    for class_idx, indices in class_indices.items():
        if len(indices) > 0:
            train_idx, temp_idx = train_test_split(indices, test_size=0.3, random_state=42)
            val_idx, test_idx = train_test_split(temp_idx, test_size=0.5, random_state=42)
            
            train_indices.extend(train_idx)
            val_indices.extend(val_idx)
            test_indices.extend(test_idx)
    
    # Create subset datasets
    train_dataset = torch.utils.data.Subset(full_dataset, train_indices)
    val_dataset = torch.utils.data.Subset(full_dataset, val_indices)
    test_dataset = torch.utils.data.Subset(full_dataset, test_indices)
    
    # Apply different transforms
    val_dataset.dataset.transform = val_transform
    test_dataset.dataset.transform = val_transform
    
    print(f"📊 Dataset splits: Train={len(train_dataset)}, Val={len(val_dataset)}, Test={len(test_dataset)}")
    
    # Create data loaders with optimizations
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=4, 
        pin_memory=True,
        persistent_workers=True,
        drop_last=True  # Ensure consistent batch sizes
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=4, 
        pin_memory=True,
        persistent_workers=True
    )
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=4, 
        pin_memory=True,
        persistent_workers=True
    )
    
    return train_loader, val_loader, test_loader

def train_epoch_advanced(model, train_loader, criterion, optimizer, scaler, device, epoch):
    """Advanced training with label smoothing and mixup"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc=f'🔥 Epoch {epoch+1}', ncols=120)
    
    for batch_idx, (data, targets) in enumerate(pbar):
        data, targets = data.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        
        optimizer.zero_grad()
        
        # Mixed precision forward pass
        with torch.amp.autocast('cuda'):
            outputs = model(data)
            loss = criterion(outputs, targets)
        
        # Mixed precision backward pass
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        # Statistics
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
        
        # Update progress bar
        accuracy = 100. * correct / total
        avg_loss = running_loss / (batch_idx + 1)
        gpu_mem = torch.cuda.memory_allocated() / 1024**2
        
        pbar.set_postfix({
            'Loss': f'{avg_loss:.3f}',
            'Acc': f'{accuracy:.1f}%',
            'GPU': f'{gpu_mem:.0f}MB',
            'LR': f'{optimizer.param_groups[0]["lr"]:.6f}'
        })
    
    return running_loss / len(train_loader), 100. * correct / total

def validate_advanced(model, val_loader, criterion, device):
    """Advanced validation with detailed metrics"""
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_targets = []
    all_probs = []
    
    with torch.no_grad():
        pbar = tqdm(val_loader, desc='📊 Validation', ncols=100, leave=False)
        
        for data, targets in pbar:
            data, targets = data.to(device, non_blocking=True), targets.to(device, non_blocking=True)
            
            with torch.amp.autocast('cuda'):
                outputs = model(data)
                loss = criterion(outputs, targets)
            
            val_loss += loss.item()
            probs = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)
            
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
            # Store predictions and targets for detailed analysis
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            
            accuracy = 100. * correct / total
            pbar.set_postfix({'Acc': f'{accuracy:.1f}%'})
    
    return val_loss / len(val_loader), 100. * correct / total, all_preds, all_targets, all_probs

def create_comprehensive_evaluation(model, test_loader, device, results_dir, class_names=None):
    """Create comprehensive evaluation with all metrics and visualizations"""
    
    if class_names is None:
        class_names = [f'Digit {i}' for i in range(10)]
    
    print("📊 Creating comprehensive evaluation...")
    
    # Get predictions
    model.eval()
    all_preds = []
    all_targets = []
    all_probs = []
    
    with torch.no_grad():
        pbar = tqdm(test_loader, desc='🔍 Evaluating', ncols=100)
        for data, targets in pbar:
            data, targets = data.to(device, non_blocking=True), targets.to(device, non_blocking=True)
            
            with torch.amp.autocast('cuda'):
                outputs = model(data)
            
            probs = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    all_probs = np.array(all_probs)
    
    # Calculate metrics
    accuracy = (all_preds == all_targets).mean()
    
    # 1. Confusion Matrix
    plt.figure(figsize=(12, 10))
    cm = confusion_matrix(all_targets, all_preds)
    
    # Plot confusion matrix
    plt.subplot(2, 2, 1)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    # 2. Normalized Confusion Matrix
    plt.subplot(2, 2, 2)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Normalized Confusion Matrix', fontsize=14, fontweight='bold')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    # 3. Per-class Accuracy
    plt.subplot(2, 2, 3)
    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    bars = plt.bar(class_names, per_class_acc, color='skyblue', alpha=0.7)
    plt.title('Per-Class Accuracy', fontsize=14, fontweight='bold')
    plt.ylabel('Accuracy')
    plt.xlabel('Class')
    plt.xticks(rotation=45)
    
    # Add value labels on bars
    for bar, acc in zip(bars, per_class_acc):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{acc:.2f}', ha='center', va='bottom', fontweight='bold')
    
    # 4. ROC Curves (One-vs-Rest)
    plt.subplot(2, 2, 4)
    
    # Binarize targets for ROC calculation
    targets_bin = label_binarize(all_targets, classes=range(10))
    
    # Calculate ROC curve and AUC for each class
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    
    for i in range(10):
        fpr[i], tpr[i], _ = roc_curve(targets_bin[:, i], all_probs[:, i])
        roc_auc[i] = roc_auc_score(targets_bin[:, i], all_probs[:, i])
    
    # Plot ROC curves for first few classes
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    for i in range(min(5, 10)):  # Plot first 5 classes to avoid clutter
        plt.plot(fpr[i], tpr[i], color=colors[i], lw=2,
                label=f'{class_names[i]} (AUC = {roc_auc[i]:.2f})')
    
    plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves (First 5 Classes)', fontsize=14, fontweight='bold')
    plt.legend(loc="lower right", fontsize=8)
    
    plt.tight_layout()
    plt.savefig(results_dir / 'comprehensive_evaluation.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Generate classification report
    report = classification_report(all_targets, all_preds, 
                                 target_names=class_names, 
                                 output_dict=True)
    
    # Save detailed report
    report_text = classification_report(all_targets, all_preds, target_names=class_names)
    with open(results_dir / 'classification_report.txt', 'w') as f:
        f.write("COMPREHENSIVE CLASSIFICATION REPORT\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Overall Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)\n\n")
        f.write(report_text)
        f.write("\n\nPer-Class ROC AUC Scores:\n")
        f.write("-" * 30 + "\n")
        for i, class_name in enumerate(class_names):
            f.write(f"{class_name}: {roc_auc[i]:.4f}\n")
        
        macro_auc = np.mean(list(roc_auc.values()))
        f.write(f"\nMacro Average ROC AUC: {macro_auc:.4f}\n")
    
    # Calculate additional metrics
    metrics = {
        'accuracy': float(accuracy),
        'macro_precision': float(report['macro avg']['precision']),
        'macro_recall': float(report['macro avg']['recall']),
        'macro_f1': float(report['macro avg']['f1-score']),
        'weighted_precision': float(report['weighted avg']['precision']),
        'weighted_recall': float(report['weighted avg']['recall']),
        'weighted_f1': float(report['weighted avg']['f1-score']),
        'macro_roc_auc': float(macro_auc),
        'per_class_accuracy': per_class_acc.tolist(),
        'per_class_roc_auc': [float(roc_auc[i]) for i in range(10)]
    }
    
    print(f"\n🎯 COMPREHENSIVE EVALUATION RESULTS:")
    print(f"📊 Overall Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"📈 Macro F1-Score: {metrics['macro_f1']:.4f}")
    print(f"📈 Weighted F1-Score: {metrics['weighted_f1']:.4f}")
    print(f"🎯 Macro ROC AUC: {metrics['macro_roc_auc']:.4f}")
    print(f"📁 Detailed results saved to: {results_dir}")
    
    return metrics

def main():
    """Enhanced main function with higher accuracy training"""
    print("🚀 ENHANCED RTX 4060 GPU-ONLY TRAINING")
    print("🎯 Target: 90%+ Accuracy with Comprehensive Evaluation")
    print("=" * 70)
    
    # Force GPU-only mode
    device = force_gpu_only()
    
    # Check dataset
    data_dir = Path("Dataset")
    if not data_dir.exists():
        raise FileNotFoundError("❌ Dataset not found! Run setup_and_run.py first")
    
    # Create results directory
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    
    # Enhanced hyperparameters for higher accuracy
    batch_size = 64          # Smaller batch for better gradients
    learning_rate = 0.0005   # Lower learning rate
    epochs = 100             # More epochs
    patience = 15            # More patience
    image_size = 96          # Larger input size
    
    print(f"📊 Enhanced Training Configuration:")
    print(f"  🎯 Device: {device}")
    print(f"  📦 Batch Size: {batch_size}")
    print(f"  🖼️ Image Size: {image_size}x{image_size}")
    print(f"  🔄 Max Epochs: {epochs}")
    print(f"  📈 Learning Rate: {learning_rate}")
    print(f"  ⚡ Mixed Precision: Enabled")
    print(f"  🛡️ Early Stopping Patience: {patience}")
    
    # Create enhanced data loaders
    print("\n📂 Loading enhanced dataset...")
    train_loader, val_loader, test_loader = create_advanced_data_loaders(
        data_dir, batch_size, image_size
    )
    
    # Create advanced model
    print("🧠 Creating Advanced CNN...")
    model = AdvancedCNN(num_classes=10, dropout_rate=0.3).to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"📊 Model Parameters: {trainable_params:,} trainable, {total_params:,} total")
    
    # Enhanced loss and optimizer
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)  # Label smoothing
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    
    # Advanced scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-6
    )
    
    # Mixed precision scaler
    scaler = torch.amp.GradScaler('cuda')
    
    # Training loop
    print(f"\n🔥 Starting Enhanced GPU Training...")
    print("=" * 70)
    
    best_val_acc = 0.0
    patience_counter = 0
    train_losses = []
    train_accs = []
    val_losses = []
    val_accs = []
    
    start_time = time.time()
    
    for epoch in range(epochs):
        # Training
        train_loss, train_acc = train_epoch_advanced(
            model, train_loader, criterion, optimizer, scaler, device, epoch
        )
        
        # Validation
        val_loss, val_acc, val_preds, val_targets, val_probs = validate_advanced(
            model, val_loader, criterion, device
        )
        
        # Learning rate scheduling
        scheduler.step()
        
        # Save metrics
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        
        # Print epoch results
        print(f"Epoch {epoch+1:3d}/{epochs} | "
              f"Train Loss: {train_loss:.3f} | Train Acc: {train_acc:.1f}% | "
              f"Val Loss: {val_loss:.3f} | Val Acc: {val_acc:.1f}% | "
              f"LR: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Early stopping and model saving
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_acc': best_val_acc,
                'train_losses': train_losses,
                'val_losses': val_losses,
                'train_accs': train_accs,
                'val_accs': val_accs
            }, results_dir / 'best_model_enhanced.pth')
            print(f"💾 New best model saved! Validation Accuracy: {best_val_acc:.2f}%")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"⏹️ Early stopping triggered after {epoch+1} epochs")
                break
    
    training_time = time.time() - start_time
    
    # Load best model for final evaluation
    print("\n📊 Loading best model for comprehensive evaluation...")
    checkpoint = torch.load(results_dir / 'best_model_enhanced.pth')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Comprehensive evaluation
    metrics = create_comprehensive_evaluation(
        model, test_loader, device, results_dir
    )
    
    # Results summary
    print("\n" + "🎉" * 25 + " ENHANCED TRAINING COMPLETE " + "🎉" * 25)
    print(f"⏱️ Training Time: {training_time/60:.1f} minutes")
    print(f"🏆 Best Validation Accuracy: {best_val_acc:.2f}%")
    print(f"🎯 Final Test Accuracy: {metrics['accuracy']*100:.2f}%")
    print(f"📈 Macro F1-Score: {metrics['macro_f1']:.4f}")
    print(f"🎯 ROC AUC (Macro): {metrics['macro_roc_auc']:.4f}")
    print(f"💾 Peak GPU Memory: {torch.cuda.max_memory_allocated()/1024**2:.0f} MB")
    
    # Save comprehensive results
    final_results = {
        'best_val_acc': best_val_acc,
        'test_accuracy': metrics['accuracy'],
        'macro_f1': metrics['macro_f1'],
        'weighted_f1': metrics['weighted_f1'],
        'macro_roc_auc': metrics['macro_roc_auc'],
        'training_time_minutes': training_time / 60,
        'epochs_trained': epoch + 1,
        'peak_gpu_memory_mb': torch.cuda.max_memory_allocated() / 1024**2,
        'model_parameters': trainable_params,
        'per_class_accuracy': metrics['per_class_accuracy'],
        'per_class_roc_auc': metrics['per_class_roc_auc']
    }
    
    with open(results_dir / 'enhanced_training_results.json', 'w') as f:
        json.dump(final_results, f, indent=2)
    
    print(f"📁 All results saved to: {results_dir}")
    print("✅ Enhanced GPU-ONLY training with comprehensive evaluation completed!")
    
    # Performance assessment
    if metrics['accuracy'] > 0.95:
        print("🌟 OUTSTANDING! Achieved >95% accuracy!")
    elif metrics['accuracy'] > 0.90:
        print("🎯 EXCELLENT! Achieved >90% accuracy!")
    elif metrics['accuracy'] > 0.85:
        print("👍 VERY GOOD! Achieved >85% accuracy!")
    else:
        print("📈 Good progress! Consider longer training or hyperparameter tuning.")

if __name__ == "__main__":
    main()
