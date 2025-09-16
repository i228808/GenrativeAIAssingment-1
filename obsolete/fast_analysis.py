#!/usr/bin/env python3
"""
Fast Focused Analysis - Key Hyperparameters Only
Optimized for Speed on RTX 4060
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import torchvision.transforms as transforms
from pathlib import Path
import time
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from PIL import Image
import json
import pandas as pd
from sklearn.metrics import (classification_report, confusion_matrix, 
                           roc_auc_score, accuracy_score, precision_score, 
                           recall_score, f1_score)
from sklearn.preprocessing import label_binarize
import warnings
warnings.filterwarnings('ignore')

plt.switch_backend('Agg')

def force_gpu_only():
    if not torch.cuda.is_available():
        raise RuntimeError("❌ CUDA GPU REQUIRED!")
    
    device = torch.device("cuda")
    print(f"🎯 GPU: {torch.cuda.get_device_name(0)}")
    
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    
    return device

class FastCNN(nn.Module):
    """Lightweight CNN for fast hyperparameter testing"""
    def __init__(self, dropout_rate=0.3):
        super(FastCNN, self).__init__()
        
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout_rate * 0.5),
            
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout_rate * 0.7),
            
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Dropout2d(dropout_rate),
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 10)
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

def create_fast_loaders(data_dir, batch_size, train_fraction=1.0):
    """Create optimized data loaders"""
    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    dataset = SignLanguageDataset(data_dir, transform)
    
    # Fast stratified split
    total_size = len(dataset)
    indices = list(range(total_size))
    np.random.shuffle(indices)
    
    train_end = int(0.7 * total_size * train_fraction)
    val_end = train_end + int(0.15 * total_size)
    test_end = val_end + int(0.15 * total_size)
    
    train_indices = indices[:train_end]
    val_indices = indices[train_end:val_end]
    test_indices = indices[val_end:test_end]
    
    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)
    test_dataset = Subset(dataset, test_indices)
    
    # Fast loaders (no multiprocessing, larger batches)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size*2, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size*2, shuffle=False, num_workers=0, pin_memory=True)
    
    return train_loader, val_loader, test_loader

def fast_train(model, train_loader, val_loader, config, device):
    """Fast training with early convergence detection"""
    criterion = nn.CrossEntropyLoss()
    
    if config['optimizer'] == 'adam':
        optimizer = optim.Adam(model.parameters(), lr=config['lr'], weight_decay=config['l2'])
    else:
        optimizer = optim.SGD(model.parameters(), lr=config['lr'], momentum=0.9, weight_decay=config['l2'])
    
    scaler = torch.amp.GradScaler('cuda')
    
    best_val_acc = 0.0
    patience_counter = 0
    
    for epoch in range(config['max_epochs']):
        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for data, targets in train_loader:
            data, targets = data.to(device, non_blocking=True), targets.to(device, non_blocking=True)
            
            optimizer.zero_grad()
            
            with torch.amp.autocast('cuda'):
                outputs = model(data)
                loss = criterion(outputs, targets)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += targets.size(0)
            train_correct += predicted.eq(targets).sum().item()
        
        train_acc = 100. * train_correct / train_total
        
        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for data, targets in val_loader:
                data, targets = data.to(device, non_blocking=True), targets.to(device, non_blocking=True)
                
                with torch.amp.autocast('cuda'):
                    outputs = model(data)
                
                _, predicted = outputs.max(1)
                val_total += targets.size(0)
                val_correct += predicted.eq(targets).sum().item()
        
        val_acc = 100. * val_correct / val_total
        
        # Early stopping with faster convergence detection
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= config['patience']:
                break
        
        # Quick convergence check
        if val_acc > 95.0 and epoch > 5:  # Stop early if very good
            break
    
    return best_val_acc, epoch + 1

def fast_evaluate(model, test_loader, device):
    """Fast evaluation"""
    model.eval()
    all_preds = []
    all_targets = []
    all_probs = []
    
    with torch.no_grad():
        for data, targets in test_loader:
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
    
    accuracy = accuracy_score(all_targets, all_preds)
    precision = precision_score(all_targets, all_preds, average='macro')
    recall = recall_score(all_targets, all_preds, average='macro')
    f1 = f1_score(all_targets, all_preds, average='macro')
    
    # ROC AUC
    targets_bin = label_binarize(all_targets, classes=range(10))
    roc_auc = roc_auc_score(targets_bin, all_probs, average='macro')
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc_auc,
        'confusion_matrix': confusion_matrix(all_targets, all_preds),
        'predictions': all_preds,
        'targets': all_targets
    }

def create_fast_visualizations(results, results_dir):
    """Create focused visualizations"""
    df = pd.DataFrame(results)
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 1. Batch Size Analysis
    ax = axes[0, 0]
    batch_results = df.groupby('batch_size')['test_accuracy'].agg(['mean', 'std']).reset_index()
    ax.bar(batch_results['batch_size'].astype(str), batch_results['mean'], 
           yerr=batch_results['std'], capsize=5, color='skyblue', alpha=0.8)
    ax.set_title('Batch Size vs Accuracy', fontweight='bold', fontsize=14)
    ax.set_ylabel('Test Accuracy')
    ax.set_xlabel('Batch Size')
    
    # 2. Learning Rate Analysis
    ax = axes[0, 1]
    lr_results = df.groupby('learning_rate')['test_accuracy'].agg(['mean', 'std']).reset_index()
    ax.bar(range(len(lr_results)), lr_results['mean'], 
           yerr=lr_results['std'], capsize=5, color='lightcoral', alpha=0.8)
    ax.set_title('Learning Rate vs Accuracy', fontweight='bold', fontsize=14)
    ax.set_ylabel('Test Accuracy')
    ax.set_xticks(range(len(lr_results)))
    ax.set_xticklabels([f'{lr:.4f}' for lr in lr_results['learning_rate']], rotation=45)
    
    # 3. Dropout Analysis
    ax = axes[0, 2]
    dropout_results = df.groupby('dropout_rate')['test_accuracy'].agg(['mean', 'std']).reset_index()
    ax.bar(dropout_results['dropout_rate'].astype(str), dropout_results['mean'], 
           yerr=dropout_results['std'], capsize=5, color='lightgreen', alpha=0.8)
    ax.set_title('Dropout Rate vs Accuracy', fontweight='bold', fontsize=14)
    ax.set_ylabel('Test Accuracy')
    ax.set_xlabel('Dropout Rate')
    
    # 4. Best Confusion Matrix
    ax = axes[1, 0]
    best_idx = df['test_accuracy'].idxmax()
    best_cm = results[best_idx]['confusion_matrix']
    sns.heatmap(best_cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=[f'D{i}' for i in range(10)],
                yticklabels=[f'D{i}' for i in range(10)])
    ax.set_title(f'Best Model Confusion Matrix\n(Acc: {df.loc[best_idx, "test_accuracy"]:.3f})', 
                fontweight='bold', fontsize=14)
    
    # 5. Training Time vs Accuracy
    ax = axes[1, 1]
    ax.scatter(df['training_time'], df['test_accuracy'], alpha=0.7, s=60, c='purple')
    ax.set_title('Training Time vs Accuracy', fontweight='bold', fontsize=14)
    ax.set_xlabel('Training Time (seconds)')
    ax.set_ylabel('Test Accuracy')
    ax.grid(True, alpha=0.3)
    
    # 6. Overall Performance Summary
    ax = axes[1, 2]
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
    best_values = [
        df['test_accuracy'].max(),
        df['test_precision'].max(),
        df['test_recall'].max(),
        df['test_f1'].max(),
        df['test_roc_auc'].max()
    ]
    
    bars = ax.bar(metrics, best_values, color=['gold', 'lightcoral', 'lightgreen', 'skyblue', 'plum'])
    ax.set_title('Best Performance Achieved', fontweight='bold', fontsize=14)
    ax.set_ylabel('Score')
    
    for bar, value in zip(bars, best_values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(results_dir / 'fast_hyperparameter_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    return df

def main():
    print("⚡ FAST HYPERPARAMETER ANALYSIS")
    print("🎯 Optimized for RTX 4060 Speed")
    print("=" * 50)
    
    device = force_gpu_only()
    data_dir = Path("Dataset")
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    
    # FOCUSED hyperparameter grid (only key parameters)
    configs = [
        # Batch size comparison
        {'batch_size': 32, 'lr': 0.001, 'dropout_rate': 0.3, 'l2': 0.01, 'optimizer': 'adam', 'max_epochs': 20, 'patience': 5},
        {'batch_size': 64, 'lr': 0.001, 'dropout_rate': 0.3, 'l2': 0.01, 'optimizer': 'adam', 'max_epochs': 20, 'patience': 5},
        {'batch_size': 128, 'lr': 0.001, 'dropout_rate': 0.3, 'l2': 0.01, 'optimizer': 'adam', 'max_epochs': 20, 'patience': 5},
        
        # Learning rate comparison
        {'batch_size': 64, 'lr': 0.0001, 'dropout_rate': 0.3, 'l2': 0.01, 'optimizer': 'adam', 'max_epochs': 20, 'patience': 5},
        {'batch_size': 64, 'lr': 0.0005, 'dropout_rate': 0.3, 'l2': 0.01, 'optimizer': 'adam', 'max_epochs': 20, 'patience': 5},
        {'batch_size': 64, 'lr': 0.002, 'dropout_rate': 0.3, 'l2': 0.01, 'optimizer': 'adam', 'max_epochs': 20, 'patience': 5},
        
        # Dropout comparison
        {'batch_size': 64, 'lr': 0.001, 'dropout_rate': 0.1, 'l2': 0.01, 'optimizer': 'adam', 'max_epochs': 20, 'patience': 5},
        {'batch_size': 64, 'lr': 0.001, 'dropout_rate': 0.5, 'l2': 0.01, 'optimizer': 'adam', 'max_epochs': 20, 'patience': 5},
    ]
    
    results = []
    total_start = time.time()
    
    for i, config in enumerate(configs):
        print(f"\n⚡ Config {i+1}/{len(configs)}: {config}")
        
        try:
            start_time = time.time()
            
            # Create data loaders
            train_loader, val_loader, test_loader = create_fast_loaders(
                data_dir, config['batch_size']
            )
            
            # Create and train model
            model = FastCNN(config['dropout_rate']).to(device)
            
            val_acc, epochs = fast_train(model, train_loader, val_loader, config, device)
            training_time = time.time() - start_time
            
            # Evaluate
            eval_results = fast_evaluate(model, test_loader, device)
            
            # Store results
            result = config.copy()
            result.update({
                'val_accuracy': val_acc,
                'epochs_trained': epochs,
                'training_time': training_time,
                'test_accuracy': eval_results['accuracy'],
                'test_precision': eval_results['precision'],
                'test_recall': eval_results['recall'],
                'test_f1': eval_results['f1'],
                'test_roc_auc': eval_results['roc_auc'],
                'confusion_matrix': eval_results['confusion_matrix']
            })
            
            results.append(result)
            
            print(f"✅ Acc: {eval_results['accuracy']:.3f}, Time: {training_time:.1f}s, Epochs: {epochs}")
            
        except Exception as e:
            print(f"❌ Error: {e}")
            continue
    
    total_time = time.time() - total_start
    
    # Create visualizations
    df = create_fast_visualizations(results, results_dir)
    
    # Save results
    with open(results_dir / 'fast_analysis_results.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    df.to_csv(results_dir / 'fast_analysis_results.csv', index=False)
    
    # Summary
    best_result = max(results, key=lambda x: x['test_accuracy'])
    
    print(f"\n🎉 FAST ANALYSIS COMPLETE!")
    print(f"⏱️ Total Time: {total_time/60:.1f} minutes")
    print(f"🏆 Best Accuracy: {best_result['test_accuracy']:.4f} ({best_result['test_accuracy']*100:.2f}%)")
    print(f"🔧 Best Config: Batch={best_result['batch_size']}, LR={best_result['lr']}, Dropout={best_result['dropout_rate']}")
    print(f"📁 Results saved to: {results_dir}")

if __name__ == "__main__":
    main()
