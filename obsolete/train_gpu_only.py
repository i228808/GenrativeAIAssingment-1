#!/usr/bin/env python3
"""
GPU-ONLY Sign Language Digits Training for RTX 4060
NO CPU FALLBACK - GPU REQUIRED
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
import numpy as np
from PIL import Image
import json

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
    """Custom dataset for sign language digits"""
    
    def __init__(self, data_dir, transform=None):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.images = []
        self.labels = []
        
        # Load all images
        for digit in range(10):
            digit_dir = self.data_dir / str(digit)
            if digit_dir.exists():
                for img_path in digit_dir.glob("*.jpg"):
                    self.images.append(str(img_path))
                    self.labels.append(digit)
        
        print(f"📊 Loaded {len(self.images)} images for {len(set(self.labels))} classes")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]
        
        # Load and convert image
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

class EnhancedCNN(nn.Module):
    """Enhanced CNN for RTX 4060"""
    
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
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.2),
            
            # Block 3
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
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

def create_data_loaders(data_dir, batch_size=64):
    """Create GPU-optimized data loaders"""
    
    # Transforms for training (with augmentation)
    train_transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.RandomRotation(15),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Transforms for validation/test (no augmentation)
    val_transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Create datasets
    full_dataset = SignLanguageDataset(data_dir, train_transform)
    
    # Split dataset
    total_size = len(full_dataset)
    train_size = int(0.7 * total_size)
    val_size = int(0.15 * total_size)
    test_size = total_size - train_size - val_size
    
    train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    # Update validation and test datasets with appropriate transforms
    val_dataset.dataset.transform = val_transform
    test_dataset.dataset.transform = val_transform
    
    # Create data loaders with GPU optimization
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=4, 
        pin_memory=True,
        persistent_workers=True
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

def train_epoch(model, train_loader, criterion, optimizer, scaler, device, epoch):
    """Train one epoch with mixed precision"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc=f'🔥 Epoch {epoch+1}', ncols=100)
    
    for batch_idx, (data, targets) in enumerate(pbar):
        # Move to GPU
        data, targets = data.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        
        optimizer.zero_grad()
        
        # Mixed precision forward pass
        with torch.cuda.amp.autocast():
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
            'GPU': f'{gpu_mem:.0f}MB'
        })
    
    return running_loss / len(train_loader), 100. * correct / total

def validate(model, val_loader, criterion, device):
    """Validate model"""
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        pbar = tqdm(val_loader, desc='📊 Validation', ncols=100, leave=False)
        
        for data, targets in pbar:
            data, targets = data.to(device, non_blocking=True), targets.to(device, non_blocking=True)
            
            with torch.cuda.amp.autocast():
                outputs = model(data)
                loss = criterion(outputs, targets)
            
            val_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
            accuracy = 100. * correct / total
            pbar.set_postfix({'Acc': f'{accuracy:.1f}%'})
    
    return val_loss / len(val_loader), 100. * correct / total

def main():
    """Main GPU-only training function"""
    print("🚀 RTX 4060 GPU-ONLY TRAINING")
    print("=" * 60)
    
    # Force GPU-only mode
    device = force_gpu_only()
    
    # Check dataset
    data_dir = Path("Dataset")
    if not data_dir.exists():
        raise FileNotFoundError("❌ Dataset not found! Run setup_and_run.py first")
    
    # Create results directory
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    
    # Hyperparameters optimized for RTX 4060
    batch_size = 128  # Large batch size for GPU
    learning_rate = 0.001
    epochs = 50
    patience = 10
    
    print(f"📊 Training Configuration:")
    print(f"  🎯 Device: {device}")
    print(f"  📦 Batch Size: {batch_size}")
    print(f"  🔄 Epochs: {epochs}")
    print(f"  📈 Learning Rate: {learning_rate}")
    print(f"  ⚡ Mixed Precision: Enabled")
    
    # Create data loaders
    print("\n📂 Loading dataset...")
    train_loader, val_loader, test_loader = create_data_loaders(data_dir, batch_size)
    
    # Create model
    print("🧠 Creating Enhanced CNN...")
    model = EnhancedCNN(num_classes=10).to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"📊 Model Parameters: {trainable_params:,} trainable, {total_params:,} total")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5, verbose=True)
    
    # Mixed precision scaler
    scaler = torch.cuda.amp.GradScaler()
    
    # Training loop
    print(f"\n🔥 Starting GPU Training...")
    print("=" * 60)
    
    best_val_acc = 0.0
    patience_counter = 0
    train_losses = []
    train_accs = []
    val_losses = []
    val_accs = []
    
    start_time = time.time()
    
    for epoch in range(epochs):
        # Training
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, scaler, device, epoch)
        
        # Validation
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        # Learning rate scheduling
        scheduler.step(val_loss)
        
        # Save metrics
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        
        # Print epoch results
        print(f"Epoch {epoch+1:2d}/{epochs} | "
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
            }, results_dir / 'best_model.pth')
            print(f"💾 New best model saved! Validation Accuracy: {best_val_acc:.2f}%")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"⏹️ Early stopping triggered after {epoch+1} epochs")
                break
    
    training_time = time.time() - start_time
    
    # Final evaluation on test set
    print("\n📊 Final Test Evaluation...")
    checkpoint = torch.load(results_dir / 'best_model.pth')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    test_loss, test_acc = validate(model, test_loader, criterion, device)
    
    # Results summary
    print("\n" + "🎉" * 20 + " TRAINING COMPLETE " + "🎉" * 20)
    print(f"⏱️ Training Time: {training_time/60:.1f} minutes")
    print(f"🏆 Best Validation Accuracy: {best_val_acc:.2f}%")
    print(f"🎯 Final Test Accuracy: {test_acc:.2f}%")
    print(f"💾 Peak GPU Memory: {torch.cuda.max_memory_allocated()/1024**2:.0f} MB")
    print(f"🚀 Average Speed: {len(train_loader.dataset) * (epoch+1) / training_time:.0f} samples/second")
    
    # Save final results
    results = {
        'best_val_acc': best_val_acc,
        'test_acc': test_acc,
        'training_time': training_time,
        'epochs_trained': epoch + 1,
        'peak_gpu_memory_mb': torch.cuda.max_memory_allocated() / 1024**2
    }
    
    with open(results_dir / 'training_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"📁 Results saved to: {results_dir}")
    print("✅ GPU-ONLY training completed successfully!")

if __name__ == "__main__":
    main()
