#!/usr/bin/env python3
"""
Simple GPU training test for RTX 4060
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import time
from tqdm import tqdm

def test_gpu_training():
    """Test basic GPU training functionality"""
    print("🚀 RTX 4060 GPU Training Test")
    print("=" * 50)
    
    # Check GPU
    if not torch.cuda.is_available():
        print("❌ CUDA not available!")
        return False
        
    device = torch.device("cuda")
    print(f"✅ Using device: {torch.cuda.get_device_name(0)}")
    print(f"📊 GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    # Create simple model
    class SimpleCNN(nn.Module):
        def __init__(self):
            super(SimpleCNN, self).__init__()
            self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
            self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
            self.pool = nn.MaxPool2d(2, 2)
            self.fc1 = nn.Linear(64 * 16 * 16, 128)
            self.fc2 = nn.Linear(128, 10)
            self.relu = nn.ReLU()
            self.dropout = nn.Dropout(0.3)
            
        def forward(self, x):
            x = self.pool(self.relu(self.conv1(x)))
            x = self.pool(self.relu(self.conv2(x)))
            x = x.view(-1, 64 * 16 * 16)
            x = self.relu(self.fc1(x))
            x = self.dropout(x)
            x = self.fc2(x)
            return x
    
    # Create model and move to GPU
    model = SimpleCNN().to(device)
    print("✅ Model created and moved to GPU")
    
    # Create dummy data
    batch_size = 64
    dummy_images = torch.randn(1000, 1, 64, 64).to(device)
    dummy_labels = torch.randint(0, 10, (1000,)).to(device)
    
    dataset = TensorDataset(dummy_images, dummy_labels)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # Setup training
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    print("✅ Training setup complete")
    print(f"📦 Batch size: {batch_size}")
    print(f"🔄 Total batches: {len(dataloader)}")
    
    # Training loop
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    print("\n🔥 Starting GPU training test...")
    
    start_time = time.time()
    
    with tqdm(dataloader, desc="Training", ncols=80) as pbar:
        for batch_idx, (data, targets) in enumerate(pbar):
            # Forward pass
            outputs = model(data)
            loss = criterion(outputs, targets)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Statistics
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
            # Update progress bar
            accuracy = 100. * correct / total
            avg_loss = total_loss / (batch_idx + 1)
            
            pbar.set_postfix({
                'Loss': f'{avg_loss:.3f}',
                'Acc': f'{accuracy:.1f}%',
                'GPU_Mem': f'{torch.cuda.memory_allocated()/1024**2:.0f}MB'
            })
    
    training_time = time.time() - start_time
    final_accuracy = 100. * correct / total
    
    print(f"\n🎉 GPU Training Test Completed!")
    print(f"⏱️ Training Time: {training_time:.2f} seconds")
    print(f"📊 Final Accuracy: {final_accuracy:.2f}%")
    print(f"💾 Peak GPU Memory: {torch.cuda.max_memory_allocated()/1024**2:.0f} MB")
    print(f"🔥 Average Speed: {total/training_time:.0f} samples/second")
    
    # Test mixed precision
    print("\n⚡ Testing Mixed Precision...")
    
    scaler = torch.cuda.amp.GradScaler()
    model.train()
    
    start_time = time.time()
    with tqdm(dataloader, desc="Mixed Precision", ncols=80, leave=False) as pbar:
        for data, targets in pbar:
            optimizer.zero_grad()
            
            with torch.cuda.amp.autocast():
                outputs = model(data)
                loss = criterion(outputs, targets)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            pbar.set_postfix({'Loss': f'{loss.item():.3f}'})
            break  # Just test one batch
    
    mixed_precision_time = time.time() - start_time
    print(f"✅ Mixed Precision works! Time for 1 batch: {mixed_precision_time:.3f}s")
    
    return True

if __name__ == "__main__":
    success = test_gpu_training()
    if success:
        print("\n🎯 RTX 4060 is ready for full training!")
        print("🚀 You can now run the main training scripts")
    else:
        print("\n❌ GPU test failed")
