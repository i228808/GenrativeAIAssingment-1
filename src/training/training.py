"""
Training loop and utilities for Sign Language Digits Recognition.
Includes training, validation, early stopping, and mixed precision support.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import time
import os
import json
from typing import Dict, Any, List, Tuple, Optional
from tqdm import tqdm
import matplotlib.pyplot as plt
from collections import defaultdict
import copy

class EarlyStopping:
    """Early stopping to stop training when validation loss stops improving"""
    
    def __init__(self, patience: int = 7, min_delta: float = 0.0, 
                 restore_best_weights: bool = True, verbose: bool = True):
        """
        Initialize early stopping
        
        Args:
            patience: Number of epochs to wait after last improvement
            min_delta: Minimum change to qualify as improvement
            restore_best_weights: Whether to restore best weights
            verbose: Whether to print messages
        """
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.verbose = verbose
        
        self.best_loss = float('inf')
        self.counter = 0
        self.best_weights = None
        self.early_stop = False
    
    def __call__(self, val_loss: float, model: nn.Module) -> bool:
        """
        Check if training should stop
        
        Args:
            val_loss: Current validation loss
            model: Model to potentially save weights from
            
        Returns:
            True if training should stop
        """
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            if self.restore_best_weights:
                self.best_weights = copy.deepcopy(model.state_dict())
        else:
            self.counter += 1
            
        if self.counter >= self.patience:
            self.early_stop = True
            if self.restore_best_weights and self.best_weights is not None:
                model.load_state_dict(self.best_weights)
                if self.verbose:
                    print(f"Early stopping triggered. Restored best weights from {self.patience} epochs ago.")
            return True
        
        return False

class L1Regularization:
    """L1 regularization utility"""
    
    def __init__(self, model: nn.Module, lambda_l1: float):
        self.model = model
        self.lambda_l1 = lambda_l1
    
    def __call__(self) -> torch.Tensor:
        """Calculate L1 regularization loss"""
        if self.lambda_l1 == 0:
            return torch.tensor(0.0, device=next(self.model.parameters()).device)
        
        l1_loss = torch.tensor(0.0, device=next(self.model.parameters()).device)
        for param in self.model.parameters():
            l1_loss += torch.norm(param, p=1)
        
        return self.lambda_l1 * l1_loss

class TrainingMetrics:
    """Track training metrics"""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.train_losses = []
        self.train_accuracies = []
        self.val_losses = []
        self.val_accuracies = []
        self.learning_rates = []
        self.epoch_times = []
    
    def update(self, train_loss: float, train_acc: float, 
               val_loss: float, val_acc: float, lr: float, epoch_time: float):
        """Update metrics for current epoch"""
        self.train_losses.append(train_loss)
        self.train_accuracies.append(train_acc)
        self.val_losses.append(val_loss)
        self.val_accuracies.append(val_acc)
        self.learning_rates.append(lr)
        self.epoch_times.append(epoch_time)
    
    def get_best_epoch(self) -> Tuple[int, Dict[str, float]]:
        """Get best epoch based on validation accuracy"""
        if not self.val_accuracies:
            return -1, {}
        
        best_epoch = np.argmax(self.val_accuracies)
        best_metrics = {
            'epoch': best_epoch + 1,
            'train_loss': self.train_losses[best_epoch],
            'train_acc': self.train_accuracies[best_epoch],
            'val_loss': self.val_losses[best_epoch],
            'val_acc': self.val_accuracies[best_epoch],
            'learning_rate': self.learning_rates[best_epoch]
        }
        return best_epoch, best_metrics

def train_epoch(model: nn.Module, train_loader, optimizer: torch.optim.Optimizer,
                criterion: nn.Module, device: str, l1_regularizer: Optional[L1Regularization] = None,
                scaler: Optional[torch.cuda.amp.GradScaler] = None, 
                use_mixed_precision: bool = False) -> Tuple[float, float]:
    """
    Train model for one epoch
    
    Args:
        model: PyTorch model
        train_loader: Training data loader
        optimizer: Optimizer
        criterion: Loss function
        device: Device to run on
        l1_regularizer: L1 regularization utility
        scaler: Mixed precision scaler
        use_mixed_precision: Whether to use mixed precision
        
    Returns:
        Tuple of (average_loss, accuracy)
    """
    model.train()
    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0
    
    pbar = tqdm(train_loader, desc="Training", leave=False)
    
    for batch_idx, (data, target) in enumerate(pbar):
        data, target = data.to(device), target.to(device)
        
        optimizer.zero_grad()
        
        if use_mixed_precision and scaler is not None:
            with torch.cuda.amp.autocast():
                output = model(data)
                loss = criterion(output, target)
                
                # Add L1 regularization
                if l1_regularizer is not None:
                    loss += l1_regularizer()
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            output = model(data)
            loss = criterion(output, target)
            
            # Add L1 regularization
            if l1_regularizer is not None:
                loss += l1_regularizer()
            
            loss.backward()
            optimizer.step()
        
        # Statistics
        running_loss += loss.item()
        pred = output.argmax(dim=1, keepdim=True)
        correct_predictions += pred.eq(target.view_as(pred)).sum().item()
        total_samples += target.size(0)
        
        # Update progress bar
        current_acc = 100.0 * correct_predictions / total_samples
        pbar.set_postfix({
            'Loss': f'{running_loss / (batch_idx + 1):.4f}',
            'Acc': f'{current_acc:.2f}%'
        })
    
    avg_loss = running_loss / len(train_loader)
    accuracy = 100.0 * correct_predictions / total_samples
    
    return avg_loss, accuracy

def validate_epoch(model: nn.Module, val_loader, criterion: nn.Module, 
                  device: str, l1_regularizer: Optional[L1Regularization] = None) -> Tuple[float, float]:
    """
    Validate model for one epoch
    
    Args:
        model: PyTorch model
        val_loader: Validation data loader
        criterion: Loss function
        device: Device to run on
        l1_regularizer: L1 regularization utility
        
    Returns:
        Tuple of (average_loss, accuracy)
    """
    model.eval()
    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0
    
    with torch.no_grad():
        pbar = tqdm(val_loader, desc="Validation", leave=False)
        
        for data, target in pbar:
            data, target = data.to(device), target.to(device)
            
            output = model(data)
            loss = criterion(output, target)
            
            # Add L1 regularization for validation loss
            if l1_regularizer is not None:
                loss += l1_regularizer()
            
            running_loss += loss.item()
            pred = output.argmax(dim=1, keepdim=True)
            correct_predictions += pred.eq(target.view_as(pred)).sum().item()
            total_samples += target.size(0)
            
            # Update progress bar
            current_acc = 100.0 * correct_predictions / total_samples
            pbar.set_postfix({
                'Loss': f'{running_loss / len(pbar):.4f}',
                'Acc': f'{current_acc:.2f}%'
            })
    
    avg_loss = running_loss / len(val_loader)
    accuracy = 100.0 * correct_predictions / total_samples
    
    return avg_loss, accuracy

def train_model(model: nn.Module, train_loader, val_loader, config: Dict[str, Any],
                save_path: Optional[str] = None) -> Tuple[nn.Module, TrainingMetrics, Dict[str, Any]]:
    """
    Complete training pipeline
    
    Args:
        model: PyTorch model to train
        train_loader: Training data loader
        val_loader: Validation data loader
        config: Configuration dictionary
        save_path: Optional path to save best model
        
    Returns:
        Tuple of (trained_model, metrics, training_info)
    """
    device = config.get('DEVICE', 'cpu')
    epochs = config.get('EPOCHS', 30)
    
    # Loss function
    criterion = nn.CrossEntropyLoss()
    
    # Optimizer and scheduler
    from src.models.models import create_optimizer, create_scheduler
    optimizer = create_optimizer(model, config)
    scheduler = create_scheduler(optimizer, config)
    
    # Regularization
    l1_regularizer = None
    if config.get('L1_LAMBDA', 0.0) > 0:
        l1_regularizer = L1Regularization(model, config['L1_LAMBDA'])
    
    # Early stopping
    early_stopping = None
    if config.get('EARLY_STOPPING', False):
        early_stopping = EarlyStopping(
            patience=config.get('EARLY_STOPPING_PATIENCE', 7),
            min_delta=config.get('EARLY_STOPPING_MIN_DELTA', 1e-4),
            restore_best_weights=True,
            verbose=True
        )
    
    # Mixed precision
    scaler = None
    use_mixed_precision = config.get('USE_MIXED_PRECISION', False) and torch.cuda.is_available()
    if use_mixed_precision:
        scaler = torch.cuda.amp.GradScaler()
    
    # Training metrics
    metrics = TrainingMetrics()
    
    # Training info
    training_info = {
        'start_time': time.time(),
        'config': config.copy(),
        'device': device,
        'mixed_precision': use_mixed_precision,
        'early_stopped': False,
        'best_epoch': -1
    }
    
    print(f"Starting training for {epochs} epochs...")
    print(f"Device: {device}")
    print(f"Mixed precision: {use_mixed_precision}")
    print("=" * 60)
    
    best_val_acc = 0.0
    
    for epoch in range(epochs):
        epoch_start_time = time.time()
        
        # Training
        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, criterion, device,
            l1_regularizer, scaler, use_mixed_precision
        )
        
        # Validation
        val_loss, val_acc = validate_epoch(
            model, val_loader, criterion, device, l1_regularizer
        )
        
        epoch_time = time.time() - epoch_start_time
        
        # Get current learning rate
        current_lr = optimizer.param_groups[0]['lr']
        
        # Update metrics
        metrics.update(train_loss, train_acc, val_loss, val_acc, current_lr, epoch_time)
        
        # Print epoch results
        print(f"Epoch {epoch+1:3d}/{epochs} | "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | "
              f"LR: {current_lr:.2e} | Time: {epoch_time:.1f}s")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            training_info['best_epoch'] = epoch + 1
            
            if save_path:
                torch.save({
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
                    'val_acc': val_acc,
                    'val_loss': val_loss,
                    'config': config
                }, save_path)
        
        # Learning rate scheduling
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_loss)
            else:
                scheduler.step()
        
        # Early stopping
        if early_stopping is not None:
            if early_stopping(val_loss, model):
                print(f"Early stopping triggered at epoch {epoch + 1}")
                training_info['early_stopped'] = True
                break
    
    training_info['end_time'] = time.time()
    training_info['total_time'] = training_info['end_time'] - training_info['start_time']
    
    # Get best epoch info
    best_epoch_idx, best_metrics = metrics.get_best_epoch()
    training_info['best_metrics'] = best_metrics
    
    print("\n" + "=" * 60)
    print("Training completed!")
    print(f"Total time: {training_info['total_time']:.1f}s")
    print(f"Best epoch: {training_info['best_epoch']}")
    print(f"Best validation accuracy: {best_val_acc:.2f}%")
    
    if save_path and os.path.exists(save_path):
        print(f"Best model saved to: {save_path}")
    
    return model, metrics, training_info

def plot_training_curves(metrics: TrainingMetrics, save_path: Optional[str] = None,
                        title: str = "Training Curves") -> plt.Figure:
    """
    Plot training curves (loss and accuracy)
    
    Args:
        metrics: Training metrics
        save_path: Optional path to save plot
        title: Plot title
        
    Returns:
        matplotlib Figure
    """
    epochs = range(1, len(metrics.train_losses) + 1)
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    # Loss curves
    ax1.plot(epochs, metrics.train_losses, 'b-', label='Training Loss', linewidth=2)
    ax1.plot(epochs, metrics.val_losses, 'r-', label='Validation Loss', linewidth=2)
    ax1.set_title('Training and Validation Loss', fontweight='bold')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Accuracy curves
    ax2.plot(epochs, metrics.train_accuracies, 'b-', label='Training Accuracy', linewidth=2)
    ax2.plot(epochs, metrics.val_accuracies, 'r-', label='Validation Accuracy', linewidth=2)
    ax2.set_title('Training and Validation Accuracy', fontweight='bold')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Learning rate curve
    ax3.plot(epochs, metrics.learning_rates, 'g-', linewidth=2)
    ax3.set_title('Learning Rate Schedule', fontweight='bold')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('Learning Rate')
    ax3.set_yscale('log')
    ax3.grid(True, alpha=0.3)
    
    # Training time per epoch
    ax4.plot(epochs, metrics.epoch_times, 'purple', linewidth=2)
    ax4.set_title('Training Time per Epoch', fontweight='bold')
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('Time (seconds)')
    ax4.grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training curves saved to {save_path}")
    
    return fig

def save_training_results(metrics: TrainingMetrics, training_info: Dict[str, Any],
                         save_dir: str, run_name: str = "training_run"):
    """
    Save training results to files
    
    Args:
        metrics: Training metrics
        training_info: Training information
        save_dir: Directory to save results
        run_name: Name for this training run
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Save metrics as JSON
    metrics_data = {
        'train_losses': metrics.train_losses,
        'train_accuracies': metrics.train_accuracies,
        'val_losses': metrics.val_losses,
        'val_accuracies': metrics.val_accuracies,
        'learning_rates': metrics.learning_rates,
        'epoch_times': metrics.epoch_times
    }
    
    with open(os.path.join(save_dir, f"{run_name}_metrics.json"), 'w') as f:
        json.dump(metrics_data, f, indent=2)
    
    # Save training info (ensure JSON serializable)
    import numpy as _np
    def _to_serializable(obj):
        if isinstance(obj, dict):
            return {k: _to_serializable(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_to_serializable(v) for v in obj]
        if isinstance(obj, (_np.integer,)):
            return int(obj)
        if isinstance(obj, (_np.floating,)):
            return float(obj)
        if isinstance(obj, _np.ndarray):
            return obj.tolist()
        return obj

    training_info_copy = _to_serializable(training_info.copy())
    with open(os.path.join(save_dir, f"{run_name}_info.json"), 'w') as f:
        json.dump(training_info_copy, f, indent=2)
    
    # Save training curves
    fig = plot_training_curves(metrics, title=f"Training Curves - {run_name}")
    fig.savefig(os.path.join(save_dir, f"{run_name}_curves.png"), dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    print(f"Training results saved to {save_dir}/")

if __name__ == "__main__":
    print("Training module loaded successfully!")
    
    # Test early stopping
    early_stop = EarlyStopping(patience=3, verbose=True)
    print("Early stopping initialized")
    
    # Test L1 regularization (would need a model)
    print("Training utilities ready!")

