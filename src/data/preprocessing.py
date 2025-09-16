"""
Preprocessing and data augmentation pipeline for Sign Language Digits Recognition.
Includes normalization options and augmentation transforms.
"""

import torch
import torchvision.transforms as transforms
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageEnhance
import random
from typing import Tuple, List, Dict, Any, Optional
import os

class CustomNormalize:
    """Custom normalization class that supports both min-max and standardization"""
    
    def __init__(self, method: str = "minmax", mean: Optional[float] = None, 
                 std: Optional[float] = None):
        """
        Initialize normalization
        
        Args:
            method: "minmax" or "standardize"
            mean: Mean for standardization (computed if None)
            std: Std for standardization (computed if None)
        """
        self.method = method
        self.mean = mean
        self.std = std
        
    def __call__(self, tensor):
        if self.method == "minmax":
            # Min-max normalization to [0, 1]
            tensor = tensor.float()
            tensor = (tensor - tensor.min()) / (tensor.max() - tensor.min() + 1e-8)
        elif self.method == "standardize":
            # Z-score standardization
            tensor = tensor.float()
            if self.mean is not None and self.std is not None:
                tensor = (tensor - self.mean) / (self.std + 1e-8)
            else:
                tensor = (tensor - tensor.mean()) / (tensor.std() + 1e-8)
        
        return tensor

def compute_dataset_stats(image_paths: List[str], grayscale: bool = True) -> Tuple[float, float]:
    """
    Compute mean and standard deviation of the dataset for standardization
    
    Args:
        image_paths: List of image paths
        grayscale: Whether images are grayscale
        
    Returns:
        Tuple of (mean, std)
    """
    print("Computing dataset statistics for standardization...")
    
    pixel_values = []
    sample_size = min(1000, len(image_paths))  # Sample for efficiency
    sampled_paths = random.sample(image_paths, sample_size)
    
    for img_path in sampled_paths:
        try:
            img = Image.open(img_path)
            if grayscale and img.mode != 'L':
                img = img.convert('L')
            
            # Convert to numpy array and normalize to [0, 1]
            img_array = np.array(img).astype(np.float32) / 255.0
            pixel_values.extend(img_array.flatten())
            
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
    
    pixel_values = np.array(pixel_values)
    mean = pixel_values.mean()
    std = pixel_values.std()
    
    print(f"Dataset statistics - Mean: {mean:.4f}, Std: {std:.4f}")
    return mean, std

def create_transforms(config: Dict[str, Any], is_training: bool = True, 
                     dataset_mean: Optional[float] = None, 
                     dataset_std: Optional[float] = None) -> transforms.Compose:
    """
    Create data transformation pipeline
    
    Args:
        config: Configuration dictionary
        is_training: Whether this is for training (applies augmentation)
        dataset_mean: Dataset mean for standardization
        dataset_std: Dataset std for standardization
        
    Returns:
        Composed transforms
    """
    transform_list = []
    
    # Resize to target size (if needed)
    if 'IMAGE_SIZE' in config:
        transform_list.append(transforms.Resize(config['IMAGE_SIZE']))
    
    # Convert to tensor first
    transform_list.append(transforms.ToTensor())
    
    # Apply augmentations only during training
    if is_training and config.get('AUGMENT_TRAIN', False):
        
        # Random rotation
        if config.get('ROTATION_DEGREES', 0) > 0:
            transform_list.append(
                transforms.RandomRotation(
                    degrees=config['ROTATION_DEGREES'],
                    fill=0
                )
            )
        
        # Random translation/shift
        if config.get('TRANSLATE_RANGE', 0) > 0:
            translate = config['TRANSLATE_RANGE']
            transform_list.append(
                transforms.RandomAffine(
                    degrees=0,
                    translate=(translate, translate),
                    fill=0
                )
            )
        
        # Random scale/zoom
        if 'SCALE_RANGE' in config:
            scale_min, scale_max = config['SCALE_RANGE']
            transform_list.append(
                transforms.RandomAffine(
                    degrees=0,
                    scale=(scale_min, scale_max),
                    fill=0
                )
            )
        
        # Horizontal flip (usually disabled for digits)
        if config.get('HORIZONTAL_FLIP', False):
            transform_list.append(transforms.RandomHorizontalFlip(p=0.5))
        
        # Color jitter for brightness/contrast (works on tensors)
        if config.get('BRIGHTNESS_FACTOR', 0) > 0 or config.get('CONTRAST_FACTOR', 0) > 0:
            brightness = config.get('BRIGHTNESS_FACTOR', 0)
            contrast = config.get('CONTRAST_FACTOR', 0)
            if brightness > 0 or contrast > 0:
                transform_list.append(
                    transforms.ColorJitter(
                        brightness=brightness if brightness > 0 else 0,
                        contrast=contrast if contrast > 0 else 0
                    )
                )
    
    # Normalization
    normalization_method = config.get('NORMALIZATION', 'minmax')
    if normalization_method == 'standardize' and dataset_mean is not None and dataset_std is not None:
        transform_list.append(CustomNormalize('standardize', dataset_mean, dataset_std))
    else:
        transform_list.append(CustomNormalize('minmax'))
    
    return transforms.Compose(transform_list)

def show_augmentation_examples(image_paths: List[str], labels: List[int], 
                             config: Dict[str, Any], num_examples: int = 6,
                             save_path: Optional[str] = None) -> plt.Figure:
    """
    Show examples of data augmentation
    
    Args:
        image_paths: List of image paths
        labels: Corresponding labels
        config: Configuration with augmentation settings
        num_examples: Number of examples to show
        save_path: Optional path to save the plot
        
    Returns:
        matplotlib Figure object
    """
    # Create transforms
    train_transform = create_transforms(config, is_training=True)
    
    # Sample images
    sample_indices = random.sample(range(len(image_paths)), min(num_examples, len(image_paths)))
    
    fig, axes = plt.subplots(num_examples, 3, figsize=(12, 2*num_examples))
    if num_examples == 1:
        axes = axes.reshape(1, -1)
    
    for i, idx in enumerate(sample_indices):
        # Load original image
        img_path = image_paths[idx]
        label = labels[idx]
        original_img = Image.open(img_path)
        
        # Convert to grayscale if needed
        if config.get('GRAYSCALE', True) and original_img.mode != 'L':
            original_img = original_img.convert('L')
        
        # Show original
        axes[i, 0].imshow(original_img, cmap='gray' if config.get('GRAYSCALE', True) else None)
        axes[i, 0].set_title(f'Original (Class: {label})')
        axes[i, 0].axis('off')
        
        # Show two augmented versions
        for aug_idx in range(2):
            # Apply augmentation
            augmented_tensor = train_transform(original_img)
            
            # Convert back to displayable format
            if augmented_tensor.shape[0] == 1:  # Grayscale
                augmented_img = augmented_tensor.squeeze().numpy()
                axes[i, aug_idx + 1].imshow(augmented_img, cmap='gray')
            else:  # RGB
                augmented_img = augmented_tensor.permute(1, 2, 0).numpy()
                # Clip values to [0, 1] for display
                augmented_img = np.clip(augmented_img, 0, 1)
                axes[i, aug_idx + 1].imshow(augmented_img)
            
            axes[i, aug_idx + 1].set_title(f'Augmented {aug_idx + 1}')
            axes[i, aug_idx + 1].axis('off')
    
    fig.suptitle('Data Augmentation Examples', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Augmentation examples saved to {save_path}")
    
    return fig

class DatasetSubset:
    """Helper class to create subsets of dataset for data efficiency analysis"""
    
    def __init__(self, image_paths: List[str], labels: List[int], fraction: float, 
                 stratify: bool = True, seed: int = 42):
        """
        Create a subset of the dataset
        
        Args:
            image_paths: Original image paths
            labels: Original labels
            fraction: Fraction of data to keep (0.0 to 1.0)
            stratify: Whether to maintain class distribution
            seed: Random seed
        """
        np.random.seed(seed)
        random.seed(seed)
        
        if fraction >= 1.0:
            self.image_paths = image_paths
            self.labels = labels
        else:
            n_samples = int(len(image_paths) * fraction)
            
            if stratify:
                # Stratified sampling
                from sklearn.model_selection import train_test_split
                self.image_paths, _, self.labels, _ = train_test_split(
                    image_paths, labels, train_size=n_samples,
                    stratify=labels, random_state=seed
                )
            else:
                # Random sampling
                indices = random.sample(range(len(image_paths)), n_samples)
                self.image_paths = [image_paths[i] for i in indices]
                self.labels = [labels[i] for i in indices]
        
        print(f"Created dataset subset: {len(self.image_paths)} samples ({fraction*100:.1f}%)")

def create_data_loaders(train_paths: List[str], train_labels: List[int],
                       val_paths: List[str], val_labels: List[int],
                       test_paths: List[str], test_labels: List[int],
                       config: Dict[str, Any], 
                       training_fraction: float = 1.0) -> Tuple:
    """
    Create data loaders for training, validation, and testing
    
    Args:
        train_paths, train_labels: Training data
        val_paths, val_labels: Validation data  
        test_paths, test_labels: Test data
        config: Configuration dictionary
        training_fraction: Fraction of training data to use
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader, dataset_stats)
    """
    from src.data.data_loader import SignLanguageDataset
    
    # Create subset of training data if needed
    if training_fraction < 1.0:
        train_subset = DatasetSubset(train_paths, train_labels, training_fraction, 
                                   stratify=True, seed=config.get('SEED', 42))
        train_paths = train_subset.image_paths
        train_labels = train_subset.labels
    
    # Compute dataset statistics for standardization if needed
    dataset_mean, dataset_std = None, None
    if config.get('NORMALIZATION', 'minmax') == 'standardize':
        dataset_mean, dataset_std = compute_dataset_stats(
            train_paths, config.get('GRAYSCALE', True)
        )
    
    # Create transforms
    train_transform = create_transforms(config, is_training=True, 
                                      dataset_mean=dataset_mean, dataset_std=dataset_std)
    val_test_transform = create_transforms(config, is_training=False,
                                         dataset_mean=dataset_mean, dataset_std=dataset_std)
    
    # Create datasets
    train_dataset = SignLanguageDataset(train_paths, train_labels, train_transform, 
                                       config.get('GRAYSCALE', True))
    val_dataset = SignLanguageDataset(val_paths, val_labels, val_test_transform,
                                     config.get('GRAYSCALE', True))
    test_dataset = SignLanguageDataset(test_paths, test_labels, val_test_transform,
                                      config.get('GRAYSCALE', True))
    
    # Create data loaders
    batch_size = config.get('BATCH_SIZE', 32)
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=0, pin_memory=torch.cuda.is_available()
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=0, pin_memory=torch.cuda.is_available()
    )
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=0, pin_memory=torch.cuda.is_available()
    )
    
    dataset_stats = {
        'train_size': len(train_dataset),
        'val_size': len(val_dataset),
        'test_size': len(test_dataset),
        'dataset_mean': dataset_mean,
        'dataset_std': dataset_std,
        'normalization': config.get('NORMALIZATION', 'minmax')
    }
    
    print(f"Data loaders created:")
    print(f"  Train: {len(train_dataset)} samples, {len(train_loader)} batches")
    print(f"  Val: {len(val_dataset)} samples, {len(val_loader)} batches")
    print(f"  Test: {len(test_dataset)} samples, {len(test_loader)} batches")
    
    return train_loader, val_loader, test_loader, dataset_stats

def verify_data_pipeline(train_loader, val_loader, test_loader, config: Dict[str, Any],
                        save_path: Optional[str] = None):
    """
    Verify the data pipeline by showing sample batches and statistics
    
    Args:
        train_loader, val_loader, test_loader: Data loaders
        config: Configuration dictionary
        save_path: Optional path to save verification plots
    """
    print("Verifying data pipeline...")
    
    # Get sample batch from train loader
    train_batch = next(iter(train_loader))
    images, labels = train_batch
    
    print(f"Sample batch shape: {images.shape}")
    print(f"Sample labels: {labels[:10].tolist()}")
    print(f"Image value range: [{images.min():.4f}, {images.max():.4f}]")
    print(f"Image mean: {images.mean():.4f}, std: {images.std():.4f}")
    
    # Plot sample batch
    if save_path:
        fig, axes = plt.subplots(2, 8, figsize=(16, 4))
        axes = axes.flatten()
        
        for i in range(min(16, len(images))):
            img = images[i]
            label = labels[i].item()
            
            if img.shape[0] == 1:  # Grayscale
                axes[i].imshow(img.squeeze(), cmap='gray')
            else:  # RGB
                img_display = img.permute(1, 2, 0).numpy()
                img_display = np.clip(img_display, 0, 1)
                axes[i].imshow(img_display)
            
            axes[i].set_title(f'Class: {label}')
            axes[i].axis('off')
        
        plt.suptitle('Sample Batch from Train Loader', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Data pipeline verification plot saved to {save_path}")
    
    print("Data pipeline verification completed!")

if __name__ == "__main__":
    # Test preprocessing functions
    from config import Config
    
    config = Config()
    print("Testing preprocessing pipeline...")
    
    # This would be run as part of the main pipeline
    print("Preprocessing module loaded successfully!")

