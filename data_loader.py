"""
Data loading and EDA functions for Sign Language Digits Recognition.
Handles loading images from folder structure, data splits, and exploratory analysis.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split, StratifiedKFold
from typing import Tuple, List, Dict, Any
import random
from collections import Counter
import cv2

class SignLanguageDataset(Dataset):
    """Custom Dataset class for Sign Language Digits"""
    
    def __init__(self, image_paths: List[str], labels: List[int], transform=None, grayscale=True):
        """
        Initialize dataset
        
        Args:
            image_paths: List of paths to images
            labels: List of corresponding labels
            transform: Optional transform to be applied
            grayscale: Whether to convert images to grayscale
        """
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        self.grayscale = grayscale
        
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # Load image
        image_path = self.image_paths[idx]
        image = Image.open(image_path)
        
        # Convert to grayscale if needed
        if self.grayscale and image.mode != 'L':
            image = image.convert('L')
        elif not self.grayscale and image.mode == 'L':
            image = image.convert('RGB')
            
        # Apply transforms
        if self.transform:
            image = self.transform(image)
            
        label = self.labels[idx]
        return image, label

def load_data_from_folders(data_dir: str, seed: int = 42) -> Tuple[List[str], List[int], Dict[str, Any]]:
    """
    Load images and labels from folder structure
    
    Args:
        data_dir: Path to dataset directory containing class folders (0-9)
        seed: Random seed for reproducibility
        
    Returns:
        Tuple of (image_paths, labels, metadata)
    """
    np.random.seed(seed)
    random.seed(seed)
    
    image_paths = []
    labels = []
    class_counts = {}
    
    # Check if data directory exists
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    
    # Load images from each class folder (0-9)
    for class_idx in range(10):
        class_folder = os.path.join(data_dir, str(class_idx))
        
        if not os.path.exists(class_folder):
            print(f"Warning: Class folder {class_idx} not found at {class_folder}")
            continue
            
        # Get all image files in the class folder
        image_files = [f for f in os.listdir(class_folder) 
                      if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]
        
        class_image_paths = [os.path.join(class_folder, img) for img in image_files]
        class_labels = [class_idx] * len(class_image_paths)
        
        image_paths.extend(class_image_paths)
        labels.extend(class_labels)
        class_counts[class_idx] = len(class_image_paths)
        
        print(f"Class {class_idx}: {len(class_image_paths)} images")
    
    # Create metadata
    metadata = {
        'total_images': len(image_paths),
        'num_classes': len(class_counts),
        'class_counts': class_counts,
        'class_distribution': {k: v/len(image_paths) for k, v in class_counts.items()}
    }
    
    print(f"Total images loaded: {len(image_paths)}")
    print(f"Classes found: {sorted(class_counts.keys())}")
    
    return image_paths, labels, metadata

def analyze_image_properties(image_paths: List[str], sample_size: int = 100) -> Dict[str, Any]:
    """
    Analyze image properties like size, channels, etc.
    
    Args:
        image_paths: List of image paths to analyze
        sample_size: Number of images to sample for analysis
        
    Returns:
        Dictionary with image properties analysis
    """
    # Sample images for analysis
    sample_paths = random.sample(image_paths, min(sample_size, len(image_paths)))
    
    sizes = []
    channels = []
    modes = []
    
    for img_path in sample_paths:
        try:
            img = Image.open(img_path)
            sizes.append(img.size)  # (width, height)
            modes.append(img.mode)
            
            # Count channels
            if img.mode == 'L':  # Grayscale
                channels.append(1)
            elif img.mode == 'RGB':
                channels.append(3)
            elif img.mode == 'RGBA':
                channels.append(4)
            else:
                channels.append(len(img.getbands()))
                
        except Exception as e:
            print(f"Error analyzing image {img_path}: {e}")
    
    # Analyze results
    size_counter = Counter(sizes)
    mode_counter = Counter(modes)
    channel_counter = Counter(channels)
    
    analysis = {
        'sample_size': len(sample_paths),
        'unique_sizes': len(size_counter),
        'most_common_size': size_counter.most_common(1)[0] if size_counter else None,
        'size_distribution': dict(size_counter),
        'mode_distribution': dict(mode_counter),
        'channel_distribution': dict(channel_counter),
        'all_same_size': len(size_counter) == 1,
        'recommended_grayscale': mode_counter.get('L', 0) > mode_counter.get('RGB', 0)
    }
    
    return analysis

def create_data_splits(image_paths: List[str], labels: List[int], 
                      train_ratio: float = 0.7, val_ratio: float = 0.15, 
                      test_ratio: float = 0.15, seed: int = 42) -> Tuple:
    """
    Create stratified train/validation/test splits
    
    Args:
        image_paths: List of image paths
        labels: List of labels
        train_ratio: Fraction for training set
        val_ratio: Fraction for validation set  
        test_ratio: Fraction for test set
        seed: Random seed for reproducibility
        
    Returns:
        Tuple of (train_paths, train_labels, val_paths, val_labels, test_paths, test_labels)
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1.0"
    
    # First split: separate test set
    X_temp, X_test, y_temp, y_test = train_test_split(
        image_paths, labels, test_size=test_ratio, 
        stratify=labels, random_state=seed
    )
    
    # Second split: separate train and validation from remaining data
    val_size_adjusted = val_ratio / (train_ratio + val_ratio)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_size_adjusted,
        stratify=y_temp, random_state=seed
    )
    
    print(f"Data splits created:")
    print(f"  Train: {len(X_train)} samples ({len(X_train)/len(image_paths)*100:.1f}%)")
    print(f"  Val: {len(X_val)} samples ({len(X_val)/len(image_paths)*100:.1f}%)")
    print(f"  Test: {len(X_test)} samples ({len(X_test)/len(image_paths)*100:.1f}%)")
    
    return X_train, y_train, X_val, y_val, X_test, y_test

def plot_class_distribution(labels: List[int], title: str = "Class Distribution", 
                           save_path: str = None) -> plt.Figure:
    """
    Plot class distribution as bar chart
    
    Args:
        labels: List of labels
        title: Plot title
        save_path: Optional path to save the plot
        
    Returns:
        matplotlib Figure object
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    # Count classes
    class_counts = Counter(labels)
    classes = sorted(class_counts.keys())
    counts = [class_counts[c] for c in classes]
    
    # Create bar plot
    bars = ax.bar(classes, counts, color='steelblue', alpha=0.7, edgecolor='black')
    
    # Add value labels on bars
    for bar, count in zip(bars, counts):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01*max(counts),
               f'{count}', ha='center', va='bottom', fontweight='bold')
    
    ax.set_xlabel('Digit Class', fontsize=12, fontweight='bold')
    ax.set_ylabel('Number of Images', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xticks(classes)
    ax.grid(axis='y', alpha=0.3)
    
    # Add statistics text
    total = len(labels)
    mean_per_class = total / len(classes)
    std_per_class = np.std(counts)
    
    stats_text = f'Total: {total}\nMean per class: {mean_per_class:.1f}\nStd: {std_per_class:.1f}'
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=10,
           verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Class distribution plot saved to {save_path}")
    
    return fig

def plot_sample_images(image_paths: List[str], labels: List[int], 
                      num_samples: int = 12, title: str = "Sample Images",
                      save_path: str = None, grayscale: bool = True) -> plt.Figure:
    """
    Plot sample images balanced across classes
    
    Args:
        image_paths: List of image paths
        labels: List of corresponding labels
        num_samples: Total number of samples to show
        title: Plot title
        save_path: Optional path to save the plot
        grayscale: Whether to display in grayscale
        
    Returns:
        matplotlib Figure object
    """
    # Group images by class
    class_images = {}
    for path, label in zip(image_paths, labels):
        if label not in class_images:
            class_images[label] = []
        class_images[label].append(path)
    
    # Sample balanced across classes
    samples_per_class = max(1, num_samples // len(class_images))
    sampled_paths = []
    sampled_labels = []
    
    for class_idx in sorted(class_images.keys()):
        class_paths = class_images[class_idx]
        n_samples = min(samples_per_class, len(class_paths))
        selected = random.sample(class_paths, n_samples)
        sampled_paths.extend(selected)
        sampled_labels.extend([class_idx] * n_samples)
    
    # Limit to requested number
    if len(sampled_paths) > num_samples:
        indices = random.sample(range(len(sampled_paths)), num_samples)
        sampled_paths = [sampled_paths[i] for i in indices]
        sampled_labels = [sampled_labels[i] for i in indices]
    
    # Create subplot grid
    cols = 4
    rows = (len(sampled_paths) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3*rows))
    
    if rows == 1:
        axes = axes.reshape(1, -1)
    
    for idx, (img_path, label) in enumerate(zip(sampled_paths, sampled_labels)):
        row = idx // cols
        col = idx % cols
        
        # Load and display image
        img = Image.open(img_path)
        
        if grayscale and img.mode != 'L':
            img = img.convert('L')
            axes[row, col].imshow(img, cmap='gray')
        else:
            axes[row, col].imshow(img)
            
        axes[row, col].set_title(f'Class: {label}', fontsize=10, fontweight='bold')
        axes[row, col].axis('off')
    
    # Hide unused subplots
    for idx in range(len(sampled_paths), rows * cols):
        row = idx // cols
        col = idx % cols
        axes[row, col].axis('off')
    
    fig.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Sample images plot saved to {save_path}")
    
    return fig

def perform_eda(data_dir: str, seed: int = 42, results_dir: str = "./results") -> Dict[str, Any]:
    """
    Perform complete exploratory data analysis
    
    Args:
        data_dir: Path to dataset directory
        seed: Random seed for reproducibility
        results_dir: Directory to save results
        
    Returns:
        Dictionary with EDA results and metadata
    """
    # Create results directory
    os.makedirs(results_dir, exist_ok=True)
    
    print("Starting Exploratory Data Analysis...")
    print("=" * 50)
    
    # Load data
    print("1. Loading data from folders...")
    image_paths, labels, metadata = load_data_from_folders(data_dir, seed)
    
    # Analyze image properties
    print("\n2. Analyzing image properties...")
    image_analysis = analyze_image_properties(image_paths)
    
    print(f"Image analysis results:")
    print(f"  Sample size: {image_analysis['sample_size']}")
    print(f"  Most common size: {image_analysis['most_common_size']}")
    print(f"  All same size: {image_analysis['all_same_size']}")
    print(f"  Mode distribution: {image_analysis['mode_distribution']}")
    print(f"  Recommended grayscale: {image_analysis['recommended_grayscale']}")
    
    # Create data splits
    print("\n3. Creating data splits...")
    train_paths, train_labels, val_paths, val_labels, test_paths, test_labels = create_data_splits(
        image_paths, labels, seed=seed
    )
    
    # Plot class distribution
    print("\n4. Creating visualizations...")
    fig1 = plot_class_distribution(
        labels, 
        title="Overall Class Distribution",
        save_path=os.path.join(results_dir, "class_distribution.png")
    )
    plt.close(fig1)
    
    # Plot sample images
    fig2 = plot_sample_images(
        image_paths, labels,
        num_samples=12,
        title="Sample Images from Dataset",
        save_path=os.path.join(results_dir, "sample_images.png"),
        grayscale=image_analysis['recommended_grayscale']
    )
    plt.close(fig2)
    
    # Compile EDA results
    eda_results = {
        'metadata': metadata,
        'image_analysis': image_analysis,
        'data_splits': {
            'train_size': len(train_paths),
            'val_size': len(val_paths),
            'test_size': len(test_paths),
            'train_class_dist': Counter(train_labels),
            'val_class_dist': Counter(val_labels),
            'test_class_dist': Counter(test_labels)
        },
        'paths': {
            'train_paths': train_paths,
            'train_labels': train_labels,
            'val_paths': val_paths,
            'val_labels': val_labels,
            'test_paths': test_paths,
            'test_labels': test_labels
        }
    }
    
    print("\n5. EDA completed successfully!")
    print("=" * 50)
    
    return eda_results

def create_cross_validation_splits(image_paths: List[str], labels: List[int], 
                                 n_splits: int = 5, seed: int = 42) -> List[Tuple]:
    """
    Create stratified k-fold cross-validation splits
    
    Args:
        image_paths: List of image paths
        labels: List of labels
        n_splits: Number of CV folds
        seed: Random seed
        
    Returns:
        List of (train_indices, val_indices) tuples for each fold
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    cv_splits = []
    
    for train_idx, val_idx in skf.split(image_paths, labels):
        cv_splits.append((train_idx, val_idx))
    
    print(f"Created {n_splits}-fold cross-validation splits")
    return cv_splits
