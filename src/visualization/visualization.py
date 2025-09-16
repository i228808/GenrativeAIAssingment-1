"""
Additional visualization utilities for Sign Language Digits Recognition.
Includes sample predictions, error analysis, and feature visualization.
"""

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import os
from typing import Dict, Any, List, Tuple, Optional
import random
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import cv2

def plot_sample_predictions(model: torch.nn.Module, data_loader, device: str,
                          num_samples: int = 16, save_path: Optional[str] = None,
                          title: str = "Sample Predictions") -> plt.Figure:
    """
    Plot sample predictions with confidence scores
    
    Args:
        model: Trained model
        data_loader: Data loader
        device: Device to run on
        num_samples: Number of samples to show
        save_path: Optional path to save plot
        title: Plot title
        
    Returns:
        matplotlib Figure
    """
    model.eval()
    
    # Get a batch of data
    data_iter = iter(data_loader)
    images, labels = next(data_iter)
    
    # Select random samples
    indices = random.sample(range(len(images)), min(num_samples, len(images)))
    sample_images = images[indices]
    sample_labels = labels[indices]
    
    # Make predictions
    with torch.no_grad():
        sample_images_device = sample_images.to(device)
        outputs = model(sample_images_device)
        probabilities = F.softmax(outputs, dim=1)
        predictions = outputs.argmax(dim=1)
        confidences = probabilities.max(dim=1)[0]
    
    # Create plot
    cols = 4
    rows = (num_samples + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3*rows))
    
    if rows == 1:
        axes = axes.reshape(1, -1)
    
    for idx, (img, true_label, pred_label, confidence) in enumerate(
        zip(sample_images, sample_labels, predictions.cpu(), confidences.cpu())
    ):
        row = idx // cols
        col = idx % cols
        
        # Display image
        if img.shape[0] == 1:  # Grayscale
            axes[row, col].imshow(img.squeeze(), cmap='gray')
        else:  # RGB
            img_display = img.permute(1, 2, 0).numpy()
            img_display = np.clip(img_display, 0, 1)
            axes[row, col].imshow(img_display)
        
        # Set title with prediction info
        true_label_val = true_label.item()
        pred_label_val = pred_label.item()
        confidence_val = confidence.item()
        
        color = 'green' if true_label_val == pred_label_val else 'red'
        title_text = f'True: {true_label_val}, Pred: {pred_label_val}\nConf: {confidence_val:.3f}'
        
        axes[row, col].set_title(title_text, color=color, fontweight='bold')
        axes[row, col].axis('off')
    
    # Hide unused subplots
    for idx in range(num_samples, rows * cols):
        row = idx // cols
        col = idx % cols
        axes[row, col].axis('off')
    
    fig.suptitle(title, fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Sample predictions saved to {save_path}")
    
    return fig

def plot_error_analysis(model: torch.nn.Module, data_loader, device: str,
                       num_classes: int = 10, save_path: Optional[str] = None,
                       title: str = "Error Analysis") -> plt.Figure:
    """
    Analyze and visualize model errors
    
    Args:
        model: Trained model
        data_loader: Data loader
        device: Device
        num_classes: Number of classes
        save_path: Optional save path
        title: Plot title
        
    Returns:
        matplotlib Figure
    """
    model.eval()
    
    # Collect predictions and errors
    all_images = []
    all_labels = []
    all_predictions = []
    all_confidences = []
    
    with torch.no_grad():
        for images, labels in data_loader:
            images_device = images.to(device)
            outputs = model(images_device)
            probabilities = F.softmax(outputs, dim=1)
            predictions = outputs.argmax(dim=1)
            confidences = probabilities.max(dim=1)[0]
            
            all_images.extend(images.cpu())
            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())
            all_confidences.extend(confidences.cpu().numpy())
    
    # Find errors
    errors = []
    for i, (img, true_label, pred_label, confidence) in enumerate(
        zip(all_images, all_labels, all_predictions, all_confidences)
    ):
        if true_label != pred_label:
            errors.append({
                'index': i,
                'image': img,
                'true_label': true_label,
                'pred_label': pred_label,
                'confidence': confidence
            })
    
    if not errors:
        print("No errors found!")
        return None
    
    # Sort by confidence (most confident errors first)
    errors.sort(key=lambda x: x['confidence'], reverse=True)
    
    # Create visualization
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    
    # Plot 1: Error distribution by true class
    true_labels_errors = [e['true_label'] for e in errors]
    ax1 = axes[0, 0]
    ax1.hist(true_labels_errors, bins=num_classes, alpha=0.7, color='red', edgecolor='black')
    ax1.set_xlabel('True Class')
    ax1.set_ylabel('Number of Errors')
    ax1.set_title('Error Distribution by True Class')
    ax1.set_xticks(range(num_classes))
    
    # Plot 2: Error distribution by predicted class
    pred_labels_errors = [e['pred_label'] for e in errors]
    ax2 = axes[0, 1]
    ax2.hist(pred_labels_errors, bins=num_classes, alpha=0.7, color='blue', edgecolor='black')
    ax2.set_xlabel('Predicted Class')
    ax2.set_ylabel('Number of Errors')
    ax2.set_title('Error Distribution by Predicted Class')
    ax2.set_xticks(range(num_classes))
    
    # Plot 3: Confidence distribution for errors
    confidences_errors = [e['confidence'] for e in errors]
    ax3 = axes[0, 2]
    ax3.hist(confidences_errors, bins=20, alpha=0.7, color='orange', edgecolor='black')
    ax3.set_xlabel('Confidence')
    ax3.set_ylabel('Number of Errors')
    ax3.set_title('Confidence Distribution for Errors')
    
    # Plot 4-9: Sample error images (most confident errors)
    sample_errors = errors[:6]
    for idx, error in enumerate(sample_errors):
        row = 1 + idx // 3
        col = idx % 3
        
        img = error['image']
        if img.shape[0] == 1:  # Grayscale
            axes[row, col].imshow(img.squeeze(), cmap='gray')
        else:  # RGB
            img_display = img.permute(1, 2, 0).numpy()
            img_display = np.clip(img_display, 0, 1)
            axes[row, col].imshow(img_display)
        
        title_text = f"True: {error['true_label']}, Pred: {error['pred_label']}\nConf: {error['confidence']:.3f}"
        axes[row, col].set_title(title_text, color='red', fontweight='bold')
        axes[row, col].axis('off')
    
    # Hide unused subplots
    for idx in range(len(sample_errors), 6):
        row = 1 + idx // 3
        col = idx % 3
        axes[row, col].axis('off')
    
    fig.suptitle(f"{title} ({len(errors)} total errors)", fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Error analysis saved to {save_path}")
    
    return fig

def plot_feature_maps(model: torch.nn.Module, image: torch.Tensor, device: str,
                     layer_name: str = None, save_path: Optional[str] = None,
                     title: str = "Feature Maps") -> plt.Figure:
    """
    Visualize feature maps from a specific layer
    
    Args:
        model: Trained model
        image: Input image tensor (1, C, H, W)
        device: Device
        layer_name: Name of layer to extract features from
        save_path: Optional save path
        title: Plot title
        
    Returns:
        matplotlib Figure
    """
    model.eval()
    
    # Hook to capture feature maps
    feature_maps = {}
    
    def hook_fn(name):
        def hook(module, input, output):
            feature_maps[name] = output.detach()
        return hook
    
    # Register hooks
    hooks = []
    if layer_name:
        # Find and hook specific layer
        for name, module in model.named_modules():
            if layer_name in name and isinstance(module, (torch.nn.Conv2d, torch.nn.ReLU)):
                hooks.append(module.register_forward_hook(hook_fn(name)))
                break
    else:
        # Hook first conv layer
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Conv2d):
                hooks.append(module.register_forward_hook(hook_fn(name)))
                break
    
    # Forward pass
    with torch.no_grad():
        image_device = image.to(device)
        _ = model(image_device)
    
    # Remove hooks
    for hook in hooks:
        hook.remove()
    
    if not feature_maps:
        print("No feature maps captured")
        return None
    
    # Get feature maps
    layer_name_used = list(feature_maps.keys())[0]
    features = feature_maps[layer_name_used][0]  # Remove batch dimension
    
    # Select subset of feature maps to display
    num_features = min(16, features.shape[0])
    selected_features = features[:num_features]
    
    # Create plot
    cols = 4
    rows = (num_features + cols - 1) // cols
    fig, axes = plt.subplots(rows + 1, cols, figsize=(12, 3*(rows+1)))
    
    # Show original image
    if image.shape[1] == 1:  # Grayscale
        axes[0, 0].imshow(image[0, 0], cmap='gray')
    else:  # RGB
        img_display = image[0].permute(1, 2, 0).numpy()
        img_display = np.clip(img_display, 0, 1)
        axes[0, 0].imshow(img_display)
    
    axes[0, 0].set_title('Original Image', fontweight='bold')
    axes[0, 0].axis('off')
    
    # Hide other subplots in first row
    for col in range(1, cols):
        axes[0, col].axis('off')
    
    # Show feature maps
    for idx, feature_map in enumerate(selected_features):
        row = 1 + idx // cols
        col = idx % cols
        
        # Normalize feature map for visualization
        fm = feature_map.cpu().numpy()
        fm = (fm - fm.min()) / (fm.max() - fm.min() + 1e-8)
        
        axes[row, col].imshow(fm, cmap='viridis')
        axes[row, col].set_title(f'Feature {idx}', fontweight='bold')
        axes[row, col].axis('off')
    
    # Hide unused subplots
    for idx in range(num_features, rows * cols):
        row = 1 + idx // cols
        col = idx % cols
        axes[row, col].axis('off')
    
    fig.suptitle(f"{title} - {layer_name_used}", fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Feature maps saved to {save_path}")
    
    return fig

def plot_tsne_embeddings(model: torch.nn.Module, data_loader, device: str,
                        num_samples: int = 1000, save_path: Optional[str] = None,
                        title: str = "t-SNE Embeddings") -> plt.Figure:
    """
    Create t-SNE visualization of learned embeddings
    
    Args:
        model: Trained model
        data_loader: Data loader
        device: Device
        num_samples: Number of samples to use
        save_path: Optional save path
        title: Plot title
        
    Returns:
        matplotlib Figure
    """
    model.eval()
    
    # Extract features from the layer before the final classifier
    features = []
    labels = []
    
    # Hook to capture features
    feature_maps = {}
    
    def hook_fn(module, input, output):
        feature_maps['features'] = output.detach()
    
    # Find the layer before final classifier
    layers = list(model.children())
    if hasattr(model, 'fc3'):  # Enhanced model
        hook = model.fc2.register_forward_hook(hook_fn)
    elif hasattr(model, 'fc2'):  # Baseline model
        hook = model.fc1.register_forward_hook(hook_fn)
    else:
        # Find last linear layer before output
        for layer in reversed(layers):
            if isinstance(layer, torch.nn.Linear):
                hook = layer.register_forward_hook(hook_fn)
                break
    
    sample_count = 0
    with torch.no_grad():
        for images, batch_labels in data_loader:
            if sample_count >= num_samples:
                break
                
            images_device = images.to(device)
            _ = model(images_device)
            
            if 'features' in feature_maps:
                batch_features = feature_maps['features'].cpu().numpy()
                features.extend(batch_features)
                labels.extend(batch_labels.numpy())
                sample_count += len(batch_features)
    
    hook.remove()
    
    if not features:
        print("No features extracted")
        return None
    
    # Limit to requested number of samples
    features = np.array(features[:num_samples])
    labels = np.array(labels[:num_samples])
    
    print(f"Running t-SNE on {len(features)} samples with {features.shape[1]} features...")
    
    # Apply t-SNE
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    embeddings_2d = tsne.fit_transform(features)
    
    # Create plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Plot 1: t-SNE colored by class
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    for class_idx in range(10):
        mask = labels == class_idx
        if np.any(mask):
            ax1.scatter(embeddings_2d[mask, 0], embeddings_2d[mask, 1], 
                       c=[colors[class_idx]], label=f'Class {class_idx}', alpha=0.7, s=20)
    
    ax1.set_xlabel('t-SNE 1')
    ax1.set_ylabel('t-SNE 2')
    ax1.set_title('t-SNE Embeddings by Class')
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: PCA for comparison
    print("Running PCA for comparison...")
    pca = PCA(n_components=2)
    pca_embeddings = pca.fit_transform(features)
    
    for class_idx in range(10):
        mask = labels == class_idx
        if np.any(mask):
            ax2.scatter(pca_embeddings[mask, 0], pca_embeddings[mask, 1],
                       c=[colors[class_idx]], label=f'Class {class_idx}', alpha=0.7, s=20)
    
    ax2.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} var)')
    ax2.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} var)')
    ax2.set_title('PCA Embeddings by Class')
    ax2.grid(True, alpha=0.3)
    
    fig.suptitle(title, fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"t-SNE embeddings saved to {save_path}")
    
    return fig

def create_model_comparison_plot(results_list: List[Dict[str, Any]], 
                               model_names: List[str],
                               save_path: Optional[str] = None,
                               title: str = "Model Comparison") -> plt.Figure:
    """
    Compare multiple models' performance
    
    Args:
        results_list: List of evaluation results dictionaries
        model_names: List of model names
        save_path: Optional save path
        title: Plot title
        
    Returns:
        matplotlib Figure
    """
    metrics = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro', 'roc_auc_macro']
    metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC AUC']
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    
    # Plot 1-5: Individual metrics comparison
    for i, (metric, label) in enumerate(zip(metrics, metric_labels)):
        values = [results[metric] for results in results_list]
        
        bars = axes[i].bar(model_names, values, alpha=0.8, 
                          color=plt.cm.Set3(np.linspace(0, 1, len(model_names))))
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            height = bar.get_height()
            axes[i].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
        
        axes[i].set_ylabel(label)
        axes[i].set_title(f'{label} Comparison')
        axes[i].set_ylim([0, 1.1])
        axes[i].grid(axis='y', alpha=0.3)
        axes[i].tick_params(axis='x', rotation=45)
    
    # Plot 6: Overall comparison radar chart
    ax6 = axes[5]
    ax6.axis('off')  # We'll create a custom radar chart
    
    # Create radar chart data
    angles = np.linspace(0, 2*np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]  # Complete the circle
    
    for i, (results, name) in enumerate(zip(results_list, model_names)):
        values = [results[metric] for metric in metrics]
        values += values[:1]  # Complete the circle
        
        color = plt.cm.Set3(i / len(model_names))
        ax6.plot(angles, values, 'o-', linewidth=2, label=name, color=color)
        ax6.fill(angles, values, alpha=0.25, color=color)
    
    ax6.set_xticks(angles[:-1])
    ax6.set_xticklabels(metric_labels)
    ax6.set_ylim(0, 1)
    ax6.set_title('Overall Performance Radar Chart')
    ax6.legend(loc='upper right', bbox_to_anchor=(1.3, 1))
    ax6.grid(True)
    
    fig.suptitle(title, fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Model comparison plot saved to {save_path}")
    
    return fig

def save_all_visualizations(model: torch.nn.Module, test_loader, device: str,
                          results_dir: str, run_name: str = "visualization"):
    """
    Generate and save all visualization types
    
    Args:
        model: Trained model
        test_loader: Test data loader
        device: Device
        results_dir: Results directory
        run_name: Run name for files
    """
    os.makedirs(results_dir, exist_ok=True)
    
    print("Generating comprehensive visualizations...")
    
    # 1. Sample predictions
    fig1 = plot_sample_predictions(
        model, test_loader, device,
        save_path=os.path.join(results_dir, f"{run_name}_sample_predictions.png"),
        title=f"Sample Predictions - {run_name}"
    )
    plt.close(fig1)
    
    # 2. Error analysis
    fig2 = plot_error_analysis(
        model, test_loader, device,
        save_path=os.path.join(results_dir, f"{run_name}_error_analysis.png"),
        title=f"Error Analysis - {run_name}"
    )
    if fig2:
        plt.close(fig2)
    
    # 3. Feature maps (using first test sample)
    data_iter = iter(test_loader)
    sample_image, _ = next(data_iter)
    
    fig3 = plot_feature_maps(
        model, sample_image[:1], device,
        save_path=os.path.join(results_dir, f"{run_name}_feature_maps.png"),
        title=f"Feature Maps - {run_name}"
    )
    if fig3:
        plt.close(fig3)
    
    # 4. t-SNE embeddings
    fig4 = plot_tsne_embeddings(
        model, test_loader, device,
        save_path=os.path.join(results_dir, f"{run_name}_tsne_embeddings.png"),
        title=f"t-SNE Embeddings - {run_name}"
    )
    if fig4:
        plt.close(fig4)
    
    print(f"All visualizations saved to {results_dir}/")

if __name__ == "__main__":
    print("Visualization module loaded successfully!")
    
    # Test with dummy data
    dummy_image = torch.randn(1, 1, 64, 64)
    print(f"Dummy image shape: {dummy_image.shape}")
    print("Visualization utilities ready!")
