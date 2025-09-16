"""
Comprehensive evaluation metrics and visualization for Sign Language Digits Recognition.
Includes accuracy, precision, recall, F1, confusion matrix, ROC curves, and more.
"""

import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
    precision_recall_curve, average_precision_score
)
from sklearn.preprocessing import label_binarize
from typing import Dict, Any, List, Tuple, Optional
import os
from tqdm import tqdm
import json

class ModelEvaluator:
    """Comprehensive model evaluation with multiple metrics and visualizations"""
    
    def __init__(self, num_classes: int = 10, class_names: Optional[List[str]] = None):
        """
        Initialize evaluator
        
        Args:
            num_classes: Number of classes
            class_names: Optional list of class names
        """
        self.num_classes = num_classes
        self.class_names = class_names or [str(i) for i in range(num_classes)]
        
    def evaluate_model(self, model: torch.nn.Module, data_loader, device: str,
                      return_predictions: bool = True) -> Dict[str, Any]:
        """
        Comprehensive model evaluation
        
        Args:
            model: PyTorch model to evaluate
            data_loader: Data loader for evaluation
            device: Device to run evaluation on
            return_predictions: Whether to return predictions and probabilities
            
        Returns:
            Dictionary with comprehensive evaluation results
        """
        model.eval()
        
        all_predictions = []
        all_probabilities = []
        all_targets = []
        all_losses = []
        
        criterion = torch.nn.CrossEntropyLoss(reduction='none')
        
        print("Evaluating model...")
        with torch.no_grad():
            for data, target in tqdm(data_loader, desc="Evaluation", leave=False):
                data, target = data.to(device), target.to(device)
                
                output = model(data)
                loss = criterion(output, target)
                
                # Get probabilities and predictions
                probabilities = F.softmax(output, dim=1)
                predictions = output.argmax(dim=1)
                
                all_predictions.extend(predictions.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
                all_targets.extend(target.cpu().numpy())
                all_losses.extend(loss.cpu().numpy())
        
        # Convert to numpy arrays
        y_true = np.array(all_targets)
        y_pred = np.array(all_predictions)
        y_proba = np.array(all_probabilities)
        losses = np.array(all_losses)
        
        # Calculate metrics
        results = self._calculate_metrics(y_true, y_pred, y_proba, losses)
        
        if return_predictions:
            results['predictions'] = {
                'y_true': y_true,
                'y_pred': y_pred,
                'y_proba': y_proba,
                'losses': losses
            }
        
        return results
    
    def _calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray,
                          y_proba: np.ndarray, losses: np.ndarray) -> Dict[str, Any]:
        """Calculate comprehensive metrics"""
        
        # Basic metrics
        accuracy = accuracy_score(y_true, y_pred)
        
        # Per-class and averaged metrics
        precision_macro = precision_score(y_true, y_pred, average='macro', zero_division=0)
        precision_weighted = precision_score(y_true, y_pred, average='weighted', zero_division=0)
        precision_per_class = precision_score(y_true, y_pred, average=None, zero_division=0)
        
        recall_macro = recall_score(y_true, y_pred, average='macro', zero_division=0)
        recall_weighted = recall_score(y_true, y_pred, average='weighted', zero_division=0)
        recall_per_class = recall_score(y_true, y_pred, average=None, zero_division=0)
        
        f1_macro = f1_score(y_true, y_pred, average='macro', zero_division=0)
        f1_weighted = f1_score(y_true, y_pred, average='weighted', zero_division=0)
        f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)
        
        # ROC AUC metrics (one-vs-rest)
        y_true_bin = label_binarize(y_true, classes=list(range(self.num_classes)))
        if self.num_classes == 2:
            y_true_bin = np.column_stack([1 - y_true_bin, y_true_bin])
        
        # ROC AUC per class
        roc_auc_per_class = []
        fpr_per_class = []
        tpr_per_class = []
        
        for i in range(self.num_classes):
            if np.sum(y_true_bin[:, i]) > 0:  # Check if class exists in true labels
                fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_proba[:, i])
                roc_auc = auc(fpr, tpr)
                roc_auc_per_class.append(roc_auc)
                fpr_per_class.append(fpr)
                tpr_per_class.append(tpr)
            else:
                roc_auc_per_class.append(0.0)
                fpr_per_class.append(np.array([0, 1]))
                tpr_per_class.append(np.array([0, 0]))
        
        # Macro and micro averaged ROC AUC
        roc_auc_macro = np.mean(roc_auc_per_class)
        
        # Micro-averaged ROC (treat as binary classification problem)
        fpr_micro, tpr_micro, _ = roc_curve(y_true_bin.ravel(), y_proba.ravel())
        roc_auc_micro = auc(fpr_micro, tpr_micro)
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        # Classification report
        class_report = classification_report(
            y_true, y_pred, 
            target_names=self.class_names,
            output_dict=True,
            zero_division=0
        )
        
        # Loss statistics
        avg_loss = np.mean(losses)
        loss_std = np.std(losses)
        
        return {
            'accuracy': accuracy,
            'precision_macro': precision_macro,
            'precision_weighted': precision_weighted,
            'precision_per_class': precision_per_class.tolist(),
            'recall_macro': recall_macro,
            'recall_weighted': recall_weighted,
            'recall_per_class': recall_per_class.tolist(),
            'f1_macro': f1_macro,
            'f1_weighted': f1_weighted,
            'f1_per_class': f1_per_class.tolist(),
            'roc_auc_macro': roc_auc_macro,
            'roc_auc_micro': roc_auc_micro,
            'roc_auc_per_class': roc_auc_per_class,
            'confusion_matrix': cm.tolist(),
            'classification_report': class_report,
            'average_loss': avg_loss,
            'loss_std': loss_std,
            'roc_curves': {
                'fpr_per_class': [fpr.tolist() for fpr in fpr_per_class],
                'tpr_per_class': [tpr.tolist() for tpr in tpr_per_class],
                'fpr_micro': fpr_micro.tolist(),
                'tpr_micro': tpr_micro.tolist()
            }
        }
    
    def plot_confusion_matrix(self, cm: np.ndarray, save_path: Optional[str] = None,
                             title: str = "Confusion Matrix", normalize: bool = True) -> plt.Figure:
        """
        Plot confusion matrix as heatmap
        
        Args:
            cm: Confusion matrix
            save_path: Optional path to save plot
            title: Plot title
            normalize: Whether to normalize by row (true class)
            
        Returns:
            matplotlib Figure
        """
        fig, ax = plt.subplots(figsize=(10, 8))
        
        if normalize:
            cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            cm_display = cm_normalized
            fmt = '.2%'
            title = title + " (Normalized)"
        else:
            cm_display = cm
            fmt = 'd'
        
        # Create heatmap
        sns.heatmap(cm_display, annot=True, fmt=fmt, cmap='Blues',
                   xticklabels=self.class_names, yticklabels=self.class_names,
                   ax=ax, cbar_kws={'label': 'Percentage' if normalize else 'Count'})
        
        ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
        ax.set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
        ax.set_ylabel('True Label', fontsize=12, fontweight='bold')
        
        # Add accuracy for each class
        if normalize:
            class_accuracies = np.diag(cm_normalized)
            for i, acc in enumerate(class_accuracies):
                ax.text(i + 0.5, i - 0.1, f'Acc: {acc:.1%}', 
                       ha='center', va='center', fontweight='bold', color='red')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confusion matrix saved to {save_path}")
        
        return fig
    
    def plot_roc_curves(self, roc_data: Dict[str, Any], save_path: Optional[str] = None,
                       title: str = "ROC Curves") -> plt.Figure:
        """
        Plot ROC curves for all classes
        
        Args:
            roc_data: ROC curve data from evaluation results
            save_path: Optional path to save plot
            title: Plot title
            
        Returns:
            matplotlib Figure
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Plot 1: All class ROC curves
        colors = plt.cm.tab10(np.linspace(0, 1, self.num_classes))
        
        for i in range(self.num_classes):
            fpr = np.array(roc_data['fpr_per_class'][i])
            tpr = np.array(roc_data['tpr_per_class'][i])
            auc_score = roc_data.get('roc_auc_per_class', [0]*self.num_classes)[i]
            
            ax1.plot(fpr, tpr, color=colors[i], linewidth=2,
                    label=f'Class {self.class_names[i]} (AUC = {auc_score:.3f})')
        
        # Plot micro-average ROC
        fpr_micro = np.array(roc_data['fpr_micro'])
        tpr_micro = np.array(roc_data['tpr_micro'])
        auc_micro = roc_data.get('roc_auc_micro', 0)
        
        ax1.plot(fpr_micro, tpr_micro, color='deeppink', linestyle='--', linewidth=3,
                label=f'Micro-average (AUC = {auc_micro:.3f})')
        
        # Plot macro-average (approximate)
        auc_macro = roc_data.get('roc_auc_macro', 0)
        ax1.plot([0, 1], [0, 1], 'k--', alpha=0.6, label='Random Classifier')
        
        ax1.set_xlim([0.0, 1.0])
        ax1.set_ylim([0.0, 1.05])
        ax1.set_xlabel('False Positive Rate', fontweight='bold')
        ax1.set_ylabel('True Positive Rate', fontweight='bold')
        ax1.set_title(f'ROC Curves (Macro AUC = {auc_macro:.3f})', fontweight='bold')
        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax1.grid(alpha=0.3)
        
        # Plot 2: AUC scores bar chart
        auc_scores = roc_data.get('roc_auc_per_class', [0]*self.num_classes)
        x_pos = np.arange(len(self.class_names))
        
        bars = ax2.bar(x_pos, auc_scores, color=colors, alpha=0.7, edgecolor='black')
        ax2.axhline(y=auc_macro, color='red', linestyle='--', linewidth=2, 
                   label=f'Macro Average ({auc_macro:.3f})')
        ax2.axhline(y=auc_micro, color='deeppink', linestyle='--', linewidth=2,
                   label=f'Micro Average ({auc_micro:.3f})')
        
        # Add value labels on bars
        for bar, score in zip(bars, auc_scores):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{score:.3f}', ha='center', va='bottom', fontweight='bold')
        
        ax2.set_xlabel('Class', fontweight='bold')
        ax2.set_ylabel('AUC Score', fontweight='bold')
        ax2.set_title('AUC Scores by Class', fontweight='bold')
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(self.class_names)
        ax2.set_ylim([0, 1.1])
        ax2.legend()
        ax2.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"ROC curves saved to {save_path}")
        
        return fig
    
    def plot_precision_recall_curves(self, y_true: np.ndarray, y_proba: np.ndarray,
                                    save_path: Optional[str] = None,
                                    title: str = "Precision-Recall Curves") -> plt.Figure:
        """
        Plot precision-recall curves for all classes
        
        Args:
            y_true: True labels
            y_proba: Predicted probabilities
            save_path: Optional path to save plot
            title: Plot title
            
        Returns:
            matplotlib Figure
        """
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Binarize labels
        y_true_bin = label_binarize(y_true, classes=list(range(self.num_classes)))
        if self.num_classes == 2:
            y_true_bin = np.column_stack([1 - y_true_bin, y_true_bin])
        
        colors = plt.cm.tab10(np.linspace(0, 1, self.num_classes))
        
        for i in range(self.num_classes):
            if np.sum(y_true_bin[:, i]) > 0:
                precision, recall, _ = precision_recall_curve(y_true_bin[:, i], y_proba[:, i])
                avg_precision = average_precision_score(y_true_bin[:, i], y_proba[:, i])
                
                ax.plot(recall, precision, color=colors[i], linewidth=2,
                       label=f'Class {self.class_names[i]} (AP = {avg_precision:.3f})')
        
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('Recall', fontweight='bold')
        ax.set_ylabel('Precision', fontweight='bold')
        ax.set_title(title, fontweight='bold')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Precision-recall curves saved to {save_path}")
        
        return fig
    
    def plot_class_performance_summary(self, results: Dict[str, Any],
                                     save_path: Optional[str] = None,
                                     title: str = "Class Performance Summary") -> plt.Figure:
        """
        Create comprehensive class performance summary plot
        
        Args:
            results: Evaluation results dictionary
            save_path: Optional path to save plot
            title: Plot title
            
        Returns:
            matplotlib Figure
        """
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        x_pos = np.arange(len(self.class_names))
        
        # 1. Precision, Recall, F1 by class
        precision = results['precision_per_class']
        recall = results['recall_per_class']
        f1 = results['f1_per_class']
        
        width = 0.25
        ax1.bar(x_pos - width, precision, width, label='Precision', alpha=0.8)
        ax1.bar(x_pos, recall, width, label='Recall', alpha=0.8)
        ax1.bar(x_pos + width, f1, width, label='F1-Score', alpha=0.8)
        
        ax1.set_xlabel('Class')
        ax1.set_ylabel('Score')
        ax1.set_title('Precision, Recall, F1-Score by Class')
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(self.class_names)
        ax1.legend()
        ax1.grid(axis='y', alpha=0.3)
        ax1.set_ylim([0, 1.1])
        
        # 2. ROC AUC by class
        auc_scores = results['roc_auc_per_class']
        bars = ax2.bar(x_pos, auc_scores, alpha=0.8, color='orange')
        
        # Add macro/micro averages
        ax2.axhline(y=results['roc_auc_macro'], color='red', linestyle='--',
                   label=f"Macro Avg ({results['roc_auc_macro']:.3f})")
        ax2.axhline(y=results['roc_auc_micro'], color='blue', linestyle='--',
                   label=f"Micro Avg ({results['roc_auc_micro']:.3f})")
        
        # Add value labels
        for bar, score in zip(bars, auc_scores):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{score:.3f}', ha='center', va='bottom', fontweight='bold')
        
        ax2.set_xlabel('Class')
        ax2.set_ylabel('ROC AUC')
        ax2.set_title('ROC AUC by Class')
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(self.class_names)
        ax2.legend()
        ax2.grid(axis='y', alpha=0.3)
        ax2.set_ylim([0, 1.1])
        
        # 3. Class distribution in confusion matrix (diagonal)
        cm = np.array(results['confusion_matrix'])
        class_accuracies = np.diag(cm) / np.sum(cm, axis=1)
        class_support = np.sum(cm, axis=1)
        
        bars = ax3.bar(x_pos, class_accuracies, alpha=0.8, color='green')
        
        # Add value labels
        for bar, acc, support in zip(bars, class_accuracies, class_support):
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{acc:.3f}\n(n={support})', ha='center', va='bottom', fontweight='bold')
        
        ax3.set_xlabel('Class')
        ax3.set_ylabel('Class Accuracy')
        ax3.set_title('Per-Class Accuracy')
        ax3.set_xticks(x_pos)
        ax3.set_xticklabels(self.class_names)
        ax3.grid(axis='y', alpha=0.3)
        ax3.set_ylim([0, 1.1])
        
        # 4. Overall metrics summary
        metrics_names = ['Accuracy', 'Precision\n(Macro)', 'Recall\n(Macro)', 
                        'F1\n(Macro)', 'ROC AUC\n(Macro)', 'ROC AUC\n(Micro)']
        metrics_values = [
            results['accuracy'],
            results['precision_macro'],
            results['recall_macro'],
            results['f1_macro'],
            results['roc_auc_macro'],
            results['roc_auc_micro']
        ]
        
        bars = ax4.bar(range(len(metrics_names)), metrics_values, 
                      color=['blue', 'orange', 'green', 'red', 'purple', 'brown'], alpha=0.8)
        
        # Add value labels
        for bar, value in zip(bars, metrics_values):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
        
        ax4.set_ylabel('Score')
        ax4.set_title('Overall Performance Metrics')
        ax4.set_xticks(range(len(metrics_names)))
        ax4.set_xticklabels(metrics_names, rotation=45, ha='right')
        ax4.grid(axis='y', alpha=0.3)
        ax4.set_ylim([0, 1.1])
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Class performance summary saved to {save_path}")
        
        return fig
    
    def save_classification_report(self, results: Dict[str, Any], save_path: str):
        """
        Save detailed classification report to text file
        
        Args:
            results: Evaluation results
            save_path: Path to save report
        """
        with open(save_path, 'w') as f:
            f.write("CLASSIFICATION REPORT\n")
            f.write("=" * 50 + "\n\n")
            
            # Overall metrics
            f.write("OVERALL METRICS:\n")
            f.write(f"Accuracy: {results['accuracy']:.4f}\n")
            f.write(f"Macro Precision: {results['precision_macro']:.4f}\n")
            f.write(f"Macro Recall: {results['recall_macro']:.4f}\n")
            f.write(f"Macro F1-Score: {results['f1_macro']:.4f}\n")
            f.write(f"Weighted Precision: {results['precision_weighted']:.4f}\n")
            f.write(f"Weighted Recall: {results['recall_weighted']:.4f}\n")
            f.write(f"Weighted F1-Score: {results['f1_weighted']:.4f}\n")
            f.write(f"ROC AUC (Macro): {results['roc_auc_macro']:.4f}\n")
            f.write(f"ROC AUC (Micro): {results['roc_auc_micro']:.4f}\n")
            f.write(f"Average Loss: {results['average_loss']:.4f}\n")
            f.write(f"Loss Std: {results['loss_std']:.4f}\n\n")
            
            # Per-class metrics
            f.write("PER-CLASS METRICS:\n")
            f.write(f"{'Class':<10} {'Precision':<10} {'Recall':<10} {'F1-Score':<10} {'ROC AUC':<10}\n")
            f.write("-" * 60 + "\n")
            
            for i, class_name in enumerate(self.class_names):
                precision = results['precision_per_class'][i]
                recall = results['recall_per_class'][i]
                f1 = results['f1_per_class'][i]
                auc = results['roc_auc_per_class'][i]
                
                f.write(f"{class_name:<10} {precision:<10.4f} {recall:<10.4f} {f1:<10.4f} {auc:<10.4f}\n")
            
            # Sklearn classification report
            f.write("\n\nDETAILED CLASSIFICATION REPORT:\n")
            from sklearn.metrics import classification_report
            
            # This would need the actual predictions to generate
            if 'classification_report' in results:
                f.write(str(results['classification_report']))
        
        print(f"Classification report saved to {save_path}")

def evaluate_and_save_results(model: torch.nn.Module, test_loader, device: str,
                            results_dir: str, run_name: str = "evaluation",
                            num_classes: int = 10) -> Dict[str, Any]:
    """
    Complete evaluation pipeline with all metrics and visualizations
    
    Args:
        model: Trained model to evaluate
        test_loader: Test data loader
        device: Device to run on
        results_dir: Directory to save results
        run_name: Name for this evaluation run
        num_classes: Number of classes
        
    Returns:
        Dictionary with evaluation results
    """
    os.makedirs(results_dir, exist_ok=True)
    
    # Initialize evaluator
    evaluator = ModelEvaluator(num_classes=num_classes)
    
    # Run evaluation
    print("Running comprehensive evaluation...")
    results = evaluator.evaluate_model(model, test_loader, device)
    
    # Extract predictions for plotting
    predictions = results.pop('predictions')
    y_true = predictions['y_true']
    y_pred = predictions['y_pred']
    y_proba = predictions['y_proba']
    
    # Generate all plots
    print("Generating visualizations...")
    
    # 1. Confusion Matrix
    cm = np.array(results['confusion_matrix'])
    fig1 = evaluator.plot_confusion_matrix(
        cm, 
        save_path=os.path.join(results_dir, f"{run_name}_confusion_matrix.png"),
        title=f"Confusion Matrix - {run_name}"
    )
    plt.close(fig1)
    
    # 2. ROC Curves
    fig2 = evaluator.plot_roc_curves(
        results['roc_curves'],
        save_path=os.path.join(results_dir, f"{run_name}_roc_curves.png"),
        title=f"ROC Curves - {run_name}"
    )
    plt.close(fig2)
    
    # 3. Precision-Recall Curves
    fig3 = evaluator.plot_precision_recall_curves(
        y_true, y_proba,
        save_path=os.path.join(results_dir, f"{run_name}_pr_curves.png"),
        title=f"Precision-Recall Curves - {run_name}"
    )
    plt.close(fig3)
    
    # 4. Class Performance Summary
    fig4 = evaluator.plot_class_performance_summary(
        results,
        save_path=os.path.join(results_dir, f"{run_name}_performance_summary.png"),
        title=f"Performance Summary - {run_name}"
    )
    plt.close(fig4)
    
    # 5. Save classification report
    evaluator.save_classification_report(
        results,
        os.path.join(results_dir, f"{run_name}_classification_report.txt")
    )
    
    # 6. Save detailed results as JSON
    results_copy = results.copy()
    # Convert numpy arrays to lists for JSON serialization
    for key in results_copy:
        if isinstance(results_copy[key], np.ndarray):
            results_copy[key] = results_copy[key].tolist()
    
    with open(os.path.join(results_dir, f"{run_name}_detailed_results.json"), 'w') as f:
        json.dump(results_copy, f, indent=2)
    
    print(f"Evaluation completed! Results saved to {results_dir}/")
    print(f"Test Accuracy: {results['accuracy']:.4f}")
    print(f"Macro F1-Score: {results['f1_macro']:.4f}")
    print(f"ROC AUC (Macro): {results['roc_auc_macro']:.4f}")
    
    return results

if __name__ == "__main__":
    # Test evaluator initialization
    evaluator = ModelEvaluator(num_classes=10)
    print("Evaluation module loaded successfully!")
    
    # Test with dummy data
    y_true = np.random.randint(0, 10, 100)
    y_pred = np.random.randint(0, 10, 100)
    y_proba = np.random.rand(100, 10)
    y_proba = y_proba / y_proba.sum(axis=1, keepdims=True)  # Normalize
    
    # Test metrics calculation
    results = evaluator._calculate_metrics(y_true, y_pred, y_proba, np.random.rand(100))
    print("Metrics calculation test passed!")
    print(f"Test accuracy: {results['accuracy']:.3f}")
    print(f"Test macro F1: {results['f1_macro']:.3f}")
