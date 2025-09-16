"""
Main execution pipeline for Sign Language Digits Recognition.
Provides both quick runs and comprehensive hyperparameter sweeps.
"""

import utils.session
import os
import sys
import json
import time
import torch
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, Any, Optional
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

# Import all modules
from config import Config, SWEEP_CONFIG, QUICK_CONFIG, RTX_4060_CONFIG
from data_loader import perform_eda, create_cross_validation_splits
from preprocessing import create_data_loaders, show_augmentation_examples, verify_data_pipeline
from models import build_model
from training import train_model, save_training_results
from evaluation import evaluate_and_save_results
from visualization import save_all_visualizations
from hyperparameter_sweep import HyperparameterSweep, plot_hyperparameter_analysis, create_data_efficiency_study

def set_seeds(seed: int = 42):
    """Set all random seeds for reproducibility"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    import random
    random.seed(seed)
    
    # Make CUDA operations deterministic
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def setup_results_directory(base_dir: str = "./results") -> str:
    """Create timestamped results directory"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = os.path.join(base_dir, f"run_{timestamp}")
    os.makedirs(results_dir, exist_ok=True)
    return results_dir

def train_single_run(config: Dict[str, Any], train_loader, val_loader, test_loader) -> Dict[str, Any]:
    """
    Train a single model run
    
    Args:
        config: Configuration dictionary
        train_loader, val_loader, test_loader: Data loaders
        
    Returns:
        Dictionary with training and evaluation results
    """
    device = config.get('DEVICE', 'cpu')
    
    # Build model
    model = build_model(config)
    
    # Train model
    model, metrics, training_info = train_model(
        model, train_loader, val_loader, config
    )
    
    # Evaluate on validation set
    from evaluation import ModelEvaluator
    evaluator = ModelEvaluator(num_classes=config.get('NUM_CLASSES', 10))
    val_results = evaluator.evaluate_model(model, val_loader, device, return_predictions=False)
    
    # Evaluate on test set
    test_results = evaluator.evaluate_model(model, test_loader, device, return_predictions=False)
    
    # Compile results
    results = {
        'val_accuracy': val_results['accuracy'],
        'val_precision_macro': val_results['precision_macro'],
        'val_recall_macro': val_results['recall_macro'],
        'val_f1_macro': val_results['f1_macro'],
        'val_roc_auc_macro': val_results['roc_auc_macro'],
        'test_accuracy': test_results['accuracy'],
        'test_precision_macro': test_results['precision_macro'],
        'test_recall_macro': test_results['recall_macro'],
        'test_f1_macro': test_results['f1_macro'],
        'test_roc_auc_macro': test_results['roc_auc_macro'],
        'training_info': training_info,
        'best_epoch': training_info.get('best_epoch', -1),
        'total_training_time': training_info.get('total_time', 0),
        'early_stopped': training_info.get('early_stopped', False)
    }
    
    return results

def quick_run(data_dir: str, results_dir: Optional[str] = None) -> Dict[str, Any]:
    """
    Run a quick test with default best-guess configuration
    
    Args:
        data_dir: Path to dataset directory
        results_dir: Optional results directory
        
    Returns:
        Dictionary with results
    """
    print("="*60)
    print("QUICK RUN - SIGN LANGUAGE DIGITS RECOGNITION")
    print("="*60)
    
    # Setup
    if results_dir is None:
        results_dir = setup_results_directory()
    
    config = Config()
    config.DATA_DIR = data_dir
    
    # Apply quick config
    for key, value in QUICK_CONFIG.items():
        if hasattr(config, key.upper()):
            setattr(config, key.upper(), value)
    
    set_seeds(config.SEED)
    
    print(f"Results will be saved to: {results_dir}")
    print(f"Device: {config.DEVICE}")
    print(f"Configuration: {QUICK_CONFIG}")
    
    # Data preparation
    print("\n1. Data Preparation and EDA")
    print("-" * 30)
    eda_results = perform_eda(data_dir, config.SEED, results_dir)
    
    # Show augmentation examples
    print("\n2. Data Preprocessing and Augmentation")
    print("-" * 30)
    fig_aug = show_augmentation_examples(
        eda_results['paths']['train_paths'][:50],
        eda_results['paths']['train_labels'][:50],
        config.to_dict(),
        save_path=os.path.join(results_dir, "augmentation_examples.png")
    )
    import matplotlib.pyplot as plt
    plt.close(fig_aug)
    
    # Create data loaders
    train_loader, val_loader, test_loader, dataset_stats = create_data_loaders(
        eda_results['paths']['train_paths'],
        eda_results['paths']['train_labels'],
        eda_results['paths']['val_paths'],
        eda_results['paths']['val_labels'],
        eda_results['paths']['test_paths'],
        eda_results['paths']['test_labels'],
        config.to_dict()
    )
    
    # Verify data pipeline
    verify_data_pipeline(
        train_loader, val_loader, test_loader, config.to_dict(),
        save_path=os.path.join(results_dir, "data_pipeline_verification.png")
    )
    
    # Model training and evaluation
    print("\n3. Model Training")
    print("-" * 30)
    
    results = train_single_run(config.to_dict(), train_loader, val_loader, test_loader)
    
    # Save training results
    from training import TrainingMetrics
    metrics = TrainingMetrics()  # This would need to be passed from training
    save_training_results(metrics, results['training_info'], results_dir, "quick_run")
    
    # Comprehensive evaluation
    print("\n4. Model Evaluation")
    print("-" * 30)
    
    # Rebuild model for evaluation (load best weights)
    model = build_model(config.to_dict())
    
    # Evaluate and save results
    eval_results = evaluate_and_save_results(
        model, test_loader, config.DEVICE, results_dir, "quick_run"
    )
    
    # Generate visualizations
    print("\n5. Generating Visualizations")
    print("-" * 30)
    save_all_visualizations(model, test_loader, config.DEVICE, results_dir, "quick_run")
    
    # Save final summary
    summary = {
        'run_type': 'quick_run',
        'timestamp': datetime.now().isoformat(),
        'config': config.to_dict(),
        'dataset_stats': dataset_stats,
        'results': results,
        'evaluation': eval_results
    }
    
    with open(os.path.join(results_dir, "quick_run_summary.json"), 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    
    print("\n" + "="*60)
    print("QUICK RUN COMPLETED!")
    print(f"Results saved to: {results_dir}")
    print(f"Test Accuracy: {results['test_accuracy']:.3f}")
    print(f"Test F1 (Macro): {results['test_f1_macro']:.3f}")
    print(f"Training Time: {results['total_training_time']:.1f}s")
    print("="*60)
    
    return summary

def run_hyperparameter_sweep(data_dir: str, results_dir: Optional[str] = None,
                           search_type: str = "random", max_trials: int = 50,
                           include_data_efficiency: bool = True) -> pd.DataFrame:
    """
    Run comprehensive hyperparameter sweep
    
    Args:
        data_dir: Path to dataset directory
        results_dir: Optional results directory
        search_type: "grid" or "random"
        max_trials: Maximum trials for random search
        include_data_efficiency: Whether to include data efficiency study
        
    Returns:
        DataFrame with sweep results
    """
    print("="*60)
    print("HYPERPARAMETER SWEEP - SIGN LANGUAGE DIGITS RECOGNITION")
    print("="*60)
    
    # Setup
    if results_dir is None:
        results_dir = setup_results_directory()
    
    config = Config()
    config.DATA_DIR = data_dir
    set_seeds(config.SEED)
    
    print(f"Results will be saved to: {results_dir}")
    print(f"Search type: {search_type}")
    if search_type == "random":
        print(f"Max trials: {max_trials}")
    print(f"Device: {config.DEVICE}")
    
    # Data preparation
    print("\n1. Data Preparation")
    print("-" * 30)
    eda_results = perform_eda(data_dir, config.SEED, results_dir)
    
    # Create base data loaders
    train_loader, val_loader, test_loader, dataset_stats = create_data_loaders(
        eda_results['paths']['train_paths'],
        eda_results['paths']['train_labels'],
        eda_results['paths']['val_paths'],
        eda_results['paths']['val_labels'],
        eda_results['paths']['test_paths'],
        eda_results['paths']['test_labels'],
        config.to_dict()
    )
    
    # Initialize hyperparameter sweep
    print("\n2. Hyperparameter Sweep")
    print("-" * 30)
    
    sweep = HyperparameterSweep(
        SWEEP_CONFIG, 
        results_dir=results_dir,
        search_type=search_type,
        max_trials=max_trials if search_type == "random" else None,
        seed=config.SEED
    )
    
    # Run sweep
    def train_fn(trial_config, train_loader, val_loader, test_loader):
        return train_single_run(trial_config, train_loader, val_loader, test_loader)
    
    results_df = sweep.run_sweep(
        config.to_dict(), train_fn, train_loader, val_loader, test_loader
    )
    
    # Analyze results
    print("\n3. Analyzing Results")
    print("-" * 30)
    analysis = sweep.analyze_results(top_k=10)
    
    # Generate hyperparameter analysis plots
    plot_hyperparameter_analysis(results_df, SWEEP_CONFIG, results_dir)
    
    # Print top results
    print("\nTOP 5 RESULTS BY VALIDATION ACCURACY:")
    print("-" * 50)
    successful_df = results_df[results_df['status'] == 'completed']
    if not successful_df.empty:
        top_5 = successful_df.nlargest(5, 'val_accuracy')
        for idx, (_, row) in enumerate(top_5.iterrows()):
            print(f"{idx+1}. Val Acc: {row['val_accuracy']:.3f}, "
                  f"Test Acc: {row['test_accuracy']:.3f}")
            print(f"   Config: {row['config']}")
    
    # Data efficiency study
    if include_data_efficiency:
        print("\n4. Data Efficiency Study")
        print("-" * 30)
        
        # Use best configuration from sweep
        if not successful_df.empty:
            best_config = successful_df.loc[successful_df['val_accuracy'].idxmax(), 'full_config']
        else:
            best_config = config.to_dict()
        
        data_eff_results = create_data_efficiency_study(
            best_config,
            train_fn,
            eda_results['paths']['train_paths'],
            eda_results['paths']['train_labels'],
            eda_results['paths']['val_paths'],
            eda_results['paths']['val_labels'],
            eda_results['paths']['test_paths'],
            eda_results['paths']['test_labels'],
            results_dir=results_dir
        )
    
    # Final evaluation with best model
    print("\n5. Final Evaluation with Best Model")
    print("-" * 30)
    
    if not successful_df.empty:
        best_row = successful_df.loc[successful_df['val_accuracy'].idxmax()]
        best_config = best_row['full_config']
        
        # Retrain best model
        print("Retraining best model...")
        best_results = train_single_run(best_config, train_loader, val_loader, test_loader)
        
        # Build and evaluate best model
        best_model = build_model(best_config)
        
        # Comprehensive evaluation
        eval_results = evaluate_and_save_results(
            best_model, test_loader, config.DEVICE, results_dir, "best_model"
        )
        
        # Generate visualizations
        save_all_visualizations(best_model, test_loader, config.DEVICE, results_dir, "best_model")
    
    print("\n" + "="*60)
    print("HYPERPARAMETER SWEEP COMPLETED!")
    print(f"Results saved to: {results_dir}")
    print(f"Total trials: {len(results_df)}")
    print(f"Successful trials: {len(successful_df)}")
    if not successful_df.empty:
        print(f"Best validation accuracy: {successful_df['val_accuracy'].max():.3f}")
        print(f"Best test accuracy: {successful_df['test_accuracy'].max():.3f}")
    print("="*60)
    
    return results_df

def run_cross_validation(data_dir: str, config_dict: Optional[Dict[str, Any]] = None,
                        n_folds: int = 5, results_dir: Optional[str] = None) -> Dict[str, Any]:
    """
    Run k-fold cross-validation
    
    Args:
        data_dir: Path to dataset directory
        config_dict: Optional configuration dictionary
        n_folds: Number of CV folds
        results_dir: Optional results directory
        
    Returns:
        Dictionary with CV results
    """
    print("="*60)
    print("CROSS-VALIDATION - SIGN LANGUAGE DIGITS RECOGNITION")
    print("="*60)
    
    # Setup
    if results_dir is None:
        results_dir = setup_results_directory()
    
    config = Config()
    config.DATA_DIR = data_dir
    
    if config_dict:
        for key, value in config_dict.items():
            if hasattr(config, key):
                setattr(config, key, value)
    
    set_seeds(config.SEED)
    
    print(f"Results will be saved to: {results_dir}")
    print(f"Number of folds: {n_folds}")
    print(f"Device: {config.DEVICE}")
    
    # Data preparation
    print("\n1. Data Preparation")
    print("-" * 30)
    eda_results = perform_eda(data_dir, config.SEED, results_dir)
    
    # Create CV splits
    cv_splits = create_cross_validation_splits(
        eda_results['paths']['train_paths'] + eda_results['paths']['val_paths'],
        eda_results['paths']['train_labels'] + eda_results['paths']['val_labels'],
        n_splits=n_folds,
        seed=config.SEED
    )
    
    # Run CV
    print("\n2. Cross-Validation Training")
    print("-" * 30)
    
    all_paths = eda_results['paths']['train_paths'] + eda_results['paths']['val_paths']
    all_labels = eda_results['paths']['train_labels'] + eda_results['paths']['val_labels']
    
    cv_results = []
    
    for fold, (train_idx, val_idx) in enumerate(cv_splits):
        print(f"\nFold {fold + 1}/{n_folds}")
        print("-" * 20)
        
        # Create fold data
        fold_train_paths = [all_paths[i] for i in train_idx]
        fold_train_labels = [all_labels[i] for i in train_idx]
        fold_val_paths = [all_paths[i] for i in val_idx]
        fold_val_labels = [all_labels[i] for i in val_idx]
        
        # Create data loaders
        train_loader, val_loader, test_loader, _ = create_data_loaders(
            fold_train_paths, fold_train_labels,
            fold_val_paths, fold_val_labels,
            eda_results['paths']['test_paths'],
            eda_results['paths']['test_labels'],
            config.to_dict()
        )
        
        # Train model
        fold_results = train_single_run(config.to_dict(), train_loader, val_loader, test_loader)
        fold_results['fold'] = fold + 1
        cv_results.append(fold_results)
        
        print(f"Fold {fold + 1} - Val Acc: {fold_results['val_accuracy']:.3f}, "
              f"Test Acc: {fold_results['test_accuracy']:.3f}")
    
    # Analyze CV results
    print("\n3. Cross-Validation Analysis")
    print("-" * 30)
    
    cv_df = pd.DataFrame(cv_results)
    
    # Calculate statistics
    metrics = ['val_accuracy', 'val_f1_macro', 'test_accuracy', 'test_f1_macro']
    cv_stats = {}
    
    for metric in metrics:
        values = cv_df[metric].values
        cv_stats[metric] = {
            'mean': np.mean(values),
            'std': np.std(values),
            'min': np.min(values),
            'max': np.max(values)
        }
    
    # Print results
    print("\nCROSS-VALIDATION RESULTS:")
    print("-" * 40)
    for metric, stats in cv_stats.items():
        print(f"{metric}:")
        print(f"  Mean ± Std: {stats['mean']:.3f} ± {stats['std']:.3f}")
        print(f"  Range: [{stats['min']:.3f}, {stats['max']:.3f}]")
    
    # Save results
    cv_df.to_csv(os.path.join(results_dir, "cv_results.csv"), index=False)
    
    with open(os.path.join(results_dir, "cv_summary.json"), 'w') as f:
        json.dump({
            'n_folds': n_folds,
            'config': config.to_dict(),
            'statistics': cv_stats,
            'individual_results': cv_results
        }, f, indent=2, default=str)
    
    print("\n" + "="*60)
    print("CROSS-VALIDATION COMPLETED!")
    print(f"Results saved to: {results_dir}")
    print(f"Mean validation accuracy: {cv_stats['val_accuracy']['mean']:.3f} ± {cv_stats['val_accuracy']['std']:.3f}")
    print(f"Mean test accuracy: {cv_stats['test_accuracy']['mean']:.3f} ± {cv_stats['test_accuracy']['std']:.3f}")
    print("="*60)
    
    return {
        'statistics': cv_stats,
        'results_df': cv_df,
        'individual_results': cv_results
    }

def main():
    """Main function with command line interface"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Sign Language Digits Recognition")
    parser.add_argument("--data_dir", type=str, required=True,
                       help="Path to dataset directory")
    parser.add_argument("--mode", type=str, choices=["quick", "sweep", "cv"], 
                       default="quick", help="Execution mode")
    parser.add_argument("--results_dir", type=str, default=None,
                       help="Results directory (auto-generated if not provided)")
    parser.add_argument("--search_type", type=str, choices=["grid", "random"], 
                       default="random", help="Hyperparameter search type")
    parser.add_argument("--max_trials", type=int, default=50,
                       help="Maximum trials for random search")
    parser.add_argument("--cv_folds", type=int, default=5,
                       help="Number of CV folds")
    
    args = parser.parse_args()
    
    # Validate data directory
    if not os.path.exists(args.data_dir):
        print(f"Error: Data directory not found: {args.data_dir}")
        print("Please download the dataset and set the correct path.")
        sys.exit(1)
    
    # Run based on mode
    if args.mode == "quick":
        quick_run(args.data_dir, args.results_dir)
    elif args.mode == "sweep":
        run_hyperparameter_sweep(
            args.data_dir, args.results_dir, 
            args.search_type, args.max_trials
        )
    elif args.mode == "cv":
        run_cross_validation(args.data_dir, n_folds=args.cv_folds, 
                           results_dir=args.results_dir)

if __name__ == "__main__":
    main()
