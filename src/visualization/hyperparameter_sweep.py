"""
Hyperparameter sweep system for Sign Language Digits Recognition.
Supports grid search and random search with comprehensive logging.
"""

import os
import json
import pandas as pd
import numpy as np
import random
import itertools
from typing import Dict, Any, List, Tuple, Optional, Generator
import time
from datetime import datetime
import torch
from copy import deepcopy
import matplotlib.pyplot as plt
import seaborn as sns

class HyperparameterSweep:
    """
    Hyperparameter sweep manager with grid and random search capabilities
    """
    
    def __init__(self, sweep_config: Dict[str, List], results_dir: str = "./results",
                 search_type: str = "grid", max_trials: Optional[int] = None, 
                 seed: int = 42):
        """
        Initialize hyperparameter sweep
        
        Args:
            sweep_config: Dictionary mapping parameter names to lists of values
            results_dir: Directory to save results
            search_type: "grid" or "random"
            max_trials: Maximum number of trials (for random search)
            seed: Random seed for reproducibility
        """
        self.sweep_config = sweep_config
        self.results_dir = results_dir
        self.search_type = search_type
        self.max_trials = max_trials
        self.seed = seed
        
        # Set random seeds
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        
        # Create results directory
        os.makedirs(results_dir, exist_ok=True)
        
        # Initialize results storage
        self.results = []
        self.current_trial = 0
        self.best_result = None
        
        print(f"Hyperparameter sweep initialized:")
        print(f"  Search type: {search_type}")
        print(f"  Parameters: {list(sweep_config.keys())}")
        print(f"  Results dir: {results_dir}")
        if search_type == "grid":
            total_combinations = np.prod([len(values) for values in sweep_config.values()])
            print(f"  Total combinations: {total_combinations}")
        elif max_trials:
            print(f"  Max trials: {max_trials}")
    
    def generate_configurations(self) -> Generator[Dict[str, Any], None, None]:
        """
        Generate hyperparameter configurations based on search type
        
        Yields:
            Dictionary with hyperparameter configuration
        """
        if self.search_type == "grid":
            # Grid search - all combinations
            param_names = list(self.sweep_config.keys())
            param_values = list(self.sweep_config.values())
            
            for combination in itertools.product(*param_values):
                config = dict(zip(param_names, combination))
                yield config
                
        elif self.search_type == "random":
            # Random search
            param_names = list(self.sweep_config.keys())
            
            trial_count = 0
            while self.max_trials is None or trial_count < self.max_trials:
                config = {}
                for param_name in param_names:
                    config[param_name] = random.choice(self.sweep_config[param_name])
                
                yield config
                trial_count += 1
        
        else:
            raise ValueError(f"Unknown search type: {self.search_type}")
    
    def run_single_trial(self, config: Dict[str, Any], base_config: Dict[str, Any],
                        train_fn, train_loader, val_loader, test_loader) -> Dict[str, Any]:
        """
        Run a single hyperparameter trial
        
        Args:
            config: Hyperparameter configuration for this trial
            base_config: Base configuration to merge with
            train_fn: Training function
            train_loader, val_loader, test_loader: Data loaders
            
        Returns:
            Dictionary with trial results
        """
        # Merge configurations
        trial_config = deepcopy(base_config)
        trial_config.update(config)
        
        # Add trial metadata
        trial_info = {
            'trial_id': self.current_trial,
            'timestamp': datetime.now().isoformat(),
            'config': config.copy(),
            'full_config': trial_config.copy()
        }
        
        print(f"\nTrial {self.current_trial + 1}: {config}")
        
        try:
            start_time = time.time()
            
            # Run training
            result = train_fn(trial_config, train_loader, val_loader, test_loader)
            
            # Add timing and success info
            trial_info.update({
                'training_time': time.time() - start_time,
                'status': 'completed',
                'error': None
            })
            
            # Merge results
            trial_info.update(result)
            
            print(f"Trial {self.current_trial + 1} completed successfully")
            print(f"  Val Accuracy: {result.get('val_accuracy', 'N/A'):.3f}")
            print(f"  Test Accuracy: {result.get('test_accuracy', 'N/A'):.3f}")
            
        except Exception as e:
            print(f"Trial {self.current_trial + 1} failed: {str(e)}")
            trial_info.update({
                'training_time': time.time() - start_time,
                'status': 'failed',
                'error': str(e),
                'val_accuracy': 0.0,
                'test_accuracy': 0.0
            })
        
        self.current_trial += 1
        return trial_info
    
    def run_sweep(self, base_config: Dict[str, Any], train_fn,
                  train_loader, val_loader, test_loader,
                  save_frequency: int = 5) -> pd.DataFrame:
        """
        Run complete hyperparameter sweep
        
        Args:
            base_config: Base configuration
            train_fn: Training function that takes (config, train_loader, val_loader, test_loader)
            train_loader, val_loader, test_loader: Data loaders
            save_frequency: Save results every N trials
            
        Returns:
            DataFrame with all results
        """
        print(f"Starting hyperparameter sweep...")
        print("=" * 60)
        
        for config in self.generate_configurations():
            # Run trial
            result = self.run_single_trial(
                config, base_config, train_fn, train_loader, val_loader, test_loader
            )
            
            # Store result
            self.results.append(result)
            
            # Update best result
            if (self.best_result is None or 
                result.get('val_accuracy', 0) > self.best_result.get('val_accuracy', 0)):
                self.best_result = result.copy()
                print(f"  New best result! Val Acc: {result.get('val_accuracy', 0):.3f}")
            
            # Save intermediate results
            if len(self.results) % save_frequency == 0:
                self.save_results()
                print(f"Intermediate results saved ({len(self.results)} trials completed)")
        
        # Final save
        self.save_results()
        
        print("\n" + "=" * 60)
        print("Hyperparameter sweep completed!")
        print(f"Total trials: {len(self.results)}")
        print(f"Successful trials: {sum(1 for r in self.results if r['status'] == 'completed')}")
        
        if self.best_result:
            print(f"Best validation accuracy: {self.best_result['val_accuracy']:.3f}")
            print(f"Best test accuracy: {self.best_result['test_accuracy']:.3f}")
            print(f"Best config: {self.best_result['config']}")
        
        return pd.DataFrame(self.results)
    
    def save_results(self):
        """Save current results to files"""
        # Save detailed results as JSON
        results_file = os.path.join(self.results_dir, "sweep_results.json")
        with open(results_file, 'w') as f:
            json.dump(self.results, f, indent=2, default=str)
        
        # Save best result
        if self.best_result:
            best_file = os.path.join(self.results_dir, "best_result.json")
            with open(best_file, 'w') as f:
                json.dump(self.best_result, f, indent=2, default=str)
        
        # Save results as CSV for easy analysis
        df = pd.DataFrame(self.results)
        csv_file = os.path.join(self.results_dir, "sweep_results.csv")
        df.to_csv(csv_file, index=False)
        
        print(f"Results saved to {self.results_dir}/")
    
    def analyze_results(self, top_k: int = 5) -> Dict[str, Any]:
        """
        Analyze sweep results and generate insights
        
        Args:
            top_k: Number of top results to analyze
            
        Returns:
            Dictionary with analysis results
        """
        if not self.results:
            return {"error": "No results to analyze"}
        
        df = pd.DataFrame(self.results)
        successful_df = df[df['status'] == 'completed'].copy()
        
        if successful_df.empty:
            return {"error": "No successful trials to analyze"}
        
        analysis = {
            'total_trials': len(self.results),
            'successful_trials': len(successful_df),
            'success_rate': len(successful_df) / len(self.results),
            'best_val_accuracy': successful_df['val_accuracy'].max(),
            'best_test_accuracy': successful_df['test_accuracy'].max(),
            'mean_val_accuracy': successful_df['val_accuracy'].mean(),
            'std_val_accuracy': successful_df['val_accuracy'].std(),
        }
        
        # Top K results
        top_results = successful_df.nlargest(top_k, 'val_accuracy')[
            ['trial_id', 'val_accuracy', 'test_accuracy', 'config']
        ].to_dict('records')
        analysis['top_results'] = top_results
        
        # Parameter analysis
        param_analysis = {}
        config_columns = [col for col in successful_df.columns if col.startswith('config.') or col in self.sweep_config.keys()]
        
        # If config is stored as dict, extract parameters
        if 'config' in successful_df.columns:
            for param in self.sweep_config.keys():
                param_values = []
                param_accuracies = []
                
                for _, row in successful_df.iterrows():
                    if isinstance(row['config'], dict) and param in row['config']:
                        param_values.append(row['config'][param])
                        param_accuracies.append(row['val_accuracy'])
                
                if param_values:
                    param_df = pd.DataFrame({
                        param: param_values,
                        'val_accuracy': param_accuracies
                    })
                    
                    param_stats = param_df.groupby(param)['val_accuracy'].agg([
                        'mean', 'std', 'count', 'max'
                    ]).round(4)
                    
                    param_analysis[param] = param_stats.to_dict('index')
        
        analysis['parameter_analysis'] = param_analysis
        
        # Save analysis
        analysis_file = os.path.join(self.results_dir, "sweep_analysis.json")
        with open(analysis_file, 'w') as f:
            json.dump(analysis, f, indent=2, default=str)
        
        return analysis

def plot_hyperparameter_analysis(results_df: pd.DataFrame, sweep_config: Dict[str, List],
                                save_dir: str, top_k: int = 10):
    """
    Create comprehensive hyperparameter analysis plots
    
    Args:
        results_df: DataFrame with sweep results
        sweep_config: Original sweep configuration
        save_dir: Directory to save plots
        top_k: Number of top results to highlight
    """
    successful_df = results_df[results_df['status'] == 'completed'].copy()
    
    if successful_df.empty:
        print("No successful trials to plot")
        return
    
    # Extract config parameters into separate columns
    config_data = []
    for _, row in successful_df.iterrows():
        if isinstance(row['config'], dict):
            config_data.append(row['config'])
        else:
            config_data.append({})
    
    config_df = pd.DataFrame(config_data)
    plot_df = pd.concat([successful_df.reset_index(drop=True), config_df], axis=1)
    
    # 1. Parameter vs Accuracy plots
    n_params = len(sweep_config)
    n_cols = min(3, n_params)
    n_rows = (n_params + n_cols - 1) // n_cols
    
    if n_params > 0:
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
        if n_params == 1:
            axes = [axes]
        elif n_rows == 1:
            axes = axes.reshape(1, -1)
        
        for i, param in enumerate(sweep_config.keys()):
            row = i // n_cols
            col = i % n_cols
            ax = axes[row, col] if n_rows > 1 else axes[col]
            
            if param in plot_df.columns:
                # Box plot for categorical, scatter for numerical
                if plot_df[param].dtype == 'object' or len(plot_df[param].unique()) <= 10:
                    sns.boxplot(data=plot_df, x=param, y='val_accuracy', ax=ax)
                    ax.tick_params(axis='x', rotation=45)
                else:
                    ax.scatter(plot_df[param], plot_df['val_accuracy'], alpha=0.6)
                
                ax.set_title(f'{param} vs Validation Accuracy', fontweight='bold')
                ax.set_ylabel('Validation Accuracy')
                ax.grid(True, alpha=0.3)
        
        # Hide empty subplots
        for i in range(n_params, n_rows * n_cols):
            row = i // n_cols
            col = i % n_cols
            ax = axes[row, col] if n_rows > 1 else axes[col]
            ax.axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'parameter_analysis.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    # 2. Top results comparison
    top_results = plot_df.nlargest(top_k, 'val_accuracy')
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Bar plot of top accuracies
    x_pos = range(len(top_results))
    ax1.bar(x_pos, top_results['val_accuracy'], alpha=0.7, color='steelblue', label='Validation')
    ax1.bar(x_pos, top_results['test_accuracy'], alpha=0.7, color='orange', label='Test')
    ax1.set_xlabel('Trial Rank')
    ax1.set_ylabel('Accuracy')
    ax1.set_title(f'Top {top_k} Trial Results', fontweight='bold')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([f"#{int(tid)}" for tid in top_results['trial_id']])
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Validation vs Test accuracy scatter
    ax2.scatter(plot_df['val_accuracy'], plot_df['test_accuracy'], alpha=0.6)
    ax2.plot([0, 1], [0, 1], 'r--', alpha=0.8, label='Perfect correlation')
    ax2.set_xlabel('Validation Accuracy')
    ax2.set_ylabel('Test Accuracy')
    ax2.set_title('Validation vs Test Accuracy', fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'top_results_analysis.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Training time analysis
    if 'training_time' in plot_df.columns:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Training time distribution
        ax1.hist(plot_df['training_time'], bins=20, alpha=0.7, color='green')
        ax1.set_xlabel('Training Time (seconds)')
        ax1.set_ylabel('Frequency')
        ax1.set_title('Training Time Distribution', fontweight='bold')
        ax1.grid(True, alpha=0.3)
        
        # Training time vs accuracy
        ax2.scatter(plot_df['training_time'], plot_df['val_accuracy'], alpha=0.6)
        ax2.set_xlabel('Training Time (seconds)')
        ax2.set_ylabel('Validation Accuracy')
        ax2.set_title('Training Time vs Accuracy', fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'training_time_analysis.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    print(f"Hyperparameter analysis plots saved to {save_dir}/")

def create_data_efficiency_study(base_config: Dict[str, Any], train_fn,
                               train_paths: List[str], train_labels: List[int],
                               val_paths: List[str], val_labels: List[int],
                               test_paths: List[str], test_labels: List[int],
                               fractions: List[float] = [0.25, 0.5, 0.75, 1.0],
                               results_dir: str = "./results") -> pd.DataFrame:
    """
    Study data efficiency by training with different amounts of data
    
    Args:
        base_config: Base configuration
        train_fn: Training function
        train_paths, train_labels: Training data
        val_paths, val_labels: Validation data
        test_paths, test_labels: Test data
        fractions: Fractions of training data to use
        results_dir: Directory to save results
        
    Returns:
        DataFrame with data efficiency results
    """
    from preprocessing import create_data_loaders
    
    results = []
    
    print("Starting data efficiency study...")
    print(f"Training data fractions: {fractions}")
    
    for fraction in fractions:
        print(f"\nTraining with {fraction*100}% of data...")
        
        # Create data loaders with reduced training data
        train_loader, val_loader, test_loader, _ = create_data_loaders(
            train_paths, train_labels, val_paths, val_labels, test_paths, test_labels,
            base_config, training_fraction=fraction
        )
        
        try:
            start_time = time.time()
            result = train_fn(base_config, train_loader, val_loader, test_loader)
            training_time = time.time() - start_time
            
            result.update({
                'training_fraction': fraction,
                'training_samples': len(train_loader.dataset),
                'training_time': training_time,
                'status': 'completed'
            })
            
            print(f"  Completed: Val Acc = {result.get('val_accuracy', 0):.3f}, "
                  f"Test Acc = {result.get('test_accuracy', 0):.3f}")
            
        except Exception as e:
            print(f"  Failed: {str(e)}")
            result = {
                'training_fraction': fraction,
                'training_samples': int(len(train_paths) * fraction),
                'training_time': 0,
                'val_accuracy': 0,
                'test_accuracy': 0,
                'status': 'failed',
                'error': str(e)
            }
        
        results.append(result)
    
    # Save results
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(results_dir, 'data_efficiency_results.csv'), index=False)
    
    # Plot data efficiency curve
    successful_df = df[df['status'] == 'completed']
    
    if not successful_df.empty:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Accuracy vs data fraction
        ax1.plot(successful_df['training_fraction'], successful_df['val_accuracy'], 
                'o-', label='Validation', linewidth=2, markersize=8)
        ax1.plot(successful_df['training_fraction'], successful_df['test_accuracy'],
                's-', label='Test', linewidth=2, markersize=8)
        ax1.set_xlabel('Training Data Fraction')
        ax1.set_ylabel('Accuracy')
        ax1.set_title('Data Efficiency Curve', fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_xlim(0, 1.05)
        
        # Training time vs data fraction
        ax2.plot(successful_df['training_fraction'], successful_df['training_time'],
                'o-', color='green', linewidth=2, markersize=8)
        ax2.set_xlabel('Training Data Fraction')
        ax2.set_ylabel('Training Time (seconds)')
        ax2.set_title('Training Time vs Data Size', fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.set_xlim(0, 1.05)
        
        plt.tight_layout()
        plt.savefig(os.path.join(results_dir, 'data_efficiency_curves.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Data efficiency results saved to {results_dir}/")
    
    return df

if __name__ == "__main__":
    # Test hyperparameter sweep setup
    from config import SWEEP_CONFIG
    
    sweep = HyperparameterSweep(SWEEP_CONFIG, search_type="grid")
    print("Hyperparameter sweep system loaded successfully!")
    
    # Test configuration generation
    configs = list(sweep.generate_configurations())
    print(f"Generated {len(configs)} configurations")
    if configs:
        print(f"Example config: {configs[0]}")
