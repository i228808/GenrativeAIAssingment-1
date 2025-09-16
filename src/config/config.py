"""
Configuration file for Sign Language Digits Recognition project.
Contains all hyperparameter options and default configurations.
"""

import torch
import os
from dataclasses import dataclass
from typing import Dict, Any, List, Union

@dataclass
class Config:
    """Configuration class for the project"""
    
    # Data paths
    DATA_DIR: str = "./Dataset"  # Downloaded from https://github.com/ardamavi/Sign-Language-Digits-Dataset/tree/master/Dataset
    RESULTS_DIR: str = "./results"
    
    # Random seeds for reproducibility
    SEED: int = 42
    
    # Data preprocessing
    IMAGE_SIZE: tuple = (64, 64)
    NUM_CLASSES: int = 10
    GRAYSCALE: bool = True  # Convert RGB to grayscale if needed
    
    # Data splits
    TRAIN_RATIO: float = 0.7
    VAL_RATIO: float = 0.15
    TEST_RATIO: float = 0.15
    
    # Normalization options
    NORMALIZATION: str = "minmax"  # "minmax" or "standardize"
    
    # Data augmentation
    AUGMENT_TRAIN: bool = True
    ROTATION_DEGREES: float = 15.0
    TRANSLATE_RANGE: float = 0.1
    SCALE_RANGE: tuple = (0.9, 1.1)
    BRIGHTNESS_FACTOR: float = 0.2
    CONTRAST_FACTOR: float = 0.2
    HORIZONTAL_FLIP: bool = False  # Usually False for digits to preserve semantics
    
    # Model architecture
    MODEL_TYPE: str = "enhanced"  # "baseline" or "enhanced"
    DROPOUT_RATE: float = 0.3
    USE_BATCH_NORM: bool = True
    
    # Training parameters
    BATCH_SIZE: int = 32
    EPOCHS: int = 30
    LEARNING_RATE: float = 1e-3
    OPTIMIZER: str = "Adam"  # "Adam" or "SGD"
    MOMENTUM: float = 0.9  # For SGD
    
    # Regularization
    L1_LAMBDA: float = 0.0
    L2_LAMBDA: float = 1e-4
    
    # Learning rate scheduling
    USE_SCHEDULER: bool = True
    SCHEDULER_TYPE: str = "ReduceLROnPlateau"  # "cosine" or "ReduceLROnPlateau"
    SCHEDULER_PATIENCE: int = 5
    SCHEDULER_FACTOR: float = 0.5
    
    # Early stopping
    EARLY_STOPPING: bool = True
    EARLY_STOPPING_PATIENCE: int = 8
    EARLY_STOPPING_MIN_DELTA: float = 1e-4
    
    # Mixed precision training (recommended for RTX 4060)
    USE_MIXED_PRECISION: bool = True
    
    # Cross-validation
    USE_CROSS_VALIDATION: bool = False
    CV_FOLDS: int = 5
    
    # Device
    DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Logging
    LOG_INTERVAL: int = 10
    SAVE_MODEL: bool = True
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary"""
        return {k: v for k, v in self.__dict__.items() if not k.startswith('_')}
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'Config':
        """Create config from dictionary"""
        config = cls()
        for key, value in config_dict.items():
            if hasattr(config, key):
                setattr(config, key, value)
        return config

# Hyperparameter sweep configurations
SWEEP_CONFIG = {
    'batch_size': [16, 32, 64],
    'learning_rate': [1e-1, 3e-2, 1e-2, 3e-3, 1e-3],
    'epochs': [15, 30, 60],
    'dropout_rate': [0.0, 0.2, 0.4, 0.5],
    'early_stopping_patience': [5, 8, 12],
    'l1_lambda': [0, 1e-5, 1e-4, 1e-3],
    'l2_lambda': [0, 1e-5, 1e-4, 1e-3],
    'normalization': ["minmax", "standardize"],
    'optimizer': ["SGD", "Adam"],
    'training_data_fraction': [0.25, 0.50, 0.75, 1.0]
}

# Default best-guess configuration for quick runs
QUICK_CONFIG = {
    'batch_size': 32,
    'learning_rate': 1e-3,
    'epochs': 15,
    'dropout_rate': 0.3,
    'early_stopping_patience': 5,
    'l2_lambda': 1e-4,
    'normalization': 'minmax',
    'optimizer': 'Adam'
}

# Optimized configuration for RTX 4060 Laptop GPU
RTX_4060_CONFIG = {
    'batch_size': 64,  # RTX 4060 can handle larger batches
    'learning_rate': 1e-3,
    'epochs': 30,
    'dropout_rate': 0.3,
    'early_stopping_patience': 8,
    'l2_lambda': 1e-4,
    'normalization': 'minmax',
    'optimizer': 'Adam',
    'use_mixed_precision': True,  # Essential for RTX 4060 performance
    'model_type': 'enhanced'  # Use the better model
}


