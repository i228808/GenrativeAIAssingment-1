"""
CNN Model architectures for Sign Language Digits Recognition.
Includes baseline and enhanced CNN models with configurable components.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Dict, Any, Optional

def initialize_weights(module):
    """Initialize weights using He initialization for ReLU/GELU activations"""
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
        if module.bias is not None:
            nn.init.constant_(module.bias, 0)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.constant_(module.weight, 1)
        nn.init.constant_(module.bias, 0)

class BaselineCNN(nn.Module):
    """
    Baseline CNN architecture with 3-4 convolutional blocks + dense head
    Simple architecture for comparison purposes
    """
    
    def __init__(self, input_channels: int = 1, num_classes: int = 10, 
                 dropout_rate: float = 0.3, activation: str = 'relu'):
        """
        Initialize baseline CNN
        
        Args:
            input_channels: Number of input channels (1 for grayscale, 3 for RGB)
            num_classes: Number of output classes
            dropout_rate: Dropout probability
            activation: Activation function ('relu' or 'gelu')
        """
        super(BaselineCNN, self).__init__()
        
        self.activation = nn.ReLU(inplace=True) if activation == 'relu' else nn.GELU()
        
        # Convolutional blocks
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool2d(2, 2)  # 64x64 -> 32x32
        
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool2d(2, 2)  # 32x32 -> 16x16
        
        self.conv5 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.conv6 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.pool3 = nn.MaxPool2d(2, 2)  # 16x16 -> 8x8
        
        # Global average pooling
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Dense head
        self.dropout = nn.Dropout(dropout_rate)
        self.fc1 = nn.Linear(128, 256)
        self.fc2 = nn.Linear(256, num_classes)
        
        # Initialize weights
        self.apply(initialize_weights)
    
    def forward(self, x):
        # Conv block 1
        x = self.activation(self.conv1(x))
        x = self.activation(self.conv2(x))
        x = self.pool1(x)
        
        # Conv block 2
        x = self.activation(self.conv3(x))
        x = self.activation(self.conv4(x))
        x = self.pool2(x)
        
        # Conv block 3
        x = self.activation(self.conv5(x))
        x = self.activation(self.conv6(x))
        x = self.pool3(x)
        
        # Global pooling and flatten
        x = self.global_avg_pool(x)
        x = x.view(x.size(0), -1)
        
        # Dense head
        x = self.dropout(x)
        x = self.activation(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x

class EnhancedCNN(nn.Module):
    """
    Enhanced CNN architecture with more filters, BatchNorm, Dropout, and advanced features
    """
    
    def __init__(self, input_channels: int = 1, num_classes: int = 10,
                 dropout_rate: float = 0.3, use_batch_norm: bool = True,
                 activation: str = 'relu', l2_lambda: float = 0.0):
        """
        Initialize enhanced CNN
        
        Args:
            input_channels: Number of input channels
            num_classes: Number of output classes
            dropout_rate: Dropout probability
            use_batch_norm: Whether to use batch normalization
            activation: Activation function ('relu' or 'gelu')
            l2_lambda: L2 regularization strength (handled by optimizer)
        """
        super(EnhancedCNN, self).__init__()
        
        self.use_batch_norm = use_batch_norm
        self.activation = nn.ReLU(inplace=True) if activation == 'relu' else nn.GELU()
        
        # First convolutional block - 64x64 -> 32x32
        self.conv1_1 = nn.Conv2d(input_channels, 64, kernel_size=3, padding=1)
        self.bn1_1 = nn.BatchNorm2d(64) if use_batch_norm else nn.Identity()
        self.conv1_2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn1_2 = nn.BatchNorm2d(64) if use_batch_norm else nn.Identity()
        self.pool1 = nn.MaxPool2d(2, 2)
        self.dropout1 = nn.Dropout2d(dropout_rate * 0.5)  # Lower dropout for conv layers
        
        # Second convolutional block - 32x32 -> 16x16
        self.conv2_1 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2_1 = nn.BatchNorm2d(128) if use_batch_norm else nn.Identity()
        self.conv2_2 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.bn2_2 = nn.BatchNorm2d(128) if use_batch_norm else nn.Identity()
        self.pool2 = nn.MaxPool2d(2, 2)
        self.dropout2 = nn.Dropout2d(dropout_rate * 0.5)
        
        # Third convolutional block - 16x16 -> 8x8
        self.conv3_1 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn3_1 = nn.BatchNorm2d(256) if use_batch_norm else nn.Identity()
        self.conv3_2 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.bn3_2 = nn.BatchNorm2d(256) if use_batch_norm else nn.Identity()
        self.pool3 = nn.MaxPool2d(2, 2)
        self.dropout3 = nn.Dropout2d(dropout_rate * 0.5)
        
        # Fourth convolutional block - 8x8 -> 4x4
        self.conv4_1 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.bn4_1 = nn.BatchNorm2d(512) if use_batch_norm else nn.Identity()
        self.conv4_2 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.bn4_2 = nn.BatchNorm2d(512) if use_batch_norm else nn.Identity()
        self.pool4 = nn.MaxPool2d(2, 2)
        self.dropout4 = nn.Dropout2d(dropout_rate * 0.5)
        
        # Global average pooling
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Dense head with residual connection
        self.fc1 = nn.Linear(512, 512)
        self.bn_fc1 = nn.BatchNorm1d(512) if use_batch_norm else nn.Identity()
        self.dropout_fc1 = nn.Dropout(dropout_rate)
        
        self.fc2 = nn.Linear(512, 256)
        self.bn_fc2 = nn.BatchNorm1d(256) if use_batch_norm else nn.Identity()
        self.dropout_fc2 = nn.Dropout(dropout_rate)
        
        self.fc3 = nn.Linear(256, num_classes)
        
        # Initialize weights
        self.apply(initialize_weights)
    
    def forward(self, x):
        # Conv block 1
        x = self.activation(self.bn1_1(self.conv1_1(x)))
        x = self.activation(self.bn1_2(self.conv1_2(x)))
        x = self.pool1(x)
        x = self.dropout1(x)
        
        # Conv block 2
        x = self.activation(self.bn2_1(self.conv2_1(x)))
        x = self.activation(self.bn2_2(self.conv2_2(x)))
        x = self.pool2(x)
        x = self.dropout2(x)
        
        # Conv block 3
        x = self.activation(self.bn3_1(self.conv3_1(x)))
        x = self.activation(self.bn3_2(self.conv3_2(x)))
        x = self.pool3(x)
        x = self.dropout3(x)
        
        # Conv block 4
        x = self.activation(self.bn4_1(self.conv4_1(x)))
        x = self.activation(self.bn4_2(self.conv4_2(x)))
        x = self.pool4(x)
        x = self.dropout4(x)
        
        # Global pooling and flatten
        x = self.global_avg_pool(x)
        x = x.view(x.size(0), -1)
        
        # Dense head
        x = self.activation(self.bn_fc1(self.fc1(x)))
        x = self.dropout_fc1(x)
        
        x = self.activation(self.bn_fc2(self.fc2(x)))
        x = self.dropout_fc2(x)
        
        x = self.fc3(x)
        
        return x

class ResidualBlock(nn.Module):
    """Residual block for more advanced architectures"""
    
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1,
                 use_batch_norm: bool = True, activation: str = 'relu'):
        super(ResidualBlock, self).__init__()
        
        self.activation = nn.ReLU(inplace=True) if activation == 'relu' else nn.GELU()
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, 
                              stride=stride, padding=1, bias=not use_batch_norm)
        self.bn1 = nn.BatchNorm2d(out_channels) if use_batch_norm else nn.Identity()
        
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                              padding=1, bias=not use_batch_norm)
        self.bn2 = nn.BatchNorm2d(out_channels) if use_batch_norm else nn.Identity()
        
        # Skip connection
        self.skip_connection = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.skip_connection = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, 
                         stride=stride, bias=not use_batch_norm),
                nn.BatchNorm2d(out_channels) if use_batch_norm else nn.Identity()
            )
    
    def forward(self, x):
        identity = self.skip_connection(x)
        
        out = self.activation(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        
        out += identity
        out = self.activation(out)
        
        return out

def build_model(config: Dict[str, Any]) -> nn.Module:
    """
    Build model based on configuration
    
    Args:
        config: Configuration dictionary containing model parameters
        
    Returns:
        PyTorch model
    """
    model_type = config.get('MODEL_TYPE', 'enhanced')
    input_channels = 1 if config.get('GRAYSCALE', True) else 3
    num_classes = config.get('NUM_CLASSES', 10)
    dropout_rate = config.get('DROPOUT_RATE', 0.3)
    use_batch_norm = config.get('USE_BATCH_NORM', True)
    activation = 'relu'  # Could be made configurable
    
    if model_type == 'baseline':
        model = BaselineCNN(
            input_channels=input_channels,
            num_classes=num_classes,
            dropout_rate=dropout_rate,
            activation=activation
        )
    elif model_type == 'enhanced':
        model = EnhancedCNN(
            input_channels=input_channels,
            num_classes=num_classes,
            dropout_rate=dropout_rate,
            use_batch_norm=use_batch_norm,
            activation=activation,
            l2_lambda=config.get('L2_LAMBDA', 0.0)
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    # Move to device
    device = config.get('DEVICE', 'cpu')
    model = model.to(device)
    
    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Model: {model_type}")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Model moved to: {device}")
    
    return model

def create_optimizer(model: nn.Module, config: Dict[str, Any]) -> torch.optim.Optimizer:
    """
    Create optimizer based on configuration
    
    Args:
        model: PyTorch model
        config: Configuration dictionary
        
    Returns:
        Optimizer
    """
    optimizer_name = config.get('OPTIMIZER', 'Adam')
    learning_rate = config.get('LEARNING_RATE', 1e-3)
    l1_lambda = config.get('L1_LAMBDA', 0.0)
    l2_lambda = config.get('L2_LAMBDA', 0.0)
    
    if optimizer_name == 'Adam':
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=l2_lambda  # L2 regularization
        )
    elif optimizer_name == 'SGD':
        momentum = config.get('MOMENTUM', 0.9)
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=learning_rate,
            momentum=momentum,
            weight_decay=l2_lambda  # L2 regularization
        )
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")
    
    print(f"Optimizer: {optimizer_name}")
    print(f"Learning rate: {learning_rate}")
    print(f"L1 lambda: {l1_lambda}")
    print(f"L2 lambda: {l2_lambda}")
    
    return optimizer

def create_scheduler(optimizer: torch.optim.Optimizer, config: Dict[str, Any]) -> Optional[torch.optim.lr_scheduler._LRScheduler]:
    """
    Create learning rate scheduler based on configuration
    
    Args:
        optimizer: PyTorch optimizer
        config: Configuration dictionary
        
    Returns:
        Learning rate scheduler or None
    """
    if not config.get('USE_SCHEDULER', False):
        return None
    
    scheduler_type = config.get('SCHEDULER_TYPE', 'ReduceLROnPlateau')
    
    if scheduler_type == 'ReduceLROnPlateau':
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=config.get('SCHEDULER_FACTOR', 0.5),
            patience=config.get('SCHEDULER_PATIENCE', 5),
            verbose=True,
            min_lr=1e-7
        )
    elif scheduler_type == 'cosine':
        epochs = config.get('EPOCHS', 30)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=epochs,
            eta_min=1e-7
        )
    else:
        raise ValueError(f"Unknown scheduler type: {scheduler_type}")
    
    print(f"Scheduler: {scheduler_type}")
    return scheduler

def model_summary(model: nn.Module, input_size: tuple = (1, 1, 64, 64)) -> str:
    """
    Generate model summary similar to Keras model.summary()
    
    Args:
        model: PyTorch model
        input_size: Input tensor size (batch_size, channels, height, width)
        
    Returns:
        String summary of the model
    """
    def register_hook(module):
        def hook(module, input, output):
            class_name = str(module.__class__).split(".")[-1].split("'")[0]
            module_idx = len(summary)
            
            m_key = f"{class_name}-{module_idx+1}"
            summary[m_key] = {
                "input_shape": list(input[0].size()),
                "output_shape": list(output.size()),
                "nb_params": sum([param.nelement() for param in module.parameters()])
            }
        
        if not isinstance(module, nn.Sequential) and \
           not isinstance(module, nn.ModuleList) and \
           not (module == model):
            hooks.append(module.register_forward_hook(hook))
    
    device = next(model.parameters()).device
    summary = {}
    hooks = []
    
    model.apply(register_hook)
    
    # Create dummy input
    x = torch.randn(input_size).to(device)
    
    # Forward pass
    model(x)
    
    # Remove hooks
    for h in hooks:
        h.remove()
    
    # Format summary
    summary_str = "="*70 + "\n"
    summary_str += f"{'Layer (type)':<25} {'Output Shape':<20} {'Param #':<15}\n"
    summary_str += "="*70 + "\n"
    
    total_params = 0
    total_output = 0
    trainable_params = 0
    
    for layer_name, layer_info in summary.items():
        summary_str += f"{layer_name:<25} {str(layer_info['output_shape']):<20} {layer_info['nb_params']:<15}\n"
        total_params += layer_info['nb_params']
        if len(layer_info['output_shape']) > 1:
            total_output += abs(layer_info['output_shape'][1] * layer_info['output_shape'][2] * layer_info['output_shape'][3])
    
    # Count trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    summary_str += "="*70 + "\n"
    summary_str += f"Total params: {total_params:,}\n"
    summary_str += f"Trainable params: {trainable_params:,}\n"
    summary_str += f"Non-trainable params: {total_params - trainable_params:,}\n"
    summary_str += "="*70 + "\n"
    
    return summary_str

if __name__ == "__main__":
    # Test model creation
    from src.config.config import Config
    
    config = Config().to_dict()
    
    print("Testing baseline model...")
    config['MODEL_TYPE'] = 'baseline'
    baseline_model = build_model(config)
    print(model_summary(baseline_model))
    
    print("\nTesting enhanced model...")
    config['MODEL_TYPE'] = 'enhanced'
    enhanced_model = build_model(config)
    print(model_summary(enhanced_model))
    
    print("Model architectures tested successfully!")

