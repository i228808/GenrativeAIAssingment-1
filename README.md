# Sign Language Digits Recognition using Deep CNNs

A complete, reproducible Python project for recognizing sign language digits (0–9) using deep convolutional neural networks. This project provides comprehensive data analysis, model training, hyperparameter optimization, and evaluation with automatic report generation.

## 🎯 Project Overview

This project implements state-of-the-art deep learning techniques for sign language digit recognition, featuring:

- **Complete ML Pipeline**: From data loading to model deployment
- **Multiple CNN Architectures**: Baseline and enhanced models with configurable components
- **Comprehensive Evaluation**: Accuracy, precision, recall, F1-score, ROC-AUC, confusion matrices
- **Hyperparameter Optimization**: Systematic grid and random search
- **Data Efficiency Analysis**: Performance vs. training data size
- **Reproducible Results**: Proper seed management and cross-validation
- **Automatic Reporting**: IEEE-style research report generation
- **Rich Visualizations**: Training curves, ROC curves, feature maps, t-SNE embeddings

## 📁 Project Structure

```
├── README.md                           # This file
├── requirements.txt                    # Python dependencies
├── Sign_Language_Digits_Recognition.ipynb  # Main Jupyter notebook
├── config.py                          # Configuration and hyperparameters
├── data_loader.py                     # Data loading and EDA functions
├── preprocessing.py                   # Data preprocessing and augmentation
├── models.py                          # CNN model architectures
├── training.py                        # Training loop and utilities
├── evaluation.py                      # Comprehensive evaluation metrics
├── visualization.py                   # Visualization utilities
├── hyperparameter_sweep.py           # Hyperparameter optimization
├── report_generator.py               # IEEE-style report generator
├── main.py                           # Main execution pipeline
└── results/                          # Generated results (auto-created)
    ├── run_YYYYMMDD_HHMMSS/         # Timestamped run directories
    ├── figures/                      # Generated plots and visualizations
    ├── models/                       # Saved model checkpoints
    └── reports/                      # Generated reports
```

## 🚀 Quick Start

### 1. Setup Environment

```bash
# Clone or download the project
# Navigate to project directory
cd sign-language-digits-recognition

# Install dependencies
pip install -r requirements.txt
```

### 2. Download Dataset

The dataset will be **automatically downloaded** by the setup script from:
[https://github.com/ardamavi/Sign-Language-Digits-Dataset/tree/master/Dataset](https://github.com/ardamavi/Sign-Language-Digits-Dataset/tree/master/Dataset)

**No manual download needed!** The setup script handles everything.

After download, the dataset structure will be:
```
Dataset/
├── 0/          # Images of digit 0 (sign language)
├── 1/          # Images of digit 1 (sign language)
├── 2/          # Images of digit 2 (sign language)
├── ...
└── 9/          # Images of digit 9 (sign language)
```

### 3. Run Setup (Automatic)

**No manual configuration needed!** Just run:

```bash
python setup_and_run.py
```

This automatically:
- Downloads the dataset to `./Dataset/`
- Installs all requirements
- Configures paths correctly
- Optimizes for your GPU

### 4. Run the Project

#### Option A: Jupyter Notebook (Recommended for exploration)
```bash
jupyter notebook Sign_Language_Digits_Recognition.ipynb
```

#### Option B: Command Line Interface

**Quick Run (Fast, good for testing):**
```bash
python main.py --data_dir /path/to/Dataset --mode quick
```

**Hyperparameter Sweep (Comprehensive, takes longer):**
```bash
python main.py --data_dir /path/to/Dataset --mode sweep --search_type random --max_trials 50
```

**Cross-Validation (Robust evaluation):**
```bash
python main.py --data_dir /path/to/Dataset --mode cv --cv_folds 5
```

## 🔧 Configuration Options

### Model Architectures
- **Baseline CNN**: Simple 3-4 layer architecture for comparison
- **Enhanced CNN**: Advanced architecture with batch normalization, dropout, and more filters

### Hyperparameter Search Space
- **Batch Size**: [16, 32, 64]
- **Learning Rate**: [1e-1, 3e-2, 1e-2, 3e-3, 1e-3]
- **Epochs**: [15, 30, 60] (with early stopping)
- **Dropout**: [0.0, 0.2, 0.4, 0.5]
- **Regularization**: L1/L2 with various lambda values
- **Optimizers**: SGD with momentum, Adam
- **Normalization**: Min-max scaling, standardization

### Data Augmentation
- Random rotation (±15 degrees)
- Random translation/shift (±10%)
- Random scaling (90%-110%)
- Brightness/contrast jittering
- Optional horizontal flipping (disabled for digits)

## 📊 Evaluation Metrics

The project provides comprehensive evaluation including:

### Classification Metrics
- Overall accuracy
- Per-class precision, recall, F1-score
- Macro and weighted averages
- Confusion matrix with percentages

### ROC Analysis
- ROC curves for all classes (one-vs-rest)
- Macro and micro-averaged ROC-AUC
- Area under precision-recall curves

### Visualizations
- Training/validation curves (loss, accuracy, learning rate)
- Confusion matrix heatmaps
- ROC and precision-recall curves
- Sample predictions with confidence scores
- Error analysis and failure cases
- Feature map visualizations
- t-SNE embeddings of learned representations

## 🏃‍♂️ Usage Examples

### 1. Quick Development Run
```python
from main import quick_run
results = quick_run("/path/to/Dataset")
```

### 2. Custom Hyperparameter Search
```python
from hyperparameter_sweep import HyperparameterSweep

custom_sweep = {
    'batch_size': [32, 64],
    'learning_rate': [1e-3, 3e-3],
    'dropout_rate': [0.3, 0.4]
}

sweep = HyperparameterSweep(custom_sweep, search_type="grid")
results = sweep.run_sweep(base_config, train_fn, train_loader, val_loader, test_loader)
```

### 3. Model Comparison
```python
from models import build_model
from evaluation import ModelEvaluator

# Compare baseline vs enhanced
baseline_model = build_model({'MODEL_TYPE': 'baseline'})
enhanced_model = build_model({'MODEL_TYPE': 'enhanced'})

evaluator = ModelEvaluator()
baseline_results = evaluator.evaluate_model(baseline_model, test_loader, device)
enhanced_results = evaluator.evaluate_model(enhanced_model, test_loader, device)
```

## 📈 Expected Results

### Performance Benchmarks
- **Baseline CNN**: ~85-90% test accuracy
- **Enhanced CNN**: ~90-95% test accuracy
- **Best Hyperparameters**: Typically Adam optimizer, learning rate 1e-3, moderate dropout

### Training Characteristics
- **Convergence**: Usually within 15-30 epochs with early stopping
- **Training Time**: 2-10 minutes per run (depending on hardware)
- **Memory Usage**: ~2-4GB GPU memory for enhanced model

### Generated Outputs
- **Visualizations**: 15+ comprehensive plots and figures
- **Metrics**: Detailed classification report and confusion matrices
- **Models**: Best model checkpoints saved automatically
- **Reports**: IEEE-style research report in Markdown/LaTeX format

## 🔬 Advanced Features

### Cross-Validation
```bash
python main.py --data_dir /path/to/Dataset --mode cv --cv_folds 5
```
Provides robust performance estimates with confidence intervals.

### Data Efficiency Analysis
Automatically analyzes performance vs. training data size (25%, 50%, 75%, 100%).

### Mixed Precision Training
Enable for faster training on modern GPUs:
```python
config.USE_MIXED_PRECISION = True
```

### Custom Architectures
Extend the `models.py` file to add your own architectures:
```python
class CustomCNN(nn.Module):
    def __init__(self, ...):
        # Your custom architecture
        pass
```

## 📝 Report Generation

The project automatically generates IEEE-style research reports including:

- **Abstract**: Summary of approach and results
- **Introduction**: Problem context and contributions
- **Methodology**: Model architectures and training details
- **Experiments**: Hyperparameter optimization and data studies
- **Results**: Comprehensive performance analysis
- **Discussion**: Insights and failure analysis
- **Conclusion**: Key findings and future work

Generate reports manually:
```python
from report_generator import generate_ieee_report
report = generate_ieee_report("/path/to/results", format="markdown")
```

## 🛠️ Troubleshooting

### Common Issues

**1. CUDA Out of Memory**
- Reduce batch size in config
- Use mixed precision training
- Try baseline model instead of enhanced

**2. Dataset Not Found**
- Verify the dataset path is correct
- Ensure dataset follows the expected folder structure
- Check file permissions

**3. Poor Performance**
- Increase training epochs
- Try different learning rates
- Check data augmentation settings
- Verify data normalization

**4. Import Errors**
- Install all requirements: `pip install -r requirements.txt`
- Check Python version compatibility (3.7+)
- Verify PyTorch installation

### Performance Tips

**For Faster Training:**
- Use GPU if available
- Enable mixed precision training
- Reduce image resolution (modify config)
- Use smaller batch sizes

**For Better Accuracy:**
- Increase model complexity (enhanced CNN)
- Add more data augmentation
- Use learning rate scheduling
- Try ensemble methods

## 🤝 Contributing

Contributions are welcome! Areas for improvement:

1. **New Architectures**: ResNet, DenseNet, Vision Transformers
2. **Advanced Augmentation**: Cutout, MixUp, CutMix
3. **Optimization**: Learning rate scheduling, gradient clipping
4. **Evaluation**: Additional metrics, statistical significance tests
5. **Deployment**: Model export, inference optimization

## 📚 References

1. LeCun, Y., Bengio, Y., & Hinton, G. (2015). Deep learning. Nature.
2. He, K., et al. (2016). Deep residual learning for image recognition. CVPR.
3. Ioffe, S., & Szegedy, C. (2015). Batch normalization. ICML.
4. Srivastava, N., et al. (2014). Dropout: A simple way to prevent neural networks from overfitting. JMLR.

## 📄 License

This project is provided for educational and research purposes. Please cite appropriately if used in academic work.

## 🙏 Acknowledgments

- Sign Language Digits Dataset creators
- PyTorch and scikit-learn communities
- Open source contributors

---

**Happy Learning! 🚀**

For questions or issues, please check the troubleshooting section or create an issue in the project repository.


## New Structure (in chore/structure-refactor)
- src/ (core modules)
- scripts/ (entry scripts)
- models/weights/ (checkpoints)
- results/ (artifacts)
- docs/ (architecture & migrations)
- obsolete/2025-09-16/ (archived)
