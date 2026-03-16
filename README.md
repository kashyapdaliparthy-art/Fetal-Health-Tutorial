# Fetal Health Classification Using Deep Learning with PyTorch

A comprehensive self-learning tutorial for healthcare machine learning using neural networks.

## Overview

This project demonstrates how to build a deep learning classifier to predict fetal health status from cardiotocography (CTG) data using PyTorch. The tutorial is designed for students and practitioners learning to apply machine learning to healthcare problems.

## Table of Contents

- [Project Description](#project-description)
- [Learning Outcomes](#learning-outcomes)
- [Dataset](#dataset)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Model Architecture](#model-architecture)
- [Results](#results)
- [Clinical Considerations](#clinical-considerations)
- [Future Improvements](#future-improvements)
- [Resources](#resources)
- [License](#license)

## Project Description

Cardiotocography (CTG) is a non-invasive method for monitoring fetal health by recording fetal heart rate and uterine contractions. This project builds a deep neural network to automatically classify fetal health into three categories:

- **Normal**: Routine care recommended
- **Suspect**: Closer monitoring needed
- **Pathological**: Immediate medical intervention required

The tutorial covers the complete machine learning pipeline from data exploration to model deployment, with special attention to healthcare-specific considerations like class imbalance and clinical error costs.

## Learning Outcomes

By completing this tutorial, you will learn to:

1. Perform exploratory data analysis on healthcare datasets
2. Preprocess medical data with proper train/validation/test splitting
3. Build neural network classifiers using PyTorch
4. Train models with regularization techniques (dropout, batch normalization)
5. Evaluate models using clinically relevant metrics
6. Interpret model predictions in a medical context
7. Apply best practices for healthcare machine learning

## Dataset

**Source**: Fetal Health Classification Data  
**Size**: 2,126 CTG records  
**Features**: 21 numerical features extracted from CTG exams  
**Target**: 3 classes (Normal, Suspect, Pathological)

### Feature Categories:

- **Baseline measurements**: Fetal heart rate baseline
- **Temporal patterns**: Accelerations, fetal movements, uterine contractions
- **Decelerations**: Light, severe, and prolonged decelerations
- **Variability measures**: Short-term and long-term variability
- **Histogram features**: Statistical properties of heart rate distribution

### Class Distribution:

- Normal: ~78%
- Suspect: ~14%
- Pathological: ~8%

The dataset is included in this repository (`fetal_health.csv`).

## Prerequisites

### Knowledge Requirements:

- Basic Python programming
- Understanding of machine learning concepts
- Familiarity with neural networks (helpful but not required)
- Basic statistics and linear algebra

### Software Requirements:

- Python 3.7 or higher
- Jupyter Notebook or JupyterLab
- 4GB RAM minimum (8GB recommended)
- GPU optional (training works fine on CPU for this dataset size)
  - NVIDIA GPU with CUDA support
  - Apple Silicon (M1/M2/M3) with MPS support
  - CPU fallback available

## Installation

### 1. Clone or Download Repository

```bash
git clone <your-repository-url>
cd fetal-health-classification
```

### 2. Create Virtual Environment (Recommended)

```bash
# On macOS/Linux
python3 -m venv venv
source venv/bin/activate

# On Windows
python -m venv venv
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Verify Installation

```bash
python -c "import torch; print(f'PyTorch version: {torch.__version__}')"
```

## Usage

### Running the Tutorial Notebook

1. **Start Jupyter Notebook**:
   ```bash
   jupyter notebook
   ```

2. **Open the tutorial**: Navigate to `Fetal_Health_Classification_Tutorial.ipynb`

3. **Run cells sequentially**: Execute each cell in order from top to bottom

4. **Expected runtime**: 10-15 minutes on modern CPU

### Using the Presentation Slides

The file `Fetal_Health_Classification_Slides.md` contains presentation slides with detailed speaker notes. 

**To convert to PowerPoint/PDF**:
- Use Pandoc: `pandoc Fetal_Health_Classification_Slides.md -o slides.pptx`
- Use Marp: https://marp.app/
- Copy content into Google Slides or PowerPoint manually

### Making Predictions on New Data

After training, use the saved model:

```python
import torch
import pickle
import pandas as pd

# Load model and scaler
model = FetalHealthClassifier(input_size=21, num_classes=3)
model.load_state_dict(torch.load('best_fetal_health_model.pth'))
model.eval()

scaler = pickle.load(open('feature_scaler.pkl', 'rb'))

# Prepare new data (must have same 21 features)
new_data = pd.read_csv('new_patient_data.csv')
new_data_scaled = scaler.transform(new_data.values)

# Make predictions
with torch.no_grad():
    outputs = model(torch.FloatTensor(new_data_scaled))
    probabilities = torch.softmax(outputs, dim=1)
    predictions = torch.argmax(probabilities, dim=1) + 1  # Convert to 1,2,3

print(f"Predicted class: {predictions.item()}")
print(f"Confidence: {probabilities.max().item():.2%}")
```

## Project Structure

```
fetal-health-classification/
│
├── Fetal_Health_Classification_Tutorial.ipynb  # Main tutorial notebook
├── Fetal_Health_Classification_Slides.md       # Presentation with speaker notes
├── fetal_health.csv                            # Dataset
├── requirements.txt                            # Python dependencies
├── README.md                                   # This file
│
├── models/                                     # Saved models (after training)
│   ├── best_fetal_health_model.pth            # Model weights
│   └── feature_scaler.pkl                     # Feature preprocessing
│
└── figures/                                    # Generated visualizations
    ├── class_distribution.png
    ├── training_history.png
    └── confusion_matrix.png
```

## Model Architecture

### Neural Network Design:

```
Input Layer (21 features)
    ↓
Hidden Layer 1: 128 neurons + BatchNorm + ReLU + Dropout(0.3)
    ↓
Hidden Layer 2: 64 neurons + BatchNorm + ReLU + Dropout(0.3)
    ↓
Hidden Layer 3: 32 neurons + BatchNorm + ReLU + Dropout(0.3)
    ↓
Output Layer: 3 neurons (softmax)
```

### Training Configuration:

- **Loss**: CrossEntropyLoss
- **Optimizer**: Adam (lr=0.001, weight_decay=1e-5)
- **Batch Size**: 32
- **Max Epochs**: 100
- **Early Stopping**: Patience of 15 epochs
- **Learning Rate Scheduler**: ReduceLROnPlateau

### Regularization Techniques:

- Dropout (30%) to prevent overfitting
- Batch normalization for training stability
- L2 regularization through weight decay
- Early stopping based on validation loss

## Results

### Expected Performance:

| Metric | Normal | Suspect | Pathological | Overall |
|--------|--------|---------|--------------|---------|
| Precision | 95-97% | 85-90% | 90-95% | 92-95% |
| Recall | 96-98% | 80-85% | 88-93% | 91-94% |
| F1-Score | 96-97% | 83-87% | 89-94% | 92-94% |

### Overall Test Accuracy: 92-95%

**Important Notes**:
- Exact results vary due to random initialization
- Recall for pathological cases is most critical metric
- Class imbalance affects per-class performance

### Key Findings:

1. **Model successfully identifies pathological cases** with 88-93% recall
2. **Few false negatives** for critical pathological class
3. **High confidence** in correct predictions (avg >85%)
4. **Low confidence predictions** can be flagged for manual review

## Clinical Considerations

### Why This Matters:

In healthcare ML, not all errors are equally serious:

- **False Negative (Missing pathological case)**: Most serious - could result in harm
- **False Positive (Unnecessary alarm)**: Less serious - leads to extra monitoring
- **Sensitivity vs Specificity**: For critical conditions, prioritize sensitivity

### Clinical Integration:

This model is designed as a **decision support tool**, not a replacement for clinical judgment:

1. **High confidence predictions** (>90%) can guide routine screening
2. **Low confidence predictions** (<70%) should trigger expert review
3. **Always combine with clinical assessment** and other diagnostic information
4. **Continuous monitoring** required after deployment

### Regulatory Considerations:

Before clinical deployment:
- External validation on diverse patient populations
- Regulatory approval (FDA clearance in US)
- HIPAA compliance for patient data
- Clinical trial evidence
- Ongoing performance monitoring

## Future Improvements

### Addressing Class Imbalance:

- [ ] Implement class weights in loss function
- [ ] Apply SMOTE for minority class oversampling
- [ ] Use focal loss for hard examples
- [ ] Collect more pathological case examples

### Model Enhancements:

- [ ] Hyperparameter optimization (grid search, Bayesian optimization)
- [ ] Ensemble methods (multiple models voting)
- [ ] Try different architectures (deeper, residual connections)
- [ ] Implement cross-validation for robust evaluation

### Explainability:

- [ ] Add SHAP values for feature importance
- [ ] Implement attention mechanisms
- [ ] Generate saliency maps for key features
- [ ] Create per-prediction explanations

### Production Readiness:

- [ ] Build REST API for predictions
- [ ] Create web interface for clinicians
- [ ] Implement model monitoring and drift detection
- [ ] Add comprehensive logging
- [ ] Write unit tests for all components

## Resources

### Documentation:

- [PyTorch Official Documentation](https://pytorch.org/docs/)
- [PyTorch Tutorials](https://pytorch.org/tutorials/)
- [Scikit-learn User Guide](https://scikit-learn.org/stable/user_guide.html)

### Healthcare Machine Learning:

- [Stanford ML Group](https://stanfordmlgroup.github.io/)
- [PhysioNet](https://physionet.org/) - Medical datasets
- [Papers with Code - Healthcare](https://paperswithcode.com/area/medical)

### Key Papers:

- "Development and validation of a deep learning algorithm for detection of diabetic retinopathy" (Gulshan et al., 2016)
- "Cardiologist-level arrhythmia detection with convolutional neural networks" (Rajpurkar et al., 2017)
- "A guide to deep learning in healthcare" (Esteva et al., Nature Medicine, 2019)

### Courses:

- [Fast.ai Practical Deep Learning](https://course.fast.ai/)
- [MIT 6.S897 Machine Learning for Healthcare](https://mlhc.mit.edu/)
- [Coursera: AI for Medicine Specialization](https://www.coursera.org/specializations/ai-for-medicine)

## Troubleshooting

### Common Issues:

**Issue**: Model not learning (loss not decreasing)
- Check learning rate (try 0.01 or 0.0001)
- Verify data preprocessing
- Ensure labels are correct format (0, 1, 2 not 1, 2, 3 for PyTorch)

**Issue**: CUDA out of memory
- Reduce batch size
- Use CPU instead: `device = torch.device('cpu')`

**Issue**: Poor performance on pathological class
- Implement class weighting
- Try adjusting classification threshold
- Collect more pathological examples

**Issue**: Package import errors
- Verify virtual environment is activated
- Reinstall requirements: `pip install -r requirements.txt --upgrade`

## Contributing

This is an educational project. Suggestions and improvements are welcome:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request with clear description

## Citation

If you use this tutorial in your work, please cite:

```
Fetal Health Classification Tutorial
[Your Name], [Year]
[Repository URL]
```

## Acknowledgments

- Dataset source: [Specify original data source]
- Inspired by healthcare ML best practices from Stanford ML Group
- Built using PyTorch framework

## License

This project is for educational purposes. Please check dataset license for commercial use restrictions.

---

## Contact

For questions or feedback:
- Email: [Your email]
- Issues: [GitHub Issues page]

## Quick Start Checklist

- [ ] Install Python 3.7+
- [ ] Clone repository
- [ ] Create virtual environment
- [ ] Install dependencies from requirements.txt
- [ ] Open Jupyter notebook
- [ ] Run tutorial from start to finish
- [ ] Review generated visualizations
- [ ] Read speaker notes in slides
- [ ] Try suggested improvements

---

**Last Updated**: March 2026  
**Tutorial Level**: Intermediate  
**Estimated Time**: 60-90 minutes
