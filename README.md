# Iris Classification Machine Learning Project

A complete machine learning project for Iris flower classification using RandomForestClassifier, with comprehensive testing and latency benchmarks.

## Project Overview

This project demonstrates:
- Training a classification model on the public Iris dataset
- Unit testing with pytest
- Latency benchmarking and performance testing
- Model persistence with joblib

## Dataset

Uses the [Iris dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html) from scikit-learn, a classic dataset for classification tasks containing 150 samples of iris flowers with 4 features each.

## Files

- `train_model.py` - Training script that trains RandomForestClassifier and saves the model
- `inference.py` - Inference script with basic latency measurement
- `test_model.py` - Pytest unit tests for model validation
- `test_latency.py` - Comprehensive latency benchmark tests
- `requirement.txt` - Python dependencies
- `iris_model.pkl` - Trained model (generated after running train_model.py)

## Setup

1. Create a virtual environment:
```bash
python3 -m venv venv
```

2. Activate the virtual environment:
```bash
source venv/bin/activate  # On Linux/Mac
# or
venv\Scripts\activate  # On Windows
```

3. Install dependencies:
```bash
pip install -r requirement.txt
```

## Usage

### Train the Model
```bash
python train_model.py
```
This will:
- Load the Iris dataset
- Split into train/test sets (80/20)
- Train a RandomForestClassifier with StandardScaler preprocessing
- Evaluate accuracy (achieved 100% accuracy)
- Save the model as `iris_model.pkl`

### Run Inference
```bash
python inference.py
```
This will load the model and make a prediction with latency measurement.

### Run Unit Tests
```bash
pytest test_model.py -v
```
Tests include:
- Model loading verification
- Prediction shape validation
- Known prediction testing
- Probability sum validation
- Parameterized multiple predictions

### Run Latency Benchmarks
```bash
pytest test_latency.py -v
```
Tests include:
- Single prediction latency (< 20ms average)
- Batch prediction latency (100 samples)
- Latency consistency (std dev < 2ms)
- P50, P95, P99 latency percentiles

## Model Performance

- **Accuracy**: 100% on test set
- **Average Latency**: ~12ms per prediction
- **P95 Latency**: ~12ms
- **P99 Latency**: ~13ms

## Dependencies

- scikit-learn
- pandas
- joblib
- pytest
- numpy (installed as dependency)
