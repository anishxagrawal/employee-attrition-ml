# Employee Attrition ML - Project Report

## Overview
This project is a machine learning pipeline for predicting employee attrition. It uses supervised learning to classify whether employees will leave an organization based on demographic, job-related, and performance features.

## Project Structure

### Data
- **data/raw/**: Original unmodified dataset (employee_attrition.csv)
- **data/processed/**: Cleaned and split datasets generated during preprocessing

### Source Code (src/)
- **data_loader.py**: Loads and reads the raw dataset
- **preprocessing.py**: Data cleaning, handling missing values, and encoding
- **feature_engineering.py**: Creates and transforms features
- **model_training.py**: Trains machine learning models
- **model_evaluation.py**: Evaluates model performance with metrics
- **model_explainability.py**: Generates feature importance and model interpretability
- **utils.py**: Utility functions shared across modules

### Key Files
- **main.py**: Orchestrates the complete ML pipeline (8 stages: load → split → preprocess → engineer → train → evaluate → explain → save)
- **requirements.txt**: Dependencies (numpy, pandas, scikit-learn)
- **models/**: Stores serialized trained models (.pkl files)
- **reports/**: Contains evaluation metrics and results (metrics.txt)

## Pipeline Stages
1. Load dataset
2. Train-test split (80/20 on raw data)
3. Preprocess data (fit on train, transform on test)
4. Feature engineering
5. Train models
6. Evaluate models
7. Extract feature importance
8. Save results

## Key Dependencies
- pandas: Data manipulation
- scikit-learn: Machine learning algorithms
- numpy: Numerical computations

employee-attrition-ml/
├── data/
│   ├── raw/
│   │   └── employee_attrition.csv
│   └── processed/
├── src/
│   ├── __pycache__/
│   ├── data_loader.py
│   ├── feature_engineering.py
│   ├── model_evaluation.py
│   ├── model_explainability.py
│   ├── model_training.py
│   ├── preprocessing.py
│   └── utils.py
├── models/
├── notebooks/
├── reports/
│   └── metrics.txt
├── main.py
├── README.md
├── requirements.txt
├── PROJECT_REPORT.md
└── venv/