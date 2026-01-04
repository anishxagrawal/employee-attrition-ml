"""
Model evaluation module for employee attrition prediction project.

This module provides functionality to evaluate trained machine learning models
using standard classification metrics.
"""

import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


def evaluate_models(models: dict, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    """
    Evaluate trained classification models on test data.
    
    This function generates predictions for each trained model and computes
    standard classification metrics including accuracy, precision, recall,
    F1-score, and confusion matrix.
    
    Parameters
    ----------
    models : dict
        Dictionary containing trained model objects with model names as keys.
    X_test : np.ndarray
        Test feature matrix for evaluation.
    y_test : np.ndarray
        True target labels for test data.
    
    Returns
    -------
    dict
        Nested dictionary containing evaluation metrics for each model.
        Structure: {model_name: {metric_name: metric_value}}
        Metrics include:
        - 'accuracy': Overall accuracy score
        - 'precision': Precision score
        - 'recall': Recall score
        - 'f1_score': F1-score
        - 'confusion_matrix': Confusion matrix as 2D array
    
    Examples
    --------
    >>> metrics = evaluate_models(trained_models, X_test, y_test)
    >>> lr_accuracy = metrics['logistic_regression']['accuracy']
    >>> dt_cm = metrics['decision_tree']['confusion_matrix']
    """
    evaluation_results = {}
    
    for model_name, model in models.items():
        # Generate predictions
        y_pred = model.predict(X_test)
        
        # Compute metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1_score': f1_score(y_test, y_pred, zero_division=0),
            'confusion_matrix': confusion_matrix(y_test, y_pred)
        }
        
        # Store metrics for current model
        evaluation_results[model_name] = metrics
    
    return evaluation_results