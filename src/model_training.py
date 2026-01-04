"""
Model training module for employee attrition prediction project.

This module provides functionality to train machine learning models
for binary classification of employee attrition.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier


def train_models(X: np.ndarray, y: np.ndarray) -> dict:
    """
    Train machine learning models for employee attrition prediction.
    
    This function initializes and trains two classification models:
    Logistic Regression (baseline) and Decision Tree Classifier.
    Both models are trained on the provided feature matrix and target vector.
    
    Parameters
    ----------
    X : np.ndarray
        Preprocessed feature matrix containing employee data.
    y : np.ndarray
        Target vector with binary attrition labels (1 for Yes, 0 for No).
    
    Returns
    -------
    dict
        Dictionary containing trained model objects with keys:
        - 'logistic_regression': Trained LogisticRegression model
        - 'decision_tree': Trained DecisionTreeClassifier model
    
    Examples
    --------
    >>> models = train_models(X_train, y_train)
    >>> lr_model = models['logistic_regression']
    >>> dt_model = models['decision_tree']
    """
    # Initialize models with reasonable default hyperparameters
    logistic_regression = LogisticRegression(
        random_state=42,
        max_iter=1000,
        solver='lbfgs'
    )
    
    decision_tree = DecisionTreeClassifier(
        random_state=42,
        max_depth=10,
        min_samples_split=20,
        min_samples_leaf=10
    )
    
    # Train models
    logistic_regression.fit(X, y)
    decision_tree.fit(X, y)
    
    # Store trained models in dictionary
    trained_models = {
        'logistic_regression': logistic_regression,
        'decision_tree': decision_tree
    }
    
    return trained_models