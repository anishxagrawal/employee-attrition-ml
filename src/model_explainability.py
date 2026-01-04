"""
Model explainability module for employee attrition prediction project.

This module provides functionality to extract feature importance information
from trained machine learning models.
"""

import numpy as np


def get_feature_importance(models: dict) -> dict:
    """
    Extract feature importance from trained models.
    
    This function extracts interpretability information from trained models.
    For Logistic Regression, it extracts coefficient magnitudes. For Decision
    Tree models, it extracts the feature_importances_ attribute.
    
    Parameters
    ----------
    models : dict
        Dictionary containing trained model objects with model names as keys.
    
    Returns
    -------
    dict
        Dictionary containing feature importance arrays for each model.
        Structure: {model_name: importance_array}
        - For Logistic Regression: absolute coefficient values
        - For Decision Tree: feature importance scores
    
    Examples
    --------
    >>> importance = get_feature_importance(trained_models)
    >>> lr_importance = importance['logistic_regression']
    >>> dt_importance = importance['decision_tree']
    """
    feature_importance = {}
    
    for model_name, model in models.items():
        # Check if model has coefficients (e.g., Logistic Regression)
        if hasattr(model, 'coef_'):
            # Extract coefficient magnitudes (absolute values)
            importance = np.abs(model.coef_).flatten()
            feature_importance[model_name] = importance
        
        # Check if model has feature importances (e.g., Decision Tree)
        elif hasattr(model, 'feature_importances_'):
            # Extract feature importances
            importance = model.feature_importances_
            feature_importance[model_name] = importance
        
        else:
            # Model does not support feature importance extraction
            feature_importance[model_name] = None
    
    return feature_importance