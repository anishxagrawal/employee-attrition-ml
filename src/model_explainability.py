"""
Model explainability module for employee attrition prediction project.

This module provides functionality to extract feature importance information
from trained machine learning models and rank them for interpretability.
"""

import numpy as np


def get_feature_importance(models: dict, feature_names=None, top_n=10) -> dict:
    """
    Extract and rank feature importance from trained models.
    
    This function extracts interpretability information from trained models and
    returns the top N most important features with their scores and directions.
    
    For Logistic Regression, extracts coefficient magnitudes and direction.
    For Decision Tree models, extracts feature importance scores.
    
    Parameters
    ----------
    models : dict
        Dictionary containing trained model objects with model names as keys.
    
    feature_names : list[str], optional
        List of feature names corresponding to model features.
        If None, uses generic f0, f1, ... naming.
        Default is None.
    
    top_n : int, optional
        Number of top features to return for each model.
        Default is 10.
    
    Returns
    -------
    dict
        Dictionary with model names as keys and list of ranked feature dicts as values.
        Each feature dict contains:
        - "feature": str, feature name
        - "importance": float, importance score (normalized to 0-1 range)
        - "direction": str, "increases" or "decreases" attrition (logistic regression only)
        
        If a model doesn't support feature importance, value is None.
    
    Examples
    --------
    >>> importance = get_feature_importance(
    ...     trained_models,
    ...     feature_names=["Age", "Income", "Tenure"],
    ...     top_n=5
    ... )
    >>> for feature in importance['logistic_regression']:
    ...     print(f"{feature['feature']}: {feature['importance']:.4f}")
    """
    feature_importance = {}
    
    for model_name, model in models.items():
        importance_array = None
        is_logistic = False
        raw_coefficients = None
        
        # Check if model has coefficients (e.g., Logistic Regression)
        if hasattr(model, 'coef_'):
            importance_array = np.abs(model.coef_).flatten()
            raw_coefficients = model.coef_.flatten()
            is_logistic = True
        
        # Check if model has feature importances (e.g., Decision Tree)
        elif hasattr(model, 'feature_importances_'):
            importance_array = model.feature_importances_
        
        else:
            # Model does not support feature importance extraction
            feature_importance[model_name] = None
            continue
        
        # Determine feature names
        n_features = len(importance_array)
        if feature_names is None:
            names = [f"f{i}" for i in range(n_features)]
        else:
            # Use provided feature names (truncate if necessary)
            names = list(feature_names)[:n_features]
            # Pad with generic names if not enough provided
            if len(names) < n_features:
                names.extend([f"f{i}" for i in range(len(names), n_features)])
        
        # Pair feature names with importance scores and compute direction
        features_with_importance = []
        for i, (name, score) in enumerate(zip(names, importance_array)):
            feature_dict = {
                "feature": name,
                "importance": float(score)
            }
            
            # Add direction for logistic regression (sign of coefficient)
            if is_logistic and raw_coefficients is not None:
                direction = "increases" if raw_coefficients[i] > 0 else "decreases"
                feature_dict["direction"] = direction
            
            features_with_importance.append(feature_dict)
        
        # Sort by importance descending
        features_with_importance.sort(key=lambda x: x["importance"], reverse=True)
        
        # Normalize importance scores to 0-1 range for readability
        if features_with_importance:
            max_importance = features_with_importance[0]["importance"]
            if max_importance > 0:
                for feature_dict in features_with_importance:
                    feature_dict["importance"] = feature_dict["importance"] / max_importance
        
        # Take top N
        top_features = features_with_importance[:top_n]
        
        feature_importance[model_name] = top_features
    
    return feature_importance