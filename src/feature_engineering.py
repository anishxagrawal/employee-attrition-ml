"""
Feature engineering module for employee attrition prediction project.

This module provides functionality to perform lightweight feature engineering
on preprocessed data.
"""

import numpy as np


def engineer_features(X: np.ndarray) -> np.ndarray:
    """
    Perform feature engineering on the preprocessed feature matrix.
    
    This function applies minimal transformations to ensure the feature matrix
    is in the correct format for model training. Currently implements basic
    data type validation and cleanup.
    
    Parameters
    ----------
    X : np.ndarray
        Preprocessed numeric feature matrix.
    
    Returns
    -------
    np.ndarray
        Transformed feature matrix ready for model training.
    
    Examples
    --------
    >>> X_engineered = engineer_features(X_preprocessed)
    >>> print(X_engineered.shape)
    """
    # Ensure the feature matrix is a NumPy array
    X = np.asarray(X)
    
    # Ensure the feature matrix has correct dtype (float64)
    X = X.astype(np.float64)
    
    return X