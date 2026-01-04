"""
Preprocessing module for employee attrition prediction project.

This module provides functionality to clean and preprocess the employee
attrition dataset, including encoding categorical variables and scaling
numerical features.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer


def preprocess_data(df: pd.DataFrame, preprocessor=None):
    """
    Preprocess the employee attrition dataset.
    
    This function separates features and target, encodes the target variable,
    identifies categorical and numerical columns, and applies appropriate
    transformations to prepare the data for machine learning models.
    
    Parameters
    ----------
    df : pd.DataFrame
        Raw employee attrition dataset containing features and target column.
    preprocessor : ColumnTransformer, optional
        Pre-fitted preprocessor to transform data. If None, a new preprocessor
        is created and fitted on the provided data.
    
    Returns
    -------
    tuple
        A tuple containing:
        - X : np.ndarray
            Preprocessed feature matrix with scaled numerical features and
            one-hot encoded categorical features.
        - y : np.ndarray
            Encoded target variable (1 for Yes, 0 for No).
        - preprocessor : ColumnTransformer
            Fitted preprocessor object (for reuse on test data).
    
    Raises
    ------
    KeyError
        If the 'Attrition' column is not found in the dataset.
    
    Examples
    --------
    >>> # Fit on training data
    >>> X_train, y_train, preprocessor = preprocess_data(train_df)
    >>> # Transform test data using fitted preprocessor
    >>> X_test, y_test, _ = preprocess_data(test_df, preprocessor=preprocessor)
    """
    if 'Attrition' not in df.columns:
        raise KeyError("Target column 'Attrition' not found in dataset")
    
    # Separate features and target
    X = df.drop('Attrition', axis=1)
    y = df['Attrition']
    
    # Encode target variable: Yes → 1, No → 0
    y = y.map({'Yes': 1, 'No': 0}).values
    
    # If preprocessor not provided, create and fit it
    if preprocessor is None:
        # Identify categorical and numerical columns
        categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
        numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
        
        # Create preprocessing pipeline using ColumnTransformer
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', StandardScaler(), numerical_cols),
                ('cat', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'), categorical_cols)
            ],
            remainder='passthrough'
        )
        
        # Fit and transform
        X_processed = preprocessor.fit_transform(X)
    else:
        # Only transform (do not fit)
        X_processed = preprocessor.transform(X)
    
    return X_processed, y, preprocessor