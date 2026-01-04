"""
Data loading module for employee attrition prediction project.

This module provides functionality to load the raw employee attrition dataset
from disk and return it as a pandas DataFrame.
"""

import os
import pandas as pd


def load_dataset(filepath: str) -> pd.DataFrame:
    """
    Load the employee attrition dataset from a CSV file.
    
    This function checks if the specified file exists, loads it using pandas,
    and returns the dataset as a DataFrame. No preprocessing or modification
    is performed on the data.
    
    Parameters
    ----------
    filepath : str
        Path to the CSV file containing the employee attrition dataset.
    
    Returns
    -------
    pd.DataFrame
        The loaded dataset as a pandas DataFrame.
    
    Raises
    ------
    FileNotFoundError
        If the specified file does not exist.
    Exception
        If the file cannot be loaded or parsed as a CSV.
    
    Examples
    --------
    >>> df = load_dataset('data/raw/employee_attrition.csv')
    >>> print(df.shape)
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset file not found at: {filepath}")
    
    try:
        df = pd.read_csv(filepath)
        return df
    except Exception as e:
        raise Exception(f"Error loading dataset from {filepath}: {str(e)}")