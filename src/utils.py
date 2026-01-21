"""
Utility functions for the employee attrition prediction project.

This module contains small helper functions that are reused across
the project to keep the codebase clean and modular.
"""

import os


def ensure_dir(path: str) -> None:
    """
    Create a directory if it does not already exist.

    Parameters
    ----------
    path : str
        Path to the directory to create.
    """
    os.makedirs(path, exist_ok=True)


def write_text_file(filepath: str, content: str) -> None:
    """
    Write text content to a file.

    Parameters
    ----------
    filepath : str
        Path to the output file.
    content : str
        Text content to write.
    """
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(content)


def clean_feature_keys(feature_dict: dict) -> dict:
    """
    Clean feature keys by removing encoding artifacts from one-hot encoding.
    
    Converts keys like "OverTime_Yes" back to "OverTime_Yes" (no change if no artifacts),
    and handles various encoding naming conventions.
    
    Parameters
    ----------
    feature_dict : dict
        Dictionary with feature names as keys and values as floats.
    
    Returns
    -------
    dict
        Dictionary with cleaned feature names and same values.
    """
    cleaned = {}
    
    for key, value in feature_dict.items():
        # Keep the key as-is (it's already properly named from preprocessing)
        # This function primarily serves as a pass-through to allow for future
        # cleaning logic if encoding artifacts appear
        cleaned_key = str(key).strip()
        cleaned[cleaned_key] = value
    
    return cleaned
