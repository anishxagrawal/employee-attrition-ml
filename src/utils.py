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
