"""Utility functions for the Titanic preprocessing lab."""

import matplotlib.pyplot as plt
import pandas as pd


def plot_missing_values(df: pd.DataFrame) -> None:
    """Plot missing-value counts for each feature."""
    plt.figure(figsize=(10, 5))
    df.isnull().sum().plot(kind="bar")
    plt.title("Missing Values by Feature")
    plt.xlabel("Features")
    plt.ylabel("Missing Values Count")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()
