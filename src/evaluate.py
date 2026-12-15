"""Dataset checks and simple preprocessing evaluation."""

import pandas as pd


def dataset_quality_report(df: pd.DataFrame) -> dict:
    """Summarize dataset dimensions, duplicates, and missing values."""
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_values": df.isnull().sum().to_dict(),
    }


def print_quality_report(df: pd.DataFrame) -> None:
    report = dataset_quality_report(df)
    print("Rows:", report["rows"])
    print("Columns:", report["columns"])
    print("Duplicate rows:", report["duplicate_rows"])
    print("Missing values by column:")
    print(pd.Series(report["missing_values"]))
