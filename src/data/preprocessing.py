"""Cleaning and preprocessing for the Telco dataset.

``clean_dataframe`` performs deterministic, documented cleaning:
- Converts ``TotalCharges`` blank strings to NaN then 0 (tenure=0 customers).
- Maps the ``Churn`` target to binary 1/0 while keeping the raw column.
- Does NOT drop rows silently; issues are reported by validation first.
"""

from __future__ import annotations

import pandas as pd

TARGET_COLUMN = "Churn"
TARGET_BINARY = "churn_target"


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy of the raw dataframe."""
    df = df.copy()

    # TotalCharges is stored as object with '' for zero-tenure customers.
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(
            df["TotalCharges"].replace(r"^\s*$", pd.NA, regex=True),
            errors="coerce",
        ).fillna(0.0)

    if TARGET_COLUMN in df.columns:
        df[TARGET_BINARY] = (df[TARGET_COLUMN] == "Yes").astype(int)

    return df
