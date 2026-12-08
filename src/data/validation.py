"""Configurable dataset validation.

Validates schema, types, missing values, duplicates and value domains.
Raises ``ValidationError`` with a structured report instead of silently
discarding suspicious records.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd


class ValidationError(Exception):
    """Raised when a dataset fails validation."""

    def __init__(self, report: ValidationReport):
        self.report = report
        summary = "; ".join(report.errors[:10])
        super().__init__(f"Dataset validation failed: {summary}")


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return not self.errors

    def add_error(self, msg: str) -> None:
        self.errors.append(msg)

    def add_warning(self, msg: str) -> None:
        self.warnings.append(msg)

    def to_dict(self) -> dict[str, Any]:
        return {"errors": self.errors, "warnings": self.warnings,
                "is_valid": self.is_valid}


# Canonical schema for the IBM Telco dataset. ``kind`` is one of
# int, float, str, bool, categorical.
TELCO_SCHEMA: dict[str, dict[str, Any]] = {
    "customerID": {"kind": "str"},
    "gender": {"kind": "categorical", "allowed": ["Male", "Female"]},
    "SeniorCitizen": {"kind": "int", "allowed": [0, 1]},
    "Partner": {"kind": "categorical", "allowed": ["Yes", "No"]},
    "Dependents": {"kind": "categorical", "allowed": ["Yes", "No"]},
    "tenure": {"kind": "int", "min": 0},
    "PhoneService": {"kind": "categorical", "allowed": ["Yes", "No"]},
    "MultipleLines": {"kind": "categorical",
                      "allowed": ["Yes", "No", "No phone service"]},
    "InternetService": {"kind": "categorical",
                        "allowed": ["DSL", "Fiber optic", "No"]},
    "OnlineSecurity": {"kind": "categorical",
                       "allowed": ["Yes", "No", "No internet service"]},
    "OnlineBackup": {"kind": "categorical",
                     "allowed": ["Yes", "No", "No internet service"]},
    "DeviceProtection": {"kind": "categorical",
                         "allowed": ["Yes", "No", "No internet service"]},
    "TechSupport": {"kind": "categorical",
                    "allowed": ["Yes", "No", "No internet service"]},
    "StreamingTV": {"kind": "categorical",
                    "allowed": ["Yes", "No", "No internet service"]},
    "StreamingMovies": {"kind": "categorical",
                        "allowed": ["Yes", "No", "No internet service"]},
    "Contract": {"kind": "categorical",
                 "allowed": ["Month-to-month", "One year", "Two year"]},
    "PaperlessBilling": {"kind": "categorical", "allowed": ["Yes", "No"]},
    "PaymentMethod": {"kind": "categorical",
                      "allowed": ["Electronic check", "Mailed check",
                                  "Bank transfer (automatic)",
                                  "Credit card (automatic)"]},
    "MonthlyCharges": {"kind": "float", "min": 0},
    "TotalCharges": {"kind": "numeric", "min": 0},
    "Churn": {"kind": "categorical", "allowed": ["Yes", "No"]},
}


def validate_dataframe(
    df: pd.DataFrame,
    schema: dict[str, dict[str, Any]] | None = None,
    *,
    id_column: str = "customerID",
    target_column: str = "Churn",
    check_duplicates: bool = True,
) -> ValidationReport:
    """Validate a DataFrame against a schema. Returns a report.

    Use ``validate_or_raise`` to enforce the result.
    """
    schema = schema or TELCO_SCHEMA
    report = ValidationReport()

    if df.empty:
        report.add_error("Dataset is empty (0 rows).")
        return report

    # Required columns
    required = set(schema) | {id_column, target_column}
    missing_cols = required - set(df.columns)
    if missing_cols:
        report.add_error(f"Missing required columns: {sorted(missing_cols)}")
        return report

    # Duplicates
    if check_duplicates:
        dup_mask = df.duplicated()
        n_dups = int(dup_mask.sum())
        if n_dups:
            report.add_warning(f"{n_dups} duplicate rows detected.")
        # Duplicated customer IDs are an error regardless of row equality.
        id_dups = int(df.duplicated(subset=[id_column]).sum())
        if id_dups:
            report.add_error(
                f"{id_dups} duplicate customerID values found."
            )

    # Missing values
    na_counts = df.isna().sum()
    for col, count in na_counts.items():
        if count:
            if col in schema:
                report.add_error(f"Column '{col}' has {int(count)} missing values.")
            else:
                report.add_warning(f"Column '{col}' has {int(count)} missing values.")

    # Per-column checks
    for col, spec in schema.items():
        if col not in df.columns:
            continue
        kind = spec["kind"]
        series = df[col]

        if kind in ("int", "float"):
            numeric = pd.to_numeric(series, errors="coerce")
            bad = numeric.isna() & series.notna()
            if bad.any():
                report.add_error(
                    f"Column '{col}' has {int(bad.sum())} non-numeric values."
                )
            if "min" in spec and numeric.notna().any():
                below = numeric < spec["min"]
                if below.any():
                    report.add_error(
                        f"Column '{col}' has {int(below.sum())} values below "
                        f"minimum {spec['min']}."
                    )
            if "allowed" in spec:
                invalid = ~numeric.isin(spec["allowed"]) & numeric.notna()
                if invalid.any():
                    report.add_error(
                        f"Column '{col}' has {int(invalid.sum())} values outside "
                        f"allowed set {spec['allowed']}."
                    )

        elif kind == "numeric":
            # Columns like TotalCharges contain '' for zero-tenure customers.
            non_null = series[series.astype(str).str.strip() != ""]
            coerced = pd.to_numeric(non_null, errors="coerce")
            bad = coerced.isna()
            if bad.any():
                report.add_error(
                    f"Column '{col}' has {int(bad.sum())} non-numeric values."
                )
            if "min" in spec and not coerced.empty:
                below = coerced < spec["min"]
                if below.any():
                    report.add_error(
                        f"Column '{col}' has {int(below.sum())} values below "
                        f"minimum {spec['min']}."
                    )

        elif kind == "categorical":
            allowed = spec.get("allowed")
            if allowed is not None:
                invalid = ~series.isin(allowed) & series.notna()
                if invalid.any():
                    vals = sorted(series[invalid].unique().tolist())[:5]
                    report.add_error(
                        f"Column '{col}' has {int(invalid.sum())} values outside "
                        f"allowed categories; examples: {vals}."
                    )

    return report


def validate_or_raise(df: pd.DataFrame, **kwargs) -> ValidationReport:
    """Validate and raise ``ValidationError`` if invalid."""
    report = validate_dataframe(df, **kwargs)
    if not report.is_valid:
        raise ValidationError(report)
    return report
