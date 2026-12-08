"""Data quality reporting."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.config import PROJECT_ROOT


@dataclass
class QualityReport:
    row_count: int
    column_count: int
    duplicate_rows: int
    missing_values: dict[str, int]
    dtype_summary: dict[str, str]
    numeric_stats: dict[str, dict[str, float]] = field(default_factory=dict)
    categorical_counts: dict[str, dict[str, int]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "row_count": self.row_count,
            "column_count": self.column_count,
            "duplicate_rows": self.duplicate_rows,
            "missing_values": self.missing_values,
            "dtype_summary": self.dtype_summary,
            "numeric_stats": self.numeric_stats,
            "categorical_counts": {
                k: dict(sorted(v.items(), key=lambda x: -x[1])[:10])
                for k, v in self.categorical_counts.items()
            },
        }


def generate_quality_report(df: pd.DataFrame) -> QualityReport:
    """Generate a data quality report for a DataFrame."""
    missing = df.isna().sum()
    missing = missing[missing > 0]
    # Also catch empty-string cells (common in TotalCharges).
    for col in df.select_dtypes(include="object").columns:
        blank = (df[col].astype(str).str.strip() == "") & df[col].notna()
        if blank.any():
            missing[col] = int(missing.get(col, 0) + blank.sum())

    numeric_stats: dict[str, dict[str, float]] = {}
    for col in df.select_dtypes(include="number").columns:
        s = df[col].dropna()
        if not s.empty:
            numeric_stats[col] = {
                "mean": float(s.mean()),
                "std": float(s.std()),
                "min": float(s.min()),
                "max": float(s.max()),
            }

    categorical_counts: dict[str, dict[str, int]] = {}
    for col in df.select_dtypes(include=["object", "category"]).columns:
        vc = df[col].value_counts(dropna=False)
        categorical_counts[col] = {str(k): int(v) for k, v in vc.items()}

    return QualityReport(
        row_count=int(len(df)),
        column_count=int(df.shape[1]),
        duplicate_rows=int(df.duplicated().sum()),
        missing_values={k: int(v) for k, v in missing.items()},
        dtype_summary={c: str(t) for c, t in df.dtypes.items()},
        numeric_stats=numeric_stats,
        categorical_counts=categorical_counts,
    )


def save_quality_report(report: QualityReport, name: str = "data_quality.json") -> Path:
    import json

    out_dir = PROJECT_ROOT / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return path
