"""Reproducible data preparation pipeline (DVC-tracked).

Produces ``data/processed/telco_clean.csv`` — the cleaned, validated
dataset used for training.

Usage: python -m src.data.pipeline
"""

from __future__ import annotations

from pathlib import Path

from src.data.data_quality import generate_quality_report, save_quality_report
from src.data.ingestion import download_dataset, load_csv
from src.data.preprocessing import clean_dataframe
from src.data.validation import validate_or_raise
from src.utils.config import PROJECT_ROOT
from src.utils.logging import get_logger

logger = get_logger(__name__)

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def run() -> Path:
    path = download_dataset()
    raw = load_csv(path)
    report = validate_or_raise(raw)
    logger.info("Validation passed (%d warnings)", len(report.warnings))

    clean = clean_dataframe(raw)
    quality = generate_quality_report(clean)
    logger.info("Quality report: %d rows, missing=%s",
                quality.row_count, quality.missing_values)
    save_quality_report(quality)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = PROCESSED_DIR / "telco_clean.csv"
    clean.to_csv(out, index=False)
    logger.info("Wrote %s", out)
    return out


if __name__ == "__main__":
    run()
