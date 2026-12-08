"""Data ingestion: download and load raw CSV datasets."""

from __future__ import annotations

from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

from src.utils.config import PROJECT_ROOT
from src.utils.logging import get_logger

logger = get_logger(__name__)

# IBM's public GitHub mirror of the Telco Customer Churn dataset
# (Kaggle: blastchar/telco-customer-churn; IBM repo is archived, Apache-2.0)
DEFAULT_DATASET_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)

RAW_DIR = PROJECT_ROOT / "data" / "raw"


def dataset_path(filename: str = "Telco-Customer-Churn.csv") -> Path:
    return RAW_DIR / filename


def download_dataset(url: str = DEFAULT_DATASET_URL, dest: Path | None = None) -> Path:
    """Download the dataset if it is not already present locally."""
    dest = dest or dataset_path()
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        logger.info("Dataset already present at %s", dest)
        return dest
    logger.info("Downloading dataset from %s", url)
    urlretrieve(url, dest)
    logger.info("Saved dataset to %s", dest)
    return dest


def load_csv(path: str | Path, **kwargs) -> pd.DataFrame:
    """Load a CSV file into a DataFrame."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path, **kwargs)
    logger.info("Loaded %d rows x %d columns from %s", len(df), df.shape[1], path)
    return df


def load_dataset(filename: str = "Telco-Customer-Churn.csv") -> pd.DataFrame:
    """Load the configured dataset, downloading it first if necessary."""
    path = dataset_path(filename)
    if not path.exists():
        download_dataset()
    return load_csv(path)
