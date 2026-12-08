"""Feature engineering entry points."""

from __future__ import annotations

import pandas as pd

from src.features.transformers import FeatureEngineer


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a dataframe with engineered features added (raw columns kept)."""
    return FeatureEngineer().fit_transform(df)


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return model-eligible feature columns after engineering."""
    engineered = engineer_features(df)
    from src.features.transformers import (
        CATEGORICAL_FEATURES,
        ENGINEERED_NUMERIC,
        LEAK_COLUMNS,
        NUMERIC_FEATURES,
    )
    allowed = set(NUMERIC_FEATURES + CATEGORICAL_FEATURES + ENGINEERED_NUMERIC)
    return [c for c in engineered.columns
            if c in allowed and c not in LEAK_COLUMNS]
