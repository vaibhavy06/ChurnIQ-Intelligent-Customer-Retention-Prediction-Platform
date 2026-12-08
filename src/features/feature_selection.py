"""Feature selection helpers.

Provides model-based and statistical feature selection on the
*transformed* feature matrix. Selection is always fit on training data
only to avoid leakage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif


def rf_importance(model: RandomForestClassifier, feature_names: list[str],
                  top_k: int | None = None) -> pd.DataFrame:
    """Extract feature importances from a fitted tree ensemble."""
    importances = model.feature_importances_
    df = pd.DataFrame({
        "feature": feature_names[: len(importances)],
        "importance": importances,
    }).sort_values("importance", ascending=False)
    if top_k:
        df = df.head(top_k)
    return df.reset_index(drop=True)


def mutual_information_scores(X: np.ndarray, y: np.ndarray,
                              feature_names: list[str],
                              random_state: int = 42) -> pd.DataFrame:
    """Compute mutual information between each feature and the target."""
    scores = mutual_info_classif(X, y, random_state=random_state)
    return pd.DataFrame({
        "feature": feature_names[: len(scores)],
        "mi_score": scores,
    }).sort_values("mi_score", ascending=False).reset_index(drop=True)
