"""Probability calibration wrapper.

Wraps a fitted classifier and calibrates its probabilities using either
Platt scaling (logistic on scores) or isotonic regression, fitted on the
validation set. Exposes the same ``predict_proba``/``classes_`` interface
as the wrapped model so downstream code is unchanged.
"""

from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


class CalibratedModel:
    """Calibrated probability wrapper around a fitted classifier."""

    def __init__(self, base_model, calibrator, X_cal, y_cal):
        self.base_model = base_model
        self.method = calibrator
        self.classes_ = np.array([0, 1])
        raw = base_model.predict_proba(X_cal)[:, 1]
        y = np.asarray(y_cal)
        if calibrator == "isotonic":
            self._cal = IsotonicRegression(out_of_bounds="clip")
            self._cal.fit(raw, y)
        else:  # platt / sigmoid
            self._cal = LogisticRegression(max_iter=1000)
            self._cal.fit(raw.reshape(-1, 1), y)

    def _raw_proba(self, X) -> np.ndarray:
        return self.base_model.predict_proba(X)

    def predict_proba(self, X) -> np.ndarray:
        raw = self._raw_proba(X)
        # Identify churn-class column robustly.
        classes = list(getattr(self.base_model, "classes_", [0, 1]))
        idx = classes.index(1) if 1 in classes else 1
        p = raw[:, idx]
        if self.method == "isotonic":
            p_cal = self._cal.predict(p)
        else:
            p_cal = self._cal.predict_proba(p.reshape(-1, 1))[:, 1]
        p_cal = np.clip(p_cal, 0.0, 1.0)
        return np.column_stack([1.0 - p_cal, p_cal])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    @property
    def named_steps(self):
        # Pass through for SHAP TreeExplainer fallback unwrapping.
        return getattr(self.base_model, "named_steps", {})

    def __getattr__(self, name):
        # Delegate unknown attributes (e.g. feature_names_in_) to base model.
        # Guard against recursion during unpickling when base_model is not
        # yet populated in __dict__.
        base = self.__dict__.get("base_model")
        if base is None:
            raise AttributeError(name)
        return getattr(base, name)
