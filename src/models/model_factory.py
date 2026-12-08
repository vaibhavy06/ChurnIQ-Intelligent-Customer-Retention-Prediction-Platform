"""Model factory: build candidate estimators with consistent interfaces."""

from __future__ import annotations

from typing import Any

from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.features.transformers import build_preprocessor


def _apply_imbalance(model: BaseEstimator, method: str) -> BaseEstimator:
    """Apply an imbalance-handling strategy to a model's parameters."""
    if method == "class_weight":
        if hasattr(model, "class_weight"):
            model.set_params(class_weight="balanced")
        elif hasattr(model, "class_weights"):
            model.set_params(class_weights=None)
    elif method == "scale_pos_weight":
        # XGBoost/LightGBM style parameter; harmless for sklearn models.
        try:
            model.set_params(scale_pos_weight=None)
        except Exception:
            pass
    return model


def build_model(name: str, random_state: int = 42,
                imbalance_method: str = "class_weight",
                scale_pos_weight: float | None = None) -> Pipeline:
    """Return a sklearn Pipeline (preprocessor + estimator) for ``name``.

    ``imbalance_method`` is one of ``class_weight``, ``scale_pos_weight``,
    ``smote`` (handled at training time), or ``none``.
    """
    preprocessor = build_preprocessor()

    if name == "logistic_regression":
        est = LogisticRegression(max_iter=2000, random_state=random_state)
        _apply_imbalance(est, imbalance_method)
    elif name == "decision_tree":
        est = DecisionTreeClassifier(random_state=random_state,
                                     class_weight="balanced"
                                     if imbalance_method == "class_weight"
                                     else None)
    elif name == "random_forest":
        est = RandomForestClassifier(
            n_estimators=300, random_state=random_state,
            class_weight="balanced" if imbalance_method == "class_weight"
            else None, n_jobs=-1)
    elif name == "xgboost":
        from xgboost import XGBClassifier
        params: dict[str, Any] = dict(
            n_estimators=300, learning_rate=0.05, max_depth=6,
            subsample=0.8, colsample_bytree=0.8,
            eval_metric="logloss", random_state=random_state, n_jobs=-1)
        if imbalance_method == "scale_pos_weight" and scale_pos_weight:
            params["scale_pos_weight"] = scale_pos_weight
        elif imbalance_method == "class_weight":
            params["scale_pos_weight"] = 1.0
        est = XGBClassifier(**params)
    elif name == "lightgbm":
        from lightgbm import LGBMClassifier
        params = dict(
            n_estimators=300, learning_rate=0.05, num_leaves=31,
            subsample=0.8, colsample_bytree=0.8,
            random_state=random_state, n_jobs=-1, verbose=-1)
        if imbalance_method == "scale_pos_weight" and scale_pos_weight:
            params["scale_pos_weight"] = scale_pos_weight
        elif imbalance_method == "class_weight":
            params["class_weight"] = "balanced"
        est = LGBMClassifier(**params)
    elif name == "catboost":
        from catboost import CatBoostClassifier
        params = dict(
            iterations=300, learning_rate=0.05, depth=6,
            random_state=random_state, verbose=0, allow_writing_files=False)
        if imbalance_method == "scale_pos_weight" and scale_pos_weight:
            params["scale_pos_weight"] = scale_pos_weight
        elif imbalance_method == "class_weight":
            params["auto_class_weights"] = "Balanced"
        est = CatBoostClassifier(**params)
    else:
        raise ValueError(f"Unknown model: {name}")

    return Pipeline([("preprocess", preprocessor), ("model", est)])


MODEL_NAMES = [
    "logistic_regression", "decision_tree", "random_forest",
    "xgboost", "lightgbm", "catboost",
]
