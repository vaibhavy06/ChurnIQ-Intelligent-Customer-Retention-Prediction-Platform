"""Hyperparameter tuning with Optuna.

Tuning is performed with stratified cross-validation on the *training*
data only. The validation set is reserved for threshold selection and
imbalance-method comparison; the test set is never touched during tuning.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import optuna
from sklearn.base import clone  # noqa: F401
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.models.model_factory import build_model

SEARCH_SPACES: dict[str, dict[str, Any]] = {
    "logistic_regression": {
        "C": ("float", 1e-3, 10.0, "log"),
        "penalty": ["l2"],
    },
    "decision_tree": {
        "max_depth": ("int", 3, 15),
        "min_samples_split": ("int", 2, 40),
        "min_samples_leaf": ("int", 1, 20),
    },
    "random_forest": {
        "n_estimators": ("int", 100, 500),
        "max_depth": ("int", 4, 20),
        "min_samples_split": ("int", 2, 30),
    },
    "xgboost": {
        "n_estimators": ("int", 100, 500),
        "learning_rate": ("float", 0.01, 0.3, "log"),
        "max_depth": ("int", 3, 10),
        "subsample": ("float", 0.6, 1.0, "linear"),
    },
    "lightgbm": {
        "n_estimators": ("int", 100, 500),
        "learning_rate": ("float", 0.01, 0.3, "log"),
        "num_leaves": ("int", 15, 63),
        "subsample": ("float", 0.6, 1.0, "linear"),
    },
    "catboost": {
        "iterations": ("int", 100, 500),
        "learning_rate": ("float", 0.01, 0.3, "log"),
        "depth": ("int", 4, 10),
    },
}


def _set_nested_param(model, param_path: str, value) -> None:
    """Set a parameter on a nested sklearn Pipeline ('model__C' style)."""
    model.set_params(**{param_path: value})


def tune_model(model_name: str, X_train: np.ndarray, y_train: np.ndarray,
               random_state: int = 42, n_trials: int = 30,
               cv_folds: int = 5, imbalance_method: str = "class_weight",
               scale_pos_weight: float | None = None) -> dict[str, Any]:
    """Run an Optuna study for ``model_name`` on training data.

    Returns ``{"params": {...}, "best_value": float, "study": Study}``.
    ``params`` uses sklearn Pipeline nested names (``model__<param>``).
    """
    space = SEARCH_SPACES[model_name]
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True,
                          random_state=random_state)

    def objective(trial: optuna.Trial) -> float:
        params: dict[str, Any] = {}
        for name, spec in space.items():
            if isinstance(spec, list):
                params[f"model__{name}"] = trial.suggest_categorical(name, spec)
            elif spec[0] == "int":
                params[f"model__{name}"] = trial.suggest_int(
                    name, spec[1], spec[2])
            else:
                log = spec[3] == "log"
                params[f"model__{name}"] = trial.suggest_float(
                    name, spec[1], spec[2], log=log)

        model = build_model(model_name, random_state=random_state,
                            imbalance_method=imbalance_method,
                            scale_pos_weight=scale_pos_weight)
        _set_nested_param(model, "model__random_state", random_state)
        for k, v in params.items():
            try:
                model.set_params(**{k: v})
            except ValueError:
                # Parameter not supported by this estimator; skip.
                pass

        try:
            y_prob = cross_val_predict(
                model, X_train, y_train, cv=skf, method="predict_proba",
                n_jobs=1)[:, 1]
        except Exception:
            return 0.0
        return float(average_precision_score(y_train, y_prob))

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(
                                    seed=random_state))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = {k.replace("model__", ""): v
                   for k, v in study.best_params.items()}
    return {
        "params": best_params,
        "best_value": float(study.best_value),
        "n_trials": len(study.trials),
    }
