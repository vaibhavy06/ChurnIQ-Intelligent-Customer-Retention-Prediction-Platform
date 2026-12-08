"""End-to-end training pipeline.

Split strategy (all stratified, seeded):
  raw -> clean -> engineer features -> train / val / test
  - imbalance method + hyperparameters chosen on train CV
  - decision threshold chosen on validation set
  - final metrics reported on the held-out test set only

Usage:
    python -m src.models.train [--models all|logistic_regression,...]
                               [--n-trials 30] [--skip-tuning]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import mlflow
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline  # noqa: F401

from src.data.ingestion import load_dataset
from src.data.preprocessing import TARGET_BINARY, clean_dataframe
from src.data.validation import validate_or_raise
from src.features.engineering import engineer_features
from src.models.evaluate import (
    calibration_data,
    comparison_table,
    compute_metrics,
    confusion_matrix_data,
    pr_curve_data,
    roc_curve_data,
)
from src.models.model_factory import MODEL_NAMES, build_model
from src.models.tuning import tune_model
from src.models.validation import optimise_threshold
from src.utils.config import PROJECT_ROOT, get_config
from src.utils.logging import get_logger

logger = get_logger(__name__)


def _churn_idx(model) -> int:
    """Index of the positive (churn=1) class in predict_proba output."""
    classes = list(getattr(model, "classes_", [0, 1]))
    return classes.index(1) if 1 in classes else 1

MODELS_DIR = PROJECT_ROOT / "artifacts" / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"


def prepare_data(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.Series,
                                                      pd.DataFrame, pd.Series,
                                                      pd.DataFrame, pd.Series]:
    """Clean, engineer and split data into train/val/test."""
    df = clean_dataframe(df)
    df = engineer_features(df)
    y = df[TARGET_BINARY]
    X = df.drop(columns=[TARGET_BINARY, "Churn"], errors="ignore")

    split_cfg = cfg["split"]
    rs = split_cfg["random_state"]

    # First hold out the test set.
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=split_cfg["test_size"],
        stratify=y, random_state=rs)
    # Then split the remainder into train/validation.
    val_frac = split_cfg["val_size"] / (1 - split_cfg["test_size"])
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=val_frac,
        stratify=y_tmp, random_state=rs)
    return X_train, y_train, X_val, y_val, X_test, y_test


def _apply_smote(X: pd.DataFrame, y: pd.Series, random_state: int):
    """Apply SMOTE on the *raw feature* frame is unsafe (mixed dtypes);
    instead we let the pipeline handle encoding and apply SMOTE inside a
    wrapper. For simplicity and safety we apply SMOTE after preprocessing
    via a small pipeline — implemented in ``train_one_model``."""
    raise NotImplementedError


def train_one_model(name: str, X_train, y_train, X_val, y_val, cfg: dict,
                    n_trials: int = 30, do_tuning: bool = True,
                    imbalance_method: str = "class_weight") -> dict:
    """Train a single model end-to-end: tune -> fit -> calibrate -> threshold."""
    rs = cfg["split"]["random_state"]

    scale_pos_weight = None
    if imbalance_method == "scale_pos_weight":
        n_pos = max((y_train == 1).sum(), 1)
        n_neg = max((y_train == 0).sum(), 1)
        scale_pos_weight = float(n_neg / n_pos)

    best_params = {}
    best_pr_auc = -1.0
    if do_tuning:
        logger.info("Tuning %s with Optuna (%d trials)...", name, n_trials)
        result = tune_model(name, X_train, y_train, random_state=rs,
                            n_trials=n_trials,
                            imbalance_method=imbalance_method,
                            scale_pos_weight=scale_pos_weight)
        best_params = result["params"]
        best_pr_auc = result["best_value"]
        logger.info("%s best PR-AUC (CV): %.4f", name, best_pr_auc)

    model = build_model(name, random_state=rs,
                        imbalance_method=imbalance_method,
                        scale_pos_weight=scale_pos_weight)
    for k, v in best_params.items():
        try:
            model.set_params(**{f"model__{k}": v})
        except ValueError:
            logger.warning("Could not set param %s on %s", k, name)

    # SMOTE requires dense numeric input; apply after preprocessing using a
    # wrapper pipeline so categorical encoding happens first.
    if imbalance_method == "smote":
        from imblearn.over_sampling import SMOTE
        from imblearn.pipeline import Pipeline as ImbPipeline
        pre = model.named_steps["preprocess"]
        est = model.named_steps["model"]
        model = ImbPipeline([("preprocess", pre),
                             ("smote", SMOTE(random_state=rs)),
                             ("model", est)])

    model.fit(X_train, y_train)

    # Calibrate probabilities on the validation set (Platt scaling by
    # default; isotonic available via config). Falls back to raw
    # probabilities if calibration fails.
    calibrator = "none"
    calibrated = model
    val_prob = model.predict_proba(X_val)[:, _churn_idx(model)]
    try:
        from src.models.calibration import CalibratedModel
        method = cfg.get("calibration", {}).get("method", "sigmoid")
        method = "isotonic" if method == "isotonic" else "platt"
        calibrated = CalibratedModel(model, method, X_val, y_val.to_numpy())
        val_prob = calibrated.predict_proba(X_val)[:, 1]
        calibrator = method
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("Calibration failed for %s: %s", name, exc)

    test_prob_fn = calibrated.predict_proba

    # Threshold selection on validation data only.
    cost_cfg = cfg.get("business", {})
    thr_cfg = cfg.get("threshold", {})
    thr_result = optimise_threshold(
        y_val.to_numpy(), val_prob,
        metric=thr_cfg.get("metric", "f1"),
        min_recall=thr_cfg.get("min_recall", 0.0),
        cost_config=cost_cfg or None,
    )
    threshold = thr_result["threshold"]

    return {
        "name": name,
        "model": calibrated,
        "raw_model": model,
        "val_prob": val_prob,
        "val_y": y_val.to_numpy(),
        "test_prob_fn": test_prob_fn,
        "params": best_params,
        "cv_pr_auc": best_pr_auc,
        "threshold": threshold,
        "threshold_sweep": thr_result["sweep"],
        "calibrator": calibrator,
        "imbalance_method": imbalance_method,
    }


def evaluate_on_test(result: dict, X_test, y_test) -> dict:
    """Compute final test metrics using the validation-selected threshold."""
    prob = result["test_prob_fn"](X_test)[:, 1]
    y = y_test.to_numpy()
    metrics = compute_metrics(y, prob, threshold=result["threshold"])
    metrics["roc_curve"] = roc_curve_data(y, prob)
    metrics["pr_curve"] = pr_curve_data(y, prob)
    metrics["calibration"] = calibration_data(y, prob)
    metrics["confusion_matrix"] = confusion_matrix_data(
        y, prob, result["threshold"])
    return {"metrics": metrics, "y_prob": prob}


def save_artifact(result: dict, version: str) -> Path:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = result["name"]
    path = MODELS_DIR / f"{safe_name}__{version}.joblib"
    payload = {
        "model": result["model"],
        "name": result["name"],
        "version": version,
        "threshold": result["threshold"],
        "calibrator": result["calibrator"],
        "imbalance_method": result["imbalance_method"],
        "params": result["params"],
    }
    joblib.dump(payload, path)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ChurnIQ models")
    parser.add_argument("--models", default="all",
                        help="Comma-separated model names or 'all'")
    parser.add_argument("--n-trials", type=int, default=30)
    parser.add_argument("--skip-tuning", action="store_true")
    parser.add_argument("--imbalance", default="class_weight",
                        choices=["class_weight", "scale_pos_weight", "smote",
                                 "none"])
    parser.add_argument("--mlflow", action="store_true",
                        help="Enable MLflow tracking")
    args = parser.parse_args()

    cfg = get_config()
    models = MODEL_NAMES if args.models == "all" else args.models.split(",")

    logger.info("Loading dataset...")
    raw = load_dataset()
    validate_or_raise(raw)
    X_train, y_train, X_val, y_val, X_test, y_test = prepare_data(raw, cfg)
    logger.info("Split sizes: train=%d val=%d test=%d",
                len(X_train), len(X_val), len(X_test))

    version = time.strftime("%Y%m%d-%H%M%S")
    results = {}

    if args.mlflow:
        import os
        tracking_uri = os.environ.get(
            "MLFLOW_TRACKING_URI", "sqlite:///./mlflow.db")
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment("churniq-training")

    for name in models:
        logger.info("=== Training %s ===", name)
        try:
            with mlflow.start_run(run_name=name) if args.mlflow else _nullctx():
                result = train_one_model(
                    name, X_train, y_train, X_val, y_val, cfg,
                    n_trials=args.n_trials, do_tuning=not args.skip_tuning,
                    imbalance_method=args.imbalance)
                ev = evaluate_on_test(result, X_test, y_test)
                path = save_artifact(result, version)
                results[name] = {"metrics": ev["metrics"],
                                 "threshold": result["threshold"],
                                 "artifact": str(path),
                                 "calibrator": result["calibrator"]}
                if args.mlflow:
                    mlflow.log_params(result["params"])
                    mlflow.log_metric("val_pr_auc", result["cv_pr_auc"])
                    for k, v in ev["metrics"].items():
                        if isinstance(v, float):
                            mlflow.log_metric(f"test_{k}", v)
                    mlflow.log_artifact(str(path))
                logger.info("%s test metrics: %s",
                            name, {k: round(v, 4) for k, v in
                                   ev["metrics"].items()
                                   if isinstance(v, float)})
        except Exception as exc:
            logger.error("Failed to train %s: %s", name, exc)
            results[name] = {"error": str(exc)}

    # Persist comparison report
    valid = {k: v["metrics"] for k, v in results.items() if "metrics" in v}
    if valid:
        table = comparison_table(valid)
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        table.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
        (REPORTS_DIR / "training_results.json").write_text(
            json.dumps({k: {kk: vv for kk, vv in v.items()
                            if kk in ("metrics", "threshold", "artifact",
                                      "calibrator", "error")}
                        for k, v in results.items()}, indent=2,
                       default=str), encoding="utf-8")
        logger.info("Comparison table:\n%s", table.to_string(index=False))

    # Save a manifest of trained artifacts for the API/dashboard.
    # Merge with any existing manifest so partial retraining runs don't
    # drop previously trained models.
    manifest_path = MODELS_DIR / "manifest.json"
    manifest = {"version": version,
                "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "models": {}}
    if manifest_path.exists():
        try:
            old = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["models"].update(old.get("models", {}))
        except Exception:
            pass
    manifest["models"].update(
        {k: v.get("artifact") for k, v in results.items()
         if "artifact" in v})
    manifest_path.write_text(json.dumps(manifest, indent=2),
                             encoding="utf-8")


class _nullctx:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False


if __name__ == "__main__":
    main()
