"""Unsupervised customer segmentation via K-Means and hierarchical clustering."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from src.utils.logging import get_logger

logger = get_logger(__name__)

CLUSTER_FEATURES = [
    "tenure", "MonthlyCharges", "TotalCharges", "num_services",
    "avg_monthly_charge", "is_month_to_month", "auto_payment",
]


def _prepare(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    feats = [c for c in CLUSTER_FEATURES if c in df.columns]
    X = df[feats].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    scaler = StandardScaler()
    return scaler.fit_transform(X), feats


def choose_k(X_scaled: np.ndarray, k_range: range = range(2, 9)) -> dict:
    """Select k using silhouette score."""
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        if len(set(labels)) < 2:
            continue
        sil = silhouette_score(X_scaled, labels)
        db = davies_bouldin_score(X_scaled, labels)
        rows.append({"k": k, "silhouette": float(sil),
                     "davies_bouldin": float(db),
                     "inertia": float(km.inertia_)})
    best = max(rows, key=lambda r: r["silhouette"]) if rows else None
    return {"scores": rows, "best_k": best["k"] if best else 4}


def fit_kmeans(df: pd.DataFrame, k: int | None = None,
               random_state: int = 42) -> dict:
    """Fit K-Means and return labels + evaluation metrics."""
    X, feats = _prepare(df)
    if k is None:
        k = choose_k(X)["best_k"]
    km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
    labels = km.fit_predict(X)
    return {
        "algorithm": "kmeans",
        "k": k,
        "labels": labels,
        "feature_names": feats,
        "silhouette": float(silhouette_score(X, labels))
        if len(set(labels)) > 1 else float("nan"),
        "davies_bouldin": float(davies_bouldin_score(X, labels))
        if len(set(labels)) > 1 else float("nan"),
        "inertia": float(km.inertia_),
        "centers": km.cluster_centers_.tolist(),
        "scaler_mean": None,  # scaler is internal; profiles carry interpretability
    }


def fit_hierarchical(df: pd.DataFrame, k: int = 4) -> dict:
    """Fit agglomerative clustering (Ward linkage)."""
    X, feats = _prepare(df)
    model = AgglomerativeClustering(n_clusters=k, linkage="ward")
    labels = model.fit_predict(X)
    return {
        "algorithm": "hierarchical",
        "k": k,
        "labels": labels,
        "feature_names": feats,
        "silhouette": float(silhouette_score(X, labels))
        if len(set(labels)) > 1 else float("nan"),
        "davies_bouldin": float(davies_bouldin_score(X, labels))
        if len(set(labels)) > 1 else float("nan"),
    }


def pca_coordinates(df: pd.DataFrame, labels: np.ndarray,
                    n_components: int = 2) -> pd.DataFrame:
    """Return 2-D PCA coordinates for cluster visualisation."""
    X, _ = _prepare(df)
    pca = PCA(n_components=n_components, random_state=42)
    coords = pca.fit_transform(X)
    out = pd.DataFrame({f"PC{i+1}": coords[:, i]
                        for i in range(n_components)})
    out["cluster"] = labels
    out["explained_variance"] = list(pca.explained_variance_ratio_)
    return out
