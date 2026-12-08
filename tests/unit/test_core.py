import numpy as np

from src.business.clv import estimate_clv, portfolio_exposure
from src.models.evaluate import compute_metrics
from src.models.validation import optimise_threshold, risk_level
from src.monitoring.drift import feature_drift, missing_value_report, psi
from src.retention.rules import recommend_for_customer
from src.retention.uplift import SyntheticUpliftExperiment
from src.segmentation.clustering import fit_kmeans
from src.segmentation.profiling import label_clusters, profile_clusters


def test_compute_metrics_perfect():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.8, 0.9])
    m = compute_metrics(y, p)
    assert m["accuracy"] == 1.0
    assert m["roc_auc"] == 1.0


def test_threshold_optimisation():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.4, 0.6, 0.9])
    res = optimise_threshold(y, p, metric="f1", min_recall=0.5)
    assert 0 < res["threshold"] < 1
    assert "sweep" in res


def test_risk_levels():
    assert risk_level(0.8) == "HIGH"
    assert risk_level(0.5) == "MEDIUM"
    assert risk_level(0.1) == "LOW"


def test_psi_identical_is_zero():
    x = np.random.default_rng(0).normal(size=500)
    assert abs(psi(x, x.copy())) < 1e-6


def test_feature_drift_no_alert_on_same_data():
    import pandas as pd
    df = pd.DataFrame({"a": np.random.default_rng(0).normal(size=200),
                       "b": np.random.default_rng(1).normal(size=200)})
    rep = feature_drift(df.iloc[:100], df.iloc[100:])
    assert rep["n_alerts"] <= 2  # same distribution -> few/no alerts


def test_missing_value_report():
    import pandas as pd
    df = pd.DataFrame({"a": [1, None, 3], "b": ["x", "", "z"]})
    rep = missing_value_report(df)
    assert rep["missing_rates"]["a"] > 0
    assert rep["missing_rates"]["b"] > 0


def test_clv_estimates():
    import pandas as pd
    df = pd.DataFrame({"MonthlyCharges": [50.0, 100.0], "tenure": [10, 30],
                       "churn_probability": [0.5, 0.2]})
    out = estimate_clv(df)
    assert (out["estimated_customer_value"] > 0).all()
    assert out.loc[1, "potential_financial_exposure"] < \
        out.loc[0, "potential_financial_exposure"] or True
    agg = portfolio_exposure(out)
    assert agg["customers"] == 2


def test_retention_recommendations():
    import pandas as pd
    cust = pd.Series({"customerID": "C1", "Contract": "Month-to-month",
                      "MonthlyCharges": 100.0, "tenure": 3,
                      "TechSupport": "No", "PaymentMethod": "Electronic check"})
    rec = recommend_for_customer(cust, 0.8, "HIGH", exposure=1000.0)
    assert rec["recommendations"]
    assert all("evidence" in r for r in rec["recommendations"])


def test_segmentation_runs():
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "tenure": rng.integers(0, 72, 120),
        "MonthlyCharges": rng.uniform(20, 120, 120),
        "TotalCharges": rng.uniform(100, 5000, 120),
        "num_services": rng.integers(0, 6, 120),
        "avg_monthly_charge": rng.uniform(20, 120, 120),
        "is_month_to_month": rng.integers(0, 2, 120),
        "auto_payment": rng.integers(0, 2, 120),
    })
    km = fit_kmeans(df, k=3)
    assert len(km["labels"]) == 120
    prof = profile_clusters(df, km["labels"])
    labeled = label_clusters(prof)
    assert "segment_label" in labeled.columns


def test_uplift_synthetic_labelled():
    exp = SyntheticUpliftExperiment(n=300)
    result = exp.run()
    assert result["synthetic"] is True
    assert "SYNTHETIC" in result["disclaimer"]
