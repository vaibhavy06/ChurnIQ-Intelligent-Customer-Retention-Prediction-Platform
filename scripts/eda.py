"""EDA report generator.

Produces charts under reports/eda/ and a summary JSON. Run:
    python -m scripts.eda
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.data.ingestion import load_dataset
from src.data.preprocessing import clean_dataframe
from src.utils.config import PROJECT_ROOT

OUT = PROJECT_ROOT / "reports" / "eda"
OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    df = clean_dataframe(load_dataset())
    summary: dict = {"n_rows": len(df)}

    # 1. Churn distribution
    churn_counts = df["Churn"].value_counts()
    summary["churn_rate"] = float((df["Churn"] == "Yes").mean())
    churn_counts.plot(kind="bar", color=["#2ecc71", "#e74c3c"])
    plt.title("Churn Distribution")
    plt.tight_layout()
    plt.savefig(OUT / "churn_distribution.png", dpi=120)
    plt.close()

    # 2. Tenure distribution
    df["tenure"].hist(bins=30, color="#3498db")
    plt.title("Customer Tenure Distribution")
    plt.xlabel("Tenure (months)")
    plt.tight_layout()
    plt.savefig(OUT / "tenure_distribution.png", dpi=120)
    plt.close()

    # 3. Monthly charges
    df["MonthlyCharges"].hist(bins=40, color="#9b59b6")
    plt.title("Monthly Charges Distribution")
    plt.tight_layout()
    plt.savefig(OUT / "monthly_charges.png", dpi=120)
    plt.close()

    # 4. Contract-wise churn
    ct = pd.crosstab(df["Contract"], df["Churn"], normalize="index")
    ct.plot(kind="bar", stacked=True, color=["#2ecc71", "#e74c3c"])
    plt.title("Churn Rate by Contract Type")
    plt.ylabel("Proportion")
    plt.tight_layout()
    plt.savefig(OUT / "contract_churn.png", dpi=120)
    plt.close()
    summary["churn_by_contract"] = ct["Yes"].round(3).to_dict()

    # 5. Payment method churn
    pt = pd.crosstab(df["PaymentMethod"], df["Churn"], normalize="index")
    pt.plot(kind="bar", stacked=True, color=["#2ecc71", "#e74c3c"])
    plt.title("Churn Rate by Payment Method")
    plt.ylabel("Proportion")
    plt.tight_layout()
    plt.savefig(OUT / "payment_churn.png", dpi=120)
    plt.close()
    summary["churn_by_payment"] = pt["Yes"].round(3).to_dict()

    # 6. Correlation heatmap (numeric features)
    num_cols = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
    corr = df[num_cols].corr()
    sns.heatmap(corr, annot=True, cmap="coolwarm", center=0,
                fmt=".2f")
    plt.title("Numeric Feature Correlations")
    plt.tight_layout()
    plt.savefig(OUT / "correlation_heatmap.png", dpi=120)
    plt.close()

    # 7. Internet service churn
    it = pd.crosstab(df["InternetService"], df["Churn"], normalize="index")
    it.plot(kind="bar", stacked=True, color=["#2ecc71", "#e74c3c"])
    plt.title("Churn Rate by Internet Service")
    plt.ylabel("Proportion")
    plt.tight_layout()
    plt.savefig(OUT / "internet_churn.png", dpi=120)
    plt.close()

    # 8. Tenure vs churn boxplot
    df["churn_bin"] = (df["Churn"] == "Yes").astype(int)
    sns.boxplot(data=df, x="churn_bin", y="tenure")
    plt.title("Tenure by Churn Status")
    plt.xlabel("Churned")
    plt.tight_layout()
    plt.savefig(OUT / "tenure_vs_churn.png", dpi=120)
    plt.close()

    (OUT / "eda_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"EDA artifacts written to {OUT}")


if __name__ == "__main__":
    main()
