import os
import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

CUSTOMER_COLS = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]
NAMES = {0: "New occasional buyers", 1: "Frequent regulars", 2: "High basket buyers"}

# Why K = 3? Write 2 to 4 sentences in your own words, using inertia and silhouette.
K_REASON = "K = 3 has the highest silhouette (0.700), so the groups are most clearly separated; inertia drops 68% going from 2 to 3 groups but only 22% from 3 to 4, so a 4th group adds little."


def customer_table(orders):
    """One row per customer with the 3 clustering inputs."""
    return orders.groupby("customer_id")[CUSTOMER_COLS].first()


def try_k_values(X, ks=range(2, 7)):
    """Fit K-means for each K and record inertia and silhouette."""
    rows = []
    for k in ks:
        km = KMeans(n_clusters=k, random_state=42, n_init=20).fit(X)
        rows.append({"k": k, "inertia": km.inertia_,
                     "silhouette": silhouette_score(X, km.labels_)})
    return pd.DataFrame(rows)


def main():
    orders = pd.read_csv("data/processed/orders_features.csv")
    customers = customer_table(orders)
    scaler = StandardScaler().fit(customers)
    X = scaler.transform(customers)
    k_table = try_k_values(X)

    km = KMeans(n_clusters=3, random_state=42, n_init=20).fit(X)
    customers["segment"] = pd.Series(km.labels_, index=customers.index).map(NAMES)

    os.makedirs("models", exist_ok=True)
    joblib.dump({"scaler": scaler, "kmeans": km, "columns": CUSTOMER_COLS, "names": NAMES},
                "models/segmenter.pkl")
    customers["segment"].reset_index().to_csv("data/processed/customer_segments.csv", index=False)

    model_table = orders.merge(customers["segment"].reset_index(), on="customer_id", how="left")
    assert len(model_table) == 4000 and model_table["segment"].notna().all()
    model_table.to_csv("data/processed/orders_model.csv", index=False)

    profile = customers.groupby("segment")[CUSTOMER_COLS].mean().round(3)
    profile.insert(0, "customers", customers["segment"].value_counts())
    rates = model_table.groupby("segment")["refund_requested"].agg(orders="count", rate="mean")
    profile = profile.join(rates)
    profile["request_rate_pct"] = (profile.pop("rate") * 100).round(3)

    lines = [
        "# Modelling report", "",
        "## B1 Customer segmentation", "",
        "Produced by: `python -m src.segments`. Inputs (standardised): " + ", ".join(CUSTOMER_COLS),
        "K-means with random_state=42 and n_init=20. Refund rates describe groups after fitting; they are not inputs.", "",
        k_table.round(6).to_markdown(index=False), "",
        "**Why K = 3:** " + K_REASON, "",
        profile.to_markdown(), "",
        f"orders_model.csv: {len(model_table)} rows, 0 missing segments.",
    ]
    os.makedirs("docs", exist_ok=True)
    with open("docs/modelling_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(profile.to_string())


if __name__ == "__main__":
    main()