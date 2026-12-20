import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from src.reports import update_section

TARGET = "refund_requested"
NOT_INPUTS = ["order_id", "customer_id", TARGET]
COST_FP, COST_FN = 15, 120   # INR: a false alarm, a missed request

# Write 2 sentences in your own words: why is accuracy alone not enough here?
ACCURACY_NOTE = "Only about 11% of orders ask for a refund, so a model that always says 'no refund' is 89.4% accurate yet catches 0 of the 85 requests, and our baseline still catches only 19 (recall 22%). Since a missed request costs INR 120, eight times a false alarm at INR 15, we judge models on recall and cost, not accuracy."


def model_inputs(df):
    """Numbers-only predictors: one-hot segment and distance band, drop IDs and target."""
    x = pd.get_dummies(df, columns=["segment", "distance_band"], dtype=int)
    return x.drop(columns=NOT_INPUTS).select_dtypes(["number", "bool"]).astype(float)


def load_split():
    df = pd.read_csv("data/processed/orders_model.csv")
    X, y = model_inputs(df), df[TARGET]
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)


def main():
    X_train, X_test, y_train, y_test = load_split()

    split = pd.DataFrame({
        "no_request": [int((y_train == 0).sum()), int((y_test == 0).sum())],
        "request": [int(y_train.sum()), int(y_test.sum())],
        "total": [len(y_train), len(y_test)],
    }, index=["train", "test"])
    split["request_share_pct"] = (split["request"] / split["total"] * 100).round(4)

    always_no = accuracy_score(y_test, [0] * len(y_test))

    base = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    base.fit(X_train, y_train)
    p = base.predict_proba(X_test)[:, 1]
    pred = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    cost = COST_FP * fp + COST_FN * fn

    lines = [
        "## B2 Split", "",
        f"80/20 split stratified by {TARGET}, random_state=42. Predictors: {X_train.shape[1]}.", "",
        split.to_markdown(), "",
        "## B3 Baseline (StandardScaler + LogisticRegression, threshold 0.5)", "",
        f"- Always predicting 'no request' is {always_no * 100:.3f}% accurate but finds 0 of {int(y_test.sum())} requests.",
        f"- Confusion matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}",
        f"- Precision {precision_score(y_test, pred):.4f}, recall {recall_score(y_test, pred):.4f}, "
        f"F1 {f1_score(y_test, pred):.6f}, ROC AUC {roc_auc_score(y_test, p):.6f}",
        f"- Illustrative cost: INR {COST_FP} x {fp} + INR {COST_FN} x {fn} = INR {cost}; "
        f"always 'no request' costs INR {COST_FN * int(y_test.sum())}",
        "", "**Why accuracy alone is not enough:** " + ACCURACY_NOTE,
    ]
    update_section("docs/modelling_report.md", "B2-B3", lines)
    print(split.to_string())
    print("Predictors:", X_train.shape[1], "| TN FP FN TP:", tn, fp, fn, tp,
          "| AUC:", round(roc_auc_score(y_test, p), 6), "| cost:", cost)


if __name__ == "__main__":
    main()