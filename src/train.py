import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from src.reports import update_section

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from xgboost import XGBClassifier

from scipy.stats import randint, uniform
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

import os
import re

import sklearn
from sklearn.inspection import permutation_importance

import datetime as dt
import joblib
from src.predict import load_model

FAIRNESS_NOTE = "The 5.98 percentage point flagging gap seems acceptable for this demo. Longer delays in Tier-2 may explain part of it. Recall and precision gaps of 0.07 and 0.10 are acceptable but indicative only, since Tier-2 has just 18 refund requests in the test set. If a gap were too large, we would set a separate threshold per tier so recall is equal, or give Tier-2 training rows more weight, and re-check on fresh data."

REG_C = 0.1

INTERPRET_NOTE = "The top features make business sense: how late the order was (delay_min, delay_ratio, actual_delivery_min) and the restaurant rating drive refund requests, and shuffling them lowers the test AUC. Order value, value per item, distance, tenure and promised ETA rank high only because they have many values to split on; permutation shows no real signal, and L1 also drops most of them, keeping 13 of 40 inputs."

THRESHOLDS = [0.2, 0.3, 0.4, 0.5]
PREDICT_PY = "src/predict.py"

THRESHOLD_NOTE = "A threshold of 0.2 costs the least (INR 6,525 vs INR 8,175 at 0.5) because it catches 38 of 85 refund requests instead of 17, and a missed request costs eight times a false alarm. Limitation: the threshold was chosen on the test set, so its cost is slightly optimistic, and 0.2 is the lowest value tested, so an even lower threshold might cost less."

TUNING_SCORING = "average_precision"

TUNING_NOTE = "We tuned on average precision because only about 11% of orders ask for a refund, so ROC AUC can look good while many flags are wrong, and average precision rewards ranking real refunds at the top. Tuned XGBoost is the champion because it has the higher CV average precision of the two tuned models (0.4089 vs 0.3991); test scores were not used to choose. The untuned logistic regression scores about the same (0.4096), because the refund pattern is fairly simple, so it stays as the simpler baseline."

RS = 42

OVERFIT_NOTE = "Random forest and XGBoost both overfit: they score a perfect 1.000 ROC AUC on the training data but only 0.739 and 0.712 in cross-validation, gaps of 0.26 and 0.29, so they memorised the training orders. Logistic regression does not overfit, with train 0.788 and CV 0.763, a gap of only 0.025, and it also has the best CV score of the three."

TARGET = "refund_requested"
NOT_INPUTS = ["order_id", "customer_id", TARGET]
COST_FP, COST_FN = 15, 120   # INR: a false alarm, a missed request

ACCURACY_NOTE = "Only about 11% of orders ask for a refund, so a model that always says 'no refund' is 89.4% accurate yet catches 0 of the 85 requests, and our baseline still catches only 19 (recall 22%). Since a missed request costs INR 120, eight times a false alarm at INR 15, we judge models on recall and cost, not accuracy."


def model_inputs(df):
    """Numbers-only predictors: one-hot segment and distance band, drop IDs and target."""
    x = pd.get_dummies(df, columns=["segment", "distance_band"], dtype=int)
    return x.drop(columns=NOT_INPUTS).select_dtypes(["number", "bool"]).astype(float)


def load_split():
    df = pd.read_csv("data/processed/orders_model.csv")
    X, y = model_inputs(df), df[TARGET]
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

def make_models():
    return {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=RS)),
        "Random forest": RandomForestClassifier(n_estimators=300, oob_score=True, random_state=RS, n_jobs=-1),
        "XGBoost": XGBClassifier(random_state=RS, eval_metric="logloss", n_jobs=4),
    }


def overfit_verdict(gap):
    if gap > 0.10:
        return "clear overfitting"
    if gap > 0.03:
        return "mild overfitting"
    return "no meaningful overfitting"


def compare_models(X_train, X_test, y_train, y_test):
    """B4: test metrics at 0.5, 5-fold CV ROC AUC on train, and the train-vs-CV gap."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RS)
    rows = []
    for name, model in make_models().items():
        cv_auc = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
        model.fit(X_train, y_train)
        p = model.predict_proba(X_test)[:, 1]
        pred = (p >= 0.5).astype(int)
        train_auc = roc_auc_score(y_train, model.predict_proba(X_train)[:, 1])
        tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
        rows.append({
            "model": name, "TN": tn, "FP": fp, "FN": fn, "TP": tp,
            "test precision": precision_score(y_test, pred, zero_division=0),
            "test recall": recall_score(y_test, pred),
            "test F1": f1_score(y_test, pred),
            "test ROC AUC": roc_auc_score(y_test, p),
            "CV ROC AUC mean": cv_auc.mean(),
            "CV ROC AUC std": cv_auc.std(),
            "train ROC AUC": train_auc,
            "train - CV gap": train_auc - cv_auc.mean(),
        })
    table = pd.DataFrame(rows).set_index("model")

    lines = ["## B4 Model comparison and 5-fold cross-validation", "",
             "Test metrics use threshold 0.5. CV is 5-fold stratified (shuffle=True, random_state=42) "
             "on the training part only.", "",
             table.to_markdown(floatfmt=".4f"), ""]
    for name, r in table.iterrows():
        lines.append(f"- **{name}:** train ROC AUC {r['train ROC AUC']:.4f} vs CV {r['CV ROC AUC mean']:.4f}, "
                     f"gap {r['train - CV gap']:.4f}: {overfit_verdict(r['train - CV gap'])}.")
    lines += ["", "**Overfitting:** " + OVERFIT_NOTE]
    update_section("docs/modelling_report.md", "B4", lines)
    print(table.round(4).to_string())
    return table

def tune_models(X_train, X_test, y_train, y_test):
    """B5: tune random forest (grid) and XGBoost (random search); champion = best CV score."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RS)

    rf_grid = {"max_depth": [4, 8, 12], "min_samples_leaf": [1, 5, 20]}
    gs = GridSearchCV(RandomForestClassifier(n_estimators=300, random_state=RS, n_jobs=-1),
                      rf_grid, scoring=TUNING_SCORING, cv=cv).fit(X_train, y_train)

    xgb_space = {"max_depth": randint(2, 7), "learning_rate": uniform(0.01, 0.19),
                 "n_estimators": randint(100, 501), "subsample": uniform(0.6, 0.4),
                 "colsample_bytree": uniform(0.6, 0.4), "min_child_weight": randint(1, 11)}
    rs = RandomizedSearchCV(XGBClassifier(random_state=RS, eval_metric="logloss", n_jobs=4),
                            xgb_space, n_iter=20, scoring=TUNING_SCORING, cv=cv,
                            random_state=RS).fit(X_train, y_train)

    lr = make_models()["Logistic regression"]
    lr_score = cross_val_score(lr, X_train, y_train, cv=cv, scoring=TUNING_SCORING).mean()
    lr.fit(X_train, y_train)

    cands = {"Tuned random forest (GridSearchCV)": (gs.best_estimator_, gs.best_score_),
             "Tuned XGBoost (RandomizedSearchCV)": (rs.best_estimator_, rs.best_score_),
             "Logistic regression (untuned)": (lr, lr_score)}
    rows = []
    for name, (est, score) in cands.items():
        p = est.predict_proba(X_test)[:, 1]
        pred = (p >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
        rows.append({"model": name, f"CV {TUNING_SCORING}": score,
                     "TN": tn, "FP": fp, "FN": fn, "TP": tp,
                     "test precision": precision_score(y_test, pred, zero_division=0),
                     "test recall": recall_score(y_test, pred), "test F1": f1_score(y_test, pred),
                     "test ROC AUC": roc_auc_score(y_test, p)})
    table = pd.DataFrame(rows).set_index("model")
    tuned = table.loc[[n for n in table.index if n.startswith("Tuned")]]
    champ_name = tuned[f"CV {TUNING_SCORING}"].idxmax()
    champ = cands[champ_name][0]
    xgb_best = {k: (float(round(v, 4)) if isinstance(v, float) else v) for k, v in rs.best_params_.items()}

    lines = ["## B5 Tuning", "",
             f"Test counts use threshold 0.5. Scoring for both searches: `{TUNING_SCORING}`, 5-fold stratified CV on the training part.", "",
             f"- Random forest GridSearchCV over {rf_grid}: {len(gs.cv_results_['params'])} combinations "
             f"x 5 folds = {5 * len(gs.cv_results_['params'])} fits. Best: `{gs.best_params_}`",
             f"- XGBoost RandomizedSearchCV, n_iter=20: 20 combinations x 5 folds = 100 fits. Best: `{xgb_best}`", "",
             table.to_markdown(floatfmt=".4f"), "",
             f"**Champion: {champ_name}** (highest CV {TUNING_SCORING} of the two tuned models; "
             "test scores were not used to choose).", "",
             "**Why:** " + TUNING_NOTE]
    update_section("docs/modelling_report.md", "B5", lines)
    print(table.round(4).to_string())
    print("RF best:", gs.best_params_, "| XGB best:", xgb_best, "| champion:", champ_name)
    return champ_name, champ

def set_risk_threshold(value):
    """Write RISK_THRESHOLD = value into src/predict.py (creates the line if missing)."""
    text = open(PREDICT_PY, encoding="utf-8").read() if os.path.exists(PREDICT_PY) else ""
    line = f"RISK_THRESHOLD = {value}"
    if re.search(r"^RISK_THRESHOLD = .*$", text, flags=re.M):
        text = re.sub(r"^RISK_THRESHOLD = .*$", line, text, count=1, flags=re.M)
    else:
        text = line + "\n" + text
    with open(PREDICT_PY, "w", encoding="utf-8") as f:
        f.write(text)


def choose_threshold(champ, X_test, y_test):
    """B6: cost of each threshold on the champion's test probabilities; keep the cheapest."""
    p = champ.predict_proba(X_test)[:, 1]
    rows = []
    for t in THRESHOLDS:
        pred = (p >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
        rows.append({"threshold": t, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
                     "precision": precision_score(y_test, pred, zero_division=0),
                     "recall": recall_score(y_test, pred), "F1": f1_score(y_test, pred),
                     "cost INR": COST_FP * fp + COST_FN * fn})
    table = pd.DataFrame(rows)
    best_t = float(table.loc[table["cost INR"].idxmin(), "threshold"])
    set_risk_threshold(best_t)

    lines = ["## B6 Decision threshold with a cost", "",
             f"Champion test probabilities. False alarm INR {COST_FP}, missed request INR {COST_FN}.", "",
             table.to_markdown(index=False, floatfmt=".4f"), "",
             f"**Cheapest threshold: {best_t}**, saved as `RISK_THRESHOLD = {best_t}` in `src/predict.py`.", "",
             "**Why:** " + THRESHOLD_NOTE]
    update_section("docs/modelling_report.md", "B6", lines)
    print(table.round(4).to_string(index=False))
    print("Best threshold:", best_t)
    return best_t

def regularized_lr(kind, C=REG_C):
    """L1 or L2 logistic regression; handles the newer scikit-learn way of choosing the penalty."""
    major, minor = (int(x) for x in sklearn.__version__.split(".")[:2])
    if (major, minor) >= (1, 8):
        clf = LogisticRegression(l1_ratio=1.0 if kind == "l1" else 0.0, C=C,
                                solver="liblinear", random_state=RS)
    else:
        clf = LogisticRegression(penalty=kind, C=C, solver="liblinear", random_state=RS)
    return make_pipeline(StandardScaler(), clf)


def interpret(X_train, X_test, y_train, y_test):
    """B7: L1 vs L2 coefficients, random forest importances, permutation check on test."""
    features = list(X_train.columns)
    c2 = regularized_lr("l2").fit(X_train, y_train)[-1].coef_[0]
    c1 = regularized_lr("l1").fit(X_train, y_train)[-1].coef_[0]
    removed = [f for f, v in zip(features, c1) if v == 0]
    coefs = pd.DataFrame({"L2 coefficient": c2, "L1 coefficient": c1}, index=features)
    coefs = coefs.reindex(coefs["L2 coefficient"].abs().sort_values(ascending=False).index)

    rf = RandomForestClassifier(n_estimators=300, oob_score=True, random_state=RS, n_jobs=-1)
    rf.fit(X_train, y_train)
    top = pd.Series(rf.feature_importances_, index=features).sort_values(ascending=False).head(10)
    perm = permutation_importance(rf, X_test, y_test, scoring="roc_auc", n_repeats=10,
                                  random_state=RS, n_jobs=1)
    perm_mean = pd.Series(perm.importances_mean, index=features)
    perm_std = pd.Series(perm.importances_std, index=features)
    imp = pd.DataFrame({"impurity importance": top,
                        "permutation importance (test AUC drop)": perm_mean[top.index],
                        "permutation std": perm_std[top.index]})
    noise = [f for f in top.index if perm_mean[f] <= perm_std[f] or perm_mean[f] <= 0.002]

    lines = ["## B7 Regularization and interpretation", "",
             f"Standardised features, same training data, C={REG_C}, liblinear solver.", "",
             f"- L2: {int((c2 == 0).sum())} of {len(features)} coefficients are exactly zero.",
             f"- L1: {int((c1 == 0).sum())} of {len(features)} coefficients are exactly zero. "
             f"L1 removes: {', '.join('`' + r + '`' for r in removed) if removed else 'none'}.", "",
             coefs.to_markdown(floatfmt=".4f"), "",
             f"### Random forest (untuned, 300 trees): out-of-bag score {rf.oob_score_:.4f}", "",
             imp.to_markdown(floatfmt=".4f"), "",
             f"Top-10 features with no real signal by permutation: "
             f"{', '.join('`' + n + '`' for n in noise) if noise else 'none'}.", "",
             "**Interpretation:** " + INTERPRET_NOTE]
    update_section("docs/modelling_report.md", "B7", lines)
    print("L1 zeros:", int((c1 == 0).sum()), "| removed:", removed)
    print("OOB:", round(rf.oob_score_, 4))
    print(imp.round(4).to_string())
    print("No real signal:", noise)


def fairness(champ, best_t, X_test, y_test):
    """B8: compare the champion's flags for Metro vs Tier-2 test orders at RISK_THRESHOLD."""
    p = champ.predict_proba(X_test)[:, 1]
    d = pd.DataFrame({"tier": X_test["city_tier_Metro"].map({1.0: "Metro", 0.0: "Tier-2"}).values,
                      "actual": y_test.values, "pred": (p >= best_t).astype(int)})
    rows = []
    for tier, g in d.groupby("tier"):
        rows.append({"group": tier, "test orders": len(g), "refund requests": int(g["actual"].sum()),
                     "predicted risky %": g["pred"].mean() * 100,
                     "recall": recall_score(g["actual"], g["pred"], zero_division=0),
                     "precision": precision_score(g["actual"], g["pred"], zero_division=0)})
    table = pd.DataFrame(rows).set_index("group")
    gaps = (table.loc["Metro"] - table.loc["Tier-2"]).abs()

    lines = ["## B8 Fairness check (city_tier)", "",
             f"Champion at RISK_THRESHOLD = {best_t} on the test set.", "",
             table.to_markdown(floatfmt=".4f"), "",
             f"- Demographic parity gap (share predicted risky): {gaps['predicted risky %']:.2f} percentage points.",
             f"- Equalized odds: recall gap {gaps['recall']:.4f}, precision gap {gaps['precision']:.4f}.", "",
             "**Assessment:** " + FAIRNESS_NOTE]
    update_section("docs/modelling_report.md", "B8", lines)
    print(table.round(4).to_string())
    print("Parity gap:", round(gaps["predicted risky %"], 2), "pp | recall gap:", round(gaps["recall"], 4),
          "| precision gap:", round(gaps["precision"], 4))

def key_params(model):
    """Main settings of a model, for the registry."""
    est = model[-1] if hasattr(model, "steps") else model
    p = est.get_params()
    keys = ["C", "alpha", "max_iter", "max_depth", "min_samples_leaf", "n_estimators", "learning_rate",
            "subsample", "colsample_bytree", "min_child_weight"]
    return ", ".join(f"{k}={float(round(p[k], 4)) if isinstance(p[k], float) else p[k]}"
                    for k in keys if k in p and p[k] not in (None, "deprecated"))


def save_models(cv_table, champ_name, champ, best_t, X_train, X_test, y_train, y_test):
    """B9: save v1 (best untuned by CV ROC AUC) and v2 (champion), write the registry, check loading."""
    features = list(X_train.columns)
    v1_name = cv_table["CV ROC AUC mean"].idxmax()
    v1 = make_models()[v1_name].fit(X_train, y_train)
    os.makedirs("models", exist_ok=True)
    joblib.dump({"model": v1, "features": features, "name": f"{v1_name} (untuned)"}, "models/model_v1.pkl")
    joblib.dump({"model": champ, "features": features, "name": champ_name, "threshold": best_t},
                "models/model_v2.pkl")

    today = dt.date.today().isoformat()
    rows = []
    for version, model, label in [("v1", v1, f"{v1_name} (best untuned by CV ROC AUC)"),
                                  ("v2", champ, f"{champ_name} (champion)")]:
        p = model.predict_proba(X_test)[:, 1]
        pred = (p >= 0.5).astype(int)
        rows.append({"version": version, "file": f"models/model_{version}.pkl",
                     "training data": "data/processed/orders_model.csv (80% train)",
                     "model type": label, "key hyperparameters": key_params(model),
                     "test ROC AUC": round(roc_auc_score(y_test, p), 4),
                     "test F1 @0.5": round(f1_score(y_test, pred), 4), "date": today})
    registry = pd.DataFrame(rows).to_markdown(index=False)
    with open("models/model_registry.md", "w", encoding="utf-8") as f:
        f.write("# Model registry\n\n" + registry + f"\n\nv2 is served with RISK_THRESHOLD = {best_t}.\n")

    loaded = load_model("v2")
    same = (loaded["model"].predict_proba(X_test)[:, 1] == champ.predict_proba(X_test)[:, 1]).all()
    lines = ["## B9 Versioning", "",
             f"`models/model_v1.pkl` = best untuned model ({v1_name}); `models/model_v2.pkl` = champion "
             f"({champ_name}), saved with joblib together with the feature list. Both load with "
             "`load_model(\"v1\")` / `load_model(\"v2\")` in `src/predict.py`. See `models/model_registry.md`.", "",
             registry, "",
             f"Reload check: v2 loaded from disk gives identical test predictions: {same}."]
    update_section("docs/modelling_report.md", "B9", lines)
    print(registry)
    print("Reload check, identical predictions:", same)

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
    cv_table = compare_models(X_train, X_test, y_train, y_test)
    champ_name, champ = tune_models(X_train, X_test, y_train, y_test)
    best_t = choose_threshold(champ, X_test, y_test)
    interpret(X_train, X_test, y_train, y_test)
    fairness(champ, best_t, X_test, y_test)
    save_models(cv_table, champ_name, champ, best_t, X_train, X_test, y_train, y_test)

if __name__ == "__main__":
    main()