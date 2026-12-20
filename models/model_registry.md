# Model registry

| version   | file                | training data                               | model type                                       | key hyperparameters                                                                                               |   test ROC AUC |   test F1 @0.5 | date       |
|:----------|:--------------------|:--------------------------------------------|:-------------------------------------------------|:------------------------------------------------------------------------------------------------------------------|---------------:|---------------:|:-----------|
| v1        | models/model_v1.pkl | data/processed/orders_model.csv (80% train) | Logistic regression (best untuned by CV ROC AUC) | alpha=1.0, max_iter=2000                                                                                          |         0.79   |         0.3585 | 2026-12-20 |
| v2        | models/model_v2.pkl | data/processed/orders_model.csv (80% train) | Tuned XGBoost (RandomizedSearchCV) (champion)    | max_depth=4, n_estimators=120, learning_rate=0.0188, subsample=0.7802, colsample_bytree=0.837, min_child_weight=7 |         0.7814 |         0.3301 | 2026-12-20 |

v2 is served with RISK_THRESHOLD = 0.2.
