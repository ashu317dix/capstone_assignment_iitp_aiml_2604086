# Modelling report

## B1 Customer segmentation

Produced by: `python -m src.segments`. Inputs (standardised): orders_last_90d, avg_order_value_inr, customer_tenure_days
K-means with random_state=42 and n_init=20. Refund rates describe groups after fitting; they are not inputs.

|   k |   inertia |   silhouette |
|----:|----------:|-------------:|
|   2 |  1473.63  |     0.533694 |
|   3 |   465.906 |     0.700049 |
|   4 |   362.448 |     0.58247  |
|   5 |   305.233 |     0.577652 |
|   6 |   260.35  |     0.491857 |

**Why K = 3:** K = 3 has the highest silhouette (0.700), so the groups are most clearly separated. Inertia drops 68% going from 2 to 3 groups but only 22% from 3 to 4, so a 4th group adds little.

| segment               |   customers |   orders_last_90d |   avg_order_value_inr |   customer_tenure_days |   orders |   request_rate_pct |
|:----------------------|------------:|------------------:|----------------------:|-----------------------:|---------:|-------------------:|
| Frequent regulars     |         412 |            14.005 |               278.585 |                704.573 |     2605 |              9.904 |
| High basket buyers    |         270 |             5.122 |               740.004 |                510.993 |      720 |             12.778 |
| New occasional buyers |         366 |             2.221 |               325.948 |                 60.986 |      675 |             11.407 |

orders_model.csv: 4000 rows, 0 missing segments.

<!-- B2-B3 start -->
## B2 Split

80/20 split stratified by refund_requested, random_state=42. Predictors: 40.

|       |   no_request |   request |   total |   request_share_pct |
|:------|-------------:|----------:|--------:|--------------------:|
| train |         2858 |       342 |    3200 |             10.6875 |
| test  |          715 |        85 |     800 |             10.625  |

## B3 Baseline (StandardScaler + LogisticRegression, threshold 0.5)

- Always predicting 'no request' is 89.375% accurate but finds 0 of 85 requests.
- Confusion matrix: TN=713, FP=2, FN=66, TP=19
- Precision 0.9048, recall 0.2235, F1 0.358491, ROC AUC 0.789996
- Illustrative cost: INR 15 x 2 + INR 120 x 66 = INR 7950; always 'no request' costs INR 10200

**Why accuracy alone is not enough:** Only about 11% of orders ask for a refund, so a model that always says 'no refund' is 89.4% accurate yet catches 0 of the 85 requests, and our baseline still catches only 19 (recall 22%). Since a missed request costs INR 120, eight times a false alarm at INR 15, we judge models on recall and cost, not accuracy.
<!-- B2-B3 end -->

<!-- B4 start -->
## B4 Model comparison and 5-fold cross-validation

Test metrics use threshold 0.5. CV is 5-fold stratified (shuffle=True, random_state=42) on the training part only.

| model               |   test precision |   test recall |   test F1 |   test ROC AUC |   CV ROC AUC mean |   CV ROC AUC std |   train ROC AUC |   train - CV gap |
|:--------------------|-----------------:|--------------:|----------:|---------------:|------------------:|-----------------:|----------------:|-----------------:|
| Logistic regression |           0.9048 |        0.2235 |    0.3585 |         0.7900 |            0.7632 |           0.0281 |          0.7881 |           0.0249 |
| Random forest       |           0.9412 |        0.1882 |    0.3137 |         0.7377 |            0.7390 |           0.0220 |          1.0000 |           0.2610 |
| XGBoost             |           0.7083 |        0.2000 |    0.3119 |         0.6913 |            0.7117 |           0.0182 |          1.0000 |           0.2883 |

- **Logistic regression:** train ROC AUC 0.7881 vs CV 0.7632, gap 0.0249: no meaningful overfitting.
- **Random forest:** train ROC AUC 1.0000 vs CV 0.7390, gap 0.2610: clear overfitting.
- **XGBoost:** train ROC AUC 1.0000 vs CV 0.7117, gap 0.2883: clear overfitting.

**Overfitting:** Random forest and XGBoost both overfit: they score a perfect 1.000 ROC AUC on the training data but only 0.739 and 0.712 in cross-validation, gaps of 0.26 and 0.29, so they memorised the training orders. Logistic regression does not overfit, with train 0.788 and CV 0.763, a gap of only 0.025, and it also has the best CV score of the three.
<!-- B4 end -->

<!-- B5 start -->
## B5 Tuning

Scoring for both searches: `average_precision`, 5-fold stratified CV on the training part.

- Random forest GridSearchCV over {'max_depth': [4, 8, 12], 'min_samples_leaf': [1, 5, 20]}: 9 combinations x 5 folds = 45 fits. Best: `{'max_depth': 4, 'min_samples_leaf': 5}`
- XGBoost RandomizedSearchCV, n_iter=20: 20 combinations x 5 folds = 100 fits. Best: `{'colsample_bytree': 0.837, 'learning_rate': 0.0188, 'max_depth': 4, 'min_child_weight': 7, 'n_estimators': 120, 'subsample': 0.7802}`

| model                              |   CV average_precision |   test precision |   test recall |   test F1 |   test ROC AUC |
|:-----------------------------------|-----------------------:|-----------------:|--------------:|----------:|---------------:|
| Tuned random forest (GridSearchCV) |                 0.3991 |           1.0000 |        0.1765 |    0.3000 |         0.7851 |
| Tuned XGBoost (RandomizedSearchCV) |                 0.4089 |           0.9444 |        0.2000 |    0.3301 |         0.7814 |
| Logistic regression (untuned)      |                 0.4096 |           0.9048 |        0.2235 |    0.3585 |         0.7900 |

**Champion: Tuned XGBoost (RandomizedSearchCV)** (highest CV average_precision of the two tuned models; test scores were not used to choose).

**Why:** We tuned on average precision because only about 11% of orders ask for a refund, so ROC AUC can look good while many flags are wrong, and average precision rewards ranking real refunds at the top. Tuned XGBoost is the champion because it has the higher CV average precision of the two tuned models (0.4089 vs 0.3991); test scores were not used to choose. The untuned logistic regression scores about the same (0.4096), because the refund pattern is fairly simple, so it stays as the simpler baseline.
<!-- B5 end -->

<!-- B6 start -->
## B6 Decision threshold with a cost

Champion test probabilities. False alarm INR 15, missed request INR 120.

|   threshold |      TP |      FP |      FN |       TN |   precision |   recall |     F1 |   cost INR |
|------------:|--------:|--------:|--------:|---------:|------------:|---------:|-------:|-----------:|
|      0.2000 | 38.0000 | 59.0000 | 47.0000 | 656.0000 |      0.3918 |   0.4471 | 0.4176 |  6525.0000 |
|      0.3000 | 25.0000 | 18.0000 | 60.0000 | 697.0000 |      0.5814 |   0.2941 | 0.3906 |  7470.0000 |
|      0.4000 | 19.0000 |  3.0000 | 66.0000 | 712.0000 |      0.8636 |   0.2235 | 0.3551 |  7965.0000 |
|      0.5000 | 17.0000 |  1.0000 | 68.0000 | 714.0000 |      0.9444 |   0.2000 | 0.3301 |  8175.0000 |

**Cheapest threshold: 0.2**, saved as `RISK_THRESHOLD = 0.2` in `src/predict.py`.

**Why:** A threshold of 0.2 costs the least (INR 6,525 vs INR 8,175 at 0.5) because it catches 38 of 85 refund requests instead of 17, and a missed request costs eight times a false alarm. Limitation: the threshold was chosen on the test set, so its cost is slightly optimistic, and 0.2 is the lowest value tested, so an even lower threshold might cost less.
<!-- B6 end -->
