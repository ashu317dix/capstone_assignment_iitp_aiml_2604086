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

| model               |       TN |     FP |      FN |      TP |   test precision |   test recall |   test F1 |   test ROC AUC |   CV ROC AUC mean |   CV ROC AUC std |   train ROC AUC |   train - CV gap |
|:--------------------|---------:|-------:|--------:|--------:|-----------------:|--------------:|----------:|---------------:|------------------:|-----------------:|----------------:|-----------------:|
| Logistic regression | 713.0000 | 2.0000 | 66.0000 | 19.0000 |           0.9048 |        0.2235 |    0.3585 |         0.7900 |            0.7632 |           0.0281 |          0.7881 |           0.0249 |
| Random forest       | 714.0000 | 1.0000 | 69.0000 | 16.0000 |           0.9412 |        0.1882 |    0.3137 |         0.7377 |            0.7390 |           0.0220 |          1.0000 |           0.2610 |
| XGBoost             | 708.0000 | 7.0000 | 68.0000 | 17.0000 |           0.7083 |        0.2000 |    0.3119 |         0.6913 |            0.7117 |           0.0182 |          1.0000 |           0.2883 |

- **Logistic regression:** train ROC AUC 0.7881 vs CV 0.7632, gap 0.0249: no meaningful overfitting.
- **Random forest:** train ROC AUC 1.0000 vs CV 0.7390, gap 0.2610: clear overfitting.
- **XGBoost:** train ROC AUC 1.0000 vs CV 0.7117, gap 0.2883: clear overfitting.

**Overfitting:** Random forest and XGBoost both overfit: they score a perfect 1.000 ROC AUC on the training data but only 0.739 and 0.712 in cross-validation, gaps of 0.26 and 0.29, so they memorised the training orders. Logistic regression does not overfit, with train 0.788 and CV 0.763, a gap of only 0.025, and it also has the best CV score of the three.
<!-- B4 end -->

<!-- B5 start -->
## B5 Tuning

Test counts use threshold 0.5. Scoring for both searches: `average_precision`, 5-fold stratified CV on the training part.

- Random forest GridSearchCV over {'max_depth': [4, 8, 12], 'min_samples_leaf': [1, 5, 20]}: 9 combinations x 5 folds = 45 fits. Best: `{'max_depth': 4, 'min_samples_leaf': 5}`
- XGBoost RandomizedSearchCV, n_iter=20: 20 combinations x 5 folds = 100 fits. Best: `{'colsample_bytree': 0.837, 'learning_rate': 0.0188, 'max_depth': 4, 'min_child_weight': 7, 'n_estimators': 120, 'subsample': 0.7802}`

| model                              |   CV average_precision |       TN |     FP |      FN |      TP |   test precision |   test recall |   test F1 |   test ROC AUC |
|:-----------------------------------|-----------------------:|---------:|-------:|--------:|--------:|-----------------:|--------------:|----------:|---------------:|
| Tuned random forest (GridSearchCV) |                 0.3991 | 715.0000 | 0.0000 | 70.0000 | 15.0000 |           1.0000 |        0.1765 |    0.3000 |         0.7851 |
| Tuned XGBoost (RandomizedSearchCV) |                 0.4089 | 714.0000 | 1.0000 | 68.0000 | 17.0000 |           0.9444 |        0.2000 |    0.3301 |         0.7814 |
| Logistic regression (untuned)      |                 0.4096 | 713.0000 | 2.0000 | 66.0000 | 19.0000 |           0.9048 |        0.2235 |    0.3585 |         0.7900 |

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

<!-- B7 start -->
## B7 Regularization and interpretation

Standardised features, same training data, C=0.1, liblinear solver.

- L2: 0 of 40 coefficients are exactly zero.
- L1: 27 of 40 coefficients are exactly zero. L1 removes: `order_value_inr`, `delivery_distance_km`, `promised_eta_min`, `actual_delivery_min`, `customer_age`, `customer_tenure_days`, `is_high_value_order`, `order_month`, `order_dayofweek`, `is_weekend`, `delay_ratio`, `value_per_item`, `membership_level_code`, `city_tier_Metro`, `city_tier_Tier-2`, `cuisine_category_North Indian`, `cuisine_category_South Indian`, `payment_mode_Card`, `payment_mode_Cash on Delivery`, `payment_mode_Wallet`, `weather_Clear`, `weather_Rain`, `segment_Frequent regulars`, `segment_High basket buyers`, `segment_New occasional buyers`, `distance_band_local`, `distance_band_medium`.

|                               |   L2 coefficient |   L1 coefficient |
|:------------------------------|-----------------:|-----------------:|
| delay_min                     |           0.5381 |           1.0014 |
| restaurant_rating             |          -0.4199 |          -0.4038 |
| actual_delivery_min           |           0.3978 |           0.0000 |
| orders_last_90d               |          -0.1787 |          -0.0689 |
| delay_ratio                   |           0.1502 |           0.0000 |
| items_count                   |           0.1463 |           0.1171 |
| promised_eta_min              |          -0.1018 |           0.0000 |
| payment_mode_UPI              |          -0.0954 |          -0.1252 |
| segment_New occasional buyers |          -0.0795 |           0.0000 |
| distance_band_long            |           0.0760 |           0.0758 |
| avg_order_value_inr           |           0.0700 |           0.0190 |
| customer_tenure_days          |          -0.0684 |           0.0000 |
| order_value_inr               |          -0.0615 |           0.0000 |
| delivery_distance_km          |          -0.0542 |           0.0000 |
| cuisine_category_Fast Food    |           0.0505 |           0.0271 |
| cuisine_category_Biryani      |          -0.0495 |          -0.0129 |
| payment_mode_Cash on Delivery |           0.0491 |           0.0000 |
| payment_mode_Card             |           0.0489 |           0.0000 |
| is_high_value_order           |          -0.0488 |           0.0000 |
| cuisine_category_Chinese      |           0.0474 |           0.0134 |
| segment_Frequent regulars     |           0.0474 |           0.0000 |
| distance_band_medium          |          -0.0454 |           0.0000 |
| is_weekend                    |          -0.0452 |           0.0000 |
| cuisine_category_Desserts     |          -0.0411 |          -0.0036 |
| order_month                   |           0.0363 |           0.0000 |
| order_hour                    |           0.0357 |           0.0102 |
| membership_level_code         |           0.0343 |           0.0000 |
| payment_mode_Wallet           |           0.0332 |           0.0000 |
| distance_band_short           |           0.0311 |           0.0134 |
| cuisine_category_South Indian |          -0.0305 |           0.0000 |
| distance_band_local           |          -0.0252 |           0.0000 |
| order_dayofweek               |           0.0248 |           0.0000 |
| segment_High basket buyers    |           0.0186 |           0.0000 |
| cuisine_category_North Indian |           0.0125 |           0.0000 |
| weather_Clear                 |           0.0125 |           0.0000 |
| weather_Rain                  |          -0.0125 |           0.0000 |
| customer_age                  |           0.0117 |           0.0000 |
| city_tier_Tier-2              |          -0.0112 |           0.0000 |
| city_tier_Metro               |           0.0112 |           0.0000 |
| value_per_item                |          -0.0035 |           0.0000 |

### Random forest (untuned, 300 trees): out-of-bag score 0.9047

|                      |   impurity importance |   permutation importance (test AUC drop) |   permutation std |
|:---------------------|----------------------:|-----------------------------------------:|------------------:|
| delay_min            |                0.1049 |                                   0.0337 |            0.0163 |
| delay_ratio          |                0.1048 |                                   0.0355 |            0.0158 |
| actual_delivery_min  |                0.0876 |                                   0.0108 |            0.0092 |
| value_per_item       |                0.0562 |                                  -0.0084 |            0.0081 |
| order_value_inr      |                0.0544 |                                  -0.0063 |            0.0067 |
| avg_order_value_inr  |                0.0536 |                                  -0.0040 |            0.0066 |
| restaurant_rating    |                0.0510 |                                   0.0212 |            0.0116 |
| delivery_distance_km |                0.0510 |                                  -0.0076 |            0.0074 |
| customer_tenure_days |                0.0507 |                                   0.0021 |            0.0053 |
| promised_eta_min     |                0.0451 |                                  -0.0097 |            0.0075 |

Top-10 features with no real signal by permutation: `value_per_item`, `order_value_inr`, `avg_order_value_inr`, `delivery_distance_km`, `customer_tenure_days`, `promised_eta_min`.

**Interpretation:** The top features make business sense: how late the order was (delay_min, delay_ratio, actual_delivery_min) and the restaurant rating drive refund requests, and shuffling them lowers the test AUC. Order value, value per item, distance, tenure and promised ETA rank high only because they have many values to split on; permutation shows no real signal, and L1 also drops most of them, keeping 13 of 40 inputs.
<!-- B7 end -->

<!-- B8 start -->
## B8 Fairness check (city_tier)

Champion at RISK_THRESHOLD = 0.2 on the test set.

| group   |   test orders |   refund requests |   predicted risky % |   recall |   precision |
|:--------|--------------:|------------------:|--------------------:|---------:|------------:|
| Metro   |      634.0000 |           67.0000 |             10.8833 |   0.4328 |      0.4203 |
| Tier-2  |      166.0000 |           18.0000 |             16.8675 |   0.5000 |      0.3214 |

- Demographic parity gap (share predicted risky): 5.98 percentage points.
- Equalized odds: recall gap 0.0672, precision gap 0.0989.

**Assessment:** The 5.98 percentage point flagging gap seems acceptable for this demo. Longer delays in Tier-2 may explain part of it. Recall and precision gaps of 0.07 and 0.10 are acceptable but indicative only, since Tier-2 has just 18 refund requests in the test set. If a gap were too large, we would set a separate threshold per tier so recall is equal, or give Tier-2 training rows more weight, and re-check on fresh data.
<!-- B8 end -->

<!-- B9 start -->
## B9 Versioning

`models/model_v1.pkl` = best untuned model (Logistic regression); `models/model_v2.pkl` = champion (Tuned XGBoost (RandomizedSearchCV)), saved with joblib together with the feature list. Both load with `load_model("v1")` / `load_model("v2")` in `src/predict.py`. See `models/model_registry.md`.

| version   | file                | training data                               | model type                                       | key hyperparameters                                                                                               |   test ROC AUC |   test F1 @0.5 | date       |
|:----------|:--------------------|:--------------------------------------------|:-------------------------------------------------|:------------------------------------------------------------------------------------------------------------------|---------------:|---------------:|:-----------|
| v1        | models/model_v1.pkl | data/processed/orders_model.csv (80% train) | Logistic regression (best untuned by CV ROC AUC) | alpha=1.0, max_iter=2000                                                                                          |         0.79   |         0.3585 | 2026-12-20 |
| v2        | models/model_v2.pkl | data/processed/orders_model.csv (80% train) | Tuned XGBoost (RandomizedSearchCV) (champion)    | max_depth=4, n_estimators=120, learning_rate=0.0188, subsample=0.7802, colsample_bytree=0.837, min_child_weight=7 |         0.7814 |         0.3301 | 2026-12-20 |

Reload check: v2 loaded from disk gives identical test predictions: True.
<!-- B9 end -->
