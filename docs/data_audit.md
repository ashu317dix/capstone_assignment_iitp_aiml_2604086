# Data audit

Produced by: `python -m src.audit_report`

## Raw orders (before any cleaning)
- Rows and columns: (4080, 21)
- Fully duplicated rows beyond the first: 80
- Distinct order IDs: 4000
- Customers present: 1048
- Ticket rows and columns: (900, 4)

## Missing values per column
|                      |   missing |
|:---------------------|----------:|
| order_id             |         0 |
| customer_id          |         0 |
| order_date           |         0 |
| order_hour           |         0 |
| city                 |         0 |
| city_tier            |         0 |
| cuisine_category     |         0 |
| membership_level     |         0 |
| payment_mode         |         0 |
| weather              |         0 |
| items_count          |         0 |
| order_value_inr      |         0 |
| delivery_distance_km |         0 |
| promised_eta_min     |         0 |
| actual_delivery_min  |         0 |
| restaurant_rating    |       169 |
| customer_age         |       195 |
| customer_tenure_days |         0 |
| orders_last_90d      |         0 |
| avg_order_value_inr  |         0 |
| refund_requested     |         0 |

## Column types
|                      | type    |
|:---------------------|:--------|
| order_id             | str     |
| customer_id          | str     |
| order_date           | str     |
| order_hour           | int64   |
| city                 | str     |
| city_tier            | str     |
| cuisine_category     | str     |
| membership_level     | str     |
| payment_mode         | str     |
| weather              | str     |
| items_count          | int64   |
| order_value_inr      | int64   |
| delivery_distance_km | float64 |
| promised_eta_min     | int64   |
| actual_delivery_min  | int64   |
| restaurant_rating    | float64 |
| customer_age         | float64 |
| customer_tenure_days | int64   |
| orders_last_90d      | int64   |
| avg_order_value_inr  | int64   |
| refund_requested     | int64   |

## Numeric summary
|       |   order_hour |   items_count |   order_value_inr |   delivery_distance_km |   promised_eta_min |   actual_delivery_min |   restaurant_rating |   customer_age |   customer_tenure_days |   orders_last_90d |   avg_order_value_inr |   refund_requested |
|:------|-------------:|--------------:|------------------:|-----------------------:|-------------------:|----------------------:|--------------------:|---------------:|-----------------------:|------------------:|----------------------:|-------------------:|
| count |      4080    |       4080    |           4080    |                4080    |            4080    |               4080    |             3911    |        3885    |                4080    |           4080    |               4080    |            4080    |
| mean  |        17.28 |          3.59 |            397.34 |                   4.13 |              36.51 |                 50.96 |                4.08 |          40.8  |                 557.57 |             10.91 |                370.72 |               0.11 |
| std   |         3.78 |          1.58 |            370.4  |                   2.37 |               9.92 |                 18.84 |                0.49 |          13.89 |                 293.42 |              5.78 |                184.17 |               0.31 |
| min   |        10    |          1    |             95    |                   0.4  |              15    |                 13    |                2.5  |          18    |                   3    |              1    |                156    |               0    |
| 25%   |        14    |          2    |            244.75 |                   2.4  |              29    |                 39    |                3.7  |          28    |                 417.75 |              5    |                262    |               0    |
| 50%   |        18    |          3    |            312    |                   3.7  |              35    |                 49    |                4.1  |          41    |                 588    |             13    |                298.5  |               0    |
| 75%   |        20    |          5    |            430    |                   5.4  |              42    |                 59    |                4.4  |          53    |                 755    |             15    |                355    |               0    |
| max   |        23    |          9    |           8874    |                  14    |              80    |                290    |                5    |          65    |                1309    |             22    |                963    |               1    |

## Cleaning (clean_orders)
- Exact duplicate rows removed, first copy kept: 80
- Remaining repeated order IDs: 0
- order_date read with format %d-%m-%Y and saved as ISO dates (YYYY-MM-DD)
- Missing restaurant ratings filled with the median 4.1
- Missing customer ages filled with the median 41.0
- High-value orders flagged by IQR fences, not removed: 410 (10.25%)
- Clean table: 4000 rows, 4000 order IDs, 0 missing values. Saved to data/processed/orders_clean.csv

Order kept unchanged to show a data limitation:

| order_id   | payment_mode     |   order_value_inr |
|:-----------|:-----------------|------------------:|
| ORD003542  | Cash on Delivery |              8303 |

- The 80 extra rows match all 21 columns, including the order ID. Keeping one copy avoids counting the same order twice.
- A rating of 4.1 is near the middle of the observed ratings. The median age of 41 is a whole number and is less affected by extreme ages.
- The 410 large orders can be real. Flagging them keeps 10.25% of the data that deleting them would lose.
- Trade-off of median filling: filling every gap with the same middle value is simple and not thrown off by extremes, but it makes the data look less varied than it really is and can hide differences between groups
- Data limitation (ORD003542): it's a cash-on-delivery order worth ₹8,303, but policy P06 says cash orders are capped at ₹2,000. We keep it as it is and report it, rather than changing the data to fit the rule

## Features (build_features)
- Feature table: 4000 rows, 44 columns. Saved to data/processed/orders_features.csv
- delay_min = actual_delivery_min - promised_eta_min (negative means early); delay_ratio = delay_min / promised_eta_min
- value_per_item = order_value_inr / items_count (items_count must be above 0)
- distance_band edges in km: short [0, 2), local [2, 5), medium [5, 8), long [8, inf). Left edge included, right excluded, so exactly 2 km is local

| distance_band   |   orders |
|:----------------|---------:|
| short           |      676 |
| local           |     2098 |
| medium          |      925 |
| long            |      301 |

- membership_level_code: Basic = 0, Silver = 1, Gold = 2
- One 0/1 column per category for city_tier, cuisine_category, payment_mode and weather
- order_id, customer_id and refund_requested stay for tracking but are never model inputs

- Membership order: sorting A to Z gives Basic, Gold, Silver, which would put Gold below Silver; mapping Basic 0, Silver 1, Gold 2 keeps their real rank
- Shared statistics: the medians and IQR fences were worked out on all 4,000 orders before the train/test split, so test orders slightly influenced them; clustering also used all customers. The classifier scaler learns only from training rows so the test values cannot affect its mean and spread