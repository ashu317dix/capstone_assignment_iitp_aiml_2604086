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

**Why K = 3:** K = 3 has the highest silhouette (0.700), so the groups are most clearly separated; inertia drops 68% going from 2 to 3 groups but only 22% from 3 to 4, so a 4th group adds little.

| segment               |   customers |   orders_last_90d |   avg_order_value_inr |   customer_tenure_days |   orders |   request_rate_pct |
|:----------------------|------------:|------------------:|----------------------:|-----------------------:|---------:|-------------------:|
| Frequent regulars     |         412 |            14.005 |               278.585 |                704.573 |     2605 |              9.904 |
| High basket buyers    |         270 |             5.122 |               740.004 |                510.993 |      720 |             12.778 |
| New occasional buyers |         366 |             2.221 |               325.948 |                 60.986 |      675 |             11.407 |

orders_model.csv: 4000 rows, 0 missing segments.