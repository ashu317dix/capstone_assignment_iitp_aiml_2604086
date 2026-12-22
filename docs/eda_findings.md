# EDA findings

Produced by: `python -m src.eda`

Raw rows: 4080. Unique-order rows (exact repeats removed): 4000.
Interpretation uses the unique-order view, measured before filling any missing values.

## Distribution and IQR outliers (raw view)
| column               |   min |     q1 |   median |    q3 |   max |   lower_fence |   upper_fence |   outside_fences |   skew |
|:---------------------|------:|-------:|---------:|------:|------:|--------------:|--------------:|-----------------:|-------:|
| order_value_inr      |  95   | 244.75 |    312   | 430   |  8874 |       -33.125 |       707.875 |              421 | 12.342 |
| delivery_distance_km |   0.4 |   2.4  |      3.7 |   5.4 |    14 |        -2.1   |         9.9   |              106 |  1.059 |
| actual_delivery_min  |  13   |  39    |     49   |  59   |   290 |         9     |        89     |              108 |  2.629 |
| restaurant_rating    |   2.5 |   3.7  |      4.1 |   4.4 |     5 |         2.65  |         5.45  |               13 | -0.139 |

## Distribution and IQR outliers (unique-order view)
| column               |   min |    q1 |   median |    q3 |   max |   lower_fence |   upper_fence |   outside_fences |   skew |
|:---------------------|------:|------:|---------:|------:|------:|--------------:|--------------:|-----------------:|-------:|
| order_value_inr      |  95   | 245   |    311   | 429   |  8874 |        -31    |        705    |              410 | 12.594 |
| delivery_distance_km |   0.4 |   2.4 |      3.7 |   5.4 |    14 |         -2.1  |          9.9  |              105 |  1.065 |
| actual_delivery_min  |  13   |  39   |     49   |  59   |   290 |          9    |         89    |              105 |  2.599 |
| restaurant_rating    |   2.5 |   3.7 |      4.1 |   4.4 |     5 |          2.65 |          5.45 |               12 | -0.137 |

## Correlation with refund_requested (unique-order view, sign kept)
|                      |   correlation |
|:---------------------|--------------:|
| actual_delivery_min  |        0.3323 |
| restaurant_rating    |       -0.1226 |
| order_hour           |        0.0784 |
| items_count          |        0.0503 |
| avg_order_value_inr  |        0.0366 |
| orders_last_90d      |       -0.0364 |
| customer_tenure_days |       -0.0175 |
| delivery_distance_km |        0.0161 |
| promised_eta_min     |        0.0143 |
| customer_age         |       -0.0074 |
| order_value_inr      |        0.0032 |

## Refund rate by city_tier (unique-order view)
| city_tier   |   orders |   refunds |   rate_pct |
|:------------|---------:|----------:|-----------:|
| Metro       |     3183 |       320 |     10.053 |
| Tier-2      |      817 |       107 |     13.097 |

## Refund rate by payment_mode (unique-order view)
| payment_mode     |   orders |   refunds |   rate_pct |
|:-----------------|---------:|----------:|-----------:|
| Card             |      743 |        80 |     10.767 |
| Cash on Delivery |      694 |        84 |     12.104 |
| UPI              |     2157 |       217 |     10.06  |
| Wallet           |      406 |        46 |     11.33  |

## Refund rate by weather (unique-order view)
| weather   |   orders |   refunds |   rate_pct |
|:----------|---------:|----------:|-----------:|
| Clear     |     3230 |       314 |      9.721 |
| Rain      |      770 |       113 |     14.675 |

## Interpretation (my own words)

- Skew (12.59): The median order value is ₹311, while a few orders have very high values, reaching up to ₹8,874. These high-value orders increase the average, making the median a better measure of typical order value
- Fences: Orders valued below −₹31 or above ₹705 are considered outliers. A total of 410 orders fall outside this range. Since unusual values are not necessarily errors, they are flagged rather than removed
- Correlation (+0.33): The analysis shows that longer delivery times are associated with more refund requests. Restaurant ratings have a weak negative correlation (−0.12) with refunds, indicating that higher ratings are generally associated with fewer refunds
- Rain: Rainy days have a 14.675% refund rate (113 of 770) against 9.721% (314 of 3,230) on clear days. However, this does not confirm that rain directly causes refunds, as longer delivery times during rainy weather may also contribute to the increase