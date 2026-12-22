import pandas as pd
from src.data import read_orders

MEASURES = ["order_value_inr", "delivery_distance_km", "actual_delivery_min", "restaurant_rating"]
GROUPS = ["city_tier", "payment_mode", "weather"]
TARGET = "refund_requested"


def summary_with_fences(df, col):
    """Min, quartiles, max, IQR fences and how many values fall outside them."""
    s = df[col].dropna()
    q1, med, q3 = s.quantile([0.25, 0.5, 0.75])
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    outside = int(((s < low) | (s > high)).sum())
    return {"column": col, "min": s.min(), "q1": q1, "median": med, "q3": q3,
            "max": s.max(), "lower_fence": low, "upper_fence": high,
            "outside_fences": outside, "skew": s.skew()}


def distribution_table(df):
    return pd.DataFrame([summary_with_fences(df, c) for c in MEASURES])


def target_correlations(df):
    """Each number column's correlation with refund_requested, biggest first, sign kept."""
    corr = df.select_dtypes("number").corr()[TARGET].drop(TARGET)
    return corr.reindex(corr.abs().sort_values(ascending=False).index).round(4)


def group_rates(df, col):
    """Orders, refunds and refund % for each group (the mean of a 0/1 column is a rate)."""
    g = df.groupby(col)[TARGET].agg(orders="count", refunds="sum", rate="mean")
    g["rate_pct"] = (g["rate"] * 100).round(3)
    return g.drop(columns="rate")

INTERPRETATION = [
    "Skew (12.59): The median order value is ₹311, while a few orders have very high values, reaching up to ₹8,874. These high-value orders increase the average, making the median a better measure of typical order value",
    "Fences: Orders valued below −₹31 or above ₹705 are considered outliers. A total of 410 orders fall outside this range. Since unusual values are not necessarily errors, they are flagged rather than removed",
    "Correlation (+0.33): The analysis shows that longer delivery times are associated with more refund requests. Restaurant ratings have a weak negative correlation (−0.12) with refunds, indicating that higher ratings are generally associated with fewer refunds",
    "Rain: Rainy days have a 14.675% refund rate (113 of 770) against 9.721% (314 of 3,230) on clear days. However, this does not confirm that rain directly causes refunds, as longer delivery times during rainy weather may also contribute to the increase",
]

def main():
    raw = read_orders()
    unique = raw.drop_duplicates()
    lines = [
        "# EDA findings", "",
        "Produced by: `python -m src.eda`", "",
        f"Raw rows: {len(raw)}. Unique-order rows (exact repeats removed): {len(unique)}.",
        "Interpretation uses the unique-order view, measured before filling any missing values.", "",
        "## Distribution and IQR outliers (raw view)",
        distribution_table(raw).round(3).to_markdown(index=False), "",
        "## Distribution and IQR outliers (unique-order view)",
        distribution_table(unique).round(3).to_markdown(index=False), "",
        "## Correlation with refund_requested (unique-order view, sign kept)",
        target_correlations(unique).to_frame("correlation").to_markdown(), "",
    ]
    for col in GROUPS:
        lines += [f"## Refund rate by {col} (unique-order view)",
                  group_rates(unique, col).to_markdown(), ""]
    lines += ["## Interpretation (my own words)", ""] + [f"- {s}" for s in INTERPRETATION]
    with open("docs/eda_findings.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(distribution_table(unique)[["column", "median", "outside_fences", "skew"]])
    print(target_correlations(unique).head(3))
    print(group_rates(unique, "weather"))


if __name__ == "__main__":
    main()