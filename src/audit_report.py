import os
from src.data import read_orders, read_tickets, audit_orders, clean_orders
from src.features import build_features
CLEANING_NOTES = [
    "The 80 extra rows match all 21 columns, including the order ID. Keeping one copy avoids counting the same order twice.",
    "A rating of 4.1 is near the middle of the observed ratings. The median age of 41 is a whole number and is less affected by extreme ages.",
    "The 410 large orders can be real. Flagging them keeps 10.25% of the data that deleting them would lose.",
    "Trade-off of median filling: filling every gap with the same middle value is simple and not thrown off by extremes, but it makes the data look less varied than it really is and can hide differences between groups",
    "Data limitation (ORD003542): it's a cash-on-delivery order worth ₹8,303, but policy P06 says cash orders are capped at ₹2,000. We keep it as it is and report it, rather than changing the data to fit the rule",
]
FEATURE_NOTES = [
    "Membership order: sorting A to Z gives Basic, Gold, Silver, which would put Gold below Silver; mapping Basic 0, Silver 1, Gold 2 keeps their real rank",
    "Shared statistics: the medians and IQR fences were worked out on all 4,000 orders before the train/test split, so test orders slightly influenced them; clustering also used all customers. The classifier scaler learns only from training rows so the test values cannot affect its mean and spread",
]

orders = read_orders()
tickets = read_tickets()
a = audit_orders(orders)

unique = orders.drop_duplicates()
rating_median = unique["restaurant_rating"].median()
age_median = unique["customer_age"].median()

clean = clean_orders(orders)
assert len(clean) == 4000
assert clean["order_id"].nunique() == 4000
assert clean.isna().sum().sum() == 0
os.makedirs("data/processed", exist_ok=True)
clean.to_csv("data/processed/orders_clean.csv", index=False)
features = build_features(clean)
features.to_csv("data/processed/orders_features.csv", index=False)
bands = features["distance_band"].value_counts().reindex(["short", "local", "medium", "long"])

odd = clean.loc[clean["order_id"] == "ORD003542", ["order_id", "payment_mode", "order_value_inr"]]
flagged = int(clean["is_high_value_order"].sum())

lines = [
    "# Data audit",
    "",
    "Produced by: `python -m src.audit_report`",
    "",
    "## Raw orders (before any cleaning)",
    f"- Rows and columns: {a['shape']}",
    f"- Fully duplicated rows beyond the first: {a['duplicates']}",
    f"- Distinct order IDs: {orders['order_id'].nunique()}",
    f"- Customers present: {orders['customer_id'].nunique()}",
    f"- Ticket rows and columns: {tickets.shape}",
    "",
    "## Missing values per column",
    a["missing"].to_frame("missing").to_markdown(),
    "",
    "## Column types",
    a["dtypes"].astype(str).to_frame("type").to_markdown(),
    "",
    "## Numeric summary",
    a["describe"].round(2).to_markdown(),
    "",
    "## Cleaning (clean_orders)",
    f"- Exact duplicate rows removed, first copy kept: {len(orders) - len(clean)}",
    "- Remaining repeated order IDs: 0",
    "- order_date read with format %d-%m-%Y and saved as ISO dates (YYYY-MM-DD)",
    f"- Missing restaurant ratings filled with the median {rating_median}",
    f"- Missing customer ages filled with the median {age_median}",
    f"- High-value orders flagged by IQR fences, not removed: {flagged} ({flagged / len(clean) * 100:.2f}%)",
    f"- Clean table: {clean.shape[0]} rows, {clean['order_id'].nunique()} order IDs, "
    f"{int(clean.isna().sum().sum())} missing values. Saved to data/processed/orders_clean.csv",
    "",
    "Order kept unchanged to show a data limitation:",
    "",
    odd.to_markdown(index=False),
    "",
] + [f"- {n}" for n in CLEANING_NOTES]

lines += [
    "",
    "## Features (build_features)",
    f"- Feature table: {features.shape[0]} rows, {features.shape[1]} columns. Saved to data/processed/orders_features.csv",
    "- delay_min = actual_delivery_min - promised_eta_min (negative means early); delay_ratio = delay_min / promised_eta_min",
    "- value_per_item = order_value_inr / items_count (items_count must be above 0)",
    "- distance_band edges in km: short [0, 2), local [2, 5), medium [5, 8), long [8, inf). Left edge included, right excluded, so exactly 2 km is local",
    "",
    bands.to_frame("orders").to_markdown(),
    "",
    "- membership_level_code: Basic = 0, Silver = 1, Gold = 2",
    "- One 0/1 column per category for city_tier, cuisine_category, payment_mode and weather",
    "- order_id, customer_id and refund_requested stay for tracking but are never model inputs",
    "",
] + [f"- {n}" for n in FEATURE_NOTES]

with open("docs/data_audit.md", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

print("Clean:", clean.shape, "| flagged:", flagged)
print(odd.to_string(index=False))