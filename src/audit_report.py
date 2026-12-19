import os
from src.data import read_orders, read_tickets, audit_orders, clean_orders

# Write the two cleaning notes below in your own words.
CLEANING_NOTES = [
    "Trade-off of median filling: filling every gap with the same middle value is simple and not thrown off by extremes, but it makes the data look less varied than it really is and can hide differences between groups",
    "Data limitation (ORD003542): it's a cash-on-delivery order worth ₹8,303, but policy P06 says cash orders are capped at ₹2,000. We keep it as it is and report it, rather than changing the data to fit the rule",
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

with open("docs/data_audit.md", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

print("Clean:", clean.shape, "| flagged:", flagged)
print(odd.to_string(index=False))