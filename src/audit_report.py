from src.data import read_orders, read_tickets, audit_orders

orders = read_orders()
tickets = read_tickets()
a = audit_orders(orders)

lines = [
    "# Data audit",
    "",
    "Produced by: `python -m src.audit_report` (raw data, before any cleaning)",
    "",
    "## Raw orders",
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
]

with open("docs/data_audit.md", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

print("Shape:", a["shape"], "| Duplicates:", a["duplicates"])
print(a["missing"][a["missing"] > 0])