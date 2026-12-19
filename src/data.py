import pandas as pd


def read_orders(path="data/raw/orders.csv"):
    """Read the raw orders file into a table (DataFrame)."""
    return pd.read_csv(path)


def read_tickets(path="data/raw/tickets.csv"):
    """Read the raw support tickets file."""
    return pd.read_csv(path)


def audit_orders(df):
    """Describe the raw orders before any cleaning."""
    return {
        "shape": df.shape,                          # (rows, columns)
        "dtypes": df.dtypes,                        # type of each column
        "missing": df.isna().sum(),                 # empty cells per column
        "duplicates": int(df.duplicated().sum()),   # rows repeated exactly
        "describe": df.describe(),                  # count, mean, min, max...
    }

def clean_orders(df):
    """Return a tidy copy: no exact repeats, real dates, no gaps, high-value flag."""
    out = df.drop_duplicates(keep="first").copy()
    repeated_ids = out["order_id"].duplicated().sum()
    assert repeated_ids == 0, f"{repeated_ids} order IDs repeat with different data"
    out["order_date"] = pd.to_datetime(out["order_date"], format="%d-%m-%Y")
    out["restaurant_rating"] = out["restaurant_rating"].fillna(out["restaurant_rating"].median())
    out["customer_age"] = out["customer_age"].fillna(out["customer_age"].median())
    q1, q3 = out["order_value_inr"].quantile([0.25, 0.75])
    iqr = q3 - q1
    value = out["order_value_inr"]
    out["is_high_value_order"] = (value < q1 - 1.5 * iqr) | (value > q3 + 1.5 * iqr)
    return out