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