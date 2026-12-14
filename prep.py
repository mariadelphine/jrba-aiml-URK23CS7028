
# AI-assisted (ChatGPT), checked against JRBA Task 1 rules.
import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


COLUMNS = [
    "customer_id", "area", "area_type", "plan", "monthly_fee",
    "tenure_months", "avg_speed_mbps", "outages_last_3m",
    "support_calls_last_3m", "late_payments_last_6m",
    "payment_mode", "final_bill_raised", "churned"
]


def load_raw(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def clean_customers(raw):
    df = raw.copy()

    # R1: Remove spaces at the beginning and end.
    for column in df.columns:
        df[column] = df[column].str.strip()

    # R2: Standardize plan and area type.
    df["plan"] = df["plan"].str.title()
    df["area_type"] = df["area_type"].str.title()

    # R3: Convert monthly fee into a whole number.
    df["monthly_fee"] = (
        df["monthly_fee"]
        .str.replace("Rs", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    df["monthly_fee"] = pd.to_numeric(df["monthly_fee"]).astype(int)

    # R4: Convert churn labels to 1 and 0.
    churn_map = {"yes": 1, "no": 0}
    df["churned"] = df["churned"].str.lower().map(churn_map)
    df = df.dropna(subset=["churned"])

    # R5: Keep the first record for each customer ID.
    df = df.drop_duplicates(subset=["customer_id"], keep="first")

    # R6: Keep tenure of at least one month.
    df["tenure_months"] = pd.to_numeric(
        df["tenure_months"], errors="coerce"
    )
    df = df.dropna(subset=["tenure_months"])
    df = df[df["tenure_months"] >= 1]
    df["tenure_months"] = df["tenure_months"].astype(int)

    # R7: Convert speed to numeric; missing values remain NaN.
    df["avg_speed_mbps"] = pd.to_numeric(
        df["avg_speed_mbps"], errors="coerce"
    )

    # R8: Convert count columns to integers.
    count_columns = [
        "outages_last_3m",
        "support_calls_last_3m",
        "late_payments_last_6m"
    ]
    for column in count_columns:
        df[column] = pd.to_numeric(df[column]).astype(int)

    # Return original column order and reset index.
    return df[COLUMNS].reset_index(drop=True)


def churn_rate_by(df, column):
    return (
        df.groupby(column)["churned"]
        .mean()
        .mul(100)
        .round(1)
        .sort_index()
    )


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]

    path = argv[0] if argv else "data/customers.csv"

    raw = load_raw(path)
    clean = clean_customers(raw)

    Path("out").mkdir(exist_ok=True)

    clean.to_csv("out/customers_clean.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    churn_rate_by(clean, "payment_mode").plot(
        kind="bar", ax=axes[0], title="Churn % by Payment Mode"
    )
    churn_rate_by(clean, "support_calls_last_3m").plot(
        kind="bar", ax=axes[1], title="Churn % by Support Calls"
    )

    axes[0].set_ylabel("Churn rate (%)")
    axes[1].set_ylabel("Churn rate (%)")
    plt.tight_layout()
    plt.savefig("out/eda.png")
    plt.close()

    print(f"Raw rows: {len(raw)}")
    print(f"Clean rows: {len(clean)}")
    print(f"Churn rate: {clean['churned'].mean() * 100:.1f}%")
    print(f"Missing avg_speed_mbps: {clean['avg_speed_mbps'].isna().sum()}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
