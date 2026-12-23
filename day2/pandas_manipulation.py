"""W1D2 Practical Tasks: Pandas for Data Manipulation.

Tasks covered:
1. Load Indian retail dataset (CSV) into Pandas DataFrame. Print: shape, dtypes, head(10).
2. Perform: filter, groupby, merge, pivot_table (documented with comments).
3. Export cleaned DataFrame to CSV and Parquet, and compare file sizes.
"""

from pathlib import Path
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
SALES_CSV = ROOT_DIR / "data" / "indian_retail_sales.csv"
CITY_REF_CSV = ROOT_DIR / "data" / "indian_city_reference.csv"
CLEANED_CSV = ROOT_DIR / "data" / "cleaned_data.csv"
CLEANED_PARQUET = ROOT_DIR / "data" / "cleaned_data.parquet"


def main() -> None:
    if not SALES_CSV.exists() or not CITY_REF_CSV.exists():
        raise FileNotFoundError("Run data/prepare_datasets.py first to create the Day 2 CSV files.")

    # 1. Load Indian retail dataset and inspect shape, dtypes, and first 10 rows
    df = pd.read_csv(SALES_CSV)
    city_ref = pd.read_csv(CITY_REF_CSV)

    print("=== 1. Raw Dataset Inspection ===")
    print(f"Shape: {df.shape}")
    print("\nData Types:")
    print(df.dtypes)
    print("\nFirst 10 rows:")
    print(df.head(10).to_string())

    # Clean duplicates and missing values before manipulation
    df_clean = df.drop_duplicates().copy()
    df_clean["unit_price_inr"] = df_clean["unit_price_inr"].fillna(df_clean["unit_price_inr"].median())
    df_clean["customer_rating"] = df_clean["customer_rating"].fillna(df_clean["customer_rating"].median())

    # Feature engineering: compute net revenue in INR after discount
    df_clean["net_revenue_inr"] = (
        df_clean["unit_price_inr"] * df_clean["quantity"] * (1.0 - df_clean["discount_pct"])
    ).round(2)

    # 2a. FILTER: keep high-value UPI transactions (net_revenue_inr >= 5000)
    high_value_upi = df_clean[
        (df_clean["payment_mode"] == "UPI") & (df_clean["net_revenue_inr"] >= 5000)
    ]
    print(f"\n=== 2a. FILTER (UPI & net_revenue >= INR 5,000) ===")
    print(f"Matching orders: {len(high_value_upi)}")
    print(high_value_upi[["order_id", "city", "category", "net_revenue_inr"]].head(5).to_string(index=False))

    # 2b. MERGE: enrich orders with Indian state and city tier via left join on 'city'
    merged_df = pd.merge(df_clean, city_ref, on="city", how="left")
    print(f"\n=== 2b. MERGE (Left join with city reference table) ===")
    print(f"Merged shape: {merged_df.shape}")
    print(merged_df[["order_id", "city", "state", "tier", "net_revenue_inr"]].head(5).to_string(index=False))

    # 2c. GROUPBY: aggregate total revenue, order count, and avg rating per category
    category_summary = (
        merged_df.groupby("category", as_index=False)
        .agg(
            orders=("order_id", "count"),
            total_revenue_inr=("net_revenue_inr", "sum"),
            avg_rating=("customer_rating", "mean"),
        )
        .sort_values("total_revenue_inr", ascending=False)
    )
    category_summary["avg_rating"] = category_summary["avg_rating"].round(2)
    print("\n=== 2c. GROUPBY (Summary by Product Category) ===")
    print(category_summary.to_string(index=False))

    # 2d. PIVOT_TABLE: revenue matrix of city tier vs payment mode
    pivot = pd.pivot_table(
        merged_df,
        values="net_revenue_inr",
        index="tier",
        columns="payment_mode",
        aggfunc="sum",
        fill_value=0.0,
    ).round(2)
    print("\n=== 2d. PIVOT TABLE (Net Revenue INR: City Tier x Payment Mode) ===")
    print(pivot.to_string())

    # 3. Export cleaned merged DataFrame to CSV and Parquet & compare file sizes
    merged_df.to_csv(CLEANED_CSV, index=False)
    merged_df.to_parquet(CLEANED_PARQUET, index=False)

    csv_bytes = CLEANED_CSV.stat().st_size
    parquet_bytes = CLEANED_PARQUET.stat().st_size
    reduction_pct = ((csv_bytes - parquet_bytes) / csv_bytes) * 100

    print("\n=== 3. Export & File Size Comparison ===")
    print(f"CSV file     : {CLEANED_CSV.relative_to(ROOT_DIR)} -> {csv_bytes:,} bytes")
    print(f"Parquet file : {CLEANED_PARQUET.relative_to(ROOT_DIR)} -> {parquet_bytes:,} bytes")
    print(f"Size savings : {reduction_pct:.1f}% smaller with Parquet")


if __name__ == "__main__":
    main()
