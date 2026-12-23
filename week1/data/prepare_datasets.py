"""Prepare Week 1 datasets:
1. data/sample_dataset.csv      - Real Breast Cancer Wisconsin dataset (569 rows, binary target)
2. data/indian_retail_sales.csv - Structured Indian retail sales dataset (600 rows) for Day 2 Pandas tasks
   (Replace with any downloaded Kaggle Indian CSV at the same path if desired.)
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

DATA_DIR = Path(__file__).resolve().parent


def build_sample_dataset() -> Path:
    """Export scikit-learn's real Breast Cancer Wisconsin dataset (569 rows, 30+ features)."""
    bunch = load_breast_cancer(as_frame=True)
    df = bunch.frame.copy()

    # Add human-readable target label & categorical bucket for EDA / top-category plots
    df["diagnosis"] = df["target"].map({0: "malignant", 1: "benign"})
    df["radius_bucket"] = pd.qcut(
        df["mean radius"],
        q=5,
        labels=["very_small", "small", "medium", "large", "very_large"],
    )

    out_path = DATA_DIR / "sample_dataset.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved real dataset: {out_path} | shape={df.shape}")
    return out_path


def build_indian_retail_dataset() -> tuple[Path, Path]:
    """Create a realistic offline Indian retail dataset (600 rows) + city reference table."""
    rng = np.random.default_rng(42)
    n_rows = 600

    cities = [
        "Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Chennai",
        "Pune", "Kolkata", "Ahmedabad", "Jaipur", "Kochi",
    ]
    city_states = {
        "Mumbai": "Maharashtra",
        "Delhi": "Delhi NCR",
        "Bengaluru": "Karnataka",
        "Hyderabad": "Telangana",
        "Chennai": "Tamil Nadu",
        "Pune": "Maharashtra",
        "Kolkata": "West Bengal",
        "Ahmedabad": "Gujarat",
        "Jaipur": "Rajasthan",
        "Kochi": "Kerala",
    }
    city_tiers = {
        "Mumbai": "Tier-1", "Delhi": "Tier-1", "Bengaluru": "Tier-1",
        "Hyderabad": "Tier-1", "Chennai": "Tier-1", "Kolkata": "Tier-1",
        "Pune": "Tier-2", "Ahmedabad": "Tier-2", "Jaipur": "Tier-2", "Kochi": "Tier-2",
    }
    categories = ["Electronics", "Apparel", "Groceries", "Home & Kitchen", "Books", "Beauty"]
    payment_modes = ["UPI", "Credit Card", "Debit Card", "Net Banking", "Cash on Delivery"]

    selected_cities = rng.choice(cities, size=n_rows)
    selected_categories = rng.choice(categories, size=n_rows)
    base_prices = {
        "Electronics": (2500, 45000),
        "Apparel": (500, 4500),
        "Groceries": (150, 2200),
        "Home & Kitchen": (400, 8500),
        "Books": (200, 1500),
        "Beauty": (250, 3000),
    }

    unit_prices = np.array(
        [round(float(rng.uniform(*base_prices[cat])), 2) for cat in selected_categories]
    )
    quantities = rng.integers(1, 6, size=n_rows)
    discounts = rng.choice([0.0, 0.05, 0.10, 0.15, 0.20], size=n_rows, p=[0.35, 0.25, 0.2, 0.12, 0.08])
    ratings = np.round(rng.uniform(2.8, 5.0, size=n_rows), 1)
    dates = pd.date_range("2026-01-01", periods=180, freq="D")

    df = pd.DataFrame(
        {
            "order_id": [f"IND-{10001 + i}" for i in range(n_rows)],
            "order_date": rng.choice(dates, size=n_rows),
            "city": selected_cities,
            "category": selected_categories,
            "payment_mode": rng.choice(payment_modes, size=n_rows, p=[0.48, 0.20, 0.14, 0.08, 0.10]),
            "unit_price_inr": unit_prices,
            "quantity": quantities,
            "discount_pct": discounts,
            "customer_rating": ratings,
        }
    )

    # Inject a small realistic number of missing values & duplicates for Day 2/3 cleaning practice
    missing_idx_price = rng.choice(n_rows, size=8, replace=False)
    missing_idx_rating = rng.choice(n_rows, size=12, replace=False)
    df.loc[missing_idx_price, "unit_price_inr"] = np.nan
    df.loc[missing_idx_rating, "customer_rating"] = np.nan
    df = pd.concat([df, df.iloc[:5]], ignore_index=True)

    sales_path = DATA_DIR / "indian_retail_sales.csv"
    df.to_csv(sales_path, index=False)

    city_ref = pd.DataFrame(
        [
            {"city": city, "state": city_states[city], "tier": city_tiers[city]}
            for city in cities
        ]
    )
    ref_path = DATA_DIR / "indian_city_reference.csv"
    city_ref.to_csv(ref_path, index=False)

    print(f"Saved Indian dataset: {sales_path} | shape={df.shape}")
    print(f"Saved city reference: {ref_path} | shape={city_ref.shape}")
    return sales_path, ref_path


if __name__ == "__main__":
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    build_sample_dataset()
    build_indian_retail_dataset()
