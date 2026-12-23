"""W1D3 Practical Tasks: Data Loading, Cleaning & Inspection."""

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.data_loader import get_dataset_summary, load_csv_dataset
from src.preprocessing import clean_dataframe, detect_outliers_iqr


def inspect_and_clean(label: str, csv_path: Path) -> None:
    print(f"\n=== {label}: {csv_path.relative_to(ROOT_DIR)} ===")
    raw_df = load_csv_dataset(csv_path)
    before = get_dataset_summary(raw_df)
    total_missing_before = sum(before["missing_values"].values())

    print(f"BEFORE cleaning -> rows={before['rows']}, cols={before['columns_count']}, "
          f"missing={total_missing_before}, duplicates={before['duplicate_rows']}")

    clean_df = clean_dataframe(raw_df)
    after = get_dataset_summary(clean_df)
    total_missing_after = sum(after["missing_values"].values())

    print(f"AFTER cleaning  -> rows={after['rows']}, cols={after['columns_count']}, "
          f"missing={total_missing_after}, duplicates={after['duplicate_rows']}")

    outliers = detect_outliers_iqr(clean_df)
    top_outliers = sorted(outliers.items(), key=lambda x: x[1], reverse=True)[:5]
    print("Top IQR outlier counts:")
    for col, count in top_outliers:
        print(f"  - {col}: {count}")


def main() -> None:
    inspect_and_clean("Day 2 Indian Retail Dataset", ROOT_DIR / "data" / "indian_retail_sales.csv")
    inspect_and_clean("Main Capstone Dataset", ROOT_DIR / "data" / "sample_dataset.csv")


if __name__ == "__main__":
    main()
