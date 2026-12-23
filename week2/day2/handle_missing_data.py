"""Week 2 Day 2: Handle Missing Data & Export Verified data/cleaned_dataset.csv."""

from pathlib import Path
import sys
import pandas as pd

WEEK2_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WEEK2_DIR))

from preprocessing.pipeline import clean_missing_values

RAW_PATH = WEEK2_DIR / "data" / "sample_dataset.csv"
OUT_PATH = WEEK2_DIR / "data" / "cleaned_dataset.csv"


def main() -> None:
    df = pd.read_csv(RAW_PATH)
    missing_before = df.isnull().sum()
    high_missing_cols = (df.isnull().mean() > 0.40)

    print("=== Week 2 Day 2: Missing Data Audit ===")
    print(f"Input shape               : {df.shape}")
    print(f"Total missing cells before: {int(missing_before.sum())}")
    print(f"Columns with >40% missing : {list(df.columns[high_missing_cols])}")

    cleaned = clean_missing_values(df, high_missing_threshold=0.40)

    # Mandatory Week 2 Day 2 assertion
    assert cleaned.isnull().sum().sum() == 0, "Missing values still present!"

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(OUT_PATH, index=False)

    print(f"Output shape              : {cleaned.shape}")
    print(f"Total missing cells after : {int(cleaned.isnull().sum().sum())}")
    print(f"ASSERT PASSED             : df.isnull().sum().sum() == 0")
    print(f"Saved verified dataset    : {OUT_PATH}")


if __name__ == "__main__":
    main()
