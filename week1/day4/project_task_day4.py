# Week 1, Day 4 — Load Sample Data Verification Script
import os
from pathlib import Path
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
data_path = ROOT_DIR / "data" / "sample_dataset.csv"

if os.path.exists(data_path):
    df = pd.read_csv(data_path)
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"\nDtypes:\n{df.dtypes}")
    print(f"\nFirst 5 rows:\n{df.head()}")
    print(f"\nMissing values:\n{df.isnull().sum()}")
else:
    print(f"File not found: {data_path}")
