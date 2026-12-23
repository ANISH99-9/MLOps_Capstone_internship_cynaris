# Week 2 — Day 2: Handle Missing Data

- Script: `handle_missing_data.py`
- Deliverable: `../data/cleaned_dataset.csv` (`569 × 33`)
- Strategy: Drop columns >40% missing, median impute numeric columns, mode/`Unknown` impute categorical columns.
- Verified assertion: `df.isnull().sum().sum() == 0` (**PASSED**).
