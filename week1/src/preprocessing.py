"""Key Module 2: Data cleaning, imputation, outlier inspection, and feature splitting."""

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd


def clean_dataframe(df: pd.DataFrame, drop_duplicates: bool = True) -> pd.DataFrame:
    """Clean a DataFrame by removing duplicates and imputing missing values.

    - Numeric columns: filled with column median (robust to outliers).
    - Categorical/object columns: filled with column mode (or 'Unknown').
    """
    cleaned = df.copy()

    # Standardize column names: strip whitespace
    cleaned.columns = [str(c).strip() for c in cleaned.columns]

    if drop_duplicates:
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    # Impute missing numeric values with median
    numeric_cols = cleaned.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if cleaned[col].isnull().any():
            median_val = cleaned[col].median()
            cleaned[col] = cleaned[col].fillna(median_val)

    # Impute missing categorical values with mode
    cat_cols = cleaned.select_dtypes(exclude=[np.number, "bool"]).columns
    for col in cat_cols:
        if cleaned[col].isnull().any():
            mode_series = cleaned[col].mode(dropna=True)
            fill_val = mode_series.iloc[0] if not mode_series.empty else "Unknown"
            cleaned[col] = cleaned[col].fillna(fill_val)

    return cleaned


def detect_outliers_iqr(df: pd.DataFrame, multiplier: float = 1.5) -> Dict[str, int]:
    """Count IQR-based outliers for each numeric column."""
    outlier_counts: Dict[str, int] = {}
    numeric_cols = df.select_dtypes(include=[np.number]).columns

    for col in numeric_cols:
        series = df[col].dropna()
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - multiplier * iqr
        upper = q3 + multiplier * iqr
        count = int(((series < lower) | (series > upper)).sum())
        outlier_counts[col] = count

    return outlier_counts


def split_features_target(
    df: pd.DataFrame,
    target_col: str = "target",
    drop_cols: List[str] | None = None,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Separate numeric feature matrix X and prediction target vector y."""
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame.")

    cols_to_drop = [target_col] + (drop_cols or [])
    existing_drops = [c for c in cols_to_drop if c in df.columns]
    X = df.drop(columns=existing_drops).select_dtypes(include=[np.number])
    y = df[target_col]
    return X, y
