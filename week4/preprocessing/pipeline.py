"""Week 2 Day 5: End-to-End Reusable Data Preprocessing Pipeline."""

from pathlib import Path
from typing import List, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

WEEK2_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = WEEK2_DIR / "data" / "cleaned_dataset.csv"
DEFAULT_SCALER_PATH = WEEK2_DIR / "models" / "scaler.pkl"

ENGINEERED_FEATURES: List[str] = [
    "area_perimeter_ratio",
    "compactness_concavity_product",
    "log_mean_area",
    "worst_to_mean_radius_ratio",
]


def clean_missing_values(df: pd.DataFrame, high_missing_threshold: float = 0.40) -> pd.DataFrame:
    """Drop columns with >40% missing values, impute numeric with median and categorical with mode."""
    cleaned = df.copy()
    cleaned.columns = [str(c).strip() for c in cleaned.columns]
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    # Drop sparse columns exceeding threshold
    missing_frac = cleaned.isnull().mean()
    cols_to_drop = missing_frac[missing_frac > high_missing_threshold].index.tolist()
    if cols_to_drop:
        cleaned = cleaned.drop(columns=cols_to_drop)

    # Numeric columns -> median imputation (robust to outliers)
    for col in cleaned.select_dtypes(include=[np.number]).columns:
        if cleaned[col].isnull().any():
            cleaned[col] = cleaned[col].fillna(cleaned[col].median())

    # Categorical columns -> mode imputation (fallback 'Unknown')
    for col in cleaned.select_dtypes(exclude=[np.number, "bool"]).columns:
        if cleaned[col].isnull().any():
            mode_vals = cleaned[col].mode(dropna=True)
            fill_val = mode_vals.iloc[0] if not mode_vals.empty else "Unknown"
            cleaned[col] = cleaned[col].fillna(fill_val)

    return cleaned


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-meaningful geometric ratios, interaction, log transform, and size tier."""
    feat_df = df.copy()

    # feature_1 (ratio): area-to-perimeter ratio captures shape compactness (larger for circles/smooth nuclei)
    feat_df["area_perimeter_ratio"] = feat_df["mean area"] / feat_df["mean perimeter"].replace(0, np.nan)
    feat_df["area_perimeter_ratio"] = feat_df["area_perimeter_ratio"].fillna(0.0)

    # feature_2 (interaction): joint boundary irregularity signal
    feat_df["compactness_concavity_product"] = feat_df["mean compactness"] * feat_df["mean concavity"]

    # feature_3 (log transform): reduces strong right-skew in mean area
    feat_df["log_mean_area"] = np.log1p(feat_df["mean area"].clip(lower=0))

    # feature_4 (ratio): heterogeneity between worst and mean nucleus radius
    feat_df["worst_to_mean_radius_ratio"] = feat_df["worst radius"] / feat_df["mean radius"].replace(0, np.nan)
    feat_df["worst_to_mean_radius_ratio"] = feat_df["worst_to_mean_radius_ratio"].fillna(1.0)

    return feat_df


def preprocess(
    df: pd.DataFrame,
    target_col: str = "target",
    fit_scaler: bool = True,
    scaler: StandardScaler | None = None,
    save_scaler_path: Path | None = None,
) -> Tuple[pd.DataFrame, pd.Series | None, StandardScaler]:
    """Run the full end-to-end preprocessing pipeline on a raw or cleaned DataFrame.

    Steps: clean missing values and duplicates, engineer domain features, separate X/y,
    and apply StandardScaler so outputs are directly ready for model training or inference.
    """
    cleaned = clean_missing_values(df)
    assert int(cleaned.isnull().sum().sum()) == 0, "Missing values remain after cleaning!"

    engineered = engineer_features(cleaned)

    drop_non_features = ["diagnosis", "radius_bucket", "area_size_tier"]
    y = engineered[target_col].copy() if target_col in engineered.columns else None

    cols_to_drop = [c for c in ([target_col] + drop_non_features) if c in engineered.columns]
    X_raw = engineered.drop(columns=cols_to_drop).select_dtypes(include=[np.number])

    if fit_scaler or scaler is None:
        scaler = StandardScaler()
        X_scaled_arr = scaler.fit_transform(X_raw)
        if save_scaler_path is not None:
            save_scaler_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(scaler, save_scaler_path)
    else:
        X_scaled_arr = scaler.transform(X_raw)

    X_scaled = pd.DataFrame(X_scaled_arr, columns=X_raw.columns, index=X_raw.index)
    return X_scaled, y, scaler


if __name__ == "__main__":
    raw_df = pd.read_csv(DEFAULT_DATA_PATH)
    X, y, fitted_scaler = preprocess(
        raw_df,
        fit_scaler=True,
        save_scaler_path=DEFAULT_SCALER_PATH,
    )
    print("=== Week 2 End-to-End Preprocessing Pipeline ===")
    print(f"Input CSV        : {DEFAULT_DATA_PATH} | shape={raw_df.shape}")
    print(f"Output X shape   : {X.shape}")
    print(f"Output y shape   : {y.shape if y is not None else None}")
    print(f"Missing in X     : {int(X.isnull().sum().sum())}")
    print(f"Engineered cols  : {ENGINEERED_FEATURES}")
    print(f"Scaler saved to  : {DEFAULT_SCALER_PATH}")
    print(f"Mean (first 3)   : {np.round(X.iloc[:, :3].mean().values, 6)}")
    print(f"Std  (first 3)   : {np.round(X.iloc[:, :3].std(ddof=0).values, 6)}")
