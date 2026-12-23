"""Key Module 1: Reusable CSV data loader and schema inspection utilities."""

from pathlib import Path
from typing import Any, Dict, Union
import pandas as pd


def load_csv_dataset(path: Union[str, Path]) -> pd.DataFrame:
    """Load a CSV dataset from disk with explicit existence validation."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {csv_path}")
    return pd.read_csv(csv_path)


def get_dataset_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Return structured shape, column names, dtypes, and missing value counts."""
    return {
        "rows": int(df.shape[0]),
        "columns_count": int(df.shape[1]),
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_values": {col: int(count) for col, count in df.isnull().sum().items()},
        "duplicate_rows": int(df.duplicated().sum()),
    }
