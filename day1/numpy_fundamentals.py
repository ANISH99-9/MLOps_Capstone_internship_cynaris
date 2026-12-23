"""W1D1 Practical Tasks: Python for ML — NumPy Fundamentals.

Tasks covered:
1. Create 1D, 2D, and 3D NumPy arrays and verify shapes, dimensions, and dtypes.
2. Perform broadcasting, vectorised operations, and matrix multiplication (no Python loops).
3. Calculate mean, std, and correlation matrix on a real CSV dataset (data/sample_dataset.csv).
"""

from pathlib import Path
import time
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT_DIR / "data" / "sample_dataset.csv"


def main() -> None:
    print("=== 1. Creating 1D, 2D, and 3D Arrays ===")
    arr_1d = np.array([10, 20, 30, 40, 50], dtype=np.float64)
    arr_2d = np.arange(1, 13, dtype=np.float64).reshape(3, 4)
    arr_3d = np.linspace(0, 1, 24).reshape(2, 3, 4)

    for label, arr in [("1D", arr_1d), ("2D", arr_2d), ("3D", arr_3d)]:
        print(f"{label} array | shape={arr.shape} | ndim={arr.ndim} | size={arr.size} | dtype={arr.dtype}")

    print("\n=== 2. Broadcasting, Vectorised Ops & Matrix Multiplication (No Loops) ===")
    # Broadcasting: add a 1D row bias (shape: (4,)) to a 2D matrix (shape: (3, 4))
    bias = np.array([1.0, 2.0, 3.0, 4.0])
    broadcast_result = arr_2d + bias
    print("Broadcast (3x4 + 4,) result:\n", broadcast_result)

    # Vectorised min-max normalization on arr_2d (no Python loops)
    norm_2d = (arr_2d - arr_2d.min()) / (arr_2d.max() - arr_2d.min())
    print("Vectorised normalized 2D array (rounded):\n", np.round(norm_2d, 3))

    # Matrix multiplication using @ operator (3x4 @ 4x2 -> 3x2)
    weights = np.array(
        [
            [0.2, 0.8],
            [0.5, 0.1],
            [0.3, 0.6],
            [0.7, 0.4],
        ]
    )
    matmul_result = arr_2d @ weights
    print(f"Matrix multiplication shape: {arr_2d.shape} @ {weights.shape} -> {matmul_result.shape}")
    print(matmul_result)

    # Speed comparison: vectorised NumPy vs Python loop
    big = np.arange(1_000_000, dtype=np.float64)
    t0 = time.perf_counter()
    np_sum = np.sum(big ** 2)
    np_time = time.perf_counter() - t0

    py_list = big.tolist()
    t1 = time.perf_counter()
    py_sum = sum(x * x for x in py_list)
    py_time = time.perf_counter() - t1
    print(f"\nVectorised NumPy time: {np_time * 1000:.2f} ms (sum={np_sum:.2e})")
    print(f"Python loop time     : {py_time * 1000:.2f} ms (sum={py_sum:.2e})")
    print(f"Speedup              : {py_time / max(np_time, 1e-9):.1f}x")

    print("\n=== 3. NumPy Statistics on Real CSV Dataset ===")
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Run data/prepare_datasets.py first. Missing: {DATASET_PATH}")

    df = pd.read_csv(DATASET_PATH)
    selected_cols = ["mean radius", "mean texture", "mean perimeter", "mean area", "mean smoothness"]
    data_matrix = df[selected_cols].to_numpy(dtype=np.float64)

    # Vectorised column-wise mean and standard deviation
    col_means = np.mean(data_matrix, axis=0)
    col_stds = np.std(data_matrix, axis=0)

    print(f"Loaded matrix shape: {data_matrix.shape} (rows x selected features)")
    print(f"{'Feature':<20} {'Mean':>12} {'Std Dev':>12}")
    print("-" * 46)
    for col, mean_v, std_v in zip(selected_cols, col_means, col_stds):
        print(f"{col:<20} {mean_v:>12.3f} {std_v:>12.3f}")

    # Correlation matrix across selected columns
    corr_matrix = np.corrcoef(data_matrix, rowvar=False)
    print("\nCorrelation Matrix (NumPy np.corrcoef):")
    corr_df = pd.DataFrame(np.round(corr_matrix, 3), index=selected_cols, columns=selected_cols)
    print(corr_df.to_string())


if __name__ == "__main__":
    main()
