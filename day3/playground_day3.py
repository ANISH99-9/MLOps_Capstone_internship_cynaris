# Day 3 — NumPy Array Stats & Boolean Masking (from Cynaris Learning Playground)
import numpy as np

# EXERCISE 1: Create and explore arrays
data = np.array([23, 45, 12, 67, 34, 89, 56, 78, 90, 11])
print("=== Array Stats ===")
print(f"Shape  : {data.shape}")
print(f"Mean   : {data.mean():.2f}")
print(f"Std    : {data.std():.2f}")
print(f"Min/Max: {data.min()} / {data.max()}")

# EXERCISE 2: Boolean masking — find values above average
threshold = data.mean()
above_avg = data[data > threshold]
print(f"\nAbove average ({threshold:.1f}): {above_avg}")
