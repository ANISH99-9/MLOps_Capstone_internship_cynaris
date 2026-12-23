# Day 4 — Sample Student Dataset EDA Playground (from Cynaris Learning Playground)
import numpy as np
import pandas as pd

# Create a sample student dataset
np.random.seed(42)
df = pd.DataFrame(
    {
        "student_id": range(1, 21),
        "name": [f"Student_{i}" for i in range(1, 21)],
        "age": np.random.randint(20, 26, 20),
        "math": np.random.randint(50, 100, 20),
        "python": np.random.randint(45, 100, 20),
        "ml_score": np.random.randint(40, 100, 20),
        "attended": np.random.choice([True, False], 20, p=[0.8, 0.2]),
    }
)

# Introduce some missing values and inspect
df.loc[[2, 7], "math"] = np.nan
df.loc[[5], "ml_score"] = np.nan

print("=== Sample Student DataFrame ===")
print(df.head(10).to_string())
print("\n=== Missing Values ===")
print(df.isnull().sum())
print("\n=== Summary Stats ===")
print(df.describe().round(2).to_string())
