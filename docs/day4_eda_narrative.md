# Day 4 — Exploratory Data Analysis (EDA) Summary & Narrative

## Dataset Overview
- **File:** `data/sample_dataset.csv` (Breast Cancer Wisconsin Diagnostic dataset, loaded via `sklearn.datasets.load_breast_cancer`)
- **Shape:** 569 rows × 33 columns (30 continuous numeric measurements, `target`, `diagnosis`, `radius_bucket`)
- **Prediction Target:** `target` (`0` = malignant, `1` = benign)

## 5 Key Observations (from `df.info()`, `df.describe()`, `df.isnull().sum()`)
1. **Zero missing values and zero duplicates:** All 569 rows are complete across all 33 columns (`isnull().sum() == 0`), requiring no imputation for this dataset.
2. **Moderate class imbalance:** There are **357 benign (62.7%)** and **212 malignant (37.3%)** cases — manageable with stratified splits and F1/ROC-AUC metrics rather than raw accuracy alone.
3. **Strong right-skew and outliers in size/error features:** `mean area` ranges from **143.5 to 2501.0** (mean 654.9, median 551.1, std 351.9), and IQR inspection flags substantial outliers in `area error` (65), `radius error` (38), and `perimeter error` (38).
4. **Extreme multicollinearity among geometry features:** `mean radius` correlates at **0.998** with `mean perimeter` and **0.987** with `mean area` (verified with NumPy `np.corrcoef` on Day 1 and the Day 4 correlation heatmap).
5. **Wide scale differences across features:** `mean smoothness` centers around **0.096** while `mean area` spans up to **2501.0** (~26,000× larger scale), making feature scaling essential for linear models like Logistic Regression.

## 200-Word EDA Narrative
This dataset captures 569 diagnostic tumor records described by 30 cell-nucleus measurements alongside a binary `target` (`357` benign, `212` malignant). Initial inspection confirms clean structural integrity: zero missing values, zero duplicate rows, and consistent numeric types (`float64`) for all measurement columns. However, distribution plots reveal pronounced right-skewness across size and error features—most notably `mean area` (median `551.1`, maximum `2501.0`) and `area error`—producing dozens of IQR outliers that reflect genuinely large malignant tumors rather than corrupt entries. The correlation heatmap highlights severe multicollinearity among geometric measurements (`mean radius`, `mean perimeter`, and `mean area` share correlations above `0.98`), which is mathematically expected because perimeter and area derive from radius. What looks suspicious and warrants close checking are the zero minimums in `mean concavity` and `mean concave points`, which likely represent rounded smooth boundaries, and extreme upper-tail error values that may disproportionately influence distance-based or unregularized models. Before production training, three fixes are recommended: apply `StandardScaler` inside a scikit-learn `Pipeline` to neutralize scale gaps, use stratified train/test splitting to preserve the 63/37 class ratio, and evaluate regularization or feature selection to manage redundant correlated inputs.
