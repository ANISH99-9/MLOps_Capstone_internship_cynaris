# Model Card — Week 3 Best Model Candidate

## Summary
- **Selected Model:** `LogisticRegression_Baseline` (wrapped in `StandardScaler` + classifier `Pipeline`)
- **Artifact Path:** `models/best_model.pkl` (`joblib` serialized)
- **Best Holdout Accuracy:** **0.9737** (`accuracy`)
- **Training Data:** `data/cleaned_dataset.csv` — Breast Cancer Wisconsin Diagnostic dataset (`569` rows × `34` numeric & engineered features)
- **Target Variable:** `target` (`0` = malignant, `1` = benign)

## Model Comparison (`models/results.csv`)

| Model | Metric | Score | Date |
|---|---|---:|---|
| `LogisticRegression_Baseline` | `accuracy` | **0.9737** | 2026-12-23 |
| `GradientBoostingClassifier` | `accuracy` | **0.9649** | 2026-12-23 |
| `RandomForestClassifier` | `accuracy` | **0.9561** | 2026-12-23 |
| `DecisionTreeClassifier_d5` | `accuracy` | **0.9386** | 2026-12-23 |

## Retraining Strategy
The winning model was retrained on **100% of the cleaned dataset (`n=569`)** inside a scikit-learn `Pipeline` containing `StandardScaler` so inference accepts raw engineered feature vectors with zero train/serve skew.

## Known Limitations
1. **Small Dataset Size (`n=569`):** Performance may vary on external clinical cohorts or imaging devices outside the Wisconsin study.
2. **Moderate Class Imbalance:** `62.7%` benign vs `37.3%` malignant — Week 4 adds cross-validation, recall/precision analysis, and confusion matrices.
3. **High Feature Collinearity:** Geometric features (`mean radius`, `mean perimeter`, `mean area`) correlate above `0.98`; regularization and drift monitoring are important.
4. **Research/Educational Scope:** Not cleared for clinical diagnosis; predictions require medical review.

---

## Week 4 Day 2 — Hyperparameter Tuning Update
- **Base Estimator:** `LogisticRegression`
- **Search Strategy:** `RandomizedSearchCV(n_iter=20, cv=5, scoring="roc_auc")`
- **Best CV ROC-AUC:** **0.9957**
- **Holdout Test Accuracy:** **0.9649**
- **Saved Artifact:** `models/tuned_model.pkl` (retrained on 100% cleaned data, `n=569`)

### Best Parameters
- `clf__solver`: `lbfgs`
- `clf__penalty`: `l2`
- `clf__class_weight`: `balanced`
- `clf__C`: `1.0`
