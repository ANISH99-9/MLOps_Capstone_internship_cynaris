# Week 4 — Day 2: Hyperparameter Tuning

- Script: `hyperparameter_tuning.py` (`RandomizedSearchCV(n_iter=20, cv=5)`)
- Best Params: `{'clf__solver': 'lbfgs', 'clf__penalty': 'l2', 'clf__class_weight': 'balanced', 'clf__C': 1.0}`
- Best CV ROC-AUC: **`0.9957`** | Holdout Test Accuracy: **`0.9649`**
- Deliverables: `../models/tuned_model.pkl` + updated `../models/model_card.md`
