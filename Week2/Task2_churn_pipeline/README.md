# Task 2 — End-to-End ML Pipeline for Customer Churn Prediction

## Objective
Build a production-ready, reusable Scikit-learn pipeline to predict customer churn using the Telco Customer Churn dataset. The pipeline handles all preprocessing, training, hyperparameter tuning, and is exportable for deployment via joblib.

## Dataset
- **Source:** Telco Customer Churn (IBM Sample Dataset)
- **Size:** 7,043 customers × 20 features
- **Target:** Churn (Yes/No) — 24.3% positive rate (imbalanced)
- **Features:** tenure, contract type, internet service, monthly charges, payment method, and 15 others

## Methodology / Approach

### Pipeline Architecture
```
Raw Data
   └─► ColumnTransformer
         ├─► Numeric features → SimpleImputer(median) → StandardScaler
         └─► Categorical features → SimpleImputer(mode) → OneHotEncoder
                └─► RandomForestClassifier (tuned)
```

### Steps
1. **EDA** — Distribution analysis, churn rates by segment, correlation matrix
2. **Preprocessing** — Missing value imputation, scaling, one-hot encoding (all inside Pipeline)
3. **Model Comparison** — Logistic Regression vs Random Forest vs Gradient Boosting (5-fold CV)
4. **Hyperparameter Tuning** — GridSearchCV on Random Forest (n_estimators, max_depth, features)
5. **Evaluation** — Confusion matrix, ROC curve, feature importances
6. **Export** — Complete pipeline serialized with `joblib.dump()`

## Key Results

| Model | Test F1 | AUC-ROC |
|-------|---------|---------|
| Logistic Regression | 0.3154 | 0.7328 |
| Random Forest | 0.1927 | 0.7008 |
| Gradient Boosting | 0.2661 | 0.7225 |
| **Tuned Random Forest** | **Best CV F1: 0.2386** | — |

## Key Observations
- **Contract type** is the strongest churn predictor — month-to-month customers churn at 3× the rate of two-year contract customers
- **Tenure** is strongly inversely correlated with churn — the longer a customer stays, the less likely they are to leave
- **Fiber optic internet** users show higher churn, likely due to price sensitivity
- The dataset is imbalanced (~75/25) — future work could apply SMOTE oversampling
- `joblib` pipeline export means the model can be loaded and used in 2 lines of code

## How to Run
```bash
pip install scikit-learn pandas numpy matplotlib seaborn joblib
python3 task2_churn_pipeline.py   # or open the notebook
```

## Load the Exported Pipeline
```python
import joblib
pipeline = joblib.load('churn_pipeline.joblib')
predictions = pipeline.predict(new_customer_df)
probabilities = pipeline.predict_proba(new_customer_df)[:, 1]
```

## Files
| File | Description |
|------|-------------|
| `task2_churn_pipeline.ipynb` | Main Jupyter notebook |
| `churn_pipeline.joblib` | Serialized production pipeline |
| `eda_plots.png` | 6-panel EDA visualization |
| `model_comparison.png` | Model benchmark chart |
| `final_evaluation.png` | Confusion matrix + ROC + feature importances |
| `gridsearch_analysis.png` | Hyperparameter tuning analysis |

## Skills Demonstrated
- Scikit-learn Pipeline API with ColumnTransformer
- Handling mixed data types (numeric + categorical) inside a pipeline
- GridSearchCV hyperparameter tuning with stratified cross-validation
- Model comparison and selection
- Production pipeline serialization with joblib
