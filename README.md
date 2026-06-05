# 🧠 Machine Learning & AI Task Portfolio

## Overview

This repository contains six standalone Python tasks covering data exploration, regression, classification, and interactive chatbots.

## Requirements

Install dependencies with:

```bash
pip install -r requirements.txt
```

Required packages:

- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- yfinance
- streamlit
- requests

### Recommended environment

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

### Optional API setup for chatbots

For full Anthropic API functionality in Task 4 and Task 5, set:

```cmd
set ANTHROPIC_API_KEY=your_api_key_here
```

If the key is not set, the chatbots still run using built-in fallback behavior.

---

## Project Files

- `Task1.py` — Iris dataset exploration and visualizations
- `Task2.py` — AAPL stock prediction
- `Task3.py` — Heart disease classification
- `Task4.py` — General health query chatbot
- `Task5.py` — Mental health support chatbot
- `Task6.py` — House price prediction
- `requirements.txt` — dependencies
- `Output Img/` — generated plots and task outputs

---

## Task 1 — Iris Dataset Exploration

### Objective
Explore the Iris dataset with descriptive statistics and six visualizations.

### Run

```bash
python Task1.py
```

### Output files
Saved to `Output Img/Task1`

- `fig1_scatter_plots.png`
- `fig2_histograms.png`
- `fig3_boxplots.png`
- `fig4_correlation_heatmap.png`
- `fig5_pairplot.png`
- `fig6_violin_plots.png`

### Description
- Loads Seaborn's Iris dataset
- Prints dataset shape, head, info, stats, class counts, and missing values
- Generates scatter plots, histograms, boxplots, correlations, pairplot, and violin plots

---

## Task 2 — Stock Price Prediction

### Objective
Predict the next day’s AAPL closing price using feature-engineered regression.

### Run

```bash
python Task2.py
```

### Output files
Saved to `Output Img/Task2`

- `fig1_price_predictions.png`
- `fig2_scatter_actual_vs_pred.png`
- `fig3_feature_importance.png`
- `fig4_metrics_comparison.png`

### Description
- Downloads AAPL data using yfinance or generates synthetic data if unavailable
- Builds features including moving averages, lagged closes, RSI, and volatility
- Trains Linear Regression and Random Forest models
- Evaluates MAE, RMSE, R², and MAPE

### Latest results
- Linear Regression: MAE=$3.48 | RMSE=$4.50 | R²=0.9455 | MAPE=1.28%
- Random Forest: MAE=$7.67 | RMSE=$11.91 | R²=0.6175 | MAPE=2.64%

---

## Task 3 — Heart Disease Prediction

### Objective
Predict heart disease risk using clinical features and binary classification models.

### Run

```bash
python Task3.py
```

### Output files
Saved to `Output Img/Task3`

- `fig1_target_distribution.png`
- `fig2_feature_distributions.png`
- `fig3_correlation_heatmap.png`
- `fig4_roc_curves.png`
- `fig5_confusion_matrices.png`
- `fig6_feature_importance.png`
- `fig7_model_comparison.png`

### Description
- Loads the UCI Heart Disease dataset
- Cleans missing values and binarizes the target label
- Trains Logistic Regression, Decision Tree, and Random Forest classifiers
- Produces classification reports, ROC curves, confusion matrices, and importance plots

### Latest results
- Logistic Regression: Accuracy=0.833 | AUC=0.950
- Decision Tree: Accuracy=0.700 | AUC=0.745
- Random Forest: Accuracy=0.800 | AUC=0.935

---

## Task 4 — General Health Query Chatbot

### Objective
Answer general health questions safely with prompt-engineered chatbot logic.

### Run demo

```bash
python Task4.py
```

### Interactive mode

```bash
python Task4.py interactive
```

### Description
- Filters unsafe medical queries using regex patterns
- Uses Anthropic API when available
- Falls back to local keyword-based health responses when API is unavailable
- Appends a medical disclaimer to every answer

### Output
- Terminal output only
- No static image files generated

---

## Task 5 — Mental Health Support Chatbot

### Objective
Provide empathetic support with emotion detection, safe crisis handling, and supportive guidance.

### Run demo

```bash
python Task5.py
```

### Interactive mode

```bash
python Task5.py interactive
```

### Description
- Validates feelings using empathy prompts
- Detects crisis keywords and returns support resources
- Uses the Anthropic API if configured, otherwise runs fallback empathy logic
- Includes an optional fine-tuning code reference via --finetune

### Output
- Terminal output only
- No static image files generated

---

## Task 6 — House Price Prediction

### Objective
Predict house sale prices using a realistic synthetic dataset and compare regression models.

### Run

```bash
python Task6.py
```

### Output files
Saved to `Output Img/Task6`

- `fig1_price_distribution.png`
- `fig2_feature_correlations.png`
- `fig3_actual_vs_predicted.png`
- `fig4_residuals.png`
- `fig5_feature_importance.png`
- `fig6_model_comparison.png`
- `fig7_price_by_neighborhood.png`

### Description
- Generates a synthetic housing dataset with neighborhood, quality, size, and age features
- Imputes missing values and encodes categorical data
- Trains Linear Regression, Ridge, Gradient Boosting, and Random Forest
- Visualizes model predictions, residuals, and importance

### Latest results
- Gradient Boosting: MAE=$14,418 | RMSE=$18,557 | R²=0.9223 | MAPE=5.9%
- Random Forest: MAE=$17,055 | RMSE=$22,509 | R²=0.8857 | MAPE=7.1%

---

## Output locations

- Task 1: `Output Img/Task1`
- Task 2: `Output Img/Task2`
- Task 3: `Output Img/Task3`
- Task 4: terminal chatbot output
- Task 5: terminal chatbot output
- Task 6: `Output Img/Task6`

---

## Notes

- Task 4 and Task 5 are console-based chatbots and do not produce static images.
- Task 2, Task 3, and Task 6 include fallback logic for offline or blocked environments.
- Set ANTHROPIC_API_KEY to enable real API-based chatbot responses.

---

## Quick run commands

```bash
python Task1.py
python Task2.py
python Task3.py
python Task4.py
python Task5.py
python Task6.py
```
