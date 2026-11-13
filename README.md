# Telco Customer Churn Prediction (CM2604 Coursework Part 01)

Binary classification of customer churn on the IBM Telco Customer Churn dataset using
K-Nearest Neighbours, Logistic Regression and Random Forest, under two experimental settings:
**A. default hyperparameters** and **B. hyperparameters tuned with GridSearchCV** (5-fold stratified CV, F1).

## Contents
| Path | What it is |
|---|---|
| `telco_churn.ipynb` | Full pipeline: data checks, EDA, preprocessing + feature engineering, settings A and B, comparison, fairness |
| `telco_churn.py` | The same code exported as a script (used for the report appendix) |
| `data/Telco-Customer-Churn.csv` | Dataset (IBM sample data, via Kaggle: blastchar/telco-customer-churn) |
| `figures/` | Every plot used in the report |
| `results_test_set.csv`, `results_summary.json` | Saved metrics |
| `report/` | Report source and exports |

## Run
```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace telco_churn.ipynb
```
Runs in about 2–3 minutes on a laptop. Random seed 42 throughout.

## Headline results (test set, 1,409 customers)
| Model | Default F1 | Tuned F1 | Tuned recall |
|---|---|---|---|
| KNN | 0.548 | 0.578 | 0.551 |
| Logistic Regression | 0.591 | 0.621 | 0.786 |
| Random Forest | 0.531 | **0.638** | 0.775 |
