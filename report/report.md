---
title: "Predicting Customer Churn with KNN, Logistic Regression and Random Forest"
subtitle: "CM2604 Machine Learning, Coursework Part 01"
author: "RGU ID: 2522847"
date: "December 2026"
---

**Git repository:** `https://github.com/<your-username>/telco-churn-ml` *(replace with your public URL before submitting)*

**GenAI statement:** Part 01 permits category 5 (Full AI). AI tools were used to help write code and draft text; all experiments were run, checked and are understood by the author.

\newpage

# 1. Introduction

Customer churn, a customer cancelling their service, is costly for telecom providers because winning a new customer usually costs more than keeping an existing one. This project builds binary classifiers that predict whether a customer will churn, so that a retention team can contact at-risk customers early. Three supervised algorithms are compared: K-Nearest Neighbours (KNN), Logistic Regression (LR) and Random Forest (RF), each under two experimental settings: (A) default hyperparameters and (B) hyperparameters tuned by cross-validated grid search.

# 2. Corpus Preparation

## 2.1 Dataset

The IBM *Telco Customer Churn* dataset (Kaggle) contains 7,043 customers and 21 columns: an identifier, 3 numeric attributes (`tenure` in months, `MonthlyCharges`, `TotalCharges`), 16 categorical attributes (demographics, contract, billing, and eight optional services) and the target `Churn` (Yes/No).

## 2.2 Data quality

`TotalCharges` was stored as text because 11 rows held a blank string. All 11 had `tenure = 0`, meaning new customers not yet billed, so the blanks were set to 0 rather than imputed with a mean, which would invent a bill. There were no other missing values and no duplicate customers. `customerID` was dropped because a unique identifier carries no general pattern and would only allow memorisation. `SeniorCitizen` (coded 0/1) was recoded as Yes/No to be treated like the other categorical fields.

## 2.3 Exploratory data analysis

![Churn rate by category (dashed line = overall rate).](../figures/churn_rate_by_category.png){width=100%}

Key insights (Figures 1–3):

1. **Imbalance.** Only 26.5% of customers churn (2.77 : 1). A model predicting "No" for everyone scores 73.5% accuracy, so accuracy is a poor metric here.
2. **Contract** is the strongest single signal: month-to-month customers churn at 42.7%, against 11.3% (one-year) and 2.8% (two-year).
3. **Tenure.** Churners have a median tenure of 10 months against 38 for retained customers; new month-to-month customers (0–12 months) churn at 51%.
4. **Price and service.** Churners pay more per month (median 79.65 vs 64.43). Fibre-optic customers churn at 41.9% (DSL 19.0%), suggesting dissatisfaction with price or quality of the premium product.
5. **Support services.** Customers without online security or tech support churn about 2.8 times as often as those with them.
6. **Payment.** Electronic-check payers churn at 45.3%, compared with 15–17% for automatic payments.
7. **Demographics.** Senior citizens (41.7%) and customers without partners or dependents churn more; gender (26.9% vs 26.2%) and phone service show almost no difference.
8. **Correlation.** `tenure` and `TotalCharges` are strongly correlated (r = 0.83), relevant to LR coefficient stability.

![Numeric features by churn class.](../figures/numeric_by_churn.png){width=95%}

![Churn rate by tenure band and contract, and tenure against monthly charges.](../figures/tenure_contract.png){width=95%}

## 2.4 Preprocessing and feature engineering

The target was encoded as 1 = churn (the positive class). Data were split 80/20 (5,634 / 1,409) with **stratification**, so both sets keep the 26.5% churn rate; the test set was used only for final evaluation.

Three features were engineered from domain reasoning: `num_services` (count of the eight optional services, a measure of how "locked in" a customer is), `avg_monthly_spend` (TotalCharges / tenure, the real average bill) and `is_new_customer` (tenure ≤ 12 months, from insight 3). In cross-validation they improved F1 for KNN (0.547 → 0.555) and RF (0.540 → 0.545) and were neutral for LR (0.592 → 0.588), so they were kept.

Numeric features were standardised (`StandardScaler`, zero mean and unit variance). This is essential for KNN, whose Euclidean or Manhattan distances would otherwise be dominated by `TotalCharges` (range 0–8,685), and it helps LR because the L2 penalty treats all coefficients equally only when features share a scale. RF splits on thresholds, so it is unaffected. Categorical features were **one-hot encoded**, because label codes (0, 1, 2) would impose a false order and false distances; this produced 50 model inputs. All steps were wrapped in a scikit-learn `Pipeline` with a `ColumnTransformer`, so scalers and encoders are fitted only on training folds, preventing data leakage.

# 3. Solution Methodology

## 3.1 Algorithms

- **KNN** classifies a customer by majority vote among its *k* nearest training customers. It is non-parametric and makes no assumption about the shape of the boundary, but it is sensitive to scaling and irrelevant features, and prediction is slow on large data.
- **Logistic Regression** models the log-odds of churn as a linear function of the features, $P(y=1\mid x)=\sigma(w^Tx+b)$ with $\sigma(z)=1/(1+e^{-z})$, fitted by minimising regularised cross-entropy. It is fast and interpretable (each $e^{w_j}$ is an odds ratio) but can only draw a linear boundary in the feature space.
- **Random Forest** averages many decision trees, each trained on a bootstrap sample with a random subset of features at each split (bagging). Averaging de-correlated trees reduces variance; it captures non-linear interactions such as contract × tenure.

## 3.2 Experimental settings

**Setting A (default)** uses scikit-learn defaults: KNN *k* = 5, uniform weights; LR C = 1.0, no class weighting; RF 100 fully grown trees.

**Setting B (tuned)** uses `GridSearchCV` with 5-fold stratified cross-validation on the training set, optimising F1:

| Model | Search space (combinations) | Best |
|---|---|---|
| KNN | k ∈ {3,5,9,15,25,35,51}; weights ∈ {uniform, distance}; p ∈ {1, 2} (28) | k = 25, uniform, p = 1 (Manhattan) |
| LR | C ∈ {0.01, 0.1, 1, 10, 100}; class_weight ∈ {None, balanced} (10) | C = 0.01, balanced |
| RF | n_estimators ∈ {100, 300}; max_depth ∈ {4, 8, 12, None}; min_samples_leaf ∈ {1, 5}; max_features ∈ {sqrt, 0.5}; class_weight ∈ {None, balanced} (64) | 300 trees, depth None, leaf 5, sqrt, balanced |

`class_weight='balanced'` re-weights the loss so each churner counts about 2.8 times as much as a non-churner, an algorithm-level answer to the imbalance that avoids creating synthetic records.

# 4. Evaluation Criteria

The primary metric is the **F1 score of the churn class**, the harmonic mean of precision (the share of flagged customers who really churn, so low precision means wasted retention offers) and recall (the share of churners caught, so low recall means lost customers). F1 ignores the many easy true negatives, so it is not inflated by imbalance. Recall, precision, ROC-AUC (threshold-independent ranking quality) and PR-AUC (average precision, more informative under imbalance) are also reported. Accuracy is shown only for completeness. Hyperparameters were selected only on cross-validation scores; the test set was used once per final model.

# 5. Model Evaluation and Experimental Results

## 5.1 Cross-validation (training set)

| Model | A: train F1 | A: CV F1 | B: train F1 | B: CV F1 |
|---|---|---|---|---|
| KNN | 0.687 | 0.555 | 0.625 | 0.604 |
| LR | 0.598 | 0.588 | 0.634 | 0.631 |
| RF | 0.997 | 0.545 | 0.755 | 0.634 |

Default RF almost perfectly fits the training data (train F1 0.997) but generalises worst: classic **over-fitting** (high variance). Requiring at least five customers per leaf and averaging 300 trees narrows the gap substantially. Default KNN with *k* = 5 also over-fits; *k* = 25 smooths the boundary. LR shows the smallest gap (low variance); strong regularisation (C = 0.01) plus class weighting gave the gain.

![Tuning curves.](../figures/tuning_curves.png){width=100%}

## 5.2 Test-set results

| Setting | Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| A: default | KNN | 0.762 | 0.553 | 0.543 | 0.548 | 0.783 | 0.523 |
| A: default | LR | **0.804** | **0.663** | 0.532 | 0.591 | **0.842** | 0.630 |
| A: default | RF | 0.779 | 0.609 | 0.471 | 0.531 | 0.821 | 0.616 |
| B: tuned | KNN | 0.786 | 0.608 | 0.551 | 0.578 | 0.830 | 0.611 |
| B: tuned | LR | 0.745 | 0.513 | **0.786** | 0.621 | 0.840 | 0.631 |
| B: tuned | RF | 0.767 | 0.542 | 0.775 | **0.638** | 0.840 | **0.646** |

![Test-set metrics, default vs tuned.](../figures/metrics_comparison.png){width=100%}

![Confusion matrices (rows = actual, columns = predicted).](../figures/confusion_matrices.png){width=90%}

Tuning improved F1 for every model: KNN +0.030, LR +0.030 and RF +0.107. The **tuned Random Forest** is the best model (F1 0.638, PR-AUC 0.646), catching 290 of 374 churners (recall 0.775) compared with 176 for default RF. The tuned models trade accuracy for recall: default LR has the highest accuracy (0.804) but misses 175 churners, which illustrates why accuracy is the wrong target for this problem. ROC-AUC barely changes for LR and RF (≈ 0.84), showing that class weighting mainly **moves the decision threshold** rather than improving ranking. Tuned LR is within 0.02 F1 of RF and is far more interpretable, so it is a credible alternative if explanations matter more than the last few points of F1.

![ROC and precision–recall curves.](../figures/roc_pr.png){width=100%}

A threshold analysis on out-of-fold training predictions found 0.5 already maximised F1 for tuned RF; lowering it to 0.35 raises cross-validated recall to about 0.87 at a precision of 0.47, a business choice that depends on the cost of a retention offer compared with a lost customer.

![Feature importance (RF) and coefficients (LR).](../figures/feature_importance.png){width=100%}

Both models confirm the EDA. Month-to-month contract, short tenure, high charges, fibre optic, electronic-check payment and missing security or support raise churn risk. In LR, a month-to-month contract multiplies the odds of churn by 1.63, and each standard deviation of tenure multiplies them by 0.63.

# 6. AI Ethics

**Strategies followed during development.**

- *Data minimisation and privacy:* the identifier was removed, and only attributes relevant to the service relationship were used. The data is a public, anonymised sample; a real deployment would need a lawful basis under UK GDPR / the Data Protection Act 2018 (legitimate interests, with customers informed through the privacy notice).
- *Fairness auditing:* group metrics were computed for gender, age (`SeniorCitizen`) and family status. Gender groups had similar recall (0.76 vs 0.80) and false-positive rate (0.23 vs 0.24), and removing `gender` left F1 unchanged (0.638), so it can be excluded without cost. Senior citizens were flagged far more often (63% vs 33%) with a higher false-positive rate (0.44 vs 0.21). This mostly reflects their genuinely higher churn rate, but it means seniors would receive more retention contact, which must not become pressure selling.
- *Transparency:* interpretable models and importance measures were used so predictions can be explained (UK GDPR Article 22 concerns about automated decisions).
- *Imbalance handled without fabricating data*, using class weights rather than synthetic customers.
- *Reproducibility and accountability:* fixed random seeds, pipelines, and version control.

**Post-deployment strategies.**

- Use predictions only to *offer* help (discounts, support), never to reduce service or raise prices for "loyal" low-risk customers, and keep a human in the loop for retention decisions.
- Monitor data and concept drift (pricing, new products and competitor offers change behaviour); track monthly precision and recall against actual churn and retrain on a schedule or when performance drops.
- Re-run the fairness audit on every retrain; investigate gaps in recall or false-positive rate across age and other groups.
- Log model versions and predictions for audit; provide customers with an explanation and an opt-out from profiling.
- Measure real impact with controlled trials (A/B tests), because a retention offer changes the outcome the model predicts (a feedback loop).

# 7. Limitations and Future Enhancements

**Limitations:** the dataset is a single, static snapshot of a fictional provider, so results may not transfer; there is no timeline, so churn timing cannot be modelled; the grid search was coarse; and impurity-based RF importance favours continuous features. The fairness analysis is limited to attributes present in the data.

**Future work:** gradient-boosting models (e.g. XGBoost, LightGBM) and stacking; permutation importance or SHAP for per-customer explanations; cost-sensitive threshold selection using real retention costs; probability calibration; survival analysis to predict *when* a customer will churn; randomised search over wider ranges; and unsupervised customer segmentation (k-means) to tailor retention offers.

# 8. Conclusion

All three algorithms were implemented in leakage-free pipelines and compared under default and tuned settings. Tuning improved every model, mainly by correcting over-fitting and the class imbalance. The tuned Random Forest achieved the best F1 (0.638) and recall (0.775), with tuned Logistic Regression a close and more interpretable second. Contract type, tenure and pricing are the main drivers of churn, which gives the business clear levers: move customers onto longer contracts, support them in their first year, and review fibre-optic pricing and quality.

# References

IBM (2019) *Telco customer churn* (sample data set). Available via Kaggle: https://www.kaggle.com/datasets/blastchar/telco-customer-churn

Pedregosa, F. et al. (2011) 'Scikit-learn: machine learning in Python', *Journal of Machine Learning Research*, 12, pp. 2825–2830.

Breiman, L. (2001) 'Random forests', *Machine Learning*, 45(1), pp. 5–32.

Information Commissioner's Office (2023) *Guidance on AI and data protection*. Available at: https://ico.org.uk

UK GDPR and Data Protection Act 2018.

\newpage

# Appendix A: Source Code

The complete source code (the notebook `telco_churn.ipynb`, exported as a Python script) is reproduced below as text.


```python
#!/usr/bin/env python
# coding: utf-8

# # CM2604 Machine Learning, Coursework Part 01: Telco Customer Churn
# **RGU ID:** 2522847
# 
# Binary classification: predict whether a customer will **churn** (`Churn = Yes`) from account, service and demographic attributes, using **K-Nearest Neighbours (KNN)**, **Logistic Regression (LR)** and **Random Forest (RF)**.
# 
# The notebook follows the phases used in the report:
# 
# | Phase | Section | Brief task |
# |---|---|---|
# | 1 | Data loading and quality checks | Task 1 |
# | 2 | Exploratory data analysis (EDA) | Task 1 |
# | 3 | Preprocessing and feature engineering | Task 2 |
# | 4 | Experimental setting A: default hyperparameters | Task 2 |
# | 5 | Experimental setting B: tuned hyperparameters (GridSearchCV) | Task 2 |
# | 6 | Model comparison, thresholds and interpretation | Task 2 |
# | 7 | Fairness checks supporting the ethics discussion | Task 3 |
# 
# Dataset: IBM *Telco Customer Churn* sample data, distributed on Kaggle (blastchar/telco-customer-churn). GenAI: Part 01 permits category 5 (Full AI).

# In[1]:

import warnings, json
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             average_precision_score, confusion_matrix, ConfusionMatrixDisplay,
                             RocCurveDisplay, PrecisionRecallDisplay, classification_report)
warnings.filterwarnings('ignore')
sns.set_theme(style='whitegrid', palette='deep'); plt.rcParams['figure.dpi'] = 100
SEED = 42
FIG = 'figures/'
import os; os.makedirs(FIG, exist_ok=True)

# ## Phase 1: Data loading and quality checks

# In[2]:

df = pd.read_csv('data/Telco-Customer-Churn.csv')
print('Shape:', df.shape)
df.head()

# In[3]:

info = pd.DataFrame({'dtype': df.dtypes.astype(str), 'n_unique': df.nunique(), 'missing (NaN)': df.isna().sum(),
                     'example': df.iloc[0]})
info

# In[4]:

# TotalCharges is read as text: find the values that are not numbers
blank = df['TotalCharges'].astype(str).str.strip() == ''
print('Blank TotalCharges rows:', blank.sum())
print(df.loc[blank, ['customerID', 'tenure', 'MonthlyCharges', 'TotalCharges', 'Churn']])
print('\nDuplicate customerIDs:', df['customerID'].duplicated().sum(),
      '| fully duplicated rows (ignoring ID):', df.drop(columns='customerID').duplicated().sum())

# **Findings.** 7,043 customers × 21 columns. `TotalCharges` is stored as text because 11 rows contain a blank string. All 11 have `tenure = 0`: they are brand-new customers who have not been billed yet, so the correct value is **0** (not the mean). No other missing values. The 22 rows that repeat after dropping the ID are different customers with identical, common profiles (e.g. short-tenure, phone-only), so they are kept. `SeniorCitizen` is coded 0/1 while the other yes/no columns are text.

# In[5]:

df['TotalCharges'] = pd.to_numeric(df['TotalCharges'].astype(str).str.strip().replace('', np.nan)).fillna(0.0)
df['SeniorCitizen'] = df['SeniorCitizen'].map({0: 'No', 1: 'Yes'})   # treat as categorical like the others
df = df.drop(columns='customerID')                                      # identifier, no predictive meaning
num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
cat_cols = [c for c in df.columns if c not in num_cols + ['Churn']]
print('Numeric:', num_cols); print('Categorical (%d):' % len(cat_cols), cat_cols)
df[num_cols].describe().T.round(2)

# ## Phase 2: Exploratory data analysis

# In[6]:

rate = (df['Churn'] == 'Yes').mean()
fig, ax = plt.subplots(figsize=(5, 3.5))
df['Churn'].value_counts().plot.bar(ax=ax, color=['tab:blue', 'tab:red'])
for i, v in enumerate(df['Churn'].value_counts()):
    ax.text(i, v + 60, f'{v} ({v/len(df):.1%})', ha='center')
ax.set(title='Class distribution', ylabel='customers', xlabel='Churn'); plt.xticks(rotation=0)
plt.tight_layout(); plt.savefig(FIG + 'class_balance.png'); plt.show()
print(f'Churn rate = {rate:.3f}. Imbalance ratio ≈ {(1-rate)/rate:.2f} : 1')

# **Insight 1: imbalance.** Only 26.5% churn (≈ 2.8 : 1). A model that always says "No" would score 73.5% accuracy while finding zero churners, so accuracy alone is misleading. This drives three decisions later: a **stratified** split and stratified CV, **F1 / recall / ROC-AUC** as the evaluation metrics, and trying `class_weight='balanced'` during tuning.

# In[7]:

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for i, c in enumerate(num_cols):
    sns.histplot(data=df, x=c, hue='Churn', bins=30, kde=True, stat='density', common_norm=False, ax=axes[0, i])
    sns.boxplot(data=df, x='Churn', y=c, ax=axes[1, i])
    axes[0, i].set_title(f'{c} distribution by churn')
plt.tight_layout(); plt.savefig(FIG + 'numeric_by_churn.png'); plt.show()
df.groupby('Churn')[num_cols].median().round(2)

# **Insight 2: tenure and charges.** Churners have much **shorter tenure** (median about 10 months vs 38) and **higher monthly charges** (median about 80 vs 64). Churn is concentrated in the first year. `TotalCharges` is lower for churners mainly because they have not stayed long (it is roughly tenure × monthly charge). The numeric features are on very different scales (0–72, 18–119, 0–8,700) and `TotalCharges` is right-skewed, so **scaling** is essential for distance-based KNN.

# In[8]:

show = ['Contract', 'InternetService', 'PaymentMethod', 'OnlineSecurity', 'TechSupport', 'PaperlessBilling',
        'SeniorCitizen', 'Partner', 'Dependents', 'gender', 'PhoneService', 'StreamingTV']
fig, axes = plt.subplots(3, 4, figsize=(18, 11))
for ax, c in zip(axes.ravel(), show):
    t = df.groupby(c)['Churn'].apply(lambda s: (s == 'Yes').mean()).sort_values(ascending=False)
    n = df[c].value_counts()[t.index]
    ax.bar(range(len(t)), t.values, color=sns.color_palette('rocket_r', len(t)))
    ax.axhline(rate, color='k', ls='--', lw=1)
    ax.set_xticks(range(len(t)), [f'{k}\n(n={n[k]})' for k in t.index], fontsize=8)
    ax.set_title(f'Churn rate by {c}'); ax.set_ylim(0, 0.5)
    for i, v in enumerate(t.values): ax.text(i, v + 0.01, f'{v:.0%}', ha='center', fontsize=8)
plt.tight_layout(); plt.savefig(FIG + 'churn_rate_by_category.png'); plt.show()

# **Insight 3: contract and services.** The dashed line is the overall rate (26.5%).
# - **Contract** is the strongest single signal: month-to-month ≈ 43% churn vs one-year ≈ 11% and two-year ≈ 3%.
# - **Fibre optic** internet ≈ 42% churn (vs DSL ≈ 19%, no internet ≈ 7%), even though fibre is the premium product: a sign of price or service-quality dissatisfaction.
# - **Electronic check** payers ≈ 45% churn; automatic payment methods ≈ 15–17%.
# - Customers **without online security or tech support** churn about 2.5× more than those with them.
# - **Senior citizens** (≈ 42%), customers **without a partner or dependents**, and **paperless billing** users churn more.
# - **Gender** and **phone service** show almost no difference, so they carry little information.

# In[9]:

df['tenure_band'] = pd.cut(df['tenure'], [-1, 12, 24, 48, 72], labels=['0-12', '13-24', '25-48', '49-72'])
pv = df.pivot_table(index='tenure_band', columns='Contract', values='Churn', aggfunc=lambda s: (s == 'Yes').mean())
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.8))
sns.heatmap(pv, annot=True, fmt='.0%', cmap='Reds', ax=a1); a1.set_title('Churn rate: tenure band × contract')
sns.scatterplot(data=df.sample(2500, random_state=SEED), x='tenure', y='MonthlyCharges', hue='Churn', alpha=0.5, s=14, ax=a2)
a2.set_title('Tenure vs monthly charges (2,500-customer sample)')
plt.tight_layout(); plt.savefig(FIG + 'tenure_contract.png'); plt.show()
df = df.drop(columns='tenure_band')

# **Insight 4: interaction.** New month-to-month customers (0–12 months) churn at ≈ 51%, while long-tenure two-year customers almost never leave. The scatter shows churners clustered at **low tenure and high monthly charges** (top-left). Contract and tenure overlap (long contracts go with long tenure), so some features are correlated.

# In[10]:

enc = pd.get_dummies(df, drop_first=True, dtype=float)
corr = enc.corr()['Churn_Yes'].drop('Churn_Yes').sort_values()
fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={'width_ratios': [1.3, 1]})
corr.plot.barh(ax=a1, color=np.where(corr > 0, 'tab:red', 'tab:blue')); a1.set_title('Correlation of each (one-hot) feature with Churn')
a1.tick_params(axis='y', labelsize=7)
sns.heatmap(df[num_cols].corr(), annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1, ax=a2)
a2.set_title('Numeric feature correlation')
plt.tight_layout(); plt.savefig(FIG + 'correlations.png'); plt.show()

# **Insight 5: correlation.** Positively linked with churn: month-to-month contract (via the absence of one/two-year dummies), fibre optic, electronic check, no online security / tech support. Negatively linked: tenure, two-year contract, no internet service. `tenure` and `TotalCharges` are strongly correlated (r ≈ 0.83), which matters for Logistic Regression coefficients (multicollinearity makes individual coefficients unstable, though predictions are fine) and is handled with L2 regularisation. Correlation only captures linear, one-at-a-time effects, so it is a guide, not a feature-selection rule.

# ## Phase 3: Preprocessing and feature engineering
# Steps, and why each is needed:
# 
# | Step | Applied to | Why |
# |---|---|---|
# | Fix `TotalCharges` (blank → 0) | 11 rows | new customers with no bill yet (done in Phase 1) |
# | Drop `customerID` | – | unique identifier, would only let models memorise |
# | Target `Churn` → 1/0 | target | scikit-learn needs a numeric label; 1 = churn is the positive class |
# | Stratified 80/20 train/test split | all | keeps the 26.5% churn rate in both sets; the test set is untouched until final evaluation |
# | Feature engineering (below) | train + test via pipeline | adds domain information |
# | `StandardScaler` | numeric | KNN uses Euclidean distance and LR uses regularised gradient-based fitting, so features must be on the same scale. RF is scale-invariant but this does no harm |
# | `OneHotEncoder(handle_unknown='ignore')` | categorical | the categories have no order; label-encoding (0,1,2) would invent a false distance for KNN and a false linear order for LR |
# 
# All transformations sit **inside a scikit-learn `Pipeline`**, so the scaler and encoder are fitted on the training folds only. This prevents **data leakage** during cross-validation and testing.

# In[11]:

y = (df['Churn'] == 'Yes').astype(int)
X = df.drop(columns='Churn')
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
print('Train:', X_train.shape, f'churn rate {y_train.mean():.3f}')
print('Test :', X_test.shape, f'churn rate {y_test.mean():.3f}')

# **Engineered features** (computed row by row, so they cannot leak information between rows):
# - `num_services`: how many of the 8 optional services the customer has (phone, multiple lines, security, backup, protection, support, TV, movies). Customers with more services are more "locked in".
# - `avg_monthly_spend` = TotalCharges / max(tenure, 1): the real average bill; its gap from `MonthlyCharges` shows recent price changes.
# - `is_new_customer` = tenure ≤ 12 months: EDA showed churn is concentrated in year one.

# In[12]:

SERVICES = ['PhoneService', 'MultipleLines', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
            'TechSupport', 'StreamingTV', 'StreamingMovies']

def add_features(d):
    d = d.copy()
    d['num_services'] = (d[SERVICES] == 'Yes').sum(axis=1)
    d['avg_monthly_spend'] = d['TotalCharges'] / d['tenure'].clip(lower=1)
    d['is_new_customer'] = (d['tenure'] <= 12).map({True: 'Yes', False: 'No'})
    return d

NUM = num_cols + ['num_services', 'avg_monthly_spend']
CAT = cat_cols + ['is_new_customer']

def make_pipeline(model, engineered=True):
    nums, cats = (NUM, CAT) if engineered else (num_cols, cat_cols)
    pre = ColumnTransformer([('num', StandardScaler(), nums),
                             ('cat', OneHotEncoder(handle_unknown='ignore'), cats)])
    steps = ([('features', FunctionTransformer(add_features))] if engineered else []) + [('pre', pre), ('model', model)]
    return Pipeline(steps)

demo = make_pipeline(LogisticRegression()).fit(X_train, y_train)
names = demo.named_steps['pre'].get_feature_names_out()
print('Model input dimension after encoding:', len(names))
add_features(X_train)[['tenure', 'TotalCharges', 'num_services', 'avg_monthly_spend', 'is_new_customer']].head()

# In[13]:

# Does feature engineering help? 5-fold stratified CV on the TRAINING set only (test set untouched)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
base_models = {'KNN': KNeighborsClassifier(), 'LR': LogisticRegression(max_iter=2000), 'RF': RandomForestClassifier(random_state=SEED)}
rows = []
for name, m in base_models.items():
    for eng in [False, True]:
        s = cross_validate(make_pipeline(m, eng), X_train, y_train, cv=cv, scoring=['f1', 'roc_auc'])
        rows.append([name, 'original 19' if not eng else '+ engineered', s['test_f1'].mean(), s['test_roc_auc'].mean()])
fe = pd.DataFrame(rows, columns=['model', 'features', 'CV F1', 'CV ROC-AUC']).round(4)
fe.pivot(index='model', columns='features', values=['CV F1', 'CV ROC-AUC'])

# The engineered features are kept for all later experiments when they help or are neutral in cross-validation (the table above is the evidence; small changes of ±0.005 are within fold-to-fold noise). They are also easy to explain to the business.

# ## Evaluation protocol (used by both experimental settings)
# - **Primary metric: F1 score of the churn class.** F1 = 2·P·R / (P + R) balances **precision** (of the customers we flag, how many really churn; wasted retention offers) and **recall** (of the real churners, how many we catch; lost customers). It ignores the large number of easy true negatives, so it is not inflated by the imbalance.
# - **Also reported:** recall (missing a churner usually costs more than an unneeded discount), precision, **ROC-AUC** (threshold-free ranking quality), PR-AUC (average precision, more informative than ROC-AUC under imbalance) and accuracy (for completeness only).
# - Model selection uses **5-fold stratified cross-validation on the training set**. The **test set (1,409 customers) is used once** per final model.

# In[14]:

def evaluate(pipe, name, setting):
    pred = pipe.predict(X_test); prob = pipe.predict_proba(X_test)[:, 1]
    return {'setting': setting, 'model': name,
            'accuracy': accuracy_score(y_test, pred), 'precision': precision_score(y_test, pred),
            'recall': recall_score(y_test, pred), 'f1': f1_score(y_test, pred),
            'roc_auc': roc_auc_score(y_test, prob), 'pr_auc': average_precision_score(y_test, prob)}
results = []
fitted = {}

# ## Phase 4: Experimental setting A, default hyperparameters
# Each algorithm with scikit-learn's defaults: KNN `n_neighbors=5, weights='uniform'`; LR `C=1.0` (L2), no class weights; RF `n_estimators=100, max_depth=None, min_samples_leaf=1`. This is the baseline that tuning must beat.

# In[15]:

cv_rows = []
for name, m in base_models.items():
    pipe = make_pipeline(m)
    s = cross_validate(pipe, X_train, y_train, cv=cv, scoring=['f1', 'recall', 'roc_auc'], return_train_score=True)
    cv_rows.append([name, s['train_f1'].mean(), s['test_f1'].mean(), s['test_f1'].std(), s['test_recall'].mean(), s['test_roc_auc'].mean()])
    pipe.fit(X_train, y_train); fitted[('A', name)] = pipe
    results.append(evaluate(pipe, name, 'A: default'))
cvA = pd.DataFrame(cv_rows, columns=['model', 'train F1', 'CV F1', 'CV F1 std', 'CV recall', 'CV ROC-AUC']).round(4)
cvA

# The **train vs CV F1 gap** diagnoses over-fitting: default Random Forest grows every tree to full depth, so it scores almost perfectly on training data but much lower in CV (high variance). Default KNN with k = 5 also over-fits slightly; Logistic Regression has the smallest gap (a simple, high-bias, low-variance model).

# ## Phase 5: Experimental setting B, hyperparameter tuning
# `GridSearchCV` tries every combination in a grid with 5-fold stratified CV on the training set, scoring by **F1**, then refits the best combination on the whole training set.
# 
# | Model | Hyperparameter | Values | Meaning |
# |---|---|---|---|
# | KNN | `n_neighbors` | 3 … 51 | small k = flexible (low bias, high variance); large k = smoother |
# | KNN | `weights` | uniform, distance | closer neighbours count more with `distance` |
# | KNN | `p` | 1, 2 | Manhattan or Euclidean distance |
# | LR | `C` | 0.01 … 100 | inverse regularisation strength (small C = stronger L2 penalty) |
# | LR | `class_weight` | None, balanced | balanced up-weights churners by ≈ 2.8× in the loss |
# | RF | `n_estimators` | 100, 300 | number of trees (more = more stable average) |
# | RF | `max_depth` | 4, 8, 12, None | limits tree complexity (controls over-fitting) |
# | RF | `min_samples_leaf` | 1, 5 | minimum customers per leaf (smoother trees) |
# | RF | `max_features` | sqrt, 0.5 | features tried per split (de-correlates trees) |
# | RF | `class_weight` | None, balanced | as for LR |

# In[16]:

grids = {
    'KNN': {'model__n_neighbors': [3, 5, 9, 15, 25, 35, 51], 'model__weights': ['uniform', 'distance'], 'model__p': [1, 2]},
    'LR':  {'model__C': [0.01, 0.1, 1, 10, 100], 'model__class_weight': [None, 'balanced']},
    'RF':  {'model__n_estimators': [100, 300], 'model__max_depth': [4, 8, 12, None], 'model__min_samples_leaf': [1, 5],
            'model__max_features': ['sqrt', 0.5], 'model__class_weight': [None, 'balanced']},
}
searches, best_rows = {}, []
for name, m in base_models.items():
    gs = GridSearchCV(make_pipeline(m), grids[name], scoring='f1', cv=cv, n_jobs=-1, return_train_score=True)
    gs.fit(X_train, y_train)
    searches[name] = gs; fitted[('B', name)] = gs.best_estimator_
    results.append(evaluate(gs.best_estimator_, name, 'B: tuned'))
    i = gs.best_index_
    best_rows.append([name, len(gs.cv_results_['params']), {k.replace('model__', ''): v for k, v in gs.best_params_.items()},
                      gs.cv_results_['mean_train_score'][i], gs.best_score_])
pd.set_option('display.max_colwidth', 120)
pd.DataFrame(best_rows, columns=['model', 'combinations tried', 'best hyperparameters', 'train F1', 'CV F1']).round(4)

# In[17]:

fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
r = pd.DataFrame(searches['KNN'].cv_results_)
for (w, p), g in r.groupby(['param_model__weights', 'param_model__p']):
    axes[0].plot(g['param_model__n_neighbors'], g['mean_test_score'], 'o-', label=f'{w}, p={p}')
axes[0].set(title='KNN: CV F1 vs k', xlabel='n_neighbors (k)', ylabel='mean CV F1'); axes[0].legend(fontsize=8)
r = pd.DataFrame(searches['LR'].cv_results_)
r['cw'] = [str(v) for v in searches['LR'].cv_results_['param_model__class_weight']]
for cw, g in r.groupby('cw'):
    axes[1].semilogx(g['param_model__C'].astype(float), g['mean_test_score'], 'o-', label=f'class_weight={cw}')
axes[1].set(title='LR: CV F1 vs C', xlabel='C (log scale)'); axes[1].legend(fontsize=8)
r = pd.DataFrame(searches['RF'].cv_results_)
r['depth'] = [str(v) for v in searches['RF'].cv_results_['param_model__max_depth']]
r['cw'] = [str(v) for v in searches['RF'].cv_results_['param_model__class_weight']]
sns.barplot(data=r, x='depth', y='mean_test_score', hue='cw', ax=axes[2], errorbar=None,
            order=['4', '8', '12', 'None'])
axes[2].set(title='RF: CV F1 by max_depth (mean over other params)', xlabel='max_depth', ylabel='mean CV F1', ylim=(0.5, 0.66)); axes[2].legend(title='class_weight', fontsize=8)
plt.tight_layout(); plt.savefig(FIG + 'tuning_curves.png'); plt.show()

# **Reading the tuning curves.** KNN improves as k grows from 3 (noisy, over-fitted) and flattens out for larger k (smoother boundary, lower variance). For LR and RF, `class_weight='balanced'` gives a clear jump in F1: it moves the decision boundary so more churners are caught (higher recall) at some cost in precision. For RF the best setting keeps full-depth trees but requires at least 5 customers per leaf (`min_samples_leaf=5`) and averages 300 trees: this smooths each tree so it can no longer memorise single customers (train F1 falls from 0.997 to about 0.75 while CV F1 rises). Tuned LR picks the strongest regularisation tried (C = 0.01), and tuned KNN picks k = 25 with Manhattan distance.

# ## Phase 6: Model comparison

# In[18]:

res = pd.DataFrame(results).set_index(['setting', 'model']).round(4)
res.to_csv('results_test_set.csv')
res

# In[19]:

fig, ax = plt.subplots(figsize=(12, 4.5))
m = res.reset_index().melt(id_vars=['setting', 'model'], value_vars=['accuracy', 'precision', 'recall', 'f1', 'roc_auc'])
m['run'] = m['model'] + ' (' + m['setting'].str[0] + ')'
sns.barplot(data=m, x='variable', y='value', hue='run', ax=ax,
            hue_order=['KNN (A)', 'KNN (B)', 'LR (A)', 'LR (B)', 'RF (A)', 'RF (B)'],
            palette=['#9ecae1', '#3182bd', '#a1d99b', '#31a354', '#fdae6b', '#e6550d'])
ax.set(ylim=(0.4, 0.9), title='Test-set metrics: default (A) vs tuned (B)', xlabel='', ylabel='score')
ax.legend(ncol=6, fontsize=8, loc='upper center')
plt.tight_layout(); plt.savefig(FIG + 'metrics_comparison.png'); plt.show()

# In[20]:

fig, axes = plt.subplots(2, 3, figsize=(14, 8.5))
for i, s in enumerate(['A', 'B']):
    for j, name in enumerate(['KNN', 'LR', 'RF']):
        ConfusionMatrixDisplay.from_estimator(fitted[(s, name)], X_test, y_test, display_labels=['Stay', 'Churn'],
                                              cmap='Blues', colorbar=False, ax=axes[i, j])
        axes[i, j].set_title(f'{name}, setting {s}')
plt.tight_layout(); plt.savefig(FIG + 'confusion_matrices.png'); plt.show()

# In[21]:

from sklearn.metrics import roc_curve, precision_recall_curve
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.5))
for name, c in zip(['KNN', 'LR', 'RF'], ['tab:blue', 'tab:green', 'tab:orange']):
    for s, ls in [('A', ':'), ('B', '-')]:
        p = fitted[(s, name)].predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, p); pr, rc, _ = precision_recall_curve(y_test, p)
        a1.plot(fpr, tpr, color=c, ls=ls, label=f'{name} ({s}) AUC={roc_auc_score(y_test, p):.3f}')
        a2.plot(rc, pr, color=c, ls=ls, label=f'{name} ({s}) AP={average_precision_score(y_test, p):.3f}')
a1.plot([0, 1], [0, 1], 'k--', lw=0.8); a1.set(title='ROC curves (dotted = default, solid = tuned)', xlabel='false positive rate', ylabel='true positive rate (recall)'); a1.legend(fontsize=8)
a2.axhline(y_test.mean(), color='k', ls='--', lw=0.8, label='no-skill'); a2.set(title='Precision-recall curves', xlabel='recall', ylabel='precision'); a2.legend(fontsize=8)
plt.tight_layout(); plt.savefig(FIG + 'roc_pr.png'); plt.show()

# In[22]:

best_name = res.xs('B: tuned')['f1'].idxmax()
best = fitted[('B', best_name)]
print('Best tuned model by test F1:', best_name, '\n')
print(classification_report(y_test, best.predict(X_test), target_names=['Stay', 'Churn'], digits=3))

# ### Decision threshold
# Classifiers output a probability; the default rule flags churn when p ≥ 0.5. Moving the threshold trades precision against recall. The threshold below is chosen on **out-of-fold predictions from the training set** (not the test set), then reported on the test set.

# In[23]:

from sklearn.model_selection import cross_val_predict
oof = cross_val_predict(best, X_train, y_train, cv=cv, method='predict_proba')[:, 1]
ths = np.round(np.arange(0.2, 0.81, 0.05), 2)
tab = pd.DataFrame({'threshold': ths,
                    'CV precision': [precision_score(y_train, oof >= t) for t in ths],
                    'CV recall': [recall_score(y_train, oof >= t) for t in ths],
                    'CV F1': [f1_score(y_train, oof >= t) for t in ths]}).round(3)
t_star = tab.loc[tab['CV F1'].idxmax(), 'threshold']
pt = best.predict_proba(X_test)[:, 1]
print(f'Threshold maximising CV F1: {t_star}')
print(f'Test at t={t_star}: precision {precision_score(y_test, pt >= t_star):.3f}, recall {recall_score(y_test, pt >= t_star):.3f}, F1 {f1_score(y_test, pt >= t_star):.3f}')
tab

# ### What drives the predictions?

# In[24]:

rf = fitted[('B', 'RF')]; lr = fitted[('B', 'LR')]
fn = rf.named_steps['pre'].get_feature_names_out()
clean = lambda s: s.replace('num__', '').replace('cat__', '')
imp = pd.Series(rf.named_steps['model'].feature_importances_, index=[clean(f) for f in fn]).sort_values(ascending=False)[:15]
coef = pd.Series(lr.named_steps['model'].coef_[0], index=[clean(f) for f in lr.named_steps['pre'].get_feature_names_out()])
coef = coef.reindex(coef.abs().sort_values(ascending=False).index)[:15]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5.5))
imp[::-1].plot.barh(ax=a1, color='tab:orange'); a1.set_title('Tuned RF: top 15 impurity importances')
coef[::-1].plot.barh(ax=a2, color=np.where(coef[::-1] > 0, 'tab:red', 'tab:blue'))
a2.set_title('Tuned LR: 15 largest coefficients (red = raises churn odds)'); a2.axvline(0, color='k', lw=0.8)
plt.tight_layout(); plt.savefig(FIG + 'feature_importance.png'); plt.show()
print('LR odds ratios (exp(coef)) for the top 5:'); print(np.exp(coef[:5]).round(2))

# Both models agree with the EDA: **tenure, contract type, monthly/total charges, fibre-optic internet, electronic-check payment, and lack of tech support / online security** drive churn. In LR, a coefficient β means a one-unit increase in that (scaled or one-hot) feature multiplies the **odds** of churn by e^β. RF impurity importance is biased towards continuous features with many split points, so the two views are complementary.

# ## Phase 7: Fairness checks (supports Task 3, AI ethics)
# The protected or sensitive attributes in the data are `gender` and `SeniorCitizen` (age), with `Partner`/`Dependents` as family-status proxies. For the best tuned model I compare, per group, the **flag rate** (share predicted to churn), **recall** (equal opportunity: are churners in each group caught equally?) and **false-positive rate**.

# In[25]:

pred = best.predict(X_test)
rows = []
for col in ['gender', 'SeniorCitizen', 'Partner', 'Dependents']:
    for v in sorted(X_test[col].unique()):
        mk = (X_test[col] == v).values; yt, yp = y_test.values[mk], pred[mk]
        tn, fp, fn_, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
        rows.append([col, v, mk.sum(), yt.mean(), yp.mean(), tp / (tp + fn_), fp / (fp + tn), tp / max(tp + fp, 1)])
fair = pd.DataFrame(rows, columns=['attribute', 'group', 'n', 'actual churn rate', 'flag rate', 'recall', 'FPR', 'precision']).round(3)
fair

# In[26]:

# Sensitivity test: does removing gender change performance? (fairness through unawareness)
from sklearn.base import clone
X_tr_ng, X_te_ng = X_train.drop(columns='gender'), X_test.drop(columns='gender')
CAT_bak = CAT.copy(); CAT.remove('gender')
p_ng = make_pipeline(clone(best.named_steps['model'])).fit(X_tr_ng, y_train)
print(f'Best model without gender: test F1 {f1_score(y_test, p_ng.predict(X_te_ng)):.4f} vs with gender {f1_score(y_test, pred):.4f}')
CAT[:] = CAT_bak

# **Reading the fairness table.** Gender groups are treated very similarly (similar flag rate, recall and FPR), and dropping `gender` barely changes F1, so it can be removed without loss (data minimisation, GDPR Art. 5(1)(c)). Senior citizens are flagged far more often and have a higher false-positive rate. This mostly reflects their genuinely higher churn rate (≈ 42% vs 24%), but it means seniors would receive more retention contacts, so the business should check that outreach to them is helpful and not pressuring. These numbers feed the ethics and post-deployment sections of the report.

# In[27]:

summary = {'results': res.reset_index().to_dict(orient='records'),
           'best_params': {r[0]: {k: str(v) for k, v in r[2].items()} for r in best_rows},
           'cv_best_f1': {r[0]: float(r[4]) for r in best_rows},
           'threshold': float(t_star), 'best_model': best_name,
           'feature_eng': fe.to_dict(orient='records'), 'cvA': cvA.to_dict(orient='records'),
           'fairness': fair.to_dict(orient='records')}
json.dump(summary, open('results_summary.json', 'w'), indent=1, default=str)
print('Saved results_summary.json, results_test_set.csv and figures/*.png')


```
