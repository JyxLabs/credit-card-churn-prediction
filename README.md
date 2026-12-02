# Credit Card Customer Churn Prediction

A leak-free machine learning pipeline comparing **Random Forest** (non-linear tree ensemble) and **Logistic Regression** (interpretable linear baseline) to predict credit card customer attrition on 10,127 banking records across 31 engineered features.

**Period:** Sep 2026 - Oct 2026  
**Stack:** Python, Scikit-Learn, Pandas, NumPy, Statsmodels, Imbalanced-Learn, Matplotlib, Seaborn

---

## Business Problem

Acquiring a new credit card customer typically costs 5x to 10x more than retaining an existing one. Because churners represent a minority of the portfolio (16.07% vs 83.93% retained), accuracy alone hides false alarms and missed churners. This project builds a leak-free modeling workflow that balances predictive performance with directional interpretability:

1. Prevents data leakage across all preprocessing, outlier clipping, scaling, and resampling steps.
2. Resolves exact multicollinearity among credit features before fitting linear models.
3. Compares **Random Forest** vs **Logistic Regression** across 6 evaluation metrics, Odds Ratio interpretability, and banking retention cost impact.

---

## Dataset & Preprocessing Pipeline

- **Source:** [Credit Card Customers (BankChurners.csv)](https://www.kaggle.com/datasets/sakshigoyal7/credit-card-customers)
- **Size:** 10,127 rows (8,500 retained / 83.93%, 1,627 churned / 16.07%), 0 formal NaNs, 0 duplicate rows.
- **Leak-Free Workflow:**
  1. **Identifier Removal:** Dropped `CLIENTNUM` and pre-computed leakage columns. Retained `Unknown` demographic labels as valid informative categories.
  2. **Stratified Split (80/20):** Split into 8,101 training rows and 2,026 unseen test rows before any statistical estimation.
  3. **Multicollinearity Audit (VIF < 10):** Detected infinite VIF on `Credit_Limit`, `Total_Revolving_Bal`, and `Avg_Open_To_Buy`. Algebraic verification confirmed `Avg_Open_To_Buy = Credit_Limit - Total_Revolving_Bal` (max absolute difference `5.68e-14`, machine precision zero). Removing `Avg_Open_To_Buy` reduced maximum VIF across the remaining 13 numeric features to `3.25`.
  4. **Outlier Mitigation (IQR Winsorizing):** Clipped extreme values using Tukey fences (`Q1 - 1.5 * IQR`, `Q3 + 1.5 * IQR`) fitted strictly on training data and applied to test data without dropping observations.
  5. **Feature Transformation:** Applied `StandardScaler` to 13 numeric features and `OneHotEncoder(drop='first')` to 5 categorical features, producing **31 model-ready features**.
  6. **Class Imbalance (SMOTE):** Applied SMOTE exclusively on training data (balancing 6,799 vs 6,799) while keeping the 2,026 test records untouched.

---

## Model Comparison (Unseen Test Set, n = 2,026)

| Metric | Random Forest | Logistic Regression | Difference (RF vs LR) |
| :--- | :---: | :---: | :---: |
| **Test Accuracy** | **95.06%** | 87.27% | +7.79% |
| **Precision (Churn)** | **87.63%** | 57.08% | +30.55% |
| **Recall (Churn)** | 80.62% | **83.08%** | -2.46% |
| **F1-Score (Churn)** | **83.97%** | 67.67% | +16.30% |
| **Macro F1** | **90.53%** | 79.87% | +10.66% |
| **ROC-AUC** | **0.9829** | 0.9355 | +0.0474 |
| **PR-AUC** | **0.9245** | 0.7662 | +0.1583 |
| **False Alarms (FP)** | **37** | 203 | -166 (-81.77%) |
| **Missed Churn (FN)** | 63 | **55** | +8 |

### Metric Comparison
![Random Forest vs Logistic Regression](./assets/model_comparison.png)

### Confusion Matrices
![Confusion Matrices](./assets/confusion_matrices.png)

### ROC-AUC & Precision-Recall Curves
![ROC and PR Curves](./assets/roc_pr_curves.png)

---

## Model Interpretability: Feature Importance & Logistic Regression Odds Ratios

Random Forest provides higher predictive precision by capturing non-linear interactions, while Logistic Regression provides explicit directional effects via **Log-Odds (`Beta`)** and **Odds Ratios (`exp(Beta)`)**. Because numeric features are standardized (`StandardScaler`), each numeric Odds Ratio measures the multiplicative change in churn odds for a **+1 standard deviation increase** in that feature, holding all other features constant.

![Feature Importance and Logistic Regression Log-Odds](./assets/feature_importance_and_odds.png)

### Top 5 Churn Risk Drivers (Logistic Regression, Odds Ratio > 1)

| Feature | Log-Odds (Beta) | Odds Ratio | Business Interpretation |
| :--- | :---: | :---: | :--- |
| `Total_Trans_Amt` | `+2.5199` | `12.43x` | Holding transaction count (`Total_Trans_Ct`) constant, a +1 SD increase in total spending implies fewer, larger lump-sum transactions (less habitual everyday usage), which strongly correlates with churn risk. |
| `Months_Inactive_12_mon` | `+0.7057` | `2.03x` | Each +1 SD increase in inactive months over the past year roughly doubles the odds of churn. |
| `Card_Category_Gold` | `+0.6743` | `1.96x` | Compared to the baseline `Blue` card tier, `Gold` cardholders show nearly double the churn odds, signaling higher sensitivity to annual fees or competing rewards. |
| `Contacts_Count_12_mon` | `+0.6486` | `1.91x` | Each +1 SD increase in customer service contacts nearly doubles churn odds, acting as a direct friction and complaint indicator. |
| `Education_Level_Post-Graduate` | `+0.3259` | `1.39x` | Relative to the baseline education group, post-graduate customers exhibit moderately higher churn propensity (+39% odds). |

### Top 5 Retention / Loyalty Protectors (Logistic Regression, Odds Ratio < 1)

| Feature | Log-Odds (Beta) | Odds Ratio | Business Interpretation |
| :--- | :---: | :---: | :--- |
| `Total_Trans_Ct` | `-4.1513` | `0.02x` | Strongest retention signal (also #1 in Random Forest Gini Importance at `0.200`). Higher transaction frequency reduces churn odds by ~98% per +1 SD increase, showing that habitual daily card use anchors loyalty. |
| `Gender_M` | `-1.0577` | `0.35x` | Male cardholders in this portfolio show ~65% lower churn odds than female cardholders when controlling for transaction behavior. |
| `Income_Category_$40K - $60K` | `-0.8393` | `0.43x` | Mid-income cardholders ($40K - $60K) have ~57% lower churn odds compared to the baseline `$120K+` segment. |
| `Total_Ct_Chng_Q4_Q1` | `-0.7406` | `0.48x` | Growing transaction frequency from Q1 to Q4 cuts churn odds by more than half (~52% reduction per +1 SD). Conversely, a sharp quarterly drop is a primary early-warning trigger. |
| `Income_Category_Unknown` | `-0.6585` | `0.52x` | Customers with undisclosed income (`Unknown`) show ~48% lower churn odds than the `$120K+` baseline, confirming that retaining `Unknown` as an informative category preserved signal rather than noise. |

---

## Cost-Sensitive Banking Impact

Assuming asymmetric banking costs of **USD 50 per retention campaign false alarm (FP)** and **USD 500 per missed churner (FN)** on the 2,026-customer test set:

| Model | FP ($50) | FP Cost | FN ($500) | FN Cost | Total Risk Cost |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **37** | **USD 1,850** | 63 | USD 31,500 | **USD 33,350** |
| **Logistic Regression** | 203 | USD 10,150 | **55** | **USD 27,500** | USD 37,650 |

- **False Alarm Reduction:** Random Forest cuts false alarms by **81.77%** (37 vs 203 FPs), saving **USD 8,300** in direct wasted retention outreach on the test sample alone.
- **Net Financial Advantage:** Even after accounting for 8 additional missed churners at the default `0.50` threshold, Random Forest reduces total risk cost by **USD 4,300** compared to Logistic Regression (USD 33,350 vs USD 37,650). Because Random Forest dominates the ROC curve (`0.9829` vs `0.9355`), lowering its decision threshold slightly below `0.50` in production can recover additional churners while preserving high precision.

---

## Repository Structure

```text
credit-card-churn-prediction/
├── assets/
│   ├── confusion_matrices.png
│   ├── feature_importance_and_odds.png
│   ├── model_comparison.png
│   └── roc_pr_curves.png
├── notebooks/
│   └── credit_card_churn_modeling.ipynb
├── .gitignore
├── README.md
└── requirements.txt
```

---

## How to Run

1. Download `BankChurners.csv` from [Kaggle](https://www.kaggle.com/datasets/sakshigoyal7/credit-card-customers) and place it in `data/BankChurners.csv`.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Open and run `notebooks/credit_card_churn_modeling.ipynb`.
