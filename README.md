# credit-risk-modeling-verizon
Predicting customer default risk for Verizon device financing using machine learning and business-driven threshold optimization

# Verizon Default Risk Modeling

## Project Overview
This project builds a predictive model to identify customers who are likely to default on Verizon device financing (90+ days delinquent).

The goal is to support real-time credit decisions by balancing default risk and business profitability.

---

## Business Problem
Verizon needs to decide whether to approve or reject device financing applications.

Key challenge:
- Approving risky customers leads to financial loss
- Rejecting good customers reduces revenue

---

## Data
The dataset includes ~12,000 approved applications with:

- FICO score
- Device cost
- Down payment
- Borrower age
- Payment type
- Default label (90+ delinquency)

---

## Feature Engineering
- Loan-to-Value (LTV) ratio
- Down payment ratio
- Time features (month, year)
- One-hot encoding for categorical variables

---

## Modeling
Models tested:
- Logistic Regression
- Weighted Logistic Regression
- HistGradientBoosting
- XGBoost (best model)

Key approach:
- Focus on **recall** to minimize missed defaults
- Use **threshold tuning** instead of default 0.5

---

## Results
- ROC-AUC: ~0.56–0.59
- XGBoost achieved near-perfect recall at optimized threshold
- Trade-off: lower precision but better risk control

---

## Business Impact
- Model enables real-time credit scoring
- Reduces risk of approving high-risk customers
- Threshold can be adjusted based on business goals

---

## Limitations
- Only approved applicants → selection bias
- Limited feature set (no behavioral data)
- Synthetic-like dataset

---

## Future Improvements
- Add customer payment history
- Include income / affordability features
- Incorporate rejected applications
- Improve model performance (AUC → 0.65+)

---

## Tech Stack
Python, Scikit-learn, XGBoost, Pandas, Matplotlib

---

## Files
- `Verizon_EDA.ipynb` → full analysis and modeling
- `images/` → visualizations
