# Fraud Detection — Credit Card Transactions

End-to-end fraud detection pipeline built on 284,807 real credit card transactions from Worldline and the Université Libre de Bruxelles (ULB), published on Kaggle.

## Project Overview

The dataset is highly imbalanced — only 492 fraud cases out of 284,807 transactions (0.17%). This project addresses that challenge through SMOTE oversampling and evaluates three classification models using AUPRC as the primary metric, as recommended by the dataset authors.

## Pipeline

1. **EDA** — class imbalance analysis, amount and time distributions, top discriminating PCA features
2. **Preprocessing** — StandardScaler on Amount and Time, SMOTE applied to training data only
3. **Modeling** — Logistic Regression (baseline), Random Forest, XGBoost
4. **Evaluation** — Precision, Recall, F1, AUC-ROC, AUPRC, confusion matrices, PR and ROC curves

## Results

| Model | Precision | Recall | F1 | AUPRC | Fraud Caught | False Alarms |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.06 | 0.92 | 0.11 | 0.77 | 90 / 98 | 1,458 |
| Random Forest | 0.82 | 0.82 | 0.82 | 0.87 | 80 / 98 | 17 |
| XGBoost | 0.73 | 0.89 | 0.80 | 0.88 | 87 / 98 | 32 |

**XGBoost** achieves the best AUPRC (0.8773) and the best balance between catching fraud and minimizing false alarms.

## Tech Stack

- **Python** — Pandas, Scikit-learn, XGBoost, imbalanced-learn
- **FastAPI** — REST API backend deployed on Render
- **React + Plotly** — Interactive dashboard deployed on Vercel

## Dataset

- Source: [Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- 284,807 transactions, 492 fraud cases (0.17%)
- Features V1–V28 are PCA-transformed for confidentiality

## Live Demo

[nabilmanzo.com/fraud-detection](https://nabilmanzo.com/fraud-detection)