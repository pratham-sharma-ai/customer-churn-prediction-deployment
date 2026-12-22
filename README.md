# Customer Churn Prediction

End-to-end churn prediction for a telecom provider: EDA, feature engineering, three competing models, threshold tuning for class imbalance, SHAP explainability and a cost-benefit analysis to choose the production model.

## Problem

Retaining a customer costs far less than acquiring a new one. The goal is to identify at-risk customers early, explain why they are at risk, and target retention spend where it pays back.

## Approach

1. **EDA and feature engineering** to understand churn behaviour and build stronger signals
2. **Model development**: Logistic Regression, XGBoost and a TensorFlow neural network
3. **Class imbalance** handled with class weights and threshold tuning
4. **Explainability** with SHAP for stakeholder-ready insights
5. **Cost-benefit analysis** to pick the model on business cost, not accuracy alone

## Dataset

- **Source**: IBM Sample Telco Customer Churn dataset
- **Records**: 7,043 customers
- **Features**: demographics, subscribed services, account information, contract details, payment method

## Key findings from EDA

- Clear class imbalance: 26% churners vs 74% non-churners
- Senior citizens, month-to-month contracts and electronic-check payers churn more

## Feature engineering

- Security bundle (online security + backup + tech support)
- Streaming bundle (TV + movies)
- Average monthly cost
- High-risk customer tagging

## Models

| Model | Precision | Recall | ROC AUC |
|---|---|---|---|
| Logistic Regression (baseline) | 0.52 | 0.79 | 0.8442 |
| **XGBoost (selected)**, tuned with RandomizedSearchCV | 0.53 | 0.77 | 0.8457 |
| TensorFlow Neural Network | 0.53 | 0.75 | 0.8419 |

Thresholds were tuned towards recall of 80% or more, so churners are caught early, with the precision-recall trade-off reviewed against business cost.

## Cost-benefit analysis

| Model | False positive cost | False negative cost | Total cost |
|---|---|---|---|
| Logistic Regression | ₹138,500 | ₹390,000 | ₹528,500 |
| TensorFlow Neural Network | ₹125,000 | ₹460,000 | ₹585,000 |
| **XGBoost (selected)** | ₹128,000 | ₹425,000 | **₹553,000** |

## Why XGBoost

Logistic Regression has a marginally lower total cost. XGBoost was chosen over it because it:

- delivers the highest ROC AUC with a balanced precision-recall trade-off at tuned thresholds
- scales to large, high-volume telecom datasets for real-time scoring
- captures non-linear feature interactions that a linear model misses
- pairs well with SHAP for transparent, per-customer explanations

## Explainability (SHAP)

Contract type, tenure and internet service are the top drivers of churn. SHAP summary plots make the model's decisions explainable to business stakeholders.

## Recommendations

- Prioritise month-to-month customers for retention campaigns
- Focus on fibre-optic internet and electronic-check customers
- Incentivise long-term contracts
- Monitor the model and retrain quarterly as behaviour shifts

## Deployment sketch (not included)

The model can be served through a lightweight Flask REST API, for example:

```bash
python app.py
# POST /predict with a JSON list of customer records
```

This repo contains the analysis notebook only; the API is illustrative.

## Repository structure

```
customer-churn-prediction-deployment/
├── notebooks/
│   └── customer-churn-check.ipynb   # full analysis
├── requirements.txt
└── README.md
```

## Requirements

numpy, pandas, matplotlib, seaborn, scipy, scikit-learn, xgboost, tensorflow, shap, joblib, flask (see requirements.txt)

## Next steps

1. Quarterly retraining
2. Cost-benefit reassessment as churn behaviour changes
3. CRM integration for automated targeting

## Author

**Pratham Sharma**, Product & Strategy Lead, Enterprise AI · SPJIMR (MBA) · IIT Madras · INSEAD
[LinkedIn](https://www.linkedin.com/in/pratham-sharma1) · [Kaggle](https://www.kaggle.com/theprathamsharma1)
