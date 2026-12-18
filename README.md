# Credit Default Risk Analysis

### A Machine Learning Approach to Predicting Customer Credit Delinquency

## Project Overview

This project applies data analysis and machine learning techniques to assess customer credit risk and identify patterns associated with serious credit delinquency.

Using the Give Me Some Credit dataset, the project explores customer financial characteristics, examines repayment behaviour, and develops predictive models to estimate whether a customer is likely to experience serious delinquency within two years.

Two classification algorithms were implemented and compared:
- Logistic Regression
- Random Forest

## Project Objectives

- Explore and understand customer credit data.
- Identify patterns associated with credit delinquency.
- Clean and prepare data for machine learning.
- Develop predictive credit risk models.
- Compare model performance using classification metrics.
- Identify influential variables associated with model predictions.

## Dataset

**Dataset:** Give Me Some Credit  
**Source:** OpenML  
**Original records:** 150,000  
**Variables:** 11 (10 predictors and 1 target variable).

The target variable is `SeriousDlqin2yrs`:

- `0`: No serious delinquency within two years.
- `1`: Serious delinquency within two years.

### Main Features

- RevolvingUtilizationOfUnsecuredLines
- age
- NumberOfTime30-59DaysPastDueNotWorse
- DebtRatio
- MonthlyIncome
- NumberOfOpenCreditLinesAndLoans
- NumberOfTimes90DaysLate
- NumberRealEstateLoansOrLines
- NumberOfTime60-89DaysPastDueNotWorse
- NumberOfDependents

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Spyder 6

## Project Workflow

1. Dataset exploration and inspection.
2. Exploratory Data Analysis (EDA).
3. Data cleaning and preprocessing.
4. Logistic Regression model development.
5. Random Forest model development.
6. Model comparison and evaluation.
7. Feature importance analysis.

## Data Preprocessing

The following preprocessing operations were performed:

- Removal of duplicate records.
- Handling missing values using median imputation.
- Treatment of unusual values in repayment-history variables.
- Stratified training and testing split (80:20).
- Feature standardisation for Logistic Regression.
- Class weighting to address class imbalance.

## Model Performance

The models were evaluated using accuracy, precision, recall, F1 score, and ROC-AUC.

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 84.43% | 92.46% |
| Precision | 24.35% | 42.91% |
| Recall | 62.84% | 37.76% |
| F1 Score | 35.10% | 40.17% |
| ROC-AUC | 81.34% | 84.21% |

### Key Observations

- Random Forest achieved better accuracy, precision, F1 score, and ROC-AUC.
- Logistic Regression achieved higher recall, identifying a larger proportion of actual delinquent customers.
- The results demonstrate the importance of considering multiple evaluation metrics when assessing credit risk models.

## Feature Importance

The Random Forest model identified the following as its most influential features:

1. RevolvingUtilizationOfUnsecuredLines — 27.54%
2. DebtRatio — 14.09%
3. Age — 11.78%
4. MonthlyIncome — 11.52%

These scores represent model-based feature importance, not causal relationships.

## Repository Structure

```text
credit-default-risk-analysis/
│
├── data/
│   └── README.md
│
├── analysis/
│   ├── 01_dataset_exploration.py
│   ├── 02_exploratory_data_analysis.py
│   ├── 03_data_preprocessing.py
│   ├── 04_model_training.py
│   ├── 05_random_forest.py
│   └── 06_model_comparison.py
│
├── visualizations/
│   ├── model_comparison.png
│   └── random_forest_feature_importance.png
│
├── reports/
│   ├── model_comparison.csv
│   └── feature_importance.csv
│
├── README.md
└── requirements.txt
```

## Limitations

- The dataset contains imbalanced target classes.
- Some financial observations contain missing and unusual values.
- Extreme debt ratio observations were not capped or removed.
- Feature importance does not establish causation.
- The models have not been validated in a live lending environment.

## Conclusion

This project demonstrates how Python and machine learning can support credit risk analysis.

Random Forest achieved the strongest overall performance across several evaluation metrics, while Logistic Regression demonstrated better recall.

The findings highlight the importance of revolving credit utilisation, debt ratio, age, income, and repayment history in predicting customer credit delinquency.

The models are analytical prototypes and should not be treated as production-ready credit approval systems.

---

**Author:** Samuel Kato  
**Project:** Data Science Portfolio — Project 02  
**Focus:** Data Science, Machine Learning and Financial Analytics
