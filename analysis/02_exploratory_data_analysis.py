
# ============================================================
# PROJECT 02: CREDIT DEFAULT RISK ANALYSIS
# Script 02: Exploratory Data Analysis
# ============================================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ------------------------------------------------------------
# 1. LOAD DATASET
# ------------------------------------------------------------

PROJECT_DIR = Path(
    "C:/Users/1/Desktop/DataScience_Portfolio/Project_02_Credit_Default_Risk"
)

DATA_PATH = PROJECT_DIR / "data" / "GiveMeSomeCredit.csv"

df = pd.read_csv(DATA_PATH)

# Convert target variable to integer
df["SeriousDlqin2yrs"] = df["SeriousDlqin2yrs"].astype(int)


# ------------------------------------------------------------
# 2. CALCULATE TARGET DISTRIBUTION
# ------------------------------------------------------------

target_counts = df["SeriousDlqin2yrs"].value_counts().sort_index()

target_percentages = (
    df["SeriousDlqin2yrs"].value_counts(normalize=True).sort_index() * 100
)

print("\nTARGET VARIABLE COUNTS")
print(target_counts)

print("\nTARGET VARIABLE PERCENTAGES")
print(target_percentages)


# ------------------------------------------------------------
# 3. VISUALISE TARGET DISTRIBUTION
# ------------------------------------------------------------

sns.set_theme(style="whitegrid")

plt.figure(figsize=(8, 5))

ax = sns.countplot(
    data=df,
    x="SeriousDlqin2yrs"
)

plt.title("Distribution of Serious Delinquency")
plt.xlabel("Serious Delinquency Within Two Years")
plt.ylabel("Number of Customers")

# Add percentage labels
for container in ax.containers:
    ax.bar_label(container, fmt="%.0f")

plt.tight_layout()
plt.show()



# ------------------------------------------------------------
# 4. AGE AND SERIOUS DELINQUENCY ANALYSIS
# ------------------------------------------------------------

# Create age groups
age_bins = [0, 25, 35, 45, 55, 65, 75, 100]
age_labels = [
    "18-25",
    "26-35",
    "36-45",
    "46-55",
    "56-65",
    "66-75",
    "76+"
]

df["AgeGroup"] = pd.cut(
    df["age"],
    bins=age_bins,
    labels=age_labels,
    include_lowest=True
)

# Calculate delinquency rate for each age group
age_analysis = df.groupby(
    "AgeGroup", observed=False
)["SeriousDlqin2yrs"].mean() * 100

print("\nDELINQUENCY RATE BY AGE GROUP")
print(age_analysis)


# ------------------------------------------------------------
# 5. VISUALISE DELINQUENCY RATE BY AGE GROUP
# ------------------------------------------------------------

plt.figure(figsize=(10, 5))

sns.barplot(
    x=age_analysis.index,
    y=age_analysis.values
)

plt.title("Serious Delinquency Rate by Age Group")
plt.xlabel("Customer Age Group")
plt.ylabel("Delinquency Rate (%)")

plt.tight_layout()
plt.show()




# ------------------------------------------------------------
# 6. CREDIT UTILISATION AND SERIOUS DELINQUENCY
# ------------------------------------------------------------

# Create credit utilisation groups
utilisation_bins = [-0.001, 0.1, 0.3, 0.5, 0.7, 1.0, float("inf")]

utilisation_labels = [
    "0-10%",
    "10-30%",
    "30-50%",
    "50-70%",
    "70-100%",
    "Above 100%"
]

df["UtilisationGroup"] = pd.cut(
    df["RevolvingUtilizationOfUnsecuredLines"],
    bins=utilisation_bins,
    labels=utilisation_labels
)

# Calculate delinquency rate
utilisation_analysis = df.groupby(
    "UtilisationGroup", observed=False
)["SeriousDlqin2yrs"].mean() * 100

print("\nDELINQUENCY RATE BY CREDIT UTILISATION")
print(utilisation_analysis)


# ------------------------------------------------------------
# 7. VISUALISE CREDIT UTILISATION
# ------------------------------------------------------------

plt.figure(figsize=(10, 5))

sns.barplot(
    x=utilisation_analysis.index,
    y=utilisation_analysis.values
)

plt.title("Serious Delinquency Rate by Credit Utilisation")
plt.xlabel("Revolving Credit Utilisation")
plt.ylabel("Delinquency Rate (%)")

plt.tight_layout()
plt.show()



# ------------------------------------------------------------
# 8. LATE PAYMENT HISTORY ANALYSIS
# ------------------------------------------------------------

late_payment_columns = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate"
]

for column in late_payment_columns:

    print(f"\nDELINQUENCY RATE BY {column}")

    payment_analysis = df.groupby(
        column
    )["SeriousDlqin2yrs"].agg(
        ["count", "mean"]
    )

    payment_analysis["mean"] *= 100

    payment_analysis = payment_analysis.rename(
        columns={
            "count": "Customer_Count",
            "mean": "Delinquency_Rate_Percent"
        }
    )

    print(payment_analysis.head(15))



# ------------------------------------------------------------
# 9. VISUALISE PAYMENT HISTORY
# ------------------------------------------------------------

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for ax, column in zip(axes, late_payment_columns):

    payment_rates = (
        df.groupby(column)["SeriousDlqin2yrs"].mean() * 100
    )

    # Keep values between 0 and 10 occurrences
    payment_rates = payment_rates[
        (payment_rates.index >= 0) &
        (payment_rates.index <= 10)
    ]

    sns.barplot(
        x=payment_rates.index,
        y=payment_rates.values,
        ax=ax
    )

    ax.set_title(column, fontsize=9)
    ax.set_xlabel("Number of Late Payments")
    ax.set_ylabel("Delinquency Rate (%)")

plt.suptitle(
    "Serious Delinquency by Previous Late-Payment History"
)

plt.tight_layout()
plt.show()



# ------------------------------------------------------------
# 10. MONTHLY INCOME ANALYSIS
# ------------------------------------------------------------

# Create income groups using quartiles
df["IncomeGroup"] = pd.qcut(
    df["MonthlyIncome"],
    q=4,
    duplicates="drop"
)

income_analysis = df.groupby(
    "IncomeGroup", observed=False
)["SeriousDlqin2yrs"].agg(
    ["count", "mean"]
)

income_analysis["mean"] *= 100

income_analysis = income_analysis.rename(
    columns={
        "count": "Customer_Count",
        "mean": "Delinquency_Rate_Percent"
    }
)

print("\nDELINQUENCY RATE BY MONTHLY INCOME")
print(income_analysis)


# Visualise income and delinquency
plt.figure(figsize=(10, 5))

sns.barplot(
    x=income_analysis.index.astype(str),
    y=income_analysis["Delinquency_Rate_Percent"]
)

plt.title("Serious Delinquency Rate by Monthly Income")
plt.xlabel("Monthly Income Groups")
plt.ylabel("Delinquency Rate (%)")
plt.xticks(rotation=25)

plt.tight_layout()
plt.show()



# ------------------------------------------------------------
# 11. DEBT RATIO ANALYSIS
# ------------------------------------------------------------

# Create debt ratio groups using quartiles
df["DebtRatioGroup"] = pd.qcut(
    df["DebtRatio"],
    q=4,
    duplicates="drop"
)

debt_analysis = df.groupby(
    "DebtRatioGroup", observed=False
)["SeriousDlqin2yrs"].agg(
    ["count", "mean"]
)

debt_analysis["mean"] *= 100

debt_analysis = debt_analysis.rename(
    columns={
        "count": "Customer_Count",
        "mean": "Delinquency_Rate_Percent"
    }
)

print("\nDELINQUENCY RATE BY DEBT RATIO")
print(debt_analysis)


# Visualise debt ratio and delinquency
plt.figure(figsize=(10, 5))

sns.barplot(
    x=debt_analysis.index.astype(str),
    y=debt_analysis["Delinquency_Rate_Percent"]
)

plt.title("Serious Delinquency Rate by Debt Ratio")
plt.xlabel("Debt Ratio Groups")
plt.ylabel("Delinquency Rate (%)")
plt.xticks(rotation=25)

plt.tight_layout()
plt.show()


# INVESTIGATING UNUSUAL VALUES

late_payment_columns = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate"
]

print("\nLATE PAYMENT VALUES: 96 AND 98")

for column in late_payment_columns:
    print(f"\n{column}")
    print(df[column].value_counts().sort_index().tail(10))

print("\nDEBT RATIO: EXTREME VALUES")
print(df["DebtRatio"].describe(percentiles=[0.90, 0.95, 0.99, 0.999]))

print("\nHIGHEST DEBT RATIO RECORDS")
print(
    df.nlargest(10, "DebtRatio")[
        ["DebtRatio", "MonthlyIncome", "SeriousDlqin2yrs"]
    ]
)



# INVESTIGATING RECORDS WITH 96 AND 98

for column in late_payment_columns:
    unusual_records = df[df[column].isin([96, 98])]

    print(f"\n{column}")
    print("Total unusual records:", len(unusual_records))

    print(
        unusual_records[
            late_payment_columns + ["SeriousDlqin2yrs"]
        ].head(10)
    )


# INVESTIGATING DEBT RATIO DISTRIBUTION

print("\nDEBT RATIO PERCENTILES")
print(df["DebtRatio"].quantile([0.25, 0.50, 0.75, 0.90, 0.95, 0.99]))

print("\nCUSTOMERS WITH MISSING INCOME")
print(
    df.groupby(df["MonthlyIncome"].isna())["DebtRatio"]
    .describe()
)