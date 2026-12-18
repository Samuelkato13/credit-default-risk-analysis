import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(
    "C:/Users/1/Desktop/DataScience_Portfolio/Project_02_Credit_Default_Risk"
)

DATA_PATH = PROJECT_DIR / "data" / "GiveMeSomeCredit.csv"

df = pd.read_csv(DATA_PATH)

# Convert target to integer
df["SeriousDlqin2yrs"] = df["SeriousDlqin2yrs"].astype(int)

# Remove duplicate records
print("Duplicates before removal:", df.duplicated().sum())

df = df.drop_duplicates()

print("Dataset shape after removing duplicates:", df.shape)
print("\nMissing values:")
print(df.isnull().sum())


# 1. Replace suspicious late-payment values
late_payment_columns = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate"
]

for column in late_payment_columns:
    df[column] = df[column].replace([96, 98], pd.NA)


# 2. Replace infinite values, if any
import numpy as np

df = df.replace([np.inf, -np.inf], np.nan)


# 3. Fill missing values using median
for column in df.columns:
    if df[column].isnull().any():
        df[column] = df[column].fillna(df[column].median())


# 4. Check the result
print("\nMISSING VALUES AFTER IMPUTATION:")
print(df.isnull().sum())

print("\nDATASET SHAPE:")
print(df.shape)

print("\nDATA TYPES:")
print(df.dtypes)


# Separate features and target

X = df.drop("SeriousDlqin2yrs", axis=1)
y = df["SeriousDlqin2yrs"]

print("Features shape:", X.shape)
print("Target shape:", y.shape)

print("\nTarget distribution:")
print(y.value_counts())


from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

print("\nTraining target distribution:")
print(y_train.value_counts(normalize=True) * 100)

print("\nTesting target distribution:")
print(y_test.value_counts(normalize=True) * 100)