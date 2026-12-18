
# ============================================================
# PROJECT 02: CREDIT DEFAULT RISK ANALYSIS
# Script 01: Dataset Exploration
# ============================================================

import pandas as pd
from scipy.io import arff
from pathlib import Path

# ------------------------------------------------------------
# 1. DEFINE PROJECT DIRECTORIES
# ------------------------------------------------------------

PROJECT_DIR = Path(
    "C:/Users/1/Desktop/DataScience_Portfolio/Project_02_Credit_Default_Risk"
)

DATA_DIR = PROJECT_DIR / "data"

# Create data folder if it does not exist
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Dataset paths
DATA_PATH = DATA_DIR / "dataset_45577.arff"
OUTPUT_PATH = DATA_DIR / "GiveMeSomeCredit.csv"


# ------------------------------------------------------------
# 2. CHECK WHETHER DATASET EXISTS
# ------------------------------------------------------------

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found. Please check this path: {DATA_PATH}"
    )


# ------------------------------------------------------------
# 3. LOAD ARFF DATASET
# ------------------------------------------------------------

data, metadata = arff.loadarff(DATA_PATH)

df = pd.DataFrame(data)


# ------------------------------------------------------------
# 4. CONVERT BYTE COLUMNS TO NORMAL TEXT
# ------------------------------------------------------------

for column in df.select_dtypes(include=["object"]).columns:

    df[column] = df[column].apply(
        lambda value: value.decode("utf-8")
        if isinstance(value, bytes)
        else value
    )


# ------------------------------------------------------------
# 5. EXPLORE DATASET
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("CREDIT DEFAULT RISK DATASET EXPLORATION")
print("=" * 60)

# Dataset dimensions
print("\n1. DATASET SHAPE")
print(df.shape)

print(f"Total Rows: {df.shape[0]:,}")
print(f"Total Columns: {df.shape[1]}")

# First five observations
print("\n2. FIRST FIVE ROWS")
print(df.head())

# Column names
print("\n3. COLUMN NAMES")
print(df.columns.tolist())

# Data types
print("\n4. DATA TYPES")
print(df.dtypes)

# Dataset information
print("\n5. DATASET INFORMATION")
df.info()

# Missing values
print("\n6. MISSING VALUES")
print(df.isnull().sum())

# Total missing values
print("\nTotal Missing Values:")
print(df.isnull().sum().sum())

# Duplicate records
print("\n7. DUPLICATE RECORDS")
print(df.duplicated().sum())

# Statistical summary
print("\n8. STATISTICAL SUMMARY")
print(df.describe(include="all"))


# ------------------------------------------------------------
# 6. SAVE DATASET AS CSV
# ------------------------------------------------------------

df.to_csv(OUTPUT_PATH, index=False)

print("\n" + "=" * 60)
print("DATASET CONVERSION COMPLETED")
print("=" * 60)

print(f"CSV file saved successfully at:\n{OUTPUT_PATH}")
