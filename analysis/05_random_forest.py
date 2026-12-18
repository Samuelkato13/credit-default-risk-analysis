
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

# --------------------------------------------------
# 1. LOAD DATASET
# --------------------------------------------------

PROJECT_DIR = Path(
    "C:/Users/1/Desktop/DataScience_Portfolio/Project_02_Credit_Default_Risk"
)

DATA_PATH = PROJECT_DIR / "data" / "GiveMeSomeCredit.csv"

df = pd.read_csv(DATA_PATH)

df["SeriousDlqin2yrs"] = df["SeriousDlqin2yrs"].astype(int)

# Remove duplicate records
df = df.drop_duplicates()

# Replace suspicious late-payment values
late_payment_columns = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate"
]

for column in late_payment_columns:
    df[column] = df[column].replace([96, 98], float("nan"))

# --------------------------------------------------
# 2. SEPARATE FEATURES AND TARGET
# --------------------------------------------------

X = df.drop("SeriousDlqin2yrs", axis=1)
y = df["SeriousDlqin2yrs"]

# --------------------------------------------------
# 3. SPLIT DATA
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

# --------------------------------------------------
# 4. CREATE RANDOM FOREST PIPELINE
# --------------------------------------------------

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),

    ("classifier", RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])

# --------------------------------------------------
# 5. TRAIN MODEL
# --------------------------------------------------

print("\nTraining Random Forest model...")

model.fit(X_train, y_train)

print("Training completed successfully.")

# --------------------------------------------------
# 6. MAKE PREDICTIONS
# --------------------------------------------------

y_pred = model.predict(X_test)

y_probability = model.predict_proba(X_test)[:, 1]

# --------------------------------------------------
# 7. EVALUATE MODEL
# --------------------------------------------------

print("\nRANDOM FOREST MODEL EVALUATION")

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_probability))

print("\nCLASSIFICATION REPORT")
print(classification_report(y_test, y_pred))

# --------------------------------------------------
# 8. CONFUSION MATRIX
# --------------------------------------------------

cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Delinquency", "Delinquency"]
)

disp.plot()
plt.title("Random Forest - Confusion Matrix")
plt.tight_layout()
plt.show()

print("\nCONFUSION MATRIX")
print(cm)


from sklearn.metrics import precision_score, recall_score, f1_score

# Get predicted probabilities
y_probability = model.predict_proba(X_test)[:, 1]

thresholds = [0.2, 0.3, 0.4, 0.5]

print("\nRANDOM FOREST THRESHOLD COMPARISON")

for threshold in thresholds:

    y_threshold_pred = (y_probability >= threshold).astype(int)

    precision = precision_score(y_test, y_threshold_pred)
    recall = recall_score(y_test, y_threshold_pred)
    f1 = f1_score(y_test, y_threshold_pred)

    print(f"\nThreshold: {threshold}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")