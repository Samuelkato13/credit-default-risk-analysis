
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# --------------------------------------------------
# 1. LOAD AND PREPARE DATA
# --------------------------------------------------

PROJECT_DIR = Path(
    "C:/Users/1/Desktop/DataScience_Portfolio/Project_02_Credit_Default_Risk"
)

DATA_PATH = PROJECT_DIR / "data" / "GiveMeSomeCredit.csv"

df = pd.read_csv(DATA_PATH)

df["SeriousDlqin2yrs"] = df["SeriousDlqin2yrs"].astype(int)
df = df.drop_duplicates()

late_payment_columns = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate"
]

for column in late_payment_columns:
    df[column] = df[column].replace([96, 98], float("nan"))

X = df.drop("SeriousDlqin2yrs", axis=1)
y = df["SeriousDlqin2yrs"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# --------------------------------------------------
# 2. BUILD AND TRAIN LOGISTIC REGRESSION
# --------------------------------------------------

logistic_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    ))
])

logistic_model.fit(X_train, y_train)

# --------------------------------------------------
# 3. BUILD AND TRAIN RANDOM FOREST
# --------------------------------------------------

rf_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])

rf_model.fit(X_train, y_train)

# --------------------------------------------------
# 4. EVALUATE BOTH MODELS
# --------------------------------------------------

models = {
    "Logistic Regression": logistic_model,
    "Random Forest": rf_model
}

results = []

for name, model in models.items():

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions),
        "Recall": recall_score(y_test, predictions),
        "F1 Score": f1_score(y_test, predictions),
        "ROC-AUC": roc_auc_score(y_test, probabilities)
    })

comparison = pd.DataFrame(results).set_index("Model")

print("\nFINAL MODEL COMPARISON")
print(comparison.round(4))

# --------------------------------------------------
# 5. RANDOM FOREST FEATURE IMPORTANCE
# --------------------------------------------------

rf_classifier = rf_model.named_steps["classifier"]

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf_classifier.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nRANDOM FOREST FEATURE IMPORTANCE")
print(feature_importance.to_string(index=False))

# Feature importance chart
plt.figure(figsize=(10, 6))

sns.barplot(
    data=feature_importance,
    x="Importance",
    y="Feature"
)

plt.title("Random Forest - Feature Importance")
plt.xlabel("Importance Score")
plt.ylabel("Financial Variables")
plt.tight_layout()
plt.savefig(
    PROJECT_DIR / "visualizations" / "random_forest_feature_importance.png",
    dpi=300
)
plt.show()

# --------------------------------------------------
# 6. MODEL PERFORMANCE COMPARISON CHART
# --------------------------------------------------

comparison.plot(
    kind="bar",
    figsize=(11, 6)
)

plt.title("Logistic Regression vs Random Forest")
plt.ylabel("Score")
plt.xlabel("Model")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.tight_layout()

plt.savefig(
    PROJECT_DIR / "visualizations" / "model_comparison.png",
    dpi=300
)

plt.show()

# --------------------------------------------------
# 7. SAVE RESULTS
# --------------------------------------------------

comparison.to_csv(
    PROJECT_DIR / "reports" / "model_comparison.csv"
)

feature_importance.to_csv(
    PROJECT_DIR / "reports" / "feature_importance.csv",
    index=False
)

print("\nAnalysis completed successfully.")
print("Comparison and feature importance results saved.")
