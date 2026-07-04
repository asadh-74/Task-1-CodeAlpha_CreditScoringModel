"""
CodeAlpha ML Internship - Task 1: Credit Scoring Model
--------------------------------------------------------
Objective : Predict an individual's creditworthiness (Good/Bad credit risk)
            using financial history.
Approach  : Logistic Regression, Decision Tree, and Random Forest classifiers
            compared using Precision, Recall, F1-Score, and ROC-AUC.

Author: Asad Hussain
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_auc_score, roc_curve, precision_score,
                              recall_score, f1_score, accuracy_score)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# ---------------------------------------------------------------------
# 1. DATA LOADING
# ---------------------------------------------------------------------
# We build the dataset from the well-known "German Credit Data" schema
# (income, age, debts, payment history, loan amount, employment length,
# existing credits, etc.). If internet access is available, we pull the
# real UCI/OpenML German Credit dataset; otherwise we fall back to a
# realistic synthetically generated dataset with the same feature
# structure so the notebook always runs end-to-end.

def load_credit_data(n_samples=2000):
    try:
        from sklearn.datasets import fetch_openml
        data = fetch_openml("credit-g", version=1, as_frame=True)
        df = data.frame.copy()
        df.rename(columns={"class": "credit_risk"}, inplace=True)
        df["credit_risk"] = df["credit_risk"].map({"good": 1, "bad": 0})
        print("Loaded real-world German Credit dataset from OpenML.")
        return df, True
    except Exception as e:
        print(f"Could not fetch OpenML dataset ({e}). "
              f"Generating a realistic synthetic credit dataset instead.")

    age = np.random.randint(18, 70, n_samples)
    income = np.random.normal(55000, 20000, n_samples).clip(8000, None)
    existing_debt = np.random.normal(12000, 8000, n_samples).clip(0, None)
    loan_amount = np.random.normal(15000, 9000, n_samples).clip(500, None)
    employment_years = np.random.randint(0, 40, n_samples)
    num_credit_lines = np.random.randint(0, 12, n_samples)
    late_payments_last_year = np.random.poisson(1.0, n_samples)
    debt_to_income = existing_debt / income

    # Latent "creditworthiness" score drives the label so relationships
    # are realistic rather than random.
    score = (
        0.000012 * income
        - 0.00008 * existing_debt
        - 1.8 * debt_to_income
        - 0.35 * late_payments_last_year
        + 0.05 * employment_years
        - 0.02 * num_credit_lines
        + np.random.normal(0, 0.6, n_samples)
    )
    threshold = np.median(score)
    credit_risk = (score > threshold).astype(int)  # 1 = good, 0 = bad

    df = pd.DataFrame({
        "age": age,
        "income": income.round(2),
        "existing_debt": existing_debt.round(2),
        "loan_amount": loan_amount.round(2),
        "employment_years": employment_years,
        "num_credit_lines": num_credit_lines,
        "late_payments_last_year": late_payments_last_year,
        "debt_to_income": debt_to_income.round(3),
        "credit_risk": credit_risk
    })
    return df, False


df, is_real = load_credit_data()
print(df.head())
print("\nClass balance:\n", df["credit_risk"].value_counts(normalize=True))

# ---------------------------------------------------------------------
# 2. FEATURE ENGINEERING / PREPROCESSING
# ---------------------------------------------------------------------
# One-hot encode any categorical columns (present if real dataset loaded)
df_encoded = pd.get_dummies(df, drop_first=True)

X = df_encoded.drop(columns=["credit_risk"])
y = df_encoded["credit_risk"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------------------------------------------------
# 3. MODEL TRAINING
# ---------------------------------------------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=8, random_state=RANDOM_STATE),
}

results = {}
plt.figure(figsize=(7, 6))

for name, model in models.items():
    if name == "Logistic Regression":
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_proba = model.predict_proba(X_test_scaled)[:, 1]
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    results[name] = {"Accuracy": acc, "Precision": prec, "Recall": rec,
                      "F1-Score": f1, "ROC-AUC": auc}

    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")

    print(f"\n--- {name} ---")
    print(classification_report(y_test, y_pred, target_names=["Bad Risk", "Good Risk"]))

plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves - Credit Scoring Models")
plt.legend()
plt.tight_layout()
plt.savefig("roc_curves.png", dpi=150)
print("\nSaved ROC curve comparison to roc_curves.png")

# ---------------------------------------------------------------------
# 4. RESULTS SUMMARY
# ---------------------------------------------------------------------
results_df = pd.DataFrame(results).T.sort_values("ROC-AUC", ascending=False)
print("\n=== Model Comparison ===")
print(results_df.round(3))
results_df.to_csv("model_comparison_results.csv")

best_model_name = results_df.index[0]
print(f"\nBest performing model: {best_model_name}")

# Feature importance (Random Forest)
rf_model = models["Random Forest"]
importances = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values(ascending=False)
plt.figure(figsize=(8, 5))
sns.barplot(x=importances.values[:10], y=importances.index[:10])
plt.title("Top 10 Feature Importances (Random Forest)")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
print("Saved feature importance chart to feature_importance.png")

print("\nDone. Task 1 - Credit Scoring Model complete.")
