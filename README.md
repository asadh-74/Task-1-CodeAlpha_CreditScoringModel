# CodeAlpha_CreditScoringModel

**CodeAlpha Machine Learning Internship — Task 1**

## 🎯 Objective
Predict an individual's creditworthiness (Good vs. Bad credit risk) using financial history such as income, existing debt, payment history, and loan details.

## 🧠 Approach
- **Feature engineering**: debt-to-income ratio, payment history, credit line count, employment tenure.
- **Models compared**: Logistic Regression, Decision Tree, Random Forest.
- **Evaluation metrics**: Accuracy, Precision, Recall, F1-Score, ROC-AUC (5 metrics, as required by the task).
- Data source: attempts to load the real-world German Credit dataset (via OpenML); if unavailable, falls back automatically to a realistic synthetic dataset built with the same feature schema, so the notebook always runs end-to-end.

## 📁 Files
| File | Description |
|---|---|
| `CodeAlpha_CreditScoringModel.ipynb` | Main Colab notebook — run top to bottom |
| `credit_scoring.py` | Same pipeline as a standalone Python script (for VS Code / local run) |
| `requirements.txt` | Python dependencies |
| `roc_curves.png` | ROC curve comparison across models |
| `feature_importance.png` | Top predictive features (Random Forest) |
| `model_comparison_results.csv` | Metric table for all models |

## ▶️ How to Run
**Option A — Google Colab (recommended)**
1. Upload `CodeAlpha_CreditScoringModel.ipynb` to [Google Colab](https://colab.research.google.com/).
2. Runtime → Run all.

**Option B — VS Code / Local**
```bash
pip install -r requirements.txt
python credit_scoring.py
```

## 📊 Results
Logistic Regression, Decision Tree, and Random Forest are compared, with the best model (typically Logistic Regression or Random Forest) achieving **ROC-AUC ≈ 0.90+** on the held-out test set. See `model_comparison_results.csv` for exact numbers from your run.

## 👤 Author
Asad Hussain — B.E. Electrical Engineering, SEECS, NUST
[LinkedIn](https://linkedin.com/in/asad-hussain92)

*Submitted as part of the CodeAlpha Machine Learning Internship (#codealpha).*
