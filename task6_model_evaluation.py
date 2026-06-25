# ==========================================================
# SKS Internship - Task 6: Model Evaluation
# Customer Churn Analysis and Prediction
# Author: Your Name
# ==========================================================

import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    roc_curve
)

print("=" * 60)
print("CUSTOMER CHURN - MODEL EVALUATION")
print("=" * 60)

# ----------------------------------------------------------
# Load Test Data
# ----------------------------------------------------------

try:
    test_df = pd.read_csv("test_data.csv")
    print("\n Test dataset loaded successfully!")

except FileNotFoundError:
    print("\n Error: test_data.csv not found!")
    print("Run task2_data_splitting.py first.")
    exit()

# ----------------------------------------------------------
# Load Trained Model
# ----------------------------------------------------------

try:
    model = joblib.load("churn_model.pkl")
    print(" Trained model loaded successfully!")

except FileNotFoundError:
    print("\n Error: churn_model.pkl not found!")
    print("Run task5_model_training.py first.")
    exit()

# ----------------------------------------------------------
# Handle Missing Values
# ----------------------------------------------------------

test_df.fillna(test_df.median(numeric_only=True), inplace=True)
test_df.fillna(0, inplace=True)

# ----------------------------------------------------------
# Separate Features and Target
# ----------------------------------------------------------

X_test = test_df.drop("Churn", axis=1)
y_test = test_df["Churn"]

print(f"\n Test Samples : {X_test.shape[0]}")
print(f" Features     : {X_test.shape[1]}")

# ----------------------------------------------------------
# Predictions
# ----------------------------------------------------------

y_pred = model.predict(X_test)

# Probability scores for ROC-AUC
if hasattr(model, "predict_proba"):
    y_prob = model.predict_proba(X_test)[:, 1]
else:
    y_prob = y_pred

# ----------------------------------------------------------
# Evaluation Metrics
# ----------------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)

print("\n" + "=" * 60)
print(" MODEL PERFORMANCE")
print("=" * 60)

print(f" Accuracy  : {accuracy:.4f}")
print(f" Precision : {precision:.4f}")
print(f" Recall    : {recall:.4f}")
print(f" F1-Score  : {f1:.4f}")
print(f" ROC-AUC   : {roc_auc:.4f}")

# ----------------------------------------------------------
# Classification Report
# ----------------------------------------------------------

print("\n" + "=" * 60)
print(" CLASSIFICATION REPORT")
print("=" * 60)

print(classification_report(y_test, y_pred))

# ----------------------------------------------------------
# Confusion Matrix
# ----------------------------------------------------------

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues'
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()

print("\n Confusion matrix saved!")

# ----------------------------------------------------------
# ROC Curve
# ----------------------------------------------------------

fpr, tpr, thresholds = roc_curve(y_test, y_prob)

plt.figure(figsize=(7, 6))

plt.plot(
    fpr,
    tpr,
    linewidth=2,
    label=f"AUC = {roc_auc:.3f}"
)

plt.plot([0, 1], [0, 1], linestyle="--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()

plt.tight_layout()
plt.savefig("roc_curve.png")
plt.show()

print(" ROC curve saved!")

# ----------------------------------------------------------
# Completion Message
# ----------------------------------------------------------

print("\n" + "=" * 60)
print(" TASK 6 COMPLETED SUCCESSFULLY ")
print(" Evaluation completed")
print(" Plots generated")
print("=" * 60)
