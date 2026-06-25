# ==========================================================
# SKS Internship - Task 5: Model Training
# Customer Churn Analysis and Prediction
# Author: Your Name
# ==========================================================

import pandas as pd
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

print("=" * 60)
print("CUSTOMER CHURN - MODEL TRAINING")
print("=" * 60)

# ----------------------------------------------------------
# Load Training and Testing Data
# ----------------------------------------------------------

try:
    train_df = pd.read_csv("train_data.csv")
    test_df = pd.read_csv("test_data.csv")
    print("\n Train and Test datasets loaded successfully!")

except FileNotFoundError:
    print("\n Error: train_data.csv or test_data.csv not found!")
    print("Please run task2_data_splitting.py first.")
    exit()

# ----------------------------------------------------------
# Handle Missing Values
# ----------------------------------------------------------

print("\n Checking for missing values...")

print("Missing values in train data:")
print(train_df.isnull().sum())

print("\nMissing values in test data:")
print(test_df.isnull().sum())

# Fill numerical NaN with median
train_df.fillna(train_df.median(numeric_only=True), inplace=True)
test_df.fillna(test_df.median(numeric_only=True), inplace=True)

# Fill any remaining NaN with 0
train_df.fillna(0, inplace=True)
test_df.fillna(0, inplace=True)

print("\n Missing values handled successfully!")

# ----------------------------------------------------------
# Check Churn Column
# ----------------------------------------------------------

if "Churn" not in train_df.columns:
    print("\n Error: 'Churn' column not found!")
    exit()

# ----------------------------------------------------------
# Split Features and Target
# ----------------------------------------------------------

X_train = train_df.drop("Churn", axis=1)
y_train = train_df["Churn"]

X_test = test_df.drop("Churn", axis=1)
y_test = test_df["Churn"]

print(f"\n Training Samples : {X_train.shape[0]}")
print(f" Features         : {X_train.shape[1]}")

# Final NaN Check
print("\n Total NaN in X_train :", X_train.isnull().sum().sum())
print(" Total NaN in X_test  :", X_test.isnull().sum().sum())

# ----------------------------------------------------------
# Define Models
# ----------------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=5,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42
    )
}

best_model = None
best_accuracy = 0
best_model_name = ""

print("\n" + "=" * 60)
print(" TRAINING MODELS")
print("=" * 60)

# ----------------------------------------------------------
# Train Models
# ----------------------------------------------------------

for name, model in models.items():

    print(f"\n Training {name}...")

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    print(f" Accuracy: {accuracy:.4f}")

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model
        best_model_name = name

# ----------------------------------------------------------
# Save Best Model
# ----------------------------------------------------------

joblib.dump(best_model, "churn_model.pkl")

print("\n" + "=" * 60)
print(" BEST MODEL SUMMARY")
print("=" * 60)

print(f" Best Model      : {best_model_name}")
print(f" Best Accuracy   : {best_accuracy:.4f}")
print(" Saved Model     : churn_model.pkl")

print("=" * 60)
print(" TASK 5 COMPLETED SUCCESSFULLY ")
print("=" * 60)
