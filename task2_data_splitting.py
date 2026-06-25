# ==========================================================
# SKS Internship - Task 2: Data Splitting
# Customer Churn Analysis and Prediction
# Author: Your Name
# ==========================================================

import pandas as pd
from sklearn.model_selection import train_test_split

print("=" * 60)
print("CUSTOMER CHURN - DATA SPLITTING")
print("=" * 60)

# ----------------------------------------------------------
# Load Processed Dataset
# ----------------------------------------------------------

file_path = "processed_churn_data.csv"

try:
    df = pd.read_csv(file_path)
    print("\n Processed dataset loaded successfully!")
except FileNotFoundError:
    print(f"\n Dataset not found at: {file_path}")
    exit()

# ----------------------------------------------------------
# Dataset Information
# ----------------------------------------------------------

print("\n Dataset Shape:", df.shape)

if "Churn" not in df.columns:
    print("\n 'Churn' column not found!")
    exit()

# ----------------------------------------------------------
# Define Features and Target
# ----------------------------------------------------------

X = df.drop("Churn", axis=1)
y = df["Churn"]

print("\n Number of Features:", X.shape[1])
print(" Number of Records :", X.shape[0])

# ----------------------------------------------------------
# Split Dataset (80% Train, 20% Test)
# ----------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n Dataset split completed successfully!")

# ----------------------------------------------------------
# Display Shapes
# ----------------------------------------------------------

print("\n Training Features Shape :", X_train.shape)
print(" Testing Features Shape  :", X_test.shape)

print("\n Training Target Shape   :", y_train.shape)
print(" Testing Target Shape    :", y_test.shape)

# ----------------------------------------------------------
# Class Distribution
# ----------------------------------------------------------

print("\n Churn Distribution in Training Set:")
print(y_train.value_counts(normalize=True) * 100)

print("\n Churn Distribution in Testing Set:")
print(y_test.value_counts(normalize=True) * 100)

# ----------------------------------------------------------
# Save Split Datasets
# ----------------------------------------------------------

train_data = X_train.copy()
train_data["Churn"] = y_train

test_data = X_test.copy()
test_data["Churn"] = y_test

train_data.to_csv("train_data.csv", index=False)
test_data.to_csv("test_data.csv", index=False)

print("\n train_data.csv saved successfully!")
print(" test_data.csv saved successfully!")

# ----------------------------------------------------------
# Completion Message
# ----------------------------------------------------------

print("\n" + "=" * 60)
print(" TASK 2 COMPLETED SUCCESSFULLY")
print(" 80% Training Data Created")
print(" 20% Testing Data Created")
print("=" * 60)
