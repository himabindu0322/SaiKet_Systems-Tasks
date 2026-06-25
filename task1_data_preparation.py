# ==========================================================
# SKS Internship - Task 1: Data Preparation
# Customer Churn Analysis and Prediction
# Author: Your Name
# ==========================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler


# ----------------------------------------------------------
# Load Dataset
# ----------------------------------------------------------

print("=" * 60)
print("CUSTOMER CHURN DATA PREPARATION")
print("=" * 60)

file_path = "Telco_Customer_Churn.csv"

try:
    df = pd.read_csv(file_path)
    print("\n Dataset loaded successfully!")
except FileNotFoundError:
    print("\n Dataset not found!")
    exit()

# ----------------------------------------------------------
# Basic Information
# ----------------------------------------------------------

print("\n Dataset Shape:", df.shape)

print("\n First 5 Rows:")
print(df.head())

print("\n Dataset Information:")
print(df.info())

print("\n Statistical Summary:")
print(df.describe())

# ----------------------------------------------------------
# Check Missing Values
# ----------------------------------------------------------

print("\n Missing Values:")
print(df.isnull().sum())

# Replace blank spaces with NaN
df.replace(" ", np.nan, inplace=True)

# Special handling for TotalCharges
if "TotalCharges" in df.columns:
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    )

# Fill numerical missing values with median
numerical_cols = df.select_dtypes(
    include=['int64', 'float64']
).columns

for col in numerical_cols:
    df[col].fillna(df[col].median(), inplace=True)

# Fill categorical missing values with mode
categorical_cols = df.select_dtypes(
    include=['object']
).columns

for col in categorical_cols:
    df[col].fillna(df[col].mode()[0], inplace=True)

print("\n Missing values handled successfully!")

# ----------------------------------------------------------
# Remove Duplicates
# ----------------------------------------------------------

duplicates = df.duplicated().sum()

print(f"\n Duplicate Rows: {duplicates}")

df.drop_duplicates(inplace=True)

print(" Duplicates removed!")

# ----------------------------------------------------------
# Drop Customer ID
# ----------------------------------------------------------

if "customerID" in df.columns:
    df.drop("customerID", axis=1, inplace=True)
    print(" customerID column removed.")

# ----------------------------------------------------------
# Encode Categorical Variables
# ----------------------------------------------------------

label_encoder = LabelEncoder()

for col in df.select_dtypes(include='object').columns:
    df[col] = label_encoder.fit_transform(df[col])

print(" Categorical variables encoded!")

# ----------------------------------------------------------
# Feature Scaling
# ----------------------------------------------------------

scaler = StandardScaler()

scaled_features = df.drop("Churn", axis=1)

scaled_data = scaler.fit_transform(scaled_features)

scaled_df = pd.DataFrame(
    scaled_data,
    columns=scaled_features.columns
)

scaled_df["Churn"] = df["Churn"]

df = scaled_df

print(" Feature scaling completed!")

# ----------------------------------------------------------
# Final Dataset Information
# ----------------------------------------------------------

print("\n Final Dataset Shape:", df.shape)

print("\n Final Data Types:")
print(df.dtypes)

# ----------------------------------------------------------
# Save Processed Dataset
# ----------------------------------------------------------

output_file = "processed_churn_data.csv"

df.to_csv(output_file, index=False)

print(f"\n Processed dataset saved as: {output_file}")

# ----------------------------------------------------------
# Correlation Heatmap
# ----------------------------------------------------------

plt.figure(figsize=(14, 10))

sns.heatmap(
    df.corr(),
    cmap='coolwarm',
    linewidths=0.5
)

plt.title("Feature Correlation Heatmap")
plt.tight_layout()

plt.savefig("correlation_heatmap.png")
plt.show()

print("\n Correlation heatmap saved!")

# ----------------------------------------------------------
# Completion Message
# ----------------------------------------------------------

print("\n" + "=" * 60)
print(" TASK 1 COMPLETED SUCCESSFULLY")
print(" Processed dataset generated")
print(" Correlation heatmap generated")
print("=" * 60)
