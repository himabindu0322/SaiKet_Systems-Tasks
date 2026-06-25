# SaiKet_Systems-Tasks
Customer Churn Analysis and Prediction using Machine Learning with data preprocessing, train-test splitting, model training, and performance evaluation on telecom customer data.
# SKS Customer Churn Analysis and Prediction

## 📌 Project Overview

This project focuses on analyzing telecom customer data and predicting customer churn using Machine Learning techniques. The project includes data preprocessing, train-test splitting, model training, and model evaluation to identify customers who are likely to discontinue the service.

## 🚀 Features

* Data cleaning and preprocessing
* Handling missing values and encoding categorical data
* Train-test data splitting (80:20 ratio)
* Training multiple machine learning models
* Automatic best model selection
* Model performance evaluation using various metrics
* Confusion Matrix and ROC Curve visualization
* Saving the trained model for future predictions

## 🛠️ Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Matplotlib
* Seaborn
* Joblib
* VS Code

## 📂 Project Structure

SKS-Customer-Churn-Prediction/

│
├── dataset/

│ └── Telco_Customer_Churn.csv

├── task1_data_preparation.py

├── task2_data_splitting.py

├── task5_model_training.py

├── task6_model_evaluation.py

├── processed_churn_data.csv

├── train_data.csv

├── test_data.csv

├── churn_model.pkl

├── correlation_heatmap.png

├── confusion_matrix.png

└── roc_curve.png

## 📊 Tasks Completed

### Task 1 – Data Preparation

* Loaded and explored the dataset
* Handled missing values
* Encoded categorical variables
* Scaled features
* Generated correlation heatmap

### Task 2 – Data Splitting

* Split the dataset into training and testing sets
* Maintained class distribution using stratified splitting
* Saved train and test datasets

### Task 5 – Model Training

* Trained Logistic Regression, Decision Tree, and Random Forest models
* Compared model performance
* Selected and saved the best-performing model

### Task 6 – Model Evaluation

* Evaluated the model using Accuracy, Precision, Recall, F1-Score, and ROC-AUC
* Generated Classification Report
* Created Confusion Matrix and ROC Curve visualizations

## ▶️ Installation

pip install pandas numpy scikit-learn matplotlib seaborn joblib

## ▶️ Run the Project

python task1_data_preparation.py

python task2_data_splitting.py

python task5_model_training.py

python task6_model_evaluation.py

## 🎯 Outcome

Developed an end-to-end Machine Learning pipeline capable of predicting telecom customer churn and providing actionable insights through model evaluation and visualizations.

# Author
Karri Himabindu
