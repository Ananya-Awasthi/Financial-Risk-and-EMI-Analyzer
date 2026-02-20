'''
->Understanding the dataset
import pandas as pd

data = pd.read_csv("data/loan_data.csv")

print(data.head()) #head shows first 5 rows of the dataset
print("\nColumns:\n", data.columns) #columns shows the names of the columns in the dataset
print("\nShape:", data.shape) #shape shows the number of rows and columns in the dataset (rows, columns)
print("\nMissing values:\n", data.isnull().sum()) #isnull().sum() shows the number of missing values in each column of the dataset
'''


import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score



# Load dataset
data = pd.read_csv("data/loan_data.csv")

# Clean missing values
for col in data.select_dtypes(include=['float64', 'int64']):
    data[col] = data[col].fillna(data[col].median())

for col in data.select_dtypes(include=['object']):
    data[col] = data[col].fillna(data[col].mode()[0])

# =========================
# FEATURE ENGINEERING
# =========================

data["TotalIncome"] = data["ApplicantIncome"] + data["CoapplicantIncome"]
data["DebtIncomeRatio"] = data["LoanAmount"] / data["TotalIncome"]

data.replace([np.inf, -np.inf], 0, inplace=True)

# =========================
# ENCODING
# =========================

le = LabelEncoder()

for col in data.select_dtypes(include=['object']):
    data[col] = le.fit_transform(data[col])

print("Encoded Data Preview:\n")
print(data.head())

# =========================
# DEFINE FEATURES AND TARGET
# =========================

X = data.drop("Loan_Status", axis=1)
y = data["Loan_Status"]

print("\nShape of X:", X.shape)
print("Shape of y:", y.shape)


# =========================
# TRAIN TEST SPLIT
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

# =========================
# TRAIN MODEL
# =========================

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight='balanced'
)


model.fit(X_train, y_train)

print("\nModel Training Completed!")

# =========================
# MODEL EVALUATION
# =========================

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("\nModel Evaluation:\n")

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

print("ROC-AUC Score:", roc_auc_score(y_test, y_prob))

import joblib

# =========================
# SAVE MODEL
# =========================

joblib.dump(model, "model/loan_model.pkl")

print("\nModel saved successfully!")
