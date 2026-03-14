import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score

# Load dataset
data = pd.read_csv("loan_data.csv")

print(data.head())

# Handle missing values
data = data.fillna(data.mean())

# Encode categorical columns
le = LabelEncoder()
for col in data.select_dtypes(include=['object']).columns:
    data[col] = le.fit_transform(data[col])

# Features and Target
X = data.drop("Loan_Status", axis=1)
y = data["Loan_Status"]

# Split
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2)

# Train model
model = RandomForestClassifier()
model.fit(X_train,y_train)

# Prediction
pred = model.predict(X_test)

# Evaluation
print("Confusion Matrix")
print(confusion_matrix(y_test,pred))

print("AUC Score")
print(roc_auc_score(y_test, model.predict_proba(X_test)[:,1]))