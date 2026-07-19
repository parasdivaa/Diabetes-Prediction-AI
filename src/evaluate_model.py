import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from preprocessing import load_data
from preprocessing import preprocess

# ===========================
# Load Dataset
# ===========================

df = load_data("data/raw/diabetes.csv")

X_train, X_test, y_train, y_test = preprocess(df)

# ===========================
# Load Model
# ===========================

model = joblib.load("models/model.pkl")

# ===========================
# Prediction
# ===========================

y_pred = model.predict(X_test)

y_prob = model.predict_proba(X_test)[:,1]

# ===========================
# Metrics
# ===========================

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(y_test, y_pred)

recall = recall_score(y_test, y_pred)

f1 = f1_score(y_test, y_pred)

roc = roc_auc_score(y_test, y_prob)

cm = confusion_matrix(y_test, y_pred)

print("Accuracy :",accuracy)

print("Precision :",precision)

print("Recall :",recall)

print("F1 :",f1)

print("ROC :",roc)

print(cm)

print(classification_report(y_test,y_pred))

# ===========================
# Save Metrics
# ===========================

metrics = {
    "accuracy":accuracy,
    "precision":precision,
    "recall":recall,
    "f1":f1,
    "roc_auc":roc
}

joblib.dump(metrics,"models/metrics.pkl")

joblib.dump(cm,"models/confusion.pkl")