import pandas as pd
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ----------------------------------
# 1. LOAD DATA
# ----------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(BASE_DIR, "..", "data", "Student_Performance_Dataset.csv")
df = pd.read_csv(file_path)

# ----------------------------------
# 2. DATA CLEANING
# ----------------------------------

# Drop columns that cause data leakage
df = df.drop(columns=[
    "Student_ID",
    "Final_Percentage",
    "Performance_Level",
    "Math_Score",
    "Science_Score",
    "English_Score",
    "Previous_Year_Score"
])

# Convert target variable to binary
df["Pass_Fail"] = df["Pass_Fail"].map({"Pass": 1, "Fail": 0})

# Convert categorical features
df = pd.get_dummies(df, drop_first=True)

# ----------------------------------
# 3. SPLIT FEATURES & TARGET
# ----------------------------------
X = df.drop("Pass_Fail", axis=1)
y = df["Pass_Fail"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ----------------------------------
# 4. TRAIN LOGISTIC REGRESSION MODEL
# ----------------------------------
model = LogisticRegression(max_iter=1000, class_weight='balanced')
model.fit(X_train, y_train)

# ----------------------------------
# 5. MODEL EVALUATION
# ----------------------------------
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
joblib.dump(model, "model/student_model.pkl")
joblib.dump(X.columns.tolist(), "model/feature_names.pkl")
print("Model saved successfully!")
