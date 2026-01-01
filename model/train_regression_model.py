import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(BASE_DIR, "..", "data", "Student_Performance_Dataset.csv")

# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------
df = pd.read_csv(file_path)

print("Data loaded successfully")
print(df.head())

# --------------------------------------------------
# 2. CLEAN DATA
# --------------------------------------------------

# Drop unnecessary columns
df = df.drop(columns=[
    "Student_ID",
    "Performance_Level",
    "Pass_Fail",
    "Math_Score",
    "Science_Score",
    "English_Score"
])


# Convert categorical columns to numbers
df = pd.get_dummies(df, drop_first=True)

# --------------------------------------------------
# 3. SPLIT INTO FEATURES & TARGET
# --------------------------------------------------

X = df.drop("Final_Percentage", axis=1)
y = df["Final_Percentage"]

# --------------------------------------------------
# 4. TRAIN-TEST SPLIT
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# --------------------------------------------------
# 5. TRAIN MODEL
# --------------------------------------------------

model = LinearRegression()
model.fit(X_train, y_train)

# --------------------------------------------------
# 6. EVALUATE MODEL
# --------------------------------------------------

predictions = model.predict(X_test)

print("\nModel Performance:")
print("MSE:", mean_squared_error(y_test, predictions))
print("R2 Score:", r2_score(y_test, predictions))
