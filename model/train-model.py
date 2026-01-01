import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import joblib   # used to save model
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "..", "data", "data.csv")

data = pd.read_csv(DATA_PATH)

X = data[['hours']]   # input
y = data['marks']     # output

# 2. Create model
model = LinearRegression()

# 3. Train model
model.fit(X, y)

# 4. Print learned parameters
print("Slope (m):", model.coef_[0])
print("Intercept (b):", model.intercept_)

# 5. Save the trained model
joblib.dump(model, "linear_model.pkl")

print("Model trained and saved successfully!")

# 6. Visualize
plt.scatter(X, y, color="blue", label="Actual Data")
plt.plot(X, model.predict(X), color="red", label="Best Fit Line")
plt.xlabel("Hours Studied")
plt.ylabel("Marks")
plt.legend()
plt.show()
