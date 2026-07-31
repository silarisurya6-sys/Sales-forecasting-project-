# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# Load Dataset
data = pd.read_csv("sales_data.csv")

# Convert Date column to datetime
data["Date"] = pd.to_datetime(data["Date"])

# Sort by date (important for time series)
data = data.sort_values("Date")

# Create Time-Based Features
data["Year"] = data["Date"].dt.year
data["Month"] = data["Date"].dt.month
data["Time_Index"] = np.arange(len(data))

# Define Features and Target
X = data[["Time_Index"]]
y = data["Sales"]

# Train Model
model = LinearRegression()
model.fit(X, y)

# Predict on existing data
data["Predicted_Sales"] = model.predict(X)

# Evaluate Model
mae = mean_absolute_error(y, data["Predicted_Sales"])
print("Mean Absolute Error:", mae)

# Forecast Future 3 Months
future_index = np.arange(len(data), len(data) + 3).reshape(-1, 1)
future_predictions = model.predict(future_index)

print("\nFuture 3 Months Forecast:")
for i, value in enumerate(future_predictions):
    print(f"Month {i+1}: {round(value, 2)}")

# Visualization
plt.figure(figsize=(10,5))
plt.plot(data["Date"], data["Sales"], label="Actual Sales")
plt.plot(data["Date"], data["Predicted_Sales"], label="Predicted Sales", linestyle="--")

plt.title("Sales Forecasting")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.legend()
plt.show()