import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# ---- 1) Load dataset ----
df = pd.read_csv(r"C:\Users\stefan\Desktop\anaconda blyat\dataset.csv")

print("Data Preview:\n", df.head())

# ---- 2) Features and target ----
X = df[["Year", "R&D investment"]]  # independent variables
y = df["Revenue"]                   # dependent variable

# ---- 3) Split the data ----
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ---- 4) Train model ----
model = LinearRegression()
model.fit(X_train, y_train)

# ---- 5) Predict ----
y_pred = model.predict(X_test)

# ---- 6) Evaluate ----
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

# ---- 6.5) Show feature importance (coefficients) ----
print("\nModel Coefficients:")

# Get coefficients and intercept
coefficients = model.coef_
intercept = model.intercept_

# Display them with context
for feature, coef in zip(X.columns, coefficients):
    print(f"{feature}: {coef:.2f}")

print(f"Intercept (baseline revenue): {intercept:.2f}")

# Interpret contribution
if coefficients[1] > 0:
    print(f"\n Interpretation: For every 1-unit increase in R&D investment, "
          f"the predicted revenue increases by about {coefficients[1]:.2f} units.")
else:
    print(f"\n Interpretation: For every 1-unit increase in R&D investment, "
          f"the predicted revenue decreases by about {abs(coefficients[1]):.2f} units.")

if coefficients[0] > 0:
    print(f"And for every additional year, revenue tends to increase by about {coefficients[0]:.2f} units on average.")
else:
    print(f"And for every additional year, revenue tends to decrease by about {abs(coefficients[0]):.2f} units on average.")

print(f"\nR²: {r2:.3f}")
print(f"MAE: {mae:.3f}")
print(f"RMSE: {rmse:.3f}")

# ---- 7) Plot Actual vs Predicted ----
plt.figure(figsize=(6, 6))
plt.scatter(y_test, y_pred, color="blue", alpha=0.7)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel("Actual Revenue")
plt.ylabel("Predicted Revenue")
plt.title("Actual vs Predicted Revenue")
plt.grid(True)
plt.show()

# ---- 8) Plot Regression Line (using Year) ----
# Only works meaningfully for one feature, so let's use 'Year'
plt.figure(figsize=(8, 5))
plt.scatter(df["Year"], df["Revenue"], color="blue", label="Actual data")
plt.plot(df["Year"], model.predict(df[["Year", "R&D investment"]]), color="red", label="Regression prediction")
plt.xlabel("Year")
plt.ylabel("Revenue")
plt.title("Regression Line over Years")
plt.legend()
plt.grid(True)
plt.show()
