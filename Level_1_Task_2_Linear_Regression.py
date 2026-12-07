from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# 1. Load dataset (update filename and column names if using a different CSV)
csv_path = Path("iris.csv")
feature_col = "petal_width"
target_col = "petal_length"

df = pd.read_csv(csv_path)
df = df[[feature_col, target_col]].dropna()

X = df[[feature_col]]
y = df[target_col]

# 2. Split into 80% train and 20% test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Train Simple Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

slope = model.coef_[0]
intercept = model.intercept_

# 4. Predict and evaluate
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print(f"Dataset shape (selected cols): {df.shape}")
print(f"Equation: {target_col} = {slope:.4f} * {feature_col} + {intercept:.4f}")
print(f"MSE: {mse:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R2 Score: {r2:.4f}")

# 5. Plot actual test data and regression line
output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

plt.figure(figsize=(7, 5))
plt.scatter(X_test[feature_col], y_test, label="Actual (Test)")
X_line = pd.DataFrame(
    np.linspace(X[feature_col].min(), X[feature_col].max(), 100),
    columns=[feature_col],
)
y_line = model.predict(X_line)
plt.plot(X_line[feature_col], y_line, label="Regression Line")
plt.xlabel(feature_col)
plt.ylabel(target_col)
plt.title(f"Simple Linear Regression: {target_col} vs {feature_col}")
plt.legend()
plt.tight_layout()

plot_path = output_dir / "task2_linear_regression.png"
plt.savefig(plot_path, dpi=150)
print(f"Saved plot to {plot_path}")