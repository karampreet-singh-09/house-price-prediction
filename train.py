import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os

# 1. Load the dataset
# Make sure the 'dataset' folder contains 'train.csv'
data_path = 'dataset/train.csv'
try:
    df = pd.read_csv(data_path)
    print("Dataset loaded successfully!")
except FileNotFoundError:
    print(f"Error: Could not find {data_path}. Please place the dataset there.")
    exit()

# 2. Select relevant features and target variable
features = ['GrLivArea', 'BedroomAbvGr', 'FullBath']
target = 'SalePrice'

# Keep only the columns we need
df = df[features + [target]]

# 3. Handle missing values
# We'll fill missing numerical values with the median of their respective columns
df = df.fillna(df.median())

# 4. Split dataset into train and test sets
X = df[features]
y = df[target]

# 80% for training, 20% for testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Train a Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)
print("Model training complete!")

# 6. Evaluate the model
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("-" * 30)
print("Model Evaluation Metrics:")
print(f"MAE:  {mae:,.2f}")
print(f"MSE:  {mse:,.2f}")
print(f"RMSE: {rmse:,.2f}")
print(f"R²:   {r2:.4f}")
print("-" * 30)

# 7. Plots
# Create an output directory for plots if it doesn't exist
os.makedirs('output', exist_ok=True)

# Plot 1: Actual vs Predicted Prices
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.7, color='blue')
# Draw the ideal prediction line
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2) 
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted House Prices")
plt.grid(True)
plt.savefig('output/actual_vs_predicted.png')
print("Saved 'Actual vs Predicted' plot to 'output/actual_vs_predicted.png'")
plt.close()

# Plot 2: Correlation Heatmap
plt.figure(figsize=(8, 6))
correlation_matrix = df.corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt='.2f')
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig('output/correlation_heatmap.png')
print("Saved 'Correlation Heatmap' plot to 'output/correlation_heatmap.png'")
plt.close()

# 8. Save trained model
os.makedirs('model', exist_ok=True)
model_path = 'model/linear_regression_model.pkl'
joblib.dump(model, model_path)
print(f"Model saved successfully to {model_path}")
