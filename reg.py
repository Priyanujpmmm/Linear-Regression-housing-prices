import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

def train_and_evaluate_regression_model(data, target_column: str):

    # Split data
    X = data.drop(columns=[target_column])
    y = data[target_column]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Model
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)
    print("Predicted Values:\n", y_pred)

    # MSE
    mse = mean_squared_error(y_test, y_pred)

    return mse, y_pred


if __name__ == "__main__":
    data = pd.read_excel("Housing.xlsx")

    # Convert categorical columns to numeric
    data = pd.get_dummies(data, drop_first=True)

    mse, predicted_values = train_and_evaluate_regression_model(data, "price")

    print("\nMean Squared Error:", mse)
  