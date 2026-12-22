
# ==========================================
# REAL ESTATE HOUSING PRICE PREDICTION
# OLS, RIDGE & LASSO REGRESSION
# ==========================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# STEP 1: LOAD DATASET

housing = fetch_california_housing(as_frame=True)

df = housing.frame

print("First 5 Records:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nMissing Values:")
print(df.isnull().sum())


# STEP 2: SEPARATE INPUT AND OUTPUT

X = df.drop("MedHouseVal", axis=1)

y = df["MedHouseVal"]

print("\nInput Features:")
print(X.head())

print("\nTarget Values:")
print(y.head())


# STEP 3: TRAIN TEST SPLIT (80:20)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)


# STEP 4: FEATURE ENGINEERING
# Create interaction features

preprocessor = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("interaction", PolynomialFeatures(
        degree=2,
        interaction_only=True,
        include_bias=False
    )),
    ("scaler", StandardScaler())
])


# STEP 5: CREATE REGRESSION MODELS

models = {
    "OLS Regression": LinearRegression(),

    "Ridge Regression": Ridge(alpha=1.0),

    "Lasso Regression": Lasso(
        alpha=0.01,
        max_iter=10000
    )
}


# STEP 6: TRAIN AND EVALUATE MODELS

results = []

predictions = {}

for name, model in models.items():

    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("model", model)
    ])

    # Train model
    pipeline.fit(X_train, y_train)

    # Predict house prices
    y_pred = pipeline.predict(X_test)

    predictions[name] = y_pred

    # Evaluation metrics
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    mae = mean_absolute_error(y_test, y_pred)

    r2 = r2_score(y_test, y_pred)

    results.append([
        name,
        rmse,
        mae,
        r2
    ])

    print("\n", name)
    print("-------------------------")
    print("RMSE:", round(rmse, 4))
    print("MAE:", round(mae, 4))
    print("R2 Score:", round(r2, 4))


# STEP 7: MODEL COMPARISON

result_df = pd.DataFrame(
    results,
    columns=["Model", "RMSE", "MAE", "R2 Score"]
)

print("\nMODEL PERFORMANCE COMPARISON")

print(result_df.round(4))


# STEP 8: VISUALIZE MODEL PERFORMANCE

result_df.set_index("Model").plot(
    kind="bar",
    figsize=(10, 5)
)

plt.title("Housing Price Prediction - Model Comparison")

plt.ylabel("Score")

plt.xticks(rotation=0)

plt.tight_layout()

plt.show()


# STEP 9: ACTUAL VS PREDICTED PRICE

plt.figure(figsize=(8, 5))

plt.scatter(
    y_test,
    predictions["Ridge Regression"],
    alpha=0.5
)

plt.xlabel("Actual House Price")

plt.ylabel("Predicted House Price")

plt.title("Actual vs Predicted House Prices - Ridge")

plt.tight_layout()

plt.show()


# STEP 10: CORRELATION ANALYSIS

plt.figure(figsize=(10, 7))

sns.heatmap(
    df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Feature Correlation Heatmap")

plt.tight_layout()

plt.show()


print("\nPROJECT COMPLETED SUCCESSFULLY!")
