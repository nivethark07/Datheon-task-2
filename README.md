# Daatheon-task-2
# Real Estate Housing Price Prediction using Machine Learning

## Project Overview
This project focuses on predicting median house prices using the California Housing Dataset and machine learning regression algorithms.

Three regression techniques — Ordinary Least Squares (OLS), Ridge Regression (L2), and Lasso Regression (L1) — are implemented and compared to understand their prediction performance.

## Objectives
- Predict median housing prices using machine learning.
- Handle missing values through data imputation.
- Perform feature engineering using interaction features.
- Apply feature scaling using StandardScaler.
- Handle multicollinearity using Ridge and Lasso regularization.
- Compare regression models using evaluation metrics.

## Dataset
**California Housing Dataset** from Scikit-learn.

- Total Records: 20,640
- Input Features: 8
- Target Variable: Median House Value

### Input Features
- MedInc – Median Income
- HouseAge – House Age
- AveRooms – Average Rooms
- AveBedrms – Average Bedrooms
- Population – Population
- AveOccup – Average Occupancy
- Latitude – Latitude
- Longitude – Longitude

### Algorithms Used
1. Ordinary Least Squares (OLS) Regression
2. Ridge Regression (L2 Regularization)
3. Lasso Regression (L1 Regularization)

## Data Preprocessing
- Missing Value Imputation
- Interaction Feature Engineering
- Feature Scaling using StandardScaler
- Train-Test Split (80:20)

## Evaluation Metrics
- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)
- R² Score

## Technologies Used
- Python
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn

## Project Workflow
1. Dataset Loading
2. Data Preprocessing
3. Missing Value Handling
4. Feature Engineering
5. Feature Scaling
6. Model Training
7. House Price Prediction
8. Model Performance Evaluation
9. Model Comparison and Visualization

## How to Run

```bash
pip install -r requirements.txt
python main.py
```

## Visualizations
- Model Performance Comparison
- Actual vs Predicted House Prices
- Feature Correlation Heatmap

## Conclusion
This project demonstrates a machine learning regression pipeline for predicting housing prices and compares OLS, Ridge, and Lasso regression models using standard evaluation metrics.

**Project Level:** Beginner  
**Domain:** Machine Learning | Supervised Learning | Regression
