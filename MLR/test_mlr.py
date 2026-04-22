import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import numpy as np
import joblib

# Load model
mlr_model = joblib.load('qatar_mlr_model.pkl')

# Load test data
df_test = pd.read_csv('Master_Test_Matrix_Scaled.csv')

# ✅ Ensure feature name matches training
df_test = df_test.rename(columns={'T2M_RANGE': 'Temp_Range'})

# Features (must match training EXACTLY)
refined_features = [
    'ALLSKY_SFC_SW_DWN', 
    'RH2M', 
    'PRECTOTCORR', 
    'Temp_Range', 
    'Clay_%', 
    'Silt_%'
]

X_test = df_test[refined_features]
y_test = df_test['AM_soil_moisture']

# Add constant
X_test_const = sm.add_constant(X_test)

# Predict
y_pred_mlr = mlr_model.predict(X_test_const)

# Metrics
print("--- Final MLR Baseline Metrics (2023-2025 Data) ---")
print(f"Test R-squared: {r2_score(y_test, y_pred_mlr):.4f}")
print(f"Test RMSE: {np.sqrt(mean_squared_error(y_test, y_pred_mlr)):.4f}")
print(f"Test MAE: {mean_absolute_error(y_test, y_pred_mlr):.4f}")