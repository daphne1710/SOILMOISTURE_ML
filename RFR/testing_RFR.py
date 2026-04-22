import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


# 1. Load your Model 
model = joblib.load('best_qatar_rfr_model.pkl')


# 2. Load the Master Test Matrix (2023-2025 data)
test_df = pd.read_csv('Master_Test_Matrix.csv')


# 3. Select the exact 9 features used in training (must match EXACTLY)
features = ['ALLSKY_SFC_SW_DWN', 'RH2M', 'PRECTOTCORR', 'T2M_MAX', 'T2M_MIN',
            'Clay_%', 'Sand_%', 'Silt_%', 'SOC_%']


X_test = test_df[features]
y_test = test_df['AM_soil_moisture']


# 4. Generate Predictions
y_pred = model.predict(X_test)


# 5. Calculate Final Statistics
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))


print("========================================")
print("   OFFICIAL MODEL VALIDATION RESULTS    ")
print("        (Period: 2023 - 2025)           ")
print("========================================")
print(f"Final R-squared (R2):  {r2:.4f}")
print(f"Mean Absolute Error:   {mae:.4f} m3/m3")
print(f"Root Mean Square Error: {rmse:.4f} m3/m3")
print("========================================")