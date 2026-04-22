import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.stats.outliers_influence import variance_inflation_factor
import joblib

# 1. Load Data
df = pd.read_csv('Master_Train_Matrix_Scaled.csv')

# 2. Feature Engineering
df['Temp_Range'] = df['T2M_MAX'] - df['T2M_MIN']

# 3. Define Features
refined_features = [
    'ALLSKY_SFC_SW_DWN', 'RH2M', 'PRECTOTCORR',
    'Temp_Range', 'Clay_%', 'Silt_%'
]

X = df[refined_features]
y = df['AM_soil_moisture']

# 4. VIF Diagnostics (on full dataset since no split is used)
vif_refined = pd.DataFrame()
vif_refined["Feature"] = X.columns
vif_refined["VIF"] = [
    variance_inflation_factor(X.values, i)
    for i in range(len(X.columns))
]

print("--- VIF Diagnostics ---")
print(vif_refined)

# 5. OLS Model (Full Dataset)
X_const = sm.add_constant(X)
mlr_model = sm.OLS(y, X_const).fit()

print("\n--- MLR Summary ---")
print(mlr_model.summary())

# 6. Predictions (in-sample since no split provided)
y_pred_mlr = mlr_model.predict(X_const)
residuals = y - y_pred_mlr

# 7. Visualization
plt.figure(figsize=(12, 5))

# Predicted vs Actual
plt.subplot(1, 2, 1)
sns.scatterplot(x=y, y=y_pred_mlr, alpha=0.5, color='teal')
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
plt.title('MLR: Predicted vs Actual (Full Dataset)')
plt.xlabel('Actual Soil Moisture')
plt.ylabel('Predicted Soil Moisture')

# Residuals
plt.subplot(1, 2, 2)
sns.scatterplot(x=y_pred_mlr, y=residuals, alpha=0.5, color='darkorange')
plt.axhline(y=0, color='black', linestyle='--')
plt.title('Residual Analysis')
plt.xlabel('Predicted Values')
plt.ylabel('Residuals')

plt.tight_layout()
plt.show()

# 8. Save Model
joblib.dump(mlr_model, 'qatar_mlr_model.pkl')
print("Model saved successfully!")