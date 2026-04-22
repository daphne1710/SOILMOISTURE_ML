import joblib
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# =========================================================
# 1. LOAD DATA
# =========================================================
df = pd.read_csv('Master_Train_Matrix.csv')

# =========================================================
# 2. FEATURES + TARGET
# =========================================================
features = [
    'ALLSKY_SFC_SW_DWN',
    'RH2M',
    'PRECTOTCORR',
    'T2M_MAX',
    'T2M_MIN',
    'Clay_%',
    'Sand_%',
    'Silt_%',
    'SOC_%'
]

X = df[features]
y = df['AM_soil_moisture']

locations = df['Location_ID']
dates = df['Date']   # ✅ FIX: include Date BEFORE splitting

# =========================================================
# 3. TRAIN-TEST SPLIT (FIXED)
# =========================================================
X_train, X_test, y_train, y_test, loc_train, loc_test, date_train, date_test = train_test_split(
    X, y, locations, dates,
    test_size=0.2,
    random_state=42
)

# =========================================================
# 4. RANDOM FOREST MODEL
# =========================================================
model = RandomForestRegressor(
    n_estimators=800,
    max_depth=9,
    min_samples_leaf=2,
    min_samples_split=8,
    max_features=0.7095666226435065,
    bootstrap=True,
    max_samples=0.6,
    random_state=42
)

model.fit(X_train, y_train)

# =========================================================
# 5. PREDICTIONS + METRICS
# =========================================================
y_pred_test = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
r2 = r2_score(y_test, y_pred_test)

metrics_df = pd.DataFrame({
    'Metric': ['R-squared (R2)', 'Mean Absolute Error (MAE)', 'Root Mean Squared Error (RMSE)'],
    'Value': [r2, mae, rmse]
})

metrics_df.to_csv('model_validation_metrics.csv', index=False)

# =========================================================
# 6. PWP CLASSIFICATION
# =========================================================
pwp_map = {
    "UmmAlShukhoot": 0.1465,
    "RawdatRashed": 0.1263,
    "RawdatEkdaim": 0.1332,
}

# =========================================================
# 7. DETAILED RESULTS (FIXED WITH DATE)
# =========================================================
detailed_test = pd.DataFrame({
    'Site': loc_test.values,
    'Date': date_test.values,   # ✅ FIXED
    'Actual_VWC': y_test.values,
    'Predicted_VWC': y_pred_test
})

detailed_test['PWP_Threshold'] = detailed_test['Site'].map(pwp_map)

detailed_test['Status_Actual'] = np.where(
    detailed_test['Actual_VWC'] > detailed_test['PWP_Threshold'],
    'Available',
    'Unavailable'
)

detailed_test['Status_Predicted'] = np.where(
    detailed_test['Predicted_VWC'] > detailed_test['PWP_Threshold'],
    'Available',
    'Unavailable'
)

# Optional improvement (recommended)
detailed_test['Residual'] = detailed_test['Actual_VWC'] - detailed_test['Predicted_VWC']
detailed_test['Abs_Error'] = np.abs(detailed_test['Residual'])

detailed_test.to_csv('detailed_predictions_validation.csv', index=False)

# =========================================================
# 8. FEATURE IMPORTANCE PLOT
# =========================================================
importances = model.feature_importances_
feat_df = pd.DataFrame({
    'Feature': features,
    'Importance': importances
}).sort_values('Importance', ascending=True)

plt.figure(figsize=(10, 6))
plt.barh(feat_df['Feature'], feat_df['Importance'])
plt.title('Feature Importance of Environmental Drivers')
plt.xlabel('Importance Score')
plt.tight_layout()
plt.savefig('feature_importance.png')
plt.show()

# =========================================================
# 9. SAVE MODEL
# =========================================================
joblib.dump(model, 'best_qatar_rfr_model.pkl')

print("Final locked results generated successfully.")
print(metrics_df)