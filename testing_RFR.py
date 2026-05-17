import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import (
    r2_score, mean_absolute_error, mean_squared_error,
    accuracy_score, confusion_matrix, classification_report,
    roc_auc_score
)

# =========================================================
# 1. LOAD MODEL
# =========================================================
model = joblib.load('best_qatar_rfr_model.pkl')

# =========================================================
# 2. LOAD DATA
# =========================================================
test_df = pd.read_csv('Master_Test_Matrix.csv')

# Clean location names
test_df['Location_ID'] = test_df['Location_ID'].str.strip()

# =========================================================
# 3. FEATURES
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

X_test = test_df[features]
y_test = test_df['AM_soil_moisture']

# =========================================================
# 4. PREDICTION
# =========================================================
y_pred = model.predict(X_test)

# =========================================================
# 5. REGRESSION METRICS
# =========================================================
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("\n========================================")
print("   OFFICIAL MODEL VALIDATION RESULTS    ")
print("        (Random Forest - 2023–2025)     ")
print("========================================")
print(f"R-squared (R2):       {r2:.4f}")
print(f"Mean Absolute Error:  {mae:.4f} m3/m3")
print(f"Root Mean Square Err: {rmse:.4f} m3/m3")

# =========================================================
# 6. PWP MAPPING (LOCATION-BASED)
# =========================================================

test_df['Location_clean'] = test_df['Location_ID'].str.replace(" ", "", regex=False)

pwp_map = {
    'UmmAlShukhoot': 0.1465,
    'RawdatRashed': 0.1263,
    'RawdatEkdaim': 0.1332
}

test_df['PWP'] = test_df['Location_clean'].map(pwp_map)

# =========================================================
# 7. BUILD RESULTS TABLE
# =========================================================
results = pd.DataFrame({
    'Actual_VWC': y_test.values,
    'Predicted_VWC': y_pred,
    'PWP': test_df['PWP'].values
})

# Remove missing PWP rows
results = results.dropna()

# =========================================================
# 8. PWP-BASED CLASSIFICATION (PHYSICAL MODEL)
# =========================================================
results['Actual_Class'] = np.where(
    results['Actual_VWC'] > results['PWP'],
    'Available',
    'Unavailable'
)

results['Predicted_Class'] = np.where(
    results['Predicted_VWC'] > results['PWP'],
    'Available',
    'Unavailable'
)

# =========================================================
# 9. CLASSIFICATION METRICS (PWP METHOD)
# =========================================================
y_true = results['Actual_Class']
y_pred_class = results['Predicted_Class']

print("\n========================================")
print("   PWP-BASED CLASSIFICATION RESULTS     ")
print("========================================")
print("Accuracy:", accuracy_score(y_true, y_pred_class))

print("\nConfusion Matrix:\n", confusion_matrix(y_true, y_pred_class))

print("\nClassification Report:\n", classification_report(y_true, y_pred_class))

# =========================================================
# 10. 🔥 BINARY DROUGHT VERSION (LIKE YOUR EXAMPLE)
# =========================================================

actual_binary = np.where(results['Actual_VWC'] <= results['PWP'], 1, 0)
pred_binary = np.where(results['Predicted_VWC'] <= results['PWP'], 1, 0)

print("\n========================================")
print("     BINARY DROUGHT DETECTION (0/1)     ")
print("========================================")
print("Confusion Matrix:\n", confusion_matrix(actual_binary, pred_binary))

print("\nClassification Report:\n", classification_report(actual_binary, pred_binary))

try:
    print("\nROC-AUC:", roc_auc_score(actual_binary, pred_binary))
except:
    print("\nROC-AUC not valid (class imbalance or single-class issue)")

# =========================================================
# 11. SAVE OUTPUT
# =========================================================
results.to_csv('rfr_classification_results.csv', index=False)

print("\nResults saved to 'rfr_classification_results.csv'")