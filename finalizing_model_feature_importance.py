import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# =========================================================
# 1. LOAD DATA
# =========================================================
df = pd.read_csv('Master_Train_Matrix.csv')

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

# =========================================================
# 2. TRAIN RANDOM FOREST (LOCKED HYPERPARAMETERS)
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

model.fit(X, y)

# =========================================================
# 3. TRAIN PERFORMANCE (OPTIONAL CHECK)
# =========================================================
y_pred_train = model.predict(X)

r2 = r2_score(y, y_pred_train)
mae = mean_absolute_error(y, y_pred_train)
rmse = np.sqrt(mean_squared_error(y, y_pred_train))

print("\n=== LOCKED RANDOM FOREST PERFORMANCE (TRAIN SET) ===")
print(f"R²: {r2:.4f}")
print(f"MAE: {mae:.4f}")
print(f"RMSE: {rmse:.4f}")

# =========================================================
# 4. SAVE FINAL MODEL
# =========================================================
joblib.dump(model, 'best_qatar_rfr_model.pkl')

print("\nModel saved as 'best_qatar_rfr_model.pkl'")

# =========================================================
# FEATURE IMPORTANCE EXTRACTION
# =========================================================
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 12

importances = model.feature_importances_

feat_df = pd.DataFrame({
    'Feature': features,
    'Importance': importances
}).sort_values('Importance', ascending=True)

# =========================================================
# PLOT (HORIZONTAL BAR)
# =========================================================
plt.figure(figsize=(10, 6))

plt.barh(feat_df['Feature'], feat_df['Importance'])

plt.title('Feature Importance of Environmental Drivers (Random Forest)', fontsize=12)
plt.xlabel('Importance Score', fontsize=12)
plt.ylabel('Environmental Variables', fontsize=12)

# Ensure tick labels also follow font size
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
# Save figure for thesis / paper 
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
plt.show()

# =========================================================
# PRINT FEATURE IMPORTANCE TO TERMINAL
# =========================================================
print("\n=== FEATURE IMPORTANCE (SORTED) ===")
print(feat_df.to_string(index=False))