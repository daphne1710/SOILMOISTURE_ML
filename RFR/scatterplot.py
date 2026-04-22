import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import r2_score

# 1. Load the Model and the Master Test Dataset
model = joblib.load('best_qatar_rfr_model.pkl')
df_test = pd.read_csv('Master_Test_Matrix.csv')

# 2. Define the exact same features used in training
features = ['ALLSKY_SFC_SW_DWN', 'RH2M', 'PRECTOTCORR', 'T2M_MAX', 'T2M_MIN', 
            'Clay_%', 'Sand_%', 'Silt_%', 'SOC_%']

# 3. GENERATE THE PREDICTIONS 
# We use the model to predict moisture and save it to a new column
X_test = df_test[features]
df_test['Predicted_Moisture'] = model.predict(X_test)

# 4. Generate Figure 3: Actual vs. Predicted Scatter Plot
plt.figure(figsize=(9, 9))

# Plot the data points
sns.scatterplot(
    x='AM_soil_moisture', 
    y='Predicted_Moisture', 
    data=df_test, 
    alpha=0.6, 
    edgecolor=None,
    color='#2ca02c',
    label='Test Data (2023-2025)'
)

# Add the 1:1 "Perfect Prediction" Line
# This helps see if the model is overestimating or underestimating
mn = min(df_test['AM_soil_moisture'].min(), df_test['Predicted_Moisture'].min())
mx = max(df_test['AM_soil_moisture'].max(), df_test['Predicted_Moisture'].max())
plt.plot([mn, mx], [mn, mx], color='red', linestyle='--', lw=2, label='Perfect Prediction (1:1)')

# Formatting the Chart
plt.title('Figure 3: Model Reliability on Unseen Test Data\n(Blind Validation Period: 2023 - 2025)', fontsize=14)
plt.xlabel('Actual SMAP Satellite Moisture (m3/m3)', fontsize=12)
plt.ylabel('Model Predicted Moisture (m3/m3)', fontsize=12)
plt.legend()
plt.grid(True, linestyle=':', alpha=0.6)
plt.tight_layout()

# Save and Show
plt.savefig('actual_vs_predicted_test.png', dpi=300)
plt.show()

print("Success! Figure 3 saved as 'actual_vs_predicted_test.png'")