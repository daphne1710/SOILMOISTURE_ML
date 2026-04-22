import joblib
import pandas as pd
import numpy as np

# 1. Load everything
model = joblib.load('best_qatar_rfr_model.pkl')
df = pd.read_csv('Master_Training_Matrix.csv')

# 2. Generate Predictions
features = ['ALLSKY_SFC_SW_DWN', 'RH2M', 'PRECTOTCORR', 'T2M_MAX', 'T2M_MIN', 
            'Clay(%)', 'Sand(%)', 'Silt(%)', 'SOC(%)']
df['Predicted_Moisture'] = model.predict(df[features])

# 3. Define your PWP "Stress Lines" (from Step 1.3.2)
pwp_map = {
    'RawdatAlFaras': 0.1510,
    'WadiAlAbnat': 0.1096,
    'RawdatRashed': 0.0685
}

# 4. Calculate Stress Days
def check_stress(row):
    # FIXED: Changed 'ID' to 'Location_ID' to match your CSV
    site_pwp = pwp_map.get(row['Location_ID'])
    if site_pwp is None:
        return 0
    return 1 if row['Predicted_Moisture'] < site_pwp else 0

df['In_Stress'] = df.apply(check_stress, axis=1)

# 5. Summary Table for your Thesis
# FIXED: Grouping by 'Location_ID' instead of 'ID'
summary = df.groupby('Location_ID').agg({
    'Predicted_Moisture': 'mean',
    'In_Stress': ['sum', 'mean'] # sum = total days, mean = percentage
}).reset_index()

# Flattening the multi-index columns created by agg
summary.columns = ['Location_ID', 'Avg_Predicted_VWC', 'Total_Stress_Days', 'Stress_Ratio']

summary['Stress_Percentage'] = (summary['Stress_Ratio'] * 100).round(2)

print("--- FINAL RESEARCH SUMMARY ---")
print(summary[['Location_ID', 'Avg_Predicted_VWC', 'Total_Stress_Days', 'Stress_Percentage']])

# Optional: Export this summary to a CSV for your Results section
summary.to_csv('agricultural_stress_summary.csv', index=False)