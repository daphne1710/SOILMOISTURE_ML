import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.inspection import PartialDependenceDisplay
import shap

# =========================
# GLOBAL FONT SETTINGS
# =========================
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 12

# Load model
model = joblib.load('best_qatar_rfr_model.pkl')

# Load data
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

# =========================
# 1A. RH2M
# =========================
print("RH2M PDP...")

fig, ax = plt.subplots(figsize=(6, 4))

display = PartialDependenceDisplay.from_estimator(
    model,
    X,
    features=['RH2M'],
    grid_resolution=50,
    ax=ax
)

# IMPORTANT: override AFTER plotting
display.axes_[0][0].set_ylabel('Volumetric Water Content (m³/m³)')

plt.title('Effect of Relative Humidity (RH2M) on Soil Moisture')
plt.tight_layout()
plt.savefig("PDP_RH2M.png", dpi=300, bbox_inches='tight')
plt.close()

# =========================
# 1B. PRECIPITATION
# =========================
print("Precipitation PDP...")

fig, ax = plt.subplots(figsize=(6, 4))

display = PartialDependenceDisplay.from_estimator(
    model, X, features=['PRECTOTCORR'], grid_resolution=50, ax=ax
)

display.axes_[0][0].set_ylabel('Volumetric Water Content (m³/m³)')

plt.title('Effect of Precipitation on Soil Moisture')
plt.tight_layout()
plt.savefig("PDP_Precipitation.png", dpi=300, bbox_inches='tight')
plt.close()

# =========================
# 1C. TEMPERATURE
# =========================
print("Temperature PDP...")

fig, ax = plt.subplots(figsize=(6, 4))

display = PartialDependenceDisplay.from_estimator(
    model, X, features=['T2M_MAX'], grid_resolution=50, ax=ax
)

display.axes_[0][0].set_ylabel('Volumetric Water Content (m³/m³)')

plt.title('Effect of Maximum Temperature on Soil Moisture')
plt.tight_layout()
plt.savefig("PDP_Temperature.png", dpi=300, bbox_inches='tight')
plt.close()
# =========================
# 2. SHAP SUMMARY PLOT
# =========================
print("Generating SHAP plot...")

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)

# SHAP plot (force matplotlib control)
shap.summary_plot(
    shap_values,
    X,
    plot_type="dot",
    show=False
)

# Force font AFTER SHAP renders
plt.gcf().set_size_inches(10, 6)

for text in plt.gca().texts:
    text.set_fontname('Times New Roman')
    text.set_fontsize(12)

plt.xticks(fontname='Times New Roman', fontsize=12)
plt.yticks(fontname='Times New Roman', fontsize=12)

plt.savefig("SHAP_Summary.png", dpi=300, bbox_inches='tight')
plt.close()