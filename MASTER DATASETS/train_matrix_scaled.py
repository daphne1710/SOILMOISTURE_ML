import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib

# 1. Load Soil Properties
soil_tex = pd.read_csv('soil_data.csv')

# 2. Site Config - Ensure these filenames exist in your folder
sites_config = {
    'UmmAlShukhoot': {
        'climate': 'NORTHERN RAWDAT - TRAIN DATA.csv',
        'loc_name': 'Umm Al Shukhoot',
        'lat': 25.702594, 'lon': 51.371596
    },
    'RawdatRashed': {
        'climate': 'CENTRAL RAWDAT - TRAIN DATA.csv',
        'loc_name': 'Rawdat Rashed',
        'lat': 25.232640, 'lon': 51.212330
    },
    'RawdatEkdaim': {
        'climate': 'SOUTHERN RAWDAT - TRAIN DATA.csv',
        'loc_name': 'Rawdat Ekdaim',
        'lat': 24.876634, 'lon': 50.938850
    }
}

# 3. Load SMAP (Target)
smap_train = pd.read_csv('SOIL MOISTURE - AM DATA TRAIN.csv')
smap_train['Date'] = pd.to_datetime(smap_train['Date'])
smap_train['YEAR'] = smap_train['Date'].dt.year
smap_train['DOY'] = smap_train['Date'].dt.dayofyear

master_train_list = []

for sm_id, config in sites_config.items():
    # Load weather data
    df_clim = pd.read_csv(config['climate'])

    # Select weather columns
    df_env = df_clim[['YEAR', 'DOY', 'T2M_MAX', 'T2M_MIN', 'RH2M', 'PRECTOTCORR', 'ALLSKY_SFC_SW_DWN']]

    # Select target
    target_col = 'Soil_Moisture_Retrieval_Data_AM_soil_moisture'
    target = smap_train[smap_train['ID'] == sm_id][['YEAR', 'DOY', 'Date', target_col]]
    
    # Rename target for the matrix
    target = target.rename(columns={target_col: 'AM_soil_moisture'})

    # Merge weather and target
    site_combined = pd.merge(df_env, target, on=['YEAR', 'DOY'])

    # Match soil properties (Fixed names to use _ from your CSV)
    s_props = soil_tex[soil_tex['Site'] == config['loc_name']].iloc[0]
    site_combined['Clay_%'] = s_props['Clay_%']
    site_combined['Sand_%'] = s_props['Sand_%']
    site_combined['Silt_%'] = s_props['Silt_%']
    site_combined['SOC_%'] = s_props['SOC_%']

    # Metadata
    site_combined['Site'] = config['loc_name']
    site_combined['LAT'] = config['lat']
    site_combined['LON'] = config['lon']
    site_combined['Location_ID'] = sm_id

    master_train_list.append(site_combined)

# 4. Combine
master_train = pd.concat(master_train_list, ignore_index=True)
master_train = master_train.dropna(subset=['AM_soil_moisture'])

# Feature Engineering
master_train['T2M_RANGE'] = master_train['T2M_MAX'] - master_train['T2M_MIN']

# 5. Scaling (Required for MLR)
features_to_scale = [
    'T2M_MAX', 'T2M_MIN', 'RH2M', 'PRECTOTCORR',
    'ALLSKY_SFC_SW_DWN', 'Clay_%', 'Sand_%', 'Silt_%', 'SOC_%', 'T2M_RANGE'
]

scaler = StandardScaler()
# FIXED: Changed variable name to master_train to resolve NameError
master_train[features_to_scale] = scaler.fit_transform(master_train[features_to_scale])

# ✅ SAVE SCALER (Required to scale your test data later)
joblib.dump(scaler, 'scaler.pkl')

# 6. Save final scaled matrix
master_train.to_csv('Master_Train_Matrix_Scaled.csv', index=False)

print("Master Train Set Scaled Created!")
print("Shape:", master_train.shape)
print("Features Scaled:", features_to_scale)