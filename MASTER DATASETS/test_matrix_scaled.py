import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib

# 1. Load Soil Properties
soil_tex = pd.read_csv('soil_data.csv')

# 2. Site Config - Keys MUST match the 'ID' column in your SMAP CSV
sites_config = {
    'UmmAlShukhoot': {
        'climate': 'NORTHERN RAWDAT - TEST DATA.csv',
        'loc_name': 'Umm Al Shukhoot',
        'lat':  25.702594, 'lon': 51.371596
    },
    'RawdatRashed': {
        'climate': 'CENTRAL RAWDAT - TEST DATA.csv',
        'loc_name': 'Rawdat Rashed',
        'lat': 25.232640, 'lon': 51.212330
    },
    'RawdatEkdaim': {
        'climate': 'SOUTHERN RAWDAT - TEST DATA.csv',
        'loc_name': 'Rawdat Ekdaim',
        'lat': 24.876634, 'lon': 50.938850
    }
}

# 3. Load SMAP
smap_test = pd.read_csv('SOIL MOISTURE - AM DATA TEST.csv')
smap_test['Date'] = pd.to_datetime(smap_test['Date'])
smap_test['YEAR'] = smap_test['Date'].dt.year
smap_test['DOY'] = smap_test['Date'].dt.dayofyear

master_test_list = []

for sm_id, config in sites_config.items():
    # Note: Ensure these CSV files exist in your directory
    df_clim = pd.read_csv(config['climate'])

    # FIX: Select columns directly instead of using merge
    df_env = df_clim[['YEAR', 'DOY', 'T2M_MAX', 'T2M_MIN', 'RH2M', 'PRECTOTCORR', 'ALLSKY_SFC_SW_DWN']]

    # FIX: Use the actual long column name from your CSV
    target_col = 'Soil_Moisture_Retrieval_Data_AM_soil_moisture'
    target = smap_test[smap_test['ID'] == sm_id][['YEAR', 'DOY', 'Date', target_col]]
    
    # Rename for cleaner processing
    target = target.rename(columns={target_col: 'AM_soil_moisture'})

    site_combined = pd.merge(df_env, target, on=['YEAR', 'DOY'])

    # FIX: Corrected variable name to 'soil_tex' and column name matches
    s_props = soil_tex[soil_tex['Site'] == config['loc_name']].iloc[0]

    site_combined['Clay_%'] = s_props['Clay_%']
    site_combined['Sand_%'] = s_props['Sand_%']
    site_combined['Silt_%'] = s_props['Silt_%']
    site_combined['SOC_%'] = s_props['SOC_%']

    site_combined['Site'] = config['loc_name']
    site_combined['LAT'] = config['lat']
    site_combined['LON'] = config['lon']
    site_combined['Location_ID'] = sm_id

    master_test_list.append(site_combined)

# 4. Combine
master_test = pd.concat(master_test_list, ignore_index=True)
master_test = master_test.dropna(subset=['AM_soil_moisture'])

# Feature Engineering
master_test['T2M_RANGE'] = master_test['T2M_MAX'] - master_test['T2M_MIN']

# 5. Scaling
features_to_scale = [
    'T2M_MAX', 'T2M_MIN', 'RH2M', 'PRECTOTCORR',
    'ALLSKY_SFC_SW_DWN', 'Clay_%', 'Sand_%', 'Silt_%', 'SOC_%', 'T2M_RANGE'
]

try:
    scaler = joblib.load('scaler.pkl')
    master_test[features_to_scale] = scaler.transform(master_test[features_to_scale])
    print("Used TRAINED scaler (correct)")
except:
    scaler = StandardScaler()
    master_test[features_to_scale] = scaler.fit_transform(master_test[features_to_scale])
    print("WARNING: Used new scaler (not ideal for validation)")

# 6. Save
master_test.to_csv('Master_Test_Matrix_Scaled.csv', index=False)

print("Master Test Set Scaled Created!")
print("Shape:", master_test.shape)