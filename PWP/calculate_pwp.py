import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# =========================================================
# 1. PWP FUNCTION (Saxton–Rawls)
# =========================================================
def get_pwp(clay, sand, soc):
    """
    Permanent Wilting Point (PWP) using Saxton-Rawls equation.
    Inputs: clay, sand, SOC in %
    Output: volumetric water content (m³/m³)
    """
    S = sand / 100
    C = clay / 100
    OM = (soc * 1.724) / 100  # SOC → organic matter (fraction)

    t_1500t = (
        (-0.024 * S)
        + (0.487 * C)
        + (0.006 * OM)
        + (0.005 * S * OM)
        - (0.013 * C * OM)
        + (0.068 * S * C)
        + 0.031
    )

    pwp = t_1500t + (0.14 * t_1500t - 0.02)
    return max(pwp, 0)

# =========================================================
# 2. LOAD DATA
# =========================================================
soil_texture = pd.read_csv('soil_data.csv')
moisture_test = pd.read_csv('SOIL MOISTURE - AM DATA TEST.csv')

moisture_test['Date'] = pd.to_datetime(moisture_test['Date'])

# Target column name from your raw CSV
target_col_raw = 'Soil_Moisture_Retrieval_Data_AM_soil_moisture'

id_map = {
    'Umm Al Shukhoot': 'UmmAlShukhoot',
    'Rawdat Rashed': 'RawdatRashed',
    'Rawdat Ekdaim': 'RawdatEkdaim'
}

# =========================================================
# 3. STORAGE
# =========================================================
results = []
graph_data_list = []

# =========================================================
# 4. MAIN LOOP
# =========================================================
fig, axes = plt.subplots(len(id_map), 1, figsize=(12, 4*len(id_map)), sharex=True)

for i, (display_name, internal_id) in enumerate(id_map.items()):

    # 1. Extract Soil Properties
    tex_df = soil_texture[soil_texture['Site'] == display_name]
    if tex_df.empty:
        print(f"Missing soil data: {display_name}")
        continue
    tex = tex_df.iloc[0]

    # 2. Calculate PWP Threshold
    pwp_threshold = get_pwp(tex['Clay_%'], tex['Sand_%'], tex['SOC_%'])

    # 3. Process Moisture Data
    site_df = moisture_test[moisture_test['ID'] == internal_id].sort_values('Date').copy()
    if site_df.empty:
        continue
    
    # Rename for cleaner access
    site_df = site_df.rename(columns={target_col_raw: 'AM_soil_moisture'})

    # 4. Detect Stress
    site_df['Under_Stress'] = (site_df['AM_soil_moisture'] < pwp_threshold)
    stress_periods = site_df[site_df['Under_Stress']]
    stress_pct = site_df['Under_Stress'].mean() * 100

    # 5. Store Summary
    first_stress = stress_periods['Date'].min() if not stress_periods.empty else pd.NaT
    results.append({
        'Site': display_name,
        'Clay%': tex['Clay_%'],
        'Sand%': tex['Sand_%'],
        'SOC%': tex['SOC_%'],
        'PWP': round(pwp_threshold, 4),
        'Stress Frequency (%)': round(stress_pct, 2),
        'First Stress Date': first_stress
    })

    # 6. Store Plotting Data
    site_export_df = site_df[['Date', 'AM_soil_moisture', 'Under_Stress']].copy()
    site_export_df.insert(0, 'Site', display_name)
    site_export_df['PWP_Threshold'] = pwp_threshold
    graph_data_list.append(site_export_df)

    # 7. Visualization
    ax = axes[i]
    ax.plot(site_df['Date'], site_df['AM_soil_moisture'], label='SMAP Soil Moisture')
    ax.axhline(y=pwp_threshold, color='red', linestyle='--', label=f'PWP ({pwp_threshold:.3f})')
    ax.fill_between(site_df['Date'], 0, pwp_threshold, where=site_df['Under_Stress'], 
                    color='red', alpha=0.2, label='Stress Zone')
    
    if pd.notnull(first_stress):
        ax.axvline(x=first_stress, color='black', linestyle=':', label='First Stress Event')

    ax.set_title(display_name)
    ax.set_ylabel('VWC (m³/m³)')
    ax.legend(loc='upper right')

# =========================================================
# 5. FINAL OUTPUTS
# =========================================================
plt.xlabel('Time')
plt.tight_layout()
plt.savefig('soil_stress_analysis.png')

summary_df = pd.DataFrame(results)
summary_df.to_csv('PWP_Stress_Summary_Table.csv', index=False)

full_graph_data = pd.concat(graph_data_list, ignore_index=True)
full_graph_data.to_csv('Graph_Timeseries_Data.csv', index=False)

print("Analysis Complete!")
print(summary_df)