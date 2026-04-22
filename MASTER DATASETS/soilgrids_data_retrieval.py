import requests
import pandas as pd
import numpy as np

def get_soil(lat, lon):
    url = (
        f"https://rest.isric.org/soilgrids/v2.0/properties/query"
        f"?lat={lat}&lon={lon}"
        f"&property=clay&property=sand&property=silt&property=soc"
        f"&depth=0-5cm&value=mean"
    )

    try:
        r = requests.get(url).json()
        layers = r["properties"]["layers"]

        vals = {}

        for layer in layers:
            name = layer["name"]
            value = layer["depths"][0]["values"]["mean"]

            if value is not None:
                if name == "soc":
                    vals[name] = value / 100   # SOC is in g/kg, convert to %
                else:
                    vals[name] = value / 10    # clay, sand, silt
            else:
                vals[name] = None

        return vals

    except Exception as e:
        print(f"Error at {lat}, {lon}: {e}")
        return {"clay": None, "sand": None, "silt": None, "soc": None}


def sample_area(lat, lon, site_name):
    offsets = [-0.01, 0, 0.01]

    clay_vals, sand_vals, silt_vals, soc_vals = [], [], [], []

    for dlat in offsets:
        for dlon in offsets:
            data = get_soil(lat + dlat, lon + dlon)

            if data["clay"] is not None:
                clay_vals.append(data["clay"])
            if data["sand"] is not None:
                sand_vals.append(data["sand"])
            if data["silt"] is not None:
                silt_vals.append(data["silt"])
            if data["soc"] is not None:
                soc_vals.append(data["soc"])

    return {
        "Site": site_name,
        "Latitude": lat,
        "Longitude": lon,
        "Clay_%": np.mean(clay_vals) if clay_vals else None,
        "Sand_%": np.mean(sand_vals) if sand_vals else None,
        "Silt_%": np.mean(silt_vals) if silt_vals else None,
        "SOC_%": np.mean(soc_vals) if soc_vals else None
    }

# Rawdat Locations
sites = [
    ("Umm Al Shukhoot", 25.702594, 51.371596),
    ("Rawdat Rashed", 25.23264, 51.21233),
    ("Rawdat Ekdaim", 24.876634, 50.938850),
]

results = []

for name, lat, lon in sites:
    results.append(sample_area(lat, lon, name))

df = pd.DataFrame(results)

print(df)
df.to_csv("soil_data.csv", index=False)