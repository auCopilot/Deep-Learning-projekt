import html
import json
from pathlib import Path

import folium
import pandas as pd
import requests

# ============================== Settings ==============================

# Locate the project folder relative to this script (no hardcoded user paths).
# Falls back to the working directory when run in Jupyter, where __file__ isn't defined.
HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
PROJECT_DIR = next((p for p in [HERE, *HERE.parents] if (p / "Data" / "DMI").exists()), HERE)

DMI_DIR = PROJECT_DIR / "Data" / "DMI"
STATION_FILE = DMI_DIR / "selected_stations.json"
OUTPUT_PATH = DMI_DIR / "dmi_temperature_stations.html"

BASE_URL = "https://opendataapi.dmi.dk/v2/metObs/collections"
PARAMETER = "temp_dry"
BBOX = "7,54,16,58"  # west, south, east, north


def get_features(collection, **params):
    """Fetch all features from a DMI metObs collection."""
    response = requests.get(
        f"{BASE_URL}/{collection}/items",
        params={"bbox": BBOX, "limit": 100000, **params},
        timeout=60,
    )
    response.raise_for_status()
    return response.json()["features"]


# ============================== Load data ==============================

with STATION_FILE.open(encoding="utf-8") as file:
    selected = {str(s) for s in json.load(file)["stations_by_param"][PARAMETER]}

names = {
    str(f["properties"]["stationId"]): f["properties"].get("name")
    for f in get_features("station")
}

rows = []
for f in get_features("observation", parameterId=PARAMETER, period="latest-day"):
    p, g = f["properties"], f.get("geometry")
    if g and str(p["stationId"]) in selected:
        rows.append({
            "id": str(p["stationId"]),
            "lon": g["coordinates"][0],
            "lat": g["coordinates"][1],
            "temp": p["value"],
            "observed": p["observed"],
        })

df = pd.DataFrame(rows)
if df.empty:
    raise ValueError("No observations found for the selected stations.")

# Latest observation per station, with station name (falls back to the ID)
df["observed"] = pd.to_datetime(df["observed"], utc=True)
df = df.sort_values("observed").drop_duplicates("id", keep="last")
df["name"] = df["id"].map(names).fillna(df["id"])

print(f"Stations with observations: {len(df)}")


# ============================== Map ==============================

weather_map = folium.Map(location=[56.0, 10.0], zoom_start=7)

for s in df.itertuples():
    temp = f"{s.temp:.1f} °C" if pd.notna(s.temp) else "Not available"
    popup = (
        f"<b>{html.escape(s.name)}</b><br>"
        f"Station ID: {s.id}<br>"
        f"Temperature: {temp}<br>"
        f"Observed: {s.observed:%Y-%m-%d %H:%M UTC}"
    )
    folium.CircleMarker(
        location=[s.lat, s.lon],
        radius=5,
        color="red",
        fill=True,
        fill_opacity=0.8,
        popup=folium.Popup(popup, max_width=300),
    ).add_to(weather_map)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
weather_map.save(str(OUTPUT_PATH))
print(f"Map saved to: {OUTPUT_PATH}")