import json
from pathlib import Path
import pandas as pd

data_dir = Path("Data/DMI")
metadata_file = data_dir / "metadata.json"

# Load station metadata
with metadata_file.open("r", encoding="utf-8") as file:
    metadata = json.load(file)

# Keep Danish stations that provide temp_dry
danish_temp_stations = {
    feature["properties"]["stationId"]
    for feature in metadata["features"]
    if (
        feature["properties"].get("country") == "DNK"
        and "temp_dry" in feature["properties"].get("parameterId", [])
    )
}

rows = []

# Exclude metadata.json when finding measurement files
for file in sorted(data_dir.rglob("*.txt")):
    if file == metadata_file:
        continue

    with file.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue

            document = json.loads(line)

            # Support both FeatureCollection and individual Feature
            if document.get("type") == "FeatureCollection":
                features = document["features"]
            elif document.get("type") == "Feature":
                features = [document]
            else:
                continue

            for feature in features:
                properties = feature.get("properties", {})
                station_id = properties.get("stationId")

                # Keep only Danish temp_dry measurements
                if (
                    properties.get("parameterId") == "temp_dry"
                    and station_id in danish_temp_stations
                ):
                    coordinates = feature["geometry"]["coordinates"]

                    rows.append({
                        "id": feature["id"],
                        "station_id": station_id,
                        "value": properties["value"],
                        "longitude": coordinates[0],
                        "latitude": coordinates[1],
                        "observed": properties["observed"],
                        "source_file": file.name,
                    })

# Create the DataFrame from the filtered records
df = pd.DataFrame(rows)

# Convert timestamps and sort the data
df["observed"] = pd.to_datetime(df["observed"], utc=True)
df = df.sort_values(["observed", "station_id"])

print(f"Loaded {len(df):,} Danish temp_dry measurements")
print(f"Stations: {df['station_id'].nunique()}")

df.to_csv("danish_temp_dry.csv", index=False)