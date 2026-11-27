
import json
from pathlib import Path

# ============================== Settings ==============================

YEAR = 2026

BASE_DIR = Path(
    "/Users/mathias/Documents/GitHub/Deep-Learning-projekt/Data/DMI"
)

DATA_DIR = BASE_DIR / str(YEAR)
METADATA_FILE = DATA_DIR / "metadata.json"
OUTPUT_FILE = DATA_DIR / "selected_stations.json"

PARAMETERS = ["temp_dry", "humidity", "wind_speed", "pressure"]
COUNTRY = "DNK"

REQUIRE_ALL_PARAMETERS = True

# ======================================================================

PARAMETERS = list(dict.fromkeys(PARAMETERS))


# ---------------- 1. Read metadata ----------------

with METADATA_FILE.open("r", encoding="utf-8") as file:
    metadata_features = json.load(file)["features"]


# ---------------- 2. Find stations ----------------

stations_by_param = {
    param: {
        feature["properties"]["stationId"]
        for feature in metadata_features
        if feature["properties"].get("country") == COUNTRY
        and param in feature["properties"].get("parameterId", [])
    }
    for param in PARAMETERS
}


# ---------------- 3. Apply station requirements ----------------

print("Stations found in metadata:")

for param, stations in stations_by_param.items():
    print(f"{param}: {len(stations)} stations")


if REQUIRE_ALL_PARAMETERS:

    common_stations = set.intersection(*stations_by_param.values())

    if not common_stations:
        raise SystemExit("No stations measure all parameters.")

    stations_by_param = {
        param: common_stations
        for param in PARAMETERS
    }

    print(f"\nStations measuring all parameters: {len(common_stations)}")


# ---------------- 4. Prepare output ----------------

output = {
    "year": YEAR,
    "country": COUNTRY,
    "parameters": PARAMETERS,
    "require_all_parameters": REQUIRE_ALL_PARAMETERS,
    "stations_by_param": {
        param: sorted(stations)
        for param, stations in stations_by_param.items()
    }
}


# ---------------- 5. Save station list ----------------

with OUTPUT_FILE.open("w", encoding="utf-8") as file:
    json.dump(output, file, indent=4)

total_stations = len(set.union(*stations_by_param.values()))

print(f"\nSaved {total_stations} selected stations.")
print(f"Output: {OUTPUT_FILE}")
