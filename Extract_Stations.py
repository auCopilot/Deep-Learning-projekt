
import json
from pathlib import Path

# ============================== Settings ==============================

BASE_DIR = Path(
    "/Users/mathias/Documents/GitHub/Deep-Learning-projekt/Data/DMI"
)

METADATA_FILE = BASE_DIR / "metadata.json"
OUTPUT_FILE = BASE_DIR / "selected_stations.json"

PARAMETERS = ["temp_dry", "humidity", "wind_speed", "pressure"]
COUNTRY = "DNK"

REQUIRE_ALL_PARAMETERS = True

# Bornholm exclusion boundaries
BORNHOLM_LON_MIN = 14.65
BORNHOLM_LON_MAX = 15.25

BORNHOLM_LAT_MIN = 54.95
BORNHOLM_LAT_MAX = 55.35

# ======================================================================

PARAMETERS = list(dict.fromkeys(PARAMETERS))


# ---------------- 1. Read metadata ----------------

with METADATA_FILE.open("r", encoding="utf-8") as file:
    metadata_features = json.load(file)["features"]


# ---------------- 2. Exclude Bornholm ----------------

def is_bornholm(feature):

    coordinates = feature.get("geometry", {}).get("coordinates")

    if not coordinates or len(coordinates) < 2:
        return False

    longitude, latitude = coordinates[:2]

    return (
        BORNHOLM_LON_MIN <= longitude <= BORNHOLM_LON_MAX
        and BORNHOLM_LAT_MIN <= latitude <= BORNHOLM_LAT_MAX
    )


# Identify stations located on Bornholm
excluded_stations = {
    feature["properties"]["stationId"]
    for feature in metadata_features
    if is_bornholm(feature)
}

# Remove Bornholm stations from metadata
features_without_bornholm = [
    feature
    for feature in metadata_features
    if not is_bornholm(feature)
]

print(f"Excluded {len(excluded_stations)} Bornholm stations")


# ---------------- 3. Find stations ----------------

stations_by_param = {
    param: {
        feature["properties"]["stationId"]
        for feature in features_without_bornholm
        if feature["properties"].get("country") == COUNTRY
        and param in feature["properties"].get("parameterId", [])
    }
    for param in PARAMETERS
}


# ---------------- 4. Apply station requirements ----------------

print("\nStations found:")

for param, stations in stations_by_param.items():
    print(f"{param}: {len(stations)} stations")


if REQUIRE_ALL_PARAMETERS:

    # Keep only stations measuring every parameter
    common_stations = set.intersection(*stations_by_param.values())

    if not common_stations:
        raise SystemExit("No station measures all parameters.")

    stations_by_param = {
        param: common_stations
        for param in PARAMETERS
    }

    print(
        f"\nStations measuring all parameters: "
        f"{len(common_stations)}"
    )


# ---------------- 5. Prepare output ----------------

output = {
    "country": COUNTRY,
    "parameters": PARAMETERS,
    "require_all_parameters": REQUIRE_ALL_PARAMETERS,
    "excluded_regions": ["Bornholm"],
    "excluded_station_count": len(excluded_stations),
    "stations_by_param": {
        param: sorted(stations)
        for param, stations in stations_by_param.items()
    }
}


# ---------------- 6. Save station list ----------------

with OUTPUT_FILE.open("w", encoding="utf-8") as file:
    json.dump(output, file, indent=4)

total_stations = len(set.union(*stations_by_param.values()))

print("\nStation selection completed!")
print(f"Total selected stations: {total_stations}")
print(f"Parameters: {PARAMETERS}")
print(f"Country: {COUNTRY}")
print(f"Bornholm excluded: Yes")
print(f"Saved to: {OUTPUT_FILE}")
