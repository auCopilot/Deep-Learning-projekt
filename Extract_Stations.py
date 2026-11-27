
import json
import pandas as pd
from pathlib import Path

# ============================== Settings ==============================

BASE_DIR = Path(__file__).parent / "Data" / "DMI"
METADATA_FILE = BASE_DIR / "metadata.json"
OUTPUT_FILE = BASE_DIR / "selected_stations.json"

PARAMETERS = [
    "temp_dry",
    "humidity",
    "wind_speed",
    "pressure",
    "wind_dir"
]

COUNTRY = "DNK"
REQUIRE_ALL_PARAMETERS = True
YEARS = [2024, 2025, 2026]

# ======================================================================


# ---------------- 1. Excluded geographical areas ----------------

ISLAND_BOUNDS = {
    "Bornholm": {
        "longitude": (14.65, 15.25),
        "latitude": (54.95, 55.35),
    },
    "Anholt": {
        "longitude": (11.50, 11.70),
        "latitude": (56.65, 56.75),
    },
}


def get_excluded_island(longitude, latitude):

    for island, bounds in ISLAND_BOUNDS.items():

        lon_min, lon_max = bounds["longitude"]
        lat_min, lat_max = bounds["latitude"]

        if (
            lon_min <= longitude <= lon_max
            and lat_min <= latitude <= lat_max
        ):
            return island

    return None


# ---------------- 2. Load metadata ----------------

if not METADATA_FILE.exists():
    raise FileNotFoundError(
        f"Metadata file not found: {METADATA_FILE}"
    )

with METADATA_FILE.open("r", encoding="utf-8") as file:
    metadata = json.load(file)

features = metadata["features"]

print(f"Loaded {len(features):,} metadata features")


# ---------------- 3. Initialize station collections ----------------

stations_by_param = {
    parameter: set()
    for parameter in PARAMETERS
}

station_coordinates = {}

excluded_stations = {
    island: set()
    for island in ISLAND_BOUNDS
}


# ---------------- 4. Extract stations and coordinates ----------------

for feature in features:

    properties = feature.get("properties", {})
    geometry = feature.get("geometry") or {}

    station_id = properties.get("stationId")
    country = properties.get("country")

    # Only Danish stations
    if country != COUNTRY:
        continue

    if station_id is None:
        continue

    station_id = str(station_id)

    # Get coordinates
    coordinates = geometry.get("coordinates")

    if not coordinates or len(coordinates) < 2:
        continue

    longitude = float(coordinates[0])
    latitude = float(coordinates[1])

    # Exclude Bornholm and Anholt
    excluded_island = get_excluded_island(
        longitude,
        latitude
    )

    if excluded_island is not None:
        excluded_stations[excluded_island].add(station_id)
        continue

    # IMPORTANT:
    # parameterId is a LIST in your metadata.json
    parameter_ids = properties.get("parameterId", [])

    # Handle both list and single-string formats
    if isinstance(parameter_ids, str):
        parameter_ids = [parameter_ids]

    # Add station to each parameter it measures
    for parameter in PARAMETERS:

        if parameter in parameter_ids:
            stations_by_param[parameter].add(station_id)

    # Save station coordinates
    station_coordinates[station_id] = {
        "longitude": longitude,
        "latitude": latitude,
    }


# ---------------- 5. Select stations ----------------

print("\nStations after geographical filtering:")

for parameter in PARAMETERS:
    print(
        f"{parameter}: "
        f"{len(stations_by_param[parameter])} stations"
    )

if REQUIRE_ALL_PARAMETERS:

    selected_ids = set.intersection(
        *(stations_by_param[p] for p in PARAMETERS)
    )

else:

    selected_ids = set.union(
        *(stations_by_param[p] for p in PARAMETERS)
    )


# ---------------- 5b. Keep only stations with data in every year ----------------

stations_per_year = []

for year in YEARS:
    csv_file = BASE_DIR / f"danish_temp_dry_humidity_wind_speed_pressure_wind_dir_raw_{year}_allparams.csv"
    station_ids = set(
        pd.read_csv(csv_file, usecols=["station_id"], dtype=str)["station_id"]
    )
    stations_per_year.append(station_ids)
    print(f"{year}: {len(station_ids)} stations with data")

stations_in_all_years = set.intersection(*stations_per_year)
selected_ids &= stations_in_all_years

print(f"\nStations with data in all of {YEARS}: {len(selected_ids)}")

# Keep only selected stations
stations_by_param = {
    parameter: sorted(
        stations_by_param[parameter] & selected_ids
    )
    for parameter in PARAMETERS
}

# Keep coordinates only for selected stations
station_coordinates = {
    station_id: station_coordinates[station_id]
    for station_id in sorted(selected_ids)
    if station_id in station_coordinates
}



# ---------------- 6. Print exclusion summary ----------------

print("\nExcluded stations:")

for island, station_ids in excluded_stations.items():
    print(f"{island}: {len(station_ids)} stations")

excluded_station_ids = set.union(
    *(stations for stations in excluded_stations.values())
)

print(
    f"Total unique excluded stations: "
    f"{len(excluded_station_ids)}"
)


# ---------------- 7. Create output ----------------

output_data = {
    "country": COUNTRY,
    "parameters": PARAMETERS,
    "require_all_parameters": REQUIRE_ALL_PARAMETERS,

    "excluded_regions": list(ISLAND_BOUNDS.keys()),
    "excluded_station_count": len(excluded_station_ids),

    "stations_by_param": stations_by_param,
    "station_coordinates": station_coordinates,
}


# ---------------- 8. Save JSON ----------------

with OUTPUT_FILE.open("w", encoding="utf-8") as file:
    json.dump(output_data, file, indent=4)

print("\nSelection completed!")
print("------------------------------")

for parameter, stations in stations_by_param.items():
    print(f"{parameter}: {len(stations)} stations")

print(f"\nTotal selected stations: {len(selected_ids)}")
print(f"Stations with coordinates: {len(station_coordinates)}")

print(f"\nSaved to:\n{OUTPUT_FILE}")
