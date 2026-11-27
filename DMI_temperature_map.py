
import json
import html
from pathlib import Path
from urllib.parse import urlparse, parse_qs

import requests
import pandas as pd
import folium


# ============================== 1. Settings ==============================

# Project paths
PROJECT_DIR = Path(
    "/Users/mathias/Documents/GitHub/Deep-Learning-projekt"
)

DMI_DIR = PROJECT_DIR / "Data" / "DMI"
STATION_FILE = DMI_DIR / "selected_stations.json"

# DMI API settings
BASE_URL = "https://opendataapi.dmi.dk/v2/metObs"
OBSERVATION_URL = f"{BASE_URL}/collections/observation/items"

# Geographical search area: west, south, east, north
DENMARK_BBOX = "7,54,16,58"

# Observation settings
PARAMETER = "temp_dry"
PERIOD = "latest-day"
LIMIT = 100000
REQUEST_TIMEOUT = 60
MAX_OFFSET = 500000

# Map settings
MAP_CENTER = [56.0, 10.0]
MAP_ZOOM = 7
MAP_TILES = "OpenStreetMap"

# Output file
OUTPUT_PATH = Path.home() / "Desktop" / "dmi_temperature_stations.html"


# ============================== 2. Load selected stations ==============================

def load_selected_stations():
    """Load the selected station IDs from the shared JSON file."""

    if not STATION_FILE.exists():
        raise FileNotFoundError(
            f"Station file not found: {STATION_FILE}\n"
            "Run select_stations.py first."
        )

    with STATION_FILE.open("r", encoding="utf-8") as file:
        station_data = json.load(file)

    if PARAMETER not in station_data["stations_by_param"]:
        raise ValueError(
            f"{PARAMETER} is not included in selected_stations.json."
        )

    # Convert IDs to strings for consistent comparison
    selected_stations = {
        str(station_id)
        for station_id in station_data["stations_by_param"][PARAMETER]
    }

    if not selected_stations:
        raise ValueError("No selected stations found.")

    print(f"Loaded {len(selected_stations)} selected stations.")
    print(f"Parameter: {PARAMETER}")

    return selected_stations


selected_stations = load_selected_stations()


# ============================== 3. Retrieve observations ==============================

def retrieve_observations():
    """Retrieve DMI observations using API pagination."""

    observations = []
    url = OBSERVATION_URL

    params = {
        "parameterId": PARAMETER,
        "bbox": DENMARK_BBOX,
        "period": PERIOD,
        "limit": LIMIT,
    }

    print("\nRetrieving observations from DMI...")

    while url:

        response = requests.get(
            url,
            params=params,
            timeout=REQUEST_TIMEOUT,
        )

        response.raise_for_status()
        data = response.json()

        page_observations = data.get("features", [])
        observations.extend(page_observations)

        print(f"Observations retrieved: {len(observations):,}")

        # Find the next page
        next_url = next(
            (
                link.get("href")
                for link in data.get("links", [])
                if link.get("rel") == "next" and link.get("href")
            ),
            None,
        )

        # Check maximum pagination offset
        if next_url:

            next_offset = int(
                parse_qs(urlparse(next_url).query).get("offset", ["0"])[0]
            )

            if next_offset > MAX_OFFSET:
                print("Reached DMI's maximum pagination offset.")
                break

        url = next_url

        # Next URL already contains its query parameters
        params = None

    return observations


observations = retrieve_observations()

print(f"\nTotal observations retrieved: {len(observations):,}")


# ============================== 4. Process station data ==============================

def process_station_data(observations):
    """Filter selected stations and keep their latest observation."""

    station_data = []

    for observation in observations:

        properties = observation.get("properties", {})
        geometry = observation.get("geometry")

        if not geometry or not geometry.get("coordinates"):
            continue

        station_id = properties.get("stationId")
        observed = properties.get("observed")
        temperature = properties.get("value")

        if station_id is None or observed is None:
            continue

        # Only keep stations from selected_stations.json
        if str(station_id) not in selected_stations:
            continue

        coordinates = geometry["coordinates"]

        if len(coordinates) < 2:
            continue

        longitude, latitude = coordinates[:2]

        station_data.append({
            "station_id": station_id,
            "latitude": latitude,
            "longitude": longitude,
            "temperature": temperature,
            "observed": observed,
        })

    temperature_df = pd.DataFrame(station_data)

    if temperature_df.empty:
        raise ValueError(
            "No observations found for the selected stations."
        )

    # Convert observation timestamps
    temperature_df["observed"] = pd.to_datetime(
        temperature_df["observed"],
        utc=True,
        errors="coerce",
    )

    temperature_df = temperature_df.dropna(subset=["observed"])

    # Sort newest first
    temperature_df = temperature_df.sort_values(
        "observed",
        ascending=False,
    )

    # Keep only the latest observation per station
    temperature_df = temperature_df.drop_duplicates(
        subset="station_id",
        keep="first",
    ).reset_index(drop=True)

    return temperature_df


temperature_df = process_station_data(observations)

print(f"\nSelected stations with observations: {len(temperature_df)}")

print("\nStation data:")
print(temperature_df.head().to_string(index=False))


# ============================== 5. Prepare station popups ==============================

def create_station_popup(station):
    """Create HTML popup content for one weather station."""

    temperature = station["temperature"]

    if pd.notna(temperature):
        temperature_text = f"{temperature:.1f} °C"
    else:
        temperature_text = "Not available"

    station_id = html.escape(str(station["station_id"]))

    observed_text = html.escape(
        station["observed"].strftime("%Y-%m-%d %H:%M UTC")
    )

    return f"""
    <b>Weather station</b><br>
    Station ID: {station_id}<br>
    Temperature: {temperature_text}<br>
    Observed: {observed_text}
    """


# ============================== 6. Create map ==============================

def create_station_map(stations):
    """Create a Folium map showing the selected weather stations."""

    weather_map = folium.Map(
        location=MAP_CENTER,
        zoom_start=MAP_ZOOM,
        tiles=MAP_TILES,
    )

    for _, station in stations.iterrows():

        popup_text = create_station_popup(station)

        folium.CircleMarker(
            location=[
                station["latitude"],
                station["longitude"],
            ],
            radius=5,
            color="red",
            fill=True,
            fill_color="red",
            fill_opacity=0.8,
            popup=folium.Popup(
                popup_text,
                max_width=300,
            ),
        ).add_to(weather_map)

    return weather_map


temperature_map = create_station_map(temperature_df)

print("\nMap created.")


# ============================== 7. Save map ==============================

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

temperature_map.save(str(OUTPUT_PATH))

print(f"\nMap saved to: {OUTPUT_PATH}")
