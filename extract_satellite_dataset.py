# %% ================================================================
# EUMETSAT + DMI SATELLITE DATASET EXTRACTOR
# ================================================================

"""
Creates a spatial satellite dataset for mainland Denmark.

Output:
    Satellite_Dataset/
        images/
            YYYYMMDDTHHMMSSZ.png
        station_mask/
            station_mask.png
        station_coordinates/
            station_coordinates.csv
        metadata/
            image_metadata.csv
            dataset_config.json

Satellite images:
    - EUMETSAT MTG GeoColour RGB
    - 512 x 512 pixels
    - Fixed square extent
    - Bornholm excluded

Station mapping:
    - One binary 512 x 512 image
    - Each station is represented by a 9 x 9 white marker
    - Black background
    - Pixel coordinates saved separately

All timestamps are handled in UTC.
"""


# %% ================================================================
# 0. IMPORTS
# ================================================================

import io
import json
import re
import time
import xml.etree.ElementTree as ET

from pathlib import Path

import pandas as pd
import requests

from PIL import Image, ImageDraw
from pyproj import Transformer


# %% ================================================================
# 1. SETTINGS
# ================================================================

# ------------------------------------------------
# Project paths
# ------------------------------------------------

PROJECT_DIR = Path(
    "/Users/mathias/Documents/GitHub/Deep-Learning-projekt"
)

DMI_DIR = PROJECT_DIR / "Data" / "DMI"

YEAR = 2026

YEAR_DIR = DMI_DIR / str(YEAR)

# Set this manually if automatic CSV detection finds the wrong file.
# Leave as None to search automatically.
CSV_PATH = DMI_DIR / "danish_temp_dry_humidity_wind_speed_pressure_raw_2026_allparams.csv"

# Shared station files
SELECTED_STATIONS_FILE = DMI_DIR / "selected_stations.json"
STATION_METADATA_FILE = DMI_DIR / "metadata.json"


# ------------------------------------------------
# Satellite product
# ------------------------------------------------

LAYER = "mtg_fd:rgb_geocolour"

WMS_URL = "https://view.eumetsat.int/geoserver/ows"

WMS_VERSION = "1.1.1"

IMAGE_SIZE = 512

IMAGE_FORMAT = "image/png"


# ------------------------------------------------
# Geographical area
# ------------------------------------------------

# Approximate geographical bounds for mainland Denmark.
# Bornholm is east of this area and is therefore excluded.
#
# Format:
# west, south, east, north

DENMARK_BBOX = (
    7.6,
    54.4,
    13.4,
    58.1,
)

IMAGE_CRS = "EPSG:3857"

# A square extent is calculated from DENMARK_BBOX
# after converting it to EPSG:3857.


# ------------------------------------------------
# Station mask
# ------------------------------------------------

STATION_MARKER_SIZE = 9

# Binary mask:
# 0   = background
# 255 = station


# ------------------------------------------------
# Satellite timestamp matching
# ------------------------------------------------

# Maximum difference between the DMI timestamp and
# the closest available satellite timestamp.

MAX_TIME_DIFFERENCE = pd.Timedelta("30min")


# ------------------------------------------------
# Download settings
# ------------------------------------------------

REQUEST_TIMEOUT = 120

RETRIES = 3

REQUEST_DELAY = 0.5

SKIP_EXISTING = True


# ------------------------------------------------
# Output
# ------------------------------------------------

OUTPUT_DIR = PROJECT_DIR / "Satellite_Dataset"

IMAGE_DIR = OUTPUT_DIR / "images"

MASK_DIR = OUTPUT_DIR / "station_mask"

COORDINATE_DIR = OUTPUT_DIR / "station_coordinates"

METADATA_DIR = OUTPUT_DIR / "metadata"


# ------------------------------------------------
# Testing
# ------------------------------------------------

# True:
# Only read timestamps, stations and satellite availability.
# No satellite images are downloaded.

DRY_RUN = False


# Set an integer to test only the first N timestamps.
# None means all timestamps.

MAX_IMAGES = 2000


print("Settings loaded.")


# %% ================================================================
# 2. FIND AND READ THE DMI CSV
# ================================================================

def find_csv_file():
    """
    Find the processed DMI CSV file.

    Searches both:
        Data/DMI/
        Data/DMI/2026/
    """

    if CSV_PATH is not None:
        path = Path(CSV_PATH)

        if not path.exists():
            raise FileNotFoundError(
                f"CSV file not found: {path}"
            )

        return path

    # Search the shared DMI folder and year folder.
    search_folders = [
        DMI_DIR,
        YEAR_DIR,
    ]

    candidates = []

    for folder in search_folders:

        if folder.exists():

            candidates.extend(
                folder.glob(
                    f"danish_temp_dry_humidity_wind_speed_pressure_raw_{YEAR}.csv"
                )
            )

    # Remove duplicates.
    candidates = list(set(candidates))

    if len(candidates) == 1:
        return candidates[0]

    if len(candidates) > 1:
        raise RuntimeError(
            "Multiple matching CSV files found:\n"
            + "\n".join(str(path) for path in candidates)
        )

    raise FileNotFoundError(
        f"Could not find the processed DMI CSV for {YEAR}.\n"
        f"Searched in:\n"
        f"  {DMI_DIR}\n"
        f"  {YEAR_DIR}"
    )


def read_dmi_timestamps():
    """
    Read every unique timestamp from the processed DMI CSV.
    """

    csv_file = find_csv_file()

    print(f"\nDMI CSV: {csv_file}")

    # Read only the timestamp column.
    # This avoids loading the entire weather dataset into memory.
    header = pd.read_csv(csv_file, nrows=0)

    timestamp_column = next(
        (
            column
            for column in header.columns
            if column.lower() == "observed"
        ),
        None,
    )

    if timestamp_column is None:
        raise ValueError(
            "Could not find an 'observed' column in the CSV.\n"
            f"Available columns: {list(header.columns)}"
        )

    timestamps_df = pd.read_csv(
        csv_file,
        usecols=[timestamp_column],
    )

    timestamps = pd.to_datetime(
        timestamps_df[timestamp_column],
        utc=True,
        errors="coerce",
    )

    timestamps = (
        timestamps
        .dropna()
        .drop_duplicates()
        .sort_values()
        .reset_index(drop=True)
    )

    if timestamps.empty:
        raise ValueError(
            "No valid timestamps were found in the CSV."
        )

    if MAX_IMAGES is not None:
        timestamps = timestamps.iloc[:MAX_IMAGES]

    print(f"Unique DMI timestamps: {len(timestamps):,}")
    print(f"First timestamp: {timestamps.iloc[0]}")
    print(f"Last timestamp:  {timestamps.iloc[-1]}")

    return csv_file, timestamps


# %% ================================================================
# 3. READ THE SELECTED WEATHER STATIONS
# ================================================================

def load_json(path):
    """Load a JSON file."""

    if not path.exists():
        raise FileNotFoundError(
            f"JSON file not found: {path}"
        )

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def collect_dict_records(data, parent_key=None):
    """
    Recursively collect dictionaries from nested JSON.

    This supports common structures such as:
        - A list of station dictionaries
        - GeoJSON FeatureCollections
        - Dictionaries containing a 'stations' list
        - Dictionaries keyed by station ID
    """

    records = []

    if isinstance(data, list):

        for item in data:
            records.extend(
                collect_dict_records(item)
            )

    elif isinstance(data, dict):

        # Add the parent key as a possible station ID.
        current = dict(data)

        if parent_key is not None:
            current["_parent_key"] = parent_key

        records.append(current)

        for key, value in data.items():

            if isinstance(value, (dict, list)):
                records.extend(
                    collect_dict_records(
                        value,
                        parent_key=key,
                    )
                )

    return records


def get_station_id(record):
    """Extract a station ID from a station dictionary."""

    properties = record.get("properties", {})

    possible_ids = [
        record.get("station_id"),
        record.get("stationId"),
        record.get("stationID"),
        record.get("id"),
        record.get("_parent_key"),
        properties.get("station_id"),
        properties.get("stationId"),
        properties.get("stationID"),
        properties.get("id"),
    ]

    for value in possible_ids:

        if value is not None:
            return str(value)

    return None


def get_station_coordinates(record):
    """
    Extract longitude and latitude from a station dictionary.

    Supports GeoJSON coordinates and ordinary coordinate columns.
    """

    properties = record.get("properties", {})

    longitude = None
    latitude = None

    # Ordinary coordinate fields
    longitude_fields = [
        "longitude",
        "lon",
        "long",
        "x",
    ]

    latitude_fields = [
        "latitude",
        "lat",
        "y",
    ]

    for field in longitude_fields:

        value = record.get(
            field,
            properties.get(field),
        )

        if value is not None:
            longitude = value
            break

    for field in latitude_fields:

        value = record.get(
            field,
            properties.get(field),
        )

        if value is not None:
            latitude = value
            break

    # GeoJSON geometry
    geometry = record.get("geometry")

    if (
        (longitude is None or latitude is None)
        and isinstance(geometry, dict)
    ):

        coordinates = geometry.get("coordinates")

        if coordinates and len(coordinates) >= 2:
            longitude, latitude = coordinates[:2]

    try:

        longitude = float(longitude)
        latitude = float(latitude)

    except (TypeError, ValueError):
        return None, None

    if not (
        -180 <= longitude <= 180
        and -90 <= latitude <= 90
    ):
        return None, None

    return longitude, latitude


def read_stations():
    """
    Read selected station IDs and combine them with coordinates
    from the metadata file.
    """

    selected_data = load_json(
        SELECTED_STATIONS_FILE
    )

    metadata_data = load_json(
        STATION_METADATA_FILE
    )

    selected_records = collect_dict_records(
        selected_data
    )

    metadata_records = collect_dict_records(
        metadata_data
    )

    # Extract selected station IDs.
    selected_ids = set()

    for record in selected_records:

        station_id = get_station_id(record)

        if station_id is not None:
            selected_ids.add(station_id)

    # Also support a simple list of station IDs.
    def collect_strings(data):

        values = []

        if isinstance(data, list):

            for item in data:
                values.extend(
                    collect_strings(item)
                )

        elif isinstance(data, str):

            values.append(data)

        elif isinstance(data, dict):

            for value in data.values():

                if isinstance(value, (dict, list)):
                    values.extend(
                        collect_strings(value)
                    )

        return values

    selected_ids.update(
        collect_strings(selected_data)
    )

    if not selected_ids:
        raise ValueError(
            "No station IDs could be read from "
            "selected_stations.json."
        )

    # Build metadata lookup.
    metadata_lookup = {}

    for record in metadata_records:

        station_id = get_station_id(record)

        if station_id is not None:
            metadata_lookup[station_id] = record

    stations = []

    for station_id in sorted(selected_ids):

        # First try coordinates directly in selected_stations.json.
        selected_record = next(
            (
                record
                for record in selected_records
                if get_station_id(record) == station_id
            ),
            None,
        )

        longitude = latitude = None

        if selected_record is not None:

            longitude, latitude = (
                get_station_coordinates(selected_record)
            )

        # Otherwise use metadata.json.
        if longitude is None or latitude is None:

            metadata_record = metadata_lookup.get(
                station_id
            )

            if metadata_record is not None:

                longitude, latitude = (
                    get_station_coordinates(metadata_record)
                )

        if longitude is None or latitude is None:

            print(
                f"WARNING: No coordinates found for "
                f"station {station_id}"
            )

            continue

        stations.append({
            "station_id": station_id,
            "longitude": longitude,
            "latitude": latitude,
        })

    stations_df = pd.DataFrame(stations)

    if stations_df.empty:
        raise ValueError(
            "No station coordinates could be matched. "
            "Check the structure of selected_stations.json "
            "and metadata.json."
        )

    stations_df = stations_df.drop_duplicates(
        subset="station_id"
    ).reset_index(drop=True)

    print(f"\nSelected stations with coordinates: {len(stations_df)}")

    return stations_df


# %% ================================================================
# 4. CREATE A FIXED SQUARE IMAGE EXTENT
# ================================================================

def create_square_extent(bbox):
    """
    Convert the geographical bounding box to EPSG:3857
    and expand it to a fixed square.

    Returns:
        x_min, y_min, x_max, y_max
    """

    west, south, east, north = bbox

    transformer = Transformer.from_crs(
        "EPSG:4326",
        IMAGE_CRS,
        always_xy=True,
    )

    x_min, y_min = transformer.transform(
        west,
        south,
    )

    x_max, y_max = transformer.transform(
        east,
        north,
    )

    center_x = (x_min + x_max) / 2
    center_y = (y_min + y_max) / 2

    side_length = max(
        x_max - x_min,
        y_max - y_min,
    )

    # A little extra space around Denmark.
    side_length *= 1.02

    half_side = side_length / 2

    square_extent = (
        center_x - half_side,
        center_y - half_side,
        center_x + half_side,
        center_y + half_side,
    )

    return square_extent


# %% ================================================================
# 5. CONVERT STATION LOCATIONS TO PIXEL COORDINATES
# ================================================================

def create_station_coordinates(stations_df, extent):
    """
    Convert station longitude/latitude into image pixels.

    Pixel (0, 0) is the top-left corner.
    """

    x_min, y_min, x_max, y_max = extent

    transformer = Transformer.from_crs(
        "EPSG:4326",
        IMAGE_CRS,
        always_xy=True,
    )

    pixel_stations = []

    for _, station in stations_df.iterrows():

        longitude = station["longitude"]
        latitude = station["latitude"]

        x, y = transformer.transform(
            longitude,
            latitude,
        )

        # Convert projected coordinates to pixels.
        pixel_x = int(
            round(
                (x - x_min)
                / (x_max - x_min)
                * (IMAGE_SIZE - 1)
            )
        )

        pixel_y = int(
            round(
                (y_max - y)
                / (y_max - y_min)
                * (IMAGE_SIZE - 1)
            )
        )

        # Keep only stations inside the image.
        if not (
            0 <= pixel_x < IMAGE_SIZE
            and 0 <= pixel_y < IMAGE_SIZE
        ):
            continue

        pixel_stations.append({
            "station_id": station["station_id"],
            "longitude": longitude,
            "latitude": latitude,
            "pixel_x": pixel_x,
            "pixel_y": pixel_y,
        })

    coordinates_df = pd.DataFrame(
        pixel_stations
    )

    if coordinates_df.empty:
        raise ValueError(
            "No selected stations fall inside the image extent."
        )

    print(
        f"Stations inside image extent: "
        f"{len(coordinates_df)}"
    )

    return coordinates_df


# %% ================================================================
# 6. CREATE THE BINARY STATION MASK
# ================================================================

def create_station_mask(coordinates_df):
    """
    Create a black-and-white 512 x 512 station mask.

    Each station is represented by a 9 x 9 white square.
    """

    mask = Image.new(
        mode="L",
        size=(IMAGE_SIZE, IMAGE_SIZE),
        color=0,
    )

    draw = ImageDraw.Draw(mask)

    radius = STATION_MARKER_SIZE // 2

    for _, station in coordinates_df.iterrows():

        x = int(station["pixel_x"])
        y = int(station["pixel_y"])

        draw.rectangle(
            (
                x - radius,
                y - radius,
                x + radius,
                y + radius,
            ),
            fill=255,
        )

    return mask


# %% ================================================================
# 7. READ EUMETVIEW AVAILABLE TIMESTAMPS
# ================================================================

def parse_iso_duration(value):
    """Parse an ISO-8601 duration such as PT10M or PT1H."""

    match = re.fullmatch(
        r"P(?:(\d+)D)?"
        r"(?:T(?:(\d+)H)?(?:(\d+)M)?"
        r"(?:(\d+(?:\.\d+)?)S)?)?",
        value.strip(),
    )

    if not match:
        return None

    days, hours, minutes, seconds = (
        float(group) if group else 0
        for group in match.groups()
    )

    duration = pd.Timedelta(
        days=days,
        hours=hours,
        minutes=minutes,
        seconds=seconds,
    )

    return duration if duration > pd.Timedelta(0) else None


def to_utc(value):
    """Convert a timestamp to timezone-aware UTC."""

    timestamp = pd.Timestamp(value)

    if timestamp.tzinfo is None:
        return timestamp.tz_localize("UTC")

    return timestamp.tz_convert("UTC")


def parse_time_dimension(value):
    """
    Parse a WMS time dimension.

    Supports:
        - Explicit timestamps
        - start/end intervals
        - start/end/step intervals
    """

    segments = []

    for token in value.replace("\n", "").split(","):

        token = token.strip()

        if not token:
            continue

        parts = token.split("/")

        if len(parts) >= 2:

            start = to_utc(parts[0])
            end = to_utc(parts[1])

            step = (
                parse_iso_duration(parts[2])
                if len(parts) >= 3
                else None
            )

            segments.append(
                (start, end, step)
            )

        else:

            timestamp = to_utc(parts[0])

            segments.append(
                (timestamp, timestamp, None)
            )

    return segments


def get_time_segments(layer):
    """
    Read the time dimension for the selected WMS layer.

    Time dimensions can be inherited from parent layers,
    so this function carries the parent time dimension down
    through the layer tree.
    """

    response = requests.get(
        WMS_URL,
        params={
            "service": "WMS",
            "version": "1.3.0",
            "request": "GetCapabilities",
        },
        timeout=REQUEST_TIMEOUT,
    )

    response.raise_for_status()

    root = ET.fromstring(response.content)

    def local_name(tag):
        return tag.split("}")[-1]

    def find_layer(element, inherited_time=None):

        current_time = inherited_time

        for child in element:

            if local_name(child.tag) in (
                "Dimension",
                "Extent",
            ):

                if child.get("name", "").lower() == "time":

                    current_time = child.text or ""

        name = None

        for child in element:

            if local_name(child.tag) == "Name":
                name = child.text
                break

        if name == layer:

            if current_time:
                return parse_time_dimension(
                    current_time
                )

            return None

        for child in element:

            if local_name(child.tag) == "Layer":

                result = find_layer(
                    child,
                    current_time,
                )

                if result is not None:
                    return result

        return None

    # Find the top-level capability layers.
    for element in root.iter():

        if local_name(element.tag) == "Capability":

            for child in element:

                if local_name(child.tag) == "Layer":

                    result = find_layer(child)

                    if result is not None:
                        return result

            break

    return None


def snap_to_available(requested, segments):
    """
    Find the closest available satellite timestamp.
    """

    best_time = None

    for start, end, step in segments:

        if requested <= start:
            candidate = start

        elif requested >= end:
            candidate = end

        elif step is None:

            candidate = min(
                (start, end),
                key=lambda value: abs(value - requested),
            )

        else:

            steps = round(
                (requested - start) / step
            )

            candidate = start + steps * step

            # Protect against rounding beyond the interval.
            candidate = min(
                max(candidate, start),
                end,
            )

        if (
            best_time is None
            or abs(candidate - requested)
            < abs(best_time - requested)
        ):
            best_time = candidate

    return best_time


# %% ================================================================
# 8. DOWNLOAD AND VALIDATE A SATELLITE IMAGE
# ================================================================

def download_satellite_image(timestamp, extent):
    """
    Download one GeoColour WMS image.

    The returned image is always converted to RGB and
    checked to be exactly 512 x 512 pixels.
    """

    x_min, y_min, x_max, y_max = extent

    params = {
        "service": "WMS",
        "version": WMS_VERSION,
        "request": "GetMap",
        "layers": LAYER,
        "styles": "",
        "format": IMAGE_FORMAT,
        "transparent": "false",
        "srs": IMAGE_CRS,
        "bbox": (
            f"{x_min},{y_min},{x_max},{y_max}"
        ),
        "width": IMAGE_SIZE,
        "height": IMAGE_SIZE,
        "time": timestamp.strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
    }

    last_error = None

    for attempt in range(1, RETRIES + 1):

        try:

            response = requests.get(
                WMS_URL,
                params=params,
                timeout=REQUEST_TIMEOUT,
            )

            response.raise_for_status()

            content_type = response.headers.get(
                "Content-Type",
                "",
            ).lower()

            if "image" not in content_type:

                raise ValueError(
                    "WMS returned a non-image response:\n"
                    + response.text[:500]
                )

            image = Image.open(
                io.BytesIO(response.content)
            )

            image.load()

            image = image.convert("RGB")

            if image.size != (
                IMAGE_SIZE,
                IMAGE_SIZE,
            ):

                raise ValueError(
                    f"Unexpected image size: {image.size}"
                )

            return image

        except Exception as error:

            last_error = error

            print(
                f"Attempt {attempt}/{RETRIES} failed: "
                f"{error}"
            )

            if attempt < RETRIES:
                time.sleep(2 * attempt)

    raise RuntimeError(
        f"Satellite image download failed: {last_error}"
    )


# %% ================================================================
# 9. SAVE DATASET CONFIGURATION
# ================================================================

def save_dataset_configuration(extent, csv_file):
    """Save the geographical and image settings."""

    configuration = {
        "satellite_product": LAYER,
        "wms_url": WMS_URL,
        "image_size": IMAGE_SIZE,
        "image_format": "PNG",
        "image_crs": IMAGE_CRS,
        "geographical_bbox": {
            "west": DENMARK_BBOX[0],
            "south": DENMARK_BBOX[1],
            "east": DENMARK_BBOX[2],
            "north": DENMARK_BBOX[3],
        },
        "projected_square_extent": {
            "x_min": extent[0],
            "y_min": extent[1],
            "x_max": extent[2],
            "y_max": extent[3],
        },
        "station_marker_size": STATION_MARKER_SIZE,
        "station_mask_background": 0,
        "station_mask_marker": 255,
        "station_mask_is_static": True,
        "source_csv": str(csv_file),
        "year": YEAR,
        "timestamp_timezone": "UTC",
    }

    path = METADATA_DIR / "dataset_config.json"

    with open(path, "w", encoding="utf-8") as file:

        json.dump(
            configuration,
            file,
            indent=4,
        )

    print(f"Dataset configuration saved: {path}")


# %% ================================================================
# 10. MAIN DATASET EXTRACTION
# ================================================================

def main():

    # ------------------------------------------------
    # Create output folders
    # ------------------------------------------------

    for folder in (
        IMAGE_DIR,
        MASK_DIR,
        COORDINATE_DIR,
        METADATA_DIR,
    ):
        folder.mkdir(
            parents=True,
            exist_ok=True,
        )

    # ------------------------------------------------
    # Read DMI timestamps
    # ------------------------------------------------

    csv_file, timestamps = read_dmi_timestamps()

    # ------------------------------------------------
    # Read station coordinates
    # ------------------------------------------------

    stations_df = read_stations()

    # ------------------------------------------------
    # Calculate square image extent
    # ------------------------------------------------

    extent = create_square_extent(
        DENMARK_BBOX
    )

    print("\nImage settings:")
    print(f"Resolution: {IMAGE_SIZE} x {IMAGE_SIZE}")
    print(f"Projection: {IMAGE_CRS}")
    print(f"Extent: {extent}")

    # ------------------------------------------------
    # Create station pixel coordinates
    # ------------------------------------------------

    coordinates_df = create_station_coordinates(
        stations_df,
        extent,
    )

    # ------------------------------------------------
    # Save station coordinates
    # ------------------------------------------------

    coordinate_path = (
        COORDINATE_DIR
        / "station_coordinates.csv"
    )

    coordinates_df.to_csv(
        coordinate_path,
        index=False,
    )

    print(
        f"Station coordinates saved: {coordinate_path}"
    )

    # ------------------------------------------------
    # Create and save binary station mask
    # ------------------------------------------------

    station_mask = create_station_mask(
        coordinates_df
    )

    mask_path = (
        MASK_DIR
        / "station_mask.png"
    )

    station_mask.save(mask_path)

    print(f"Station mask saved: {mask_path}")

    # ------------------------------------------------
    # Save configuration
    # ------------------------------------------------

    save_dataset_configuration(
        extent,
        csv_file,
    )

    # ------------------------------------------------
    # Read available satellite timestamps
    # ------------------------------------------------

    print("\nReading EUMETView time availability...")

    segments = get_time_segments(LAYER)

    if not segments:

        print(
            "WARNING: No time dimension was found "
            "in GetCapabilities."
        )

        print(
            "The script will try the requested DMI "
            "timestamps directly."
        )

    else:

        first_available = min(
            start for start, _, _ in segments
        )

        last_available = max(
            end for _, end, _ in segments
        )

        print(
            f"Satellite availability: "
            f"{first_available} to {last_available}"
        )

    # ------------------------------------------------
    # Match DMI timestamps to satellite timestamps
    # ------------------------------------------------

    print("\nMatching timestamps...")

    plan = []

    for requested in timestamps:

        requested = to_utc(requested)

        if segments:

            actual = snap_to_available(
                requested,
                segments,
            )

        else:

            actual = requested

        difference = abs(
            actual - requested
        )

        if difference > MAX_TIME_DIFFERENCE:

            plan.append({
                "requested_timestamp": requested,
                "satellite_timestamp": actual,
                "difference_minutes": (
                    difference.total_seconds() / 60
                ),
                "filename": "",
                "status": "no_matching_satellite_time",
            })

            continue

        filename = (
            requested.strftime("%Y%m%dT%H%M%SZ")
            + ".png"
        )

        plan.append({
            "requested_timestamp": requested,
            "satellite_timestamp": actual,
            "difference_minutes": (
                difference.total_seconds() / 60
            ),
            "filename": filename,
            "status": "planned",
        })

    plan_df = pd.DataFrame(plan)

    print(
        "\nTimestamp matching summary:"
    )

    print(
        plan_df["status"].value_counts().to_string()
    )

    if DRY_RUN:

        print("\nDRY_RUN is enabled.")
        print("No satellite images were downloaded.")

        print("\nFirst planned timestamps:")
        print(plan_df.head(10).to_string(index=False))

        return

    # ------------------------------------------------
    # Download satellite images
    # ------------------------------------------------

    successful_images = 0

    for number, row in plan_df.iterrows():

        requested = row["requested_timestamp"]
        actual = row["satellite_timestamp"]

        filename = row["filename"]

        if not filename:
            continue

        image_path = IMAGE_DIR / filename

        label = (
            f"[{number + 1}/{len(plan_df)}] "
            f"{requested:%Y-%m-%d %H:%M} UTC"
        )

        # --------------------------------------------
        # Skip images that already exist
        # --------------------------------------------

        if (
            SKIP_EXISTING
            and image_path.exists()
        ):

            try:

                with Image.open(image_path) as existing:

                    if existing.size == (
                        IMAGE_SIZE,
                        IMAGE_SIZE,
                    ):

                        print(
                            f"{label}: already exists"
                        )

                        plan_df.at[
                            number,
                            "status",
                        ] = "exists"

                        successful_images += 1

                        continue

            except Exception:
                pass

            print(
                f"{label}: existing image invalid, "
                "downloading again"
            )

        # --------------------------------------------
        # Download image
        # --------------------------------------------

        try:

            image = download_satellite_image(
                actual,
                extent,
            )

            image.save(
                image_path,
                format="PNG",
            )

            print(
                f"{label}: saved"
            )

            plan_df.at[
                number,
                "status",
            ] = "downloaded"

            successful_images += 1

        except Exception as error:

            print(
                f"{label}: FAILED - {error}"
            )

            plan_df.at[
                number,
                "status",
            ] = "failed"

        time.sleep(REQUEST_DELAY)

    # ------------------------------------------------
    # Save image metadata
    # ------------------------------------------------

    metadata_path = (
        METADATA_DIR
        / "image_metadata.csv"
    )

    plan_df.to_csv(
        metadata_path,
        index=False,
    )

    # ------------------------------------------------
    # Final summary
    # ------------------------------------------------

    print("\n" + "=" * 60)
    print("DATASET EXTRACTION FINISHED")
    print("=" * 60)

    print(
        f"Unique DMI timestamps: {len(timestamps):,}"
    )

    print(
        f"Images downloaded or already present: "
        f"{successful_images:,}"
    )

    print(
        f"Images directory: {IMAGE_DIR}"
    )

    print(
        f"Station mask: {mask_path}"
    )

    print(
        f"Station coordinates: {coordinate_path}"
    )

    print(
        f"Image metadata: {metadata_path}"
    )

    print("\nFinal status:")
    print(
        plan_df["status"].value_counts().to_string()
    )


# %% ================================================================
# 11. RUN
# ================================================================

if __name__ == "__main__":
    main()