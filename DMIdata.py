"""
DMI data extraction (optimized).

Run as a script:  python DMIdata.py
Do NOT paste into a Jupyter cell: on macOS multiprocessing uses "spawn", which
needs the __main__ guard and importable worker functions.

Requires pandas >= 2.0 (format="ISO8601").
Optional speedup:  pip install orjson
"""

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

try:
    import orjson  # pip install orjson

    _loads = orjson.loads
except ImportError:
    _loads = json.loads


# ============================== Settings ==============================

year = 2026

BASE_DIR = Path(
    "/Users/mathias/Documents/GitHub/Deep-Learning-projekt/Data/DMI"
)

DATA_DIR = BASE_DIR / str(year)
STATION_FILE = BASE_DIR / "selected_stations.json"

PARAMETERS = ["temp_dry", "humidity", "wind_speed", "pressure", "wind_dir"]
COUNTRY = "DNK"

# Hourly aggregation:
# Each interval is [HH:00, next HH:00), timestamped at HH:30 UTC.
TIME_INTERVAL = "1h"
MIN_OBSERVATIONS = 3

# Save both raw and hourly datasets.
SAVE_RAW_DATA = True

RAW_OUTPUT_FILE = (
    BASE_DIR
    / f"danish_temp_dry_humidity_wind_speed_pressure_wind_dir_raw_{year}_allparams.csv"
)

HOURLY_OUTPUT_FILE = (
    BASE_DIR
    / f"danish_temp_dry_humidity_wind_speed_pressure_wind_dir_hourly_{year}_allparams.csv"
)

FILE_PATTERN = "*.txt"

# Lookup structures used by the worker processes.
PARAM_SET = frozenset(PARAMETERS)
PARAM_DTYPE = pd.CategoricalDtype(PARAMETERS)


# ============================== Helper functions ==============================

def load_selected_stations():
    """Load selected station IDs and coordinates from selected_stations.json."""

    if not STATION_FILE.exists():
        raise FileNotFoundError(
            f"Selected station file not found: {STATION_FILE}"
        )

    with STATION_FILE.open("r", encoding="utf-8") as file:
        station_data = json.load(file)

    stations_by_param = station_data.get("stations_by_param", {})

    selected_by_param = {
        parameter: set(
            map(str, stations_by_param.get(parameter, []))
        )
        for parameter in PARAMETERS
    }

    # Use the intersection if all parameters are required.
    if station_data.get("require_all_parameters", True):
        selected_ids = set.intersection(
            *(selected_by_param[p] for p in PARAMETERS)
        )
    else:
        selected_ids = set.union(
            *(selected_by_param[p] for p in PARAMETERS)
        )

    # Load coordinates for selected stations.
    coordinates = station_data.get("station_coordinates", {})

    station_coordinates = {
        str(station_id): {
            "longitude": float(values["longitude"]),
            "latitude": float(values["latitude"]),
        }
        for station_id, values in coordinates.items()
        if str(station_id) in selected_ids
        and values.get("longitude") is not None
        and values.get("latitude") is not None
    }

    missing_coordinates = selected_ids - set(station_coordinates)

    if missing_coordinates:
        print(
            f"Warning: {len(missing_coordinates)} selected stations "
            "have no coordinates in selected_stations.json."
        )

    print(f"Selected stations: {len(selected_ids)}")
    print(f"Stations with coordinates: {len(station_coordinates)}")

    return selected_ids, station_coordinates, station_data


def read_geojson_features(file_path):
    """
    Read DMI measurement files.

    Supports:
    1. A single GeoJSON document containing a FeatureCollection.
    2. A single JSON Feature.
    3. Newline-delimited JSON (one JSON object per line).
    """

    # Read bytes: orjson (and json) parse bytes directly, skipping a decode.
    content = file_path.read_bytes()

    # First, try reading the entire file as one JSON document.
    try:
        data = _loads(content)

        if isinstance(data, dict):
            if "features" in data:
                return data["features"]

            if data.get("type") == "Feature":
                return [data]

            return [data]

        if isinstance(data, list):
            return data

    except json.JSONDecodeError:
        pass

    # If the entire file is not valid JSON, try NDJSON.
    features = []

    for line_number, line in enumerate(content.splitlines(), start=1):

        if not line.strip():
            continue

        try:
            record = _loads(line)

        except json.JSONDecodeError as error:
            raise ValueError(
                f"Invalid JSON in {file_path.name}, "
                f"line {line_number}: {error}"
            ) from error

        if isinstance(record, dict):

            if "features" in record:
                features.extend(record["features"])

            elif record.get("type") == "Feature":
                features.append(record)

            else:
                features.append(record)

        elif isinstance(record, list):
            features.extend(record)

    return features


# ------------------------------ Parallel reading ------------------------------

_selected_ids = frozenset()
_station_dtype = None


def _init_worker(selected_ids):
    """Runs once in each worker process."""

    global _selected_ids, _station_dtype
    _selected_ids = selected_ids
    _station_dtype = pd.CategoricalDtype(sorted(selected_ids))


def _read_file(file_path):
    """Runs in a worker process. Returns (name, frame, coords, error)."""

    try:
        features = read_geojson_features(file_path)
    except Exception as error:
        return file_path.name, None, {}, f"{type(error).__name__}: {error}"

    observed_list, station_list, parameter_list, value_list = [], [], [], []
    coords = {}

    for feature in features:
        properties = feature.get("properties") or {}

        # Cheapest rejection first.
        parameter = properties.get("parameterId")
        if parameter not in PARAM_SET:
            continue

        station_id = properties.get("stationId")
        if station_id is None:
            continue
        station_id = str(station_id)
        if station_id not in _selected_ids:
            continue

        observed = properties.get("observed")
        if observed is None:
            continue

        try:
            value = float(properties.get("value"))
        except (TypeError, ValueError):
            continue

        observed_list.append(observed)
        station_list.append(station_id)
        parameter_list.append(parameter)
        value_list.append(value)

        # Coordinates once per station per file, not once per record.
        if station_id not in coords:
            xy = (feature.get("geometry") or {}).get("coordinates") or []
            if len(xy) >= 2 and xy[0] is not None and xy[1] is not None:
                coords[station_id] = (xy[0], xy[1])

    if not observed_list:
        return file_path.name, None, coords, None

    frame = pd.DataFrame(
        {
            "observed": pd.to_datetime(
                observed_list, utc=True, format="ISO8601", errors="coerce"
            ),
            "station_id": pd.Categorical(station_list, dtype=_station_dtype),
            "parameter": pd.Categorical(parameter_list, dtype=PARAM_DTYPE),
            "value": np.asarray(value_list, dtype="float64"),
        }
    ).dropna(subset=["observed", "value"])

    return file_path.name, frame, coords, None


def extract_measurements(selected_ids):
    """Read selected station measurements from the year folder (parallel)."""

    if not DATA_DIR.exists():
        raise FileNotFoundError(
            f"Year data folder not found: {DATA_DIR}"
        )

    files = sorted(DATA_DIR.rglob(FILE_PATTERN))

    if not files:
        raise FileNotFoundError(
            f"No {FILE_PATTERN} files found under: {DATA_DIR}"
        )

    print(f"\nFound {len(files):,} measurement files.")

    frames = []
    found_coordinates = {}
    n_workers = max(1, (os.cpu_count() or 2) - 1)

    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_worker,
        initargs=(frozenset(selected_ids),),
    ) as pool:
        results = pool.map(_read_file, files, chunksize=4)

        for name, frame, coords, error in tqdm(
            results, total=len(files), desc="Reading DMI files"
        ):
            if error:
                print(f"\nCould not read {name}: {error}")
                continue

            if frame is not None and not frame.empty:
                frames.append(frame)

            for station_id, (lon, lat) in coords.items():
                found_coordinates.setdefault(
                    station_id,
                    {"longitude": float(lon), "latitude": float(lat)},
                )

    if not frames:
        raise ValueError(
            "No measurements were found for the selected stations "
            "and parameters. Check the station file and measurement files."
        )

    df = pd.concat(frames, ignore_index=True)

    print(f"\nMeasurements after cleaning: {len(df):,}")
    print(f"Stations with measurements: {df['station_id'].nunique()}")

    return df, found_coordinates


# ------------------------------ Coordinates ------------------------------

def update_station_coordinates(station_data, found_coordinates):
    """Update selected_stations.json with coordinates found in measurements."""

    updated_coordinates = (
        station_data.get("station_coordinates", {}).copy()
    )
    updated_coordinates.update(found_coordinates)

    station_data["station_coordinates"] = updated_coordinates

    with STATION_FILE.open("w", encoding="utf-8") as file:
        json.dump(station_data, file, indent=4)

    print(f"Updated station coordinates in: {STATION_FILE}")


def add_coordinates(frame, station_coordinates):
    """Attach lon/lat via a per-category lookup (vectorised, no merge)."""

    categories = frame["station_id"].cat.categories
    codes = frame["station_id"].cat.codes.to_numpy()

    lon = np.array(
        [
            station_coordinates.get(s, {}).get("longitude", np.nan)
            for s in categories
        ],
        dtype="float64",
    )
    lat = np.array(
        [
            station_coordinates.get(s, {}).get("latitude", np.nan)
            for s in categories
        ],
        dtype="float64",
    )

    frame["longitude"] = lon[codes]
    frame["latitude"] = lat[codes]

    return frame


# ------------------------------ Wide and hourly data ------------------------------

def create_wide_data(df, station_coordinates):
    """
    Convert long measurements into one row per station and timestamp.

    Duplicate observations (same station, parameter and timestamp) are
    averaged, then pivoted, in a single groupby/unstack step.
    """

    wide = (
        df.groupby(
            ["observed", "station_id", "parameter"],
            observed=True,
        )["value"]
        .mean()
        .unstack("parameter")
    )

    wide.columns = wide.columns.astype(str)

    # Ensure all requested parameter columns exist (missing ones become NaN).
    wide = wide.reindex(columns=PARAMETERS).reset_index()
    wide.columns.name = None

    wide = add_coordinates(wide, station_coordinates)

    # groupby already sorted by (observed, station_id), so no extra sort needed.
    return wide[
        [
            "observed",
            "station_id",
            "longitude",
            "latitude",
            *PARAMETERS,
        ]
    ]


def create_hourly_data(wide, station_coordinates):
    """
    Create hourly averages for each station.

    Bins:
        10:00 <= observation < 11:00
        11:00 <= observation < 12:00

    Timestamps:
        10:30
        11:30

    Each parameter is averaged independently and requires at least
    MIN_OBSERVATIONS non-missing observations within that hour.
    wind_dir uses a circular (vector) mean; all other parameters use
    the arithmetic mean.
    """

    print("\nCreating hourly averages...")

    # Identify the start of each hourly interval.
    hour = wide["observed"].dt.floor(TIME_INTERVAL)

    values = wide[PARAMETERS].copy()

    # Wind direction is circular (350 deg and 10 deg average to 0 deg, not
    # 180 deg), so average its unit-vector components instead.
    direction = np.deg2rad(values["wind_dir"])
    values["_wind_dir_sin"] = np.sin(direction)
    values["_wind_dir_cos"] = np.cos(direction)

    grouped = values.groupby(
        [wide["station_id"], hour],
        observed=True,
    )

    # Calculate the mean and count for each parameter independently.
    hourly_means = grouped[PARAMETERS].mean()
    hourly_counts = grouped[PARAMETERS].count()

    # Replace the arithmetic wind_dir mean with the circular mean, in [0, 360).
    hourly_means["wind_dir"] = np.rad2deg(
        np.arctan2(
            grouped["_wind_dir_sin"].mean(),
            grouped["_wind_dir_cos"].mean(),
        )
    ) % 360

    # Require at least MIN_OBSERVATIONS for each parameter.
    hourly_means = hourly_means.where(
        hourly_counts >= MIN_OBSERVATIONS
    )

    # Remove station-hours where all parameters failed the minimum count.
    hourly_means = hourly_means.dropna(how="all")

    hourly = hourly_means.reset_index()

    # Assign the timestamp to the middle of the hour.
    hourly["observed"] = (
        hourly["observed"] + pd.Timedelta(minutes=30)
    )

    hourly = add_coordinates(hourly, station_coordinates)

    hourly = hourly[
        [
            "observed",
            "station_id",
            "longitude",
            "latitude",
            *PARAMETERS,
        ]
    ]

    hourly = hourly.sort_values(
        ["observed", "station_id"]
    ).reset_index(drop=True)

    print(f"Hourly rows: {len(hourly):,}")
    print(f"Stations in hourly data: {hourly['station_id'].nunique()}")
    print(f"First hourly timestamp: {hourly['observed'].min()}")
    print(f"Last hourly timestamp:  {hourly['observed'].max()}")

    return hourly


# ============================== Main ==============================

def main():

    print("=" * 60)
    print("DMI DATA EXTRACTION")
    print("=" * 60)

    print(f"Year: {year}")
    print(f"Data folder: {DATA_DIR}")
    print(f"Parameters: {', '.join(PARAMETERS)}")
    print(f"Hourly interval: {TIME_INTERVAL}")
    print(
        "Minimum observations per parameter/hour: "
        f"{MIN_OBSERVATIONS}"
    )

    # 1. Load selected stations and coordinates.
    selected_ids, station_coordinates, station_data = (
        load_selected_stations()
    )

    # 2. Extract raw measurements (parallel).
    df, found_coordinates = extract_measurements(selected_ids)

    # 3. Update the shared station file.
    update_station_coordinates(station_data, found_coordinates)

    # Measurement coordinates take precedence, saved ones are the fallback.
    all_coordinates = {**station_coordinates, **found_coordinates}

    # 4. Create wide-format raw data.
    wide = create_wide_data(df, all_coordinates)
    del df

    print(f"\nRaw wide-format rows: {len(wide):,}")

    if SAVE_RAW_DATA:

        wide.to_csv(
            RAW_OUTPUT_FILE,
            index=False
        )

        print(f"Raw dataset saved to:\n{RAW_OUTPUT_FILE}")

    # 5. Create hourly averages.
    hourly = create_hourly_data(wide, all_coordinates)

    # 6. Save hourly dataset.
    hourly.to_csv(
        HOURLY_OUTPUT_FILE,
        index=False
    )

    print(f"\nHourly dataset saved to:\n{HOURLY_OUTPUT_FILE}")

    print("\nFinished.")


if __name__ == "__main__":
    main()