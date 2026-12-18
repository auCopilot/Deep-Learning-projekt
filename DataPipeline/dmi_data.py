"""
DMI data extraction (optimized).

Run directly (python DataPipeline/dmi_data.py) or from the repository root
with python -m DataPipeline.dmi_data
Do NOT paste into a Jupyter cell: on macOS multiprocessing uses "spawn", which
needs the __main__ guard and importable worker functions.

Requires pandas >= 2.0 (format="ISO8601").
Optional speedup:  pip install orjson
"""

import argparse
import json
import os
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

# PARAMETERS.py lives one folder up, so put the project root on the import path.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PARAMETERS import (
    DMI_COUNTRY,
    DMI_PARAMETERS,
    DMI_REQUIRE_ALL_PARAMETERS,
    DMI_STATIONS_BY_PARAM,
    DMI_STATION_COORDINATES,
)

try:
    import orjson  # pip install orjson

    _loads = orjson.loads
except ImportError:
    _loads = json.loads


# ============================== Settings ==============================

# Default year; choose another with: python -m DataPipeline.dmi_data --year 2025
year = 2022

BASE_DIR = PROJECT_ROOT / "Data" / "DMI"

DATA_DIR = BASE_DIR / str(year)

PARAMETERS = DMI_PARAMETERS
COUNTRY = DMI_COUNTRY

# Hourly aggregation:
# Each interval is [HH:00, next HH:00), timestamped at end of interval (next HH:00) UTC.
TIME_INTERVAL = "1h"
MIN_OBSERVATIONS = 1

# Save both raw and hourly datasets.
SAVE_RAW_DATA = True

RAW_OUTPUT_FILE = (
    BASE_DIR
    / f"weather_raw_{year}.csv"
)

HOURLY_OUTPUT_FILE = (
    BASE_DIR
    / f"weather_hourly_{year}.csv"
)

FILE_PATTERN = "*.txt"
# Monthly zip archives (e.g. 2022-01.zip) are read directly, without unpacking.
ZIP_PATTERN = "*.zip"

# Lookup structures used by the worker processes.
PARAM_SET = frozenset(PARAMETERS)
PARAM_DTYPE = pd.CategoricalDtype(PARAMETERS)

# Parameters that summarise the past hour, reported once an hour at HH:00
PAST_HOUR_PARAMETERS = [p for p in PARAMETERS if p.endswith("_past1h")]


# ============================== Helper functions ==============================

def load_selected_stations():
    """Get selected station IDs and coordinates from parameters.py."""

    selected_by_param = {
        parameter: set(map(str, DMI_STATIONS_BY_PARAM.get(parameter, [])))
        for parameter in PARAMETERS
    }

    # Use the intersection if all parameters are required.
    if DMI_REQUIRE_ALL_PARAMETERS:
        selected_ids = set.intersection(
            *(selected_by_param[p] for p in PARAMETERS)
        )
    else:
        selected_ids = set.union(
            *(selected_by_param[p] for p in PARAMETERS)
        )

    station_coordinates = {
        str(station_id): {
            "longitude": float(values["longitude"]),
            "latitude": float(values["latitude"]),
        }
        for station_id, values in DMI_STATION_COORDINATES.items()
        if str(station_id) in selected_ids
        and values.get("longitude") is not None
        and values.get("latitude") is not None
    }

    missing_coordinates = selected_ids - set(station_coordinates)

    if missing_coordinates:
        print(
            f"Warning: {len(missing_coordinates)} selected stations "
            "have no coordinates in parameters.py."
        )

    print(f"Selected stations: {len(selected_ids)}")
    print(f"Stations with coordinates: {len(station_coordinates)}")

    return selected_ids, station_coordinates

def read_source_bytes(source):
    """
    Return (name, bytes) for a source.

    A source is either a path to a .txt file, or a tuple
    (zip_path, member_name) pointing at a .txt file inside a zip archive.
    """

    if isinstance(source, tuple):
        zip_path, member = source
        with zipfile.ZipFile(zip_path) as archive:
            return f"{Path(zip_path).name}:{member}", archive.read(member)

    return source.name, source.read_bytes()


def read_geojson_features(source):
    """
    Read DMI measurement files (loose .txt or a .txt inside a zip).

    Supports:
    1. A single GeoJSON document containing a FeatureCollection.
    2. A single JSON Feature.
    3. Newline-delimited JSON (one JSON object per line).
    """

    # Read bytes: orjson (and json) parse bytes directly, skipping a decode.
    name, content = read_source_bytes(source)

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
                f"Invalid JSON in {name}, "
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


def _source_name(source):
    if isinstance(source, tuple):
        return f"{Path(source[0]).name}:{source[1]}"
    return source.name


def _read_file(file_path):
    """Runs in a worker process. Returns (name, frame, coords, error)."""

    try:
        features = read_geojson_features(file_path)
    except Exception as error:
        return _source_name(file_path), None, {}, f"{type(error).__name__}: {error}"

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
        return _source_name(file_path), None, coords, None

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

    return _source_name(file_path), frame, coords, None


def collect_sources(data_dir):
    """
    Find all measurement files under data_dir: loose .txt files and .txt
    files inside .zip archives. If the same day exists both loose and in a
    zip, the loose file is used, so no day is counted twice.
    """

    sources = {}

    for path in data_dir.rglob(FILE_PATTERN):
        if not path.name.startswith("._"):
            sources.setdefault(path.name, path)

    n_loose = len(sources)
    n_zip = n_skipped = 0

    for zip_path in sorted(data_dir.rglob(ZIP_PATTERN)):
        if zip_path.name.startswith("._"):
            continue
        try:
            with zipfile.ZipFile(zip_path) as archive:
                members = archive.namelist()
        except zipfile.BadZipFile:
            print(f"\nSkipping damaged zip file: {zip_path.name}")
            continue

        for member in members:
            base = Path(member).name
            if (
                member.endswith("/")
                or not base.endswith(".txt")
                or base.startswith("._")
                or member.startswith("__MACOSX/")
            ):
                continue
            if base in sources:
                n_skipped += 1
                continue
            sources[base] = (str(zip_path), member)
            n_zip += 1

    print(f"\nLoose .txt files: {n_loose:,} | inside zip files: {n_zip:,}")
    if n_skipped:
        print(f"Skipped {n_skipped:,} zipped files that also exist unpacked.")

    return [sources[name] for name in sorted(sources)]


def extract_measurements(selected_ids):
    """Read selected station measurements from the year folder (parallel)."""

    if not DATA_DIR.exists():
        raise FileNotFoundError(
            f"Year data folder not found: {DATA_DIR}"
        )

    files = collect_sources(DATA_DIR)

    if not files:
        raise FileNotFoundError(
            f"No {FILE_PATTERN} files (loose or inside {ZIP_PATTERN}) "
            f"found under: {DATA_DIR}"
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


def create_hourly_data(wide, station_coordinates, station_ids):
    """
    Create hourly averages for each station.

    Bins:
        10:00 <= observation < 11:00
        11:00 <= observation < 12:00

    Timestamps:
        11:00
        12:00

    Each parameter is averaged independently and requires at least
    MIN_OBSERVATIONS non-missing observations within that hour.
    wind_dir uses a circular (vector) mean; all other parameters use
    the arithmetic mean.
    """

    print("\nCreating hourly averages...")

    # Identify the start of each hourly interval.
    hour = wide["observed"].dt.floor(TIME_INTERVAL)
    # Past-hour parameters (e.g. precip_past1h) reported at HH:00 cover HH-1:00 to
    # HH:00, so they belong to the previous interval. Moving them back one second
    # puts them there, and they get the timestamp HH:00, when they were measured.
    past_hour = (wide["observed"] - pd.Timedelta(seconds=1)).dt.floor(TIME_INTERVAL)
    instant_parameters = [p for p in PARAMETERS if p not in PAST_HOUR_PARAMETERS]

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
    hourly_means = grouped[instant_parameters].mean()
    hourly_counts = grouped[instant_parameters].count()

    if PAST_HOUR_PARAMETERS:
        grouped_past = values[PAST_HOUR_PARAMETERS].groupby(
            [wide["station_id"], past_hour],
            observed=True,
        )
        hourly_means = hourly_means.join(grouped_past.mean(), how="outer")[PARAMETERS]
        hourly_counts = hourly_counts.join(grouped_past.count(), how="outer")[PARAMETERS]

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

    # Model-friendly wind direction: unit vector of the circular mean.
    wind_rad = np.deg2rad(hourly_means["wind_dir"])
    hourly_means["wind_dir_sin"] = np.sin(wind_rad)
    hourly_means["wind_dir_cos"] = np.cos(wind_rad)

    # Build a complete grid: every selected station x every hour of the year.
    # Missing station-hours become NaN rows instead of being dropped.
    end = min(
        pd.Timestamp(f"{year}-12-31 23:00", tz="UTC"),
        wide["observed"].max().floor(TIME_INTERVAL),
    )

    hours = pd.date_range(
        pd.Timestamp(f"{year}-01-01 00:00", tz="UTC"),
        end,
        freq=TIME_INTERVAL,
    )
    full_index = pd.MultiIndex.from_product(
        [sorted(station_ids), hours],
        names=["station_id", "observed"],
    )
    hourly_means = hourly_means.reindex(full_index)
    hourly = hourly_means.reset_index()

    # reindex turned station_id into plain strings; add_coordinates needs a category.
    hourly["station_id"] = hourly["station_id"].astype(
        pd.CategoricalDtype(sorted(station_ids))
    )

    # Assign the timestamp to end of interval.
    hourly["observed"] = (
        hourly["observed"] + pd.Timedelta(TIME_INTERVAL)
    )

    hourly = add_coordinates(hourly, station_coordinates)

    hourly = hourly[
        [
            "observed",
            "station_id",
            "longitude",
            "latitude",
            *PARAMETERS,
            "wind_dir_sin",
            "wind_dir_cos",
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
    global year, DATA_DIR, RAW_OUTPUT_FILE, HOURLY_OUTPUT_FILE

    parser = argparse.ArgumentParser(description="Extract DMI observations for one year")
    parser.add_argument("--year", type=int, default=year, help=f"year to extract (default {year})")
    year = parser.parse_args().year
    DATA_DIR = BASE_DIR / str(year)
    RAW_OUTPUT_FILE = BASE_DIR / f"weather_raw_{year}.csv"
    HOURLY_OUTPUT_FILE = BASE_DIR / f"weather_hourly_{year}.csv"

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
    selected_ids, station_coordinates = load_selected_stations()

    # 2. Extract raw measurements (parallel).
    df, found_coordinates = extract_measurements(selected_ids)

    # Measurement coordinates take precedence, saved ones are the fallback.
    all_coordinates = {**station_coordinates, **found_coordinates}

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
    hourly = create_hourly_data(wide, all_coordinates, selected_ids)
    # The dataloader merges DMI and EUMETSAT data on a column named "timestamp"
    hourly = hourly.rename(columns={"observed": "timestamp"})
    # 6. Save hourly dataset.
    hourly.to_csv(
        HOURLY_OUTPUT_FILE,
        index=False
    )

    print(f"\nHourly dataset saved to:\n{HOURLY_OUTPUT_FILE}")

    print("\nShare missing per parameter:")
    print(hourly[[*PARAMETERS, "wind_dir_sin", "wind_dir_cos"]].isna().mean().round(3))

    r = hourly["wind_dir_sin"] ** 2 + hourly["wind_dir_cos"] ** 2
    print(f"sin² + cos² range: {r.min():.6f} – {r.max():.6f}")

    print("\nFinished.")
    

if __name__ == "__main__":
    main()