"""
Preprocess DMI weather data and EUMETSAT satellite images into tensors
that the dataloader can read directly.

Run once (and again whenever the raw data changes):
    python preprocess.py

Everything is placed on one hourly time grid, so index t means the same
hour in all saved files:

    weather.pt    float32 [T, N, F]   every feature in WEATHER_PT_COLUMNS (PARAMETERS.py),
                                      short gaps interpolated, NaN where still missing
    images.pt     uint8   [T, C, H, W] satellite image for each hour (zeros if missing)
    metadata.pt   dict with "timestamps" (ISO strings), "has_image" (bool [T]),
                  "stations" and "feature_columns"

T: hours, N: stations, F: features, C/H/W: image channels/height/width.
"""

import warnings

import numpy as np
import pandas as pd
import torch
from pathlib import Path
from torchvision.io import ImageReadMode, read_image
from torchvision.transforms.functional import resize

from PARAMETERS import *


# Columns read from the DMI CSV files
CSV_COLUMNS = BASE_FEATURE_COLUMNS + STATION_EXTRA_COLUMNS + NATIONAL_MEAN_PARAMETERS


def load_weather():
    """Load DMI data and mark physically impossible values as missing (NaN)."""
    frames = []
    for path in DMI_DATA:
        frame = pd.read_csv(path, dtype={"station_id": str})
        missing = [c for c in CSV_COLUMNS if c not in frame.columns]
        if missing:
            raise ValueError(
                f"{path.name} has no column(s) {missing}. Extract that year again with "
                "python -m DataPipeline.dmi_data --year YEAR"
            )
        frames.append(frame)
    weather = pd.concat(frames, ignore_index=True)
    weather = weather[weather["station_id"].isin(DMI_STATIONS)].copy()
    weather["timestamp"] = pd.to_datetime(weather["timestamp"], utc=True)

    weather[CSV_COLUMNS] = weather[CSV_COLUMNS].apply(pd.to_numeric, errors="coerce")

    # Humidity slightly above 100 is sensor saturation; clip to the physical maximum
    weather["humidity"] = weather["humidity"].clip(upper=100)

    valid = (
        weather["temp_dry"].between(*VALID_TEMPERATURE_RANGE)
        & weather["humidity"].between(*VALID_HUMIDITY_RANGE)
        & weather["wind_speed"].between(*VALID_WIND_SPEED_RANGE)
        & weather["pressure"].between(*VALID_PRESSURE_RANGE)
        & weather["wind_dir_sin"].between(-1, 1)
        & weather["wind_dir_cos"].between(-1, 1)
    )
    # As up to Run29: one impossible value removes all base features of that station-hour
    weather.loc[~valid, BASE_FEATURE_COLUMNS] = np.nan

    # Extra parameters are checked one by one, since some stations do not measure them
    for column in STATION_EXTRA_COLUMNS + NATIONAL_MEAN_PARAMETERS:
        weather.loc[~weather[column].between(*VALID_RANGES[column]), column] = np.nan
    if "radia_glob" in weather:
        # Slightly negative night-time radiation is a sensor offset
        weather["radia_glob"] = weather["radia_glob"].clip(lower=0)

    return weather


def fill_short_gaps(weather_array, max_gap, label="weather"):
    """
    Linearly interpolate gaps of at most max_gap hours in each station's
    time series. Longer gaps stay NaN, so those hours are still excluded.

    weather_array has shape [T, N, F].
    """
    T, N, F = weather_array.shape
    df = pd.DataFrame(weather_array.reshape(T, N * F))  # one column per (station, feature)

    interpolated = df.interpolate(limit_area="inside")

    def is_short_gap(column):
        missing = column.isna()
        gap_id = (~missing).cumsum()  # every hour in the same gap gets the same id
        gap_length = missing.groupby(gap_id).transform("sum")
        return missing & (gap_length <= max_gap)

    short_gaps = df.apply(is_short_gap)
    df[short_gaps] = interpolated[short_gaps]

    print(f"Filled {short_gaps.to_numpy().sum()} missing {label} values in gaps of at most {max_gap} hours")
    return df.to_numpy().reshape(T, N, F)


def load_image_paths():
    """Return a dict {timestamp: image path} for satellite images that exist on disk."""
    satellite = pd.read_csv(EUMETSAT_DATA)
    satellite["timestamp"] = pd.to_datetime(satellite["timestamp"], utc=True)

    # The CSV may contain absolute paths from another machine, so only use the file name
    paths = satellite["img_file"].map(lambda f: EUMETSAT_IMAGE_ROOT / Path(str(f)).name)
    exists = paths.map(Path.is_file)

    return dict(zip(satellite["timestamp"][exists], paths[exists]))


def decode_image(path):
    """Read an image as a uint8 tensor [C, H, W], resized if RE_SIZE is set."""
    image = read_image(str(path), mode=ImageReadMode.RGB)
    if RE_SIZE:
        image = resize(image, list(CONV_IMAGE_SIZE), antialias=True)
    return image


def main():
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # WEATHER: [T, N, F]
    # --------------------------------------------------
    weather_df = load_weather()

    stations = sorted(DMI_STATIONS)
    timestamps = pd.date_range(
        weather_df["timestamp"].min(),
        weather_df["timestamp"].max(),
        freq="h",
    )

    # One row per (hour, station). Hours or stations without data become NaN.
    full_index = pd.MultiIndex.from_product([timestamps, stations])
    indexed = weather_df.set_index(["timestamp", "station_id"])

    def to_array(columns):
        """The given CSV columns as an array [T, N, len(columns)]."""
        return (
            indexed[columns]
            .reindex(full_index)
            .to_numpy()
            .reshape(len(timestamps), len(stations), len(columns))
        )

    # Per-station features
    station_columns = BASE_FEATURE_COLUMNS + STATION_EXTRA_COLUMNS
    station_array = fill_short_gaps(to_array(station_columns), MAX_INTERPOLATION_GAP_HOURS, "station")
    features = {column: station_array[:, :, i] for i, column in enumerate(station_columns)}

    # Change in sea-level pressure over the last PRESSURE_TENDENCY_HOURS hours
    pressure = features["pressure_at_sea"]
    tendency = np.full_like(pressure, np.nan)
    tendency[PRESSURE_TENDENCY_HOURS:] = pressure[PRESSURE_TENDENCY_HOURS:] - pressure[:-PRESSURE_TENDENCY_HOURS]
    features[PRESSURE_TENDENCY_COLUMN] = tendency

    # Parameters only some stations measure: average over the reporting stations,
    # the same value for every station
    partial = fill_short_gaps(to_array(NATIONAL_MEAN_PARAMETERS), MAX_INTERPOLATION_GAP_HOURS, "partial")
    reporting = (~np.isnan(partial)).sum(axis=1)  # [T, K] stations reporting each hour
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # mean of an all-NaN hour
        national = np.nanmean(partial, axis=1)  # [T, K]
    national[reporting < NATIONAL_MEAN_MIN_STATIONS] = np.nan
    national = fill_short_gaps(national[:, None, :], MAX_INTERPOLATION_GAP_HOURS, "national mean")[:, 0, :]
    for i, (parameter, column) in enumerate(zip(NATIONAL_MEAN_PARAMETERS, NATIONAL_MEAN_COLUMNS)):
        features[column] = np.repeat(national[:, i : i + 1], len(stations), axis=1)
        hours_with_data = reporting[:, i] > 0
        print(f"{parameter}: on average {reporting[hours_with_data, i].mean():.1f} of {len(stations)} stations report it")

    weather_array = np.stack([features[column] for column in WEATHER_PT_COLUMNS], axis=2)

    print("\nShare missing per feature:")
    for i, column in enumerate(WEATHER_PT_COLUMNS):
        print(f"  {column:26s} {np.isnan(weather_array[:, :, i]).mean():.3f}")

    weather = torch.tensor(weather_array, dtype=torch.float32)
    torch.save(weather, PROCESSED_DATA_DIR / "weather.pt")
    print(f"Saved weather {tuple(weather.shape)}")

    # --------------------------------------------------
    # IMAGES: [T, C, H, W]
    # --------------------------------------------------
    image_paths = load_image_paths()
    has_image = torch.tensor([t in image_paths for t in timestamps])

    # Use the first image to find the image shape, then fill a preallocated
    # tensor (stacking a list would need twice the memory).
    first_path = image_paths[timestamps[has_image.nonzero()[0].item()]]
    image_shape = decode_image(first_path).shape
    images = torch.zeros((len(timestamps), *image_shape), dtype=torch.uint8)

    for i, timestamp in enumerate(timestamps):
        if has_image[i]:
            images[i] = decode_image(image_paths[timestamp])

        if i % 1000 == 0:
            print(f"Decoded images for {i}/{len(timestamps)} hours")

    torch.save(images, PROCESSED_DATA_DIR / "images.pt")
    print(f"Saved images {tuple(images.shape)}")

    # --------------------------------------------------
    # METADATA
    # --------------------------------------------------
    metadata = {
        "timestamps": [t.isoformat() for t in timestamps],
        "has_image": has_image,
        "stations": stations,
        "feature_columns": WEATHER_PT_COLUMNS,
    }
    torch.save(metadata, PROCESSED_DATA_DIR / "metadata.pt")

    print(f"\nHours: {len(timestamps)}, hours with image: {has_image.sum().item()}")
    print(f"Saved to {PROCESSED_DATA_DIR}")


if __name__ == "__main__":
    main()
