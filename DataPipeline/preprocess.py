"""
Preprocess DMI weather data and EUMETSAT satellite images into tensors
that the dataloader can read directly.

Run once from the repository root (and again whenever the raw data
changes):
    python -m DataPipeline.preprocess

Everything is placed on one hourly time grid, so index t means the
same hour in all saved files:

    weather.pt    float32 [T, N, F]    raw weather features, short
                                       gaps interpolated, NaN where
                                       still missing
    images.pt     uint8   [T, C, H, W] satellite image for each hour
                                       (zeros if missing)
    metadata.pt   dict with "timestamps" (ISO strings), "has_image"
                  (bool [T]), "stations" and "feature_columns"

T: hours, N: stations, F: features, C/H/W: image channels/height/width.
"""

import sys
from pathlib import Path

# Put the project root (one folder up) on the import path, so
# PARAMETERS.py and the Model, DataPipeline and TestAndTraining
# packages are found both when this file is run directly and when it
# is run as a module with python -m.
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

import numpy as np
import pandas as pd
import torch
from torchvision.io import ImageReadMode, read_image
from torchvision.transforms.functional import resize

from PARAMETERS import (
    CONV_IMAGE_SIZE,
    DMI_DATA,
    DMI_STATIONS,
    EUMETSAT_DATA,
    EUMETSAT_IMAGE_ROOT,
    MAX_INTERPOLATION_GAP_HOURS,
    PROCESSED_DATA_DIR,
    RAW_FEATURE_COLUMNS,
    RE_SIZE,
    VALID_HUMIDITY_RANGE,
    VALID_PRESSURE_RANGE,
    VALID_TEMPERATURE_RANGE,
    VALID_WIND_SPEED_RANGE,
)


def load_weather():
    """Load DMI data and mark physically impossible values as NaN."""
    weather = pd.concat(
        [pd.read_csv(path, dtype={"station_id": str}) for path in DMI_DATA],
        ignore_index=True,
    )
    weather = weather[weather["station_id"].isin(DMI_STATIONS)].copy()
    weather["timestamp"] = pd.to_datetime(weather["timestamp"], utc=True)

    weather[RAW_FEATURE_COLUMNS] = weather[RAW_FEATURE_COLUMNS].apply(
        pd.to_numeric, errors="coerce"
    )

    # Humidity slightly above 100 is sensor saturation; clip it to the
    # physical maximum.
    weather["humidity"] = weather["humidity"].clip(upper=100)

    valid = (
        weather["temp_dry"].between(*VALID_TEMPERATURE_RANGE)
        & weather["humidity"].between(*VALID_HUMIDITY_RANGE)
        & weather["wind_speed"].between(*VALID_WIND_SPEED_RANGE)
        & weather["pressure"].between(*VALID_PRESSURE_RANGE)
        & weather["wind_dir_sin"].between(-1, 1)
        & weather["wind_dir_cos"].between(-1, 1)
    )
    weather.loc[~valid, RAW_FEATURE_COLUMNS] = np.nan

    return weather


def fill_short_gaps(weather_array, max_gap):
    """
    Linearly interpolate gaps of at most max_gap hours in each station's
    time series. Longer gaps stay NaN, so those hours are still
    excluded.

    weather_array has shape [T, N, F].
    """
    T, N, F = weather_array.shape
    # One column per (station, feature).
    df = pd.DataFrame(weather_array.reshape(T, N * F))

    interpolated = df.interpolate(limit_area="inside")

    def is_short_gap(column):
        missing = column.isna()
        # Every hour in the same gap gets the same id.
        gap_id = (~missing).cumsum()
        gap_length = missing.groupby(gap_id).transform("sum")
        return missing & (gap_length <= max_gap)

    short_gaps = df.apply(is_short_gap)
    df[short_gaps] = interpolated[short_gaps]

    print(
        f"Filled {short_gaps.to_numpy().sum()} missing values "
        f"in gaps of at most {max_gap} hours"
    )
    return df.to_numpy().reshape(T, N, F)


def load_image_paths():
    """Return {timestamp: image path} for images that exist on disk."""
    satellite = pd.read_csv(EUMETSAT_DATA)
    satellite["timestamp"] = pd.to_datetime(satellite["timestamp"], utc=True)

    # The CSV may contain absolute paths from another machine, so only
    # the file name is used.
    paths = satellite["img_file"].map(
        lambda f: EUMETSAT_IMAGE_ROOT / Path(str(f)).name
    )
    exists = paths.map(Path.is_file)

    return dict(zip(satellite["timestamp"][exists], paths[exists]))


def decode_image(path):
    """Read an image as a uint8 tensor [C, H, W], resized if RE_SIZE."""
    image = read_image(str(path), mode=ImageReadMode.RGB)
    if RE_SIZE:
        image = resize(image, list(CONV_IMAGE_SIZE), antialias=True)
    return image


def main():
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Weather: [T, N, F]
    # ------------------------------------------------------------------
    weather_df = load_weather()

    stations = sorted(DMI_STATIONS)
    timestamps = pd.date_range(
        weather_df["timestamp"].min(),
        weather_df["timestamp"].max(),
        freq="h",
    )

    # One row per (hour, station). Hours or stations without data
    # become NaN.
    full_index = pd.MultiIndex.from_product([timestamps, stations])
    weather_array = (
        weather_df
        .set_index(["timestamp", "station_id"])[RAW_FEATURE_COLUMNS]
        .reindex(full_index)
        .to_numpy()
        .reshape(len(timestamps), len(stations), len(RAW_FEATURE_COLUMNS))
    )
    weather_array = fill_short_gaps(
        weather_array, MAX_INTERPOLATION_GAP_HOURS
    )

    weather = torch.tensor(weather_array, dtype=torch.float32)
    torch.save(weather, PROCESSED_DATA_DIR / "weather.pt")
    print(f"Saved weather {tuple(weather.shape)}")

    # ------------------------------------------------------------------
    # Images: [T, C, H, W]
    # ------------------------------------------------------------------
    image_paths = load_image_paths()
    has_image = torch.tensor([t in image_paths for t in timestamps])

    # Use the first image to find the image shape, then fill a
    # preallocated tensor (stacking a list would need twice the
    # memory).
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

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------
    metadata = {
        "timestamps": [t.isoformat() for t in timestamps],
        "has_image": has_image,
        "stations": stations,
        "feature_columns": RAW_FEATURE_COLUMNS,
    }
    torch.save(metadata, PROCESSED_DATA_DIR / "metadata.pt")

    print(
        f"\nHours: {len(timestamps)}, "
        f"hours with image: {has_image.sum().item()}"
    )
    print(f"Saved to {PROCESSED_DATA_DIR}")


if __name__ == "__main__":
    main()
