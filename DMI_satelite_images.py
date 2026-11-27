
# %% [markdown]
# # DMI Satellite Image Extractor
#
# Downloads the first and last satellite images corresponding to the
# timestamps in the processed DMI CSV file.
#
# The script uses EUMETSAT's EUMETView WMS service.
#
# Workflow:
# 1. Read timestamps from the processed DMI CSV.
# 2. Select the first and last timestamps.
# 3. Check the available EUMETView image times.
# 4. Match the DMI timestamps to the nearest available images.
# 5. Download and save the images.
# 6. Save a manifest.csv describing the downloaded images.
#
# All timestamps are handled in UTC.


# %% [markdown]
# ## 0. Imports and dependencies
#
# Install missing packages using:
#
# python -m pip install requests pandas pillow geopandas shapely pyproj


# %%
import io
import re
import time
import xml.etree.ElementTree as ET

from pathlib import Path

import requests
import pandas as pd
import geopandas as gpd

from PIL import Image, ImageDraw
from pyproj import Transformer
from shapely.geometry import box


# %% [markdown]
# ## 1. Settings


# %%
# ------------------------------------------------------------
# PROJECT AND DMI DATA
# ------------------------------------------------------------

PROJECT_DIR = Path(
    "/Users/mathias/Documents/GitHub/Deep-Learning-projekt"
)

DMI_DIR = PROJECT_DIR / "Data" / "DMI"

YEAR = 2026

CSV_FILE = (
    DMI_DIR
    / f"danish_temp_dry_humidity_wind_speed_pressure_raw_{YEAR}_allparams.csv"
)

TIME_COLUMN = "observed"


# ------------------------------------------------------------
# AREA
# ------------------------------------------------------------

AREA = "denmark"

CUSTOM_BBOX = (8.0, 54.5, 12.7, 57.8)

AREA_PRESETS = {
    "denmark": (7.0, 54.0, 16.0, 58.0),
    "spain": (-10.0, 35.5, 4.8, 44.2),
    "europe": (-12.0, 34.0, 35.0, 72.0),
}


# ------------------------------------------------------------
# SATELLITE LAYER
# ------------------------------------------------------------

LAYER = "mtg_fd:rgb_geocolour"


# ------------------------------------------------------------
# TIMESTAMP MATCHING
# ------------------------------------------------------------

# Maximum allowed difference between a DMI timestamp
# and the nearest available satellite image.

MAX_TIME_DIFFERENCE = "30min"


# ------------------------------------------------------------
# IMAGE SETTINGS
# ------------------------------------------------------------

IMAGE_WIDTH = 2000

IMAGE_CRS = "EPSG:3857"

IMAGE_FORMAT = "png"


# ------------------------------------------------------------
# COUNTRY BORDERS AND COASTLINES
# ------------------------------------------------------------

DRAW_LINES = True

LINE_COLOR = (25, 25, 25)

LINE_WIDTH = 2

BOUNDARY_URL = (
    "https://naturalearth.s3.amazonaws.com/"
    "10m_cultural/ne_10m_admin_0_countries.zip"
)


# ------------------------------------------------------------
# OUTPUT
# ------------------------------------------------------------

OUTPUT_ROOT = (
    DMI_DIR / "Satellite_Images"
)

SKIP_EXISTING = True

SAVE_MANIFEST = True

PREVIEW_IMAGES = True


# ------------------------------------------------------------
# TECHNICAL SETTINGS
# ------------------------------------------------------------

WMS_URL = "https://view.eumetsat.int/geoserver/ows"

REQUEST_TIMEOUT = 120

RETRIES = 3

REQUEST_DELAY = 0.5

DRY_RUN = False


print("Settings loaded.")


# %% [markdown]
# ## 2. Read the DMI timestamps
#
# We only need the first and last timestamps from the processed CSV.
#
# The CSV may contain many stations with the same timestamp.
# We therefore use the minimum and maximum unique timestamps.


# %%
def read_dmi_timestamps():
    """Read the first and last timestamps from the DMI CSV."""

    if not CSV_FILE.exists():
        raise FileNotFoundError(
            f"Could not find the DMI CSV file:\n{CSV_FILE}"
        )

    df = pd.read_csv(CSV_FILE)

    print(f"CSV loaded: {CSV_FILE.name}")
    print(f"Rows in CSV: {len(df):,}")

    # Look for the configured timestamp column.
    if TIME_COLUMN in df.columns:
        column = TIME_COLUMN

    else:
        # Try common alternative timestamp column names.
        candidates = [
            "timestamp",
            "time",
            "datetime",
            "date",
            "Unnamed: 0",
        ]

        column = next(
            (name for name in candidates if name in df.columns),
            None
        )

    if column is None:
        raise ValueError(
            f"Could not find a timestamp column.\n"
            f"Available columns: {list(df.columns)}\n"
            f"Set TIME_COLUMN to the correct column name."
        )

    timestamps = pd.to_datetime(
        df[column],
        utc=True,
        errors="coerce"
    )

    timestamps = timestamps.dropna().drop_duplicates().sort_values()

    if timestamps.empty:
        raise ValueError(
            "No valid timestamps were found in the CSV."
        )

    first_timestamp = timestamps.iloc[0]
    last_timestamp = timestamps.iloc[-1]

    # Only two timestamps are needed.
    requested_times = [first_timestamp]

    if last_timestamp != first_timestamp:
        requested_times.append(last_timestamp)

    print(f"\nTimestamp column: {column}")
    print(f"Unique timestamps: {len(timestamps):,}")

    print(
        f"\nFirst timestamp: "
        f"{first_timestamp:%Y-%m-%d %H:%M:%S} UTC"
    )

    print(
        f"Last timestamp:  "
        f"{last_timestamp:%Y-%m-%d %H:%M:%S} UTC"
    )

    print(f"\nImages requested: {len(requested_times)}")

    return requested_times


requested_times = read_dmi_timestamps()


# %% [markdown]
# ## 3. Helper functions
#
# These functions handle the geographical area, image dimensions,
# and available satellite timestamps.


# %%
def utc(value):
    """Convert a timestamp to timezone-aware UTC."""

    timestamp = pd.Timestamp(value)

    if timestamp.tzinfo is None:
        return timestamp.tz_localize("UTC")

    return timestamp.tz_convert("UTC")


def get_area_bbox():
    """Return the selected area as west, south, east, north."""

    if AREA == "custom":
        return tuple(CUSTOM_BBOX)

    if AREA not in AREA_PRESETS:
        raise ValueError(
            f"Unknown area: {AREA}"
        )

    return AREA_PRESETS[AREA]


def get_image_extent(bbox):
    """Convert the geographic bounding box to the image CRS."""

    west, south, east, north = bbox

    transformer = Transformer.from_crs(
        "EPSG:4326",
        IMAGE_CRS,
        always_xy=True
    )

    x_min, y_min = transformer.transform(west, south)

    x_max, y_max = transformer.transform(east, north)

    return x_min, y_min, x_max, y_max


def get_image_size(extent):
    """Calculate image dimensions while preserving aspect ratio."""

    x_min, y_min, x_max, y_max = extent

    height = int(
        round(
            IMAGE_WIDTH
            * (y_max - y_min)
            / (x_max - x_min)
        )
    )

    return IMAGE_WIDTH, height


# %%
def parse_iso_duration(text):
    """Parse durations such as PT10M, PT1H and P1D."""

    match = re.fullmatch(
        r"P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+(?:\.\d+)?)S)?)?",
        text.strip()
    )

    if not match:
        return None

    days, hours, minutes, seconds = (
        float(value) if value else 0
        for value in match.groups()
    )

    step = pd.Timedelta(
        days=days,
        hours=hours,
        minutes=minutes,
        seconds=seconds
    )

    return step if step > pd.Timedelta(0) else None


def parse_time_dimension(text):
    """
    Parse a WMS time dimension.

    Supports individual timestamps and intervals:
    start/end/period
    """

    segments = []

    for token in text.replace("\n", "").split(","):

        token = token.strip()

        if not token:
            continue

        parts = token.split("/")

        if len(parts) >= 2:

            start = utc(parts[0])
            end = utc(parts[1])

            step = (
                parse_iso_duration(parts[2])
                if len(parts) > 2
                else None
            )

            segments.append((start, end, step))

        else:

            point = utc(parts[0])

            segments.append((point, point, None))

    return segments


# %% [markdown]
# ## 4. Get available EUMETView timestamps
#
# We retrieve the WMS capabilities document and find the time
# dimension belonging to the selected satellite layer.


# %%
def get_time_segments(layer):
    """Read available image timestamps from WMS capabilities."""

    response = requests.get(
        WMS_URL,
        params={
            "service": "WMS",
            "version": "1.3.0",
            "request": "GetCapabilities",
        },
        timeout=REQUEST_TIMEOUT
    )

    response.raise_for_status()

    root = ET.fromstring(response.content)

    def local(tag):
        return tag.split("}")[-1]

    for element in root.iter():

        if local(element.tag) != "Layer":
            continue

        name = next(
            (
                child.text
                for child in element
                if local(child.tag) == "Name"
            ),
            None
        )

        if name != layer:
            continue

        for child in element:

            if (
                local(child.tag) in ("Dimension", "Extent")
                and child.get("name", "").lower() == "time"
            ):

                return parse_time_dimension(
                    child.text or ""
                )

    return None


def snap_to_available(requested, segments):
    """Find the available image time closest to a requested time."""

    best = None

    for start, end, step in segments:

        if requested <= start:
            candidate = start

        elif requested >= end:
            candidate = end

        elif step is None:

            candidate = min(
                (start, end),
                key=lambda value: abs(value - requested)
            )

        else:

            steps = round(
                (requested - start) / step
            )

            candidate = start + steps * step

            candidate = min(candidate, end)

        if (
            best is None
            or abs(candidate - requested) < abs(best - requested)
        ):
            best = candidate

    return best


# %% [markdown]
# ## 5. Plan the extraction
#
# Match the first and last DMI timestamps to the nearest available
# EUMETView image timestamps.
#
# If the nearest image is more than MAX_TIME_DIFFERENCE away,
# the requested image is skipped.


# %%
bbox = get_area_bbox()

extent = get_image_extent(bbox)

size = get_image_size(extent)

print(f"Area: {AREA}")
print(f"Bounding box: {bbox}")
print(f"Layer: {LAYER}")
print(f"Image size: {size[0]} x {size[1]} pixels")
print(f"Image CRS: {IMAGE_CRS}")


# Get available satellite timestamps.
print("\nChecking EUMETView available timestamps...")

segments = get_time_segments(LAYER)

if segments:

    first_available = min(
        start for start, _, _ in segments
    )

    last_available = max(
        end for _, end, _ in segments
    )

    print(
        f"Available from: "
        f"{first_available:%Y-%m-%d %H:%M} UTC"
    )

    print(
        f"Available until: "
        f"{last_available:%Y-%m-%d %H:%M} UTC"
    )

else:

    print(
        "WARNING: Could not find a time dimension "
        "for this layer."
    )

    print(
        "The script will try using the requested "
        "DMI timestamps directly."
    )


# Match DMI timestamps to available satellite timestamps.
plan = []

max_difference = pd.Timedelta(
    MAX_TIME_DIFFERENCE
)

for requested in requested_times:

    if segments:

        actual = snap_to_available(
            requested,
            segments
        )

    else:

        actual = requested

    difference = abs(actual - requested)

    if difference > max_difference:

        print(
            f"\nSkipping {requested:%Y-%m-%d %H:%M} UTC."
        )

        print(
            f"Nearest satellite image is "
            f"{difference} away."
        )

        continue

    # Avoid downloading the same satellite image twice.
    if any(item["time"] == actual for item in plan):
        print(
            f"\nDuplicate satellite timestamp: "
            f"{actual:%Y-%m-%d %H:%M} UTC"
        )

        continue

    plan.append({
        "requested": requested,
        "time": actual,
        "difference": difference,
    })


plan_df = pd.DataFrame(plan)

print(f"\nPlanned images: {len(plan_df)}")

if not plan_df.empty:
    print(plan_df.to_string(index=False))

if DRY_RUN:
    print("\nDRY_RUN is enabled. No images will be downloaded.")


# %% [markdown]
# ## 6. Download satellite images
#
# Each image is downloaded through the EUMETView WMS service.
#
# Existing images are skipped when SKIP_EXISTING is enabled.


# %%
def download_image(layer, extent, size, timestamp):
    """Download one satellite image from EUMETView."""

    x_min, y_min, x_max, y_max = extent

    width, height = size

    image_format = (
        "image/jpeg"
        if IMAGE_FORMAT.lower() == "jpeg"
        else "image/png"
    )

    params = {
        "service": "WMS",
        "version": "1.1.1",
        "request": "GetMap",
        "layers": layer,
        "styles": "",
        "format": image_format,
        "transparent": "false",
        "srs": IMAGE_CRS,
        "bbox": f"{x_min},{y_min},{x_max},{y_max}",
        "width": width,
        "height": height,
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
                timeout=REQUEST_TIMEOUT
            )

            response.raise_for_status()

            if not response.headers.get(
                "Content-Type", ""
            ).startswith("image"):

                raise ValueError(
                    "WMS did not return an image:\n"
                    f"{response.text[:500]}"
                )

            return Image.open(
                io.BytesIO(response.content)
            ).convert("RGB")

        except (
            requests.RequestException,
            ValueError,
        ) as error:

            last_error = error

            print(
                f"Attempt {attempt}/{RETRIES} failed: {error}"
            )

            time.sleep(2 * attempt)

    raise RuntimeError(
        f"Download failed after {RETRIES} attempts: "
        f"{last_error}"
    )


# %% [markdown]
# ## 7. Prepare country borders and coastlines
#
# Optionally draw country boundaries on the downloaded images.


# %%
def iter_lines(geometry):
    """Yield simple line parts from a geometry."""

    if geometry.is_empty:
        return

    if hasattr(geometry, "geoms"):

        for part in geometry.geoms:
            yield from iter_lines(part)

    elif geometry.geom_type in (
        "LineString",
        "LinearRing"
    ):

        yield geometry


def prepare_pixel_lines(extent, size):
    """Convert country boundaries to image pixel coordinates."""

    x_min, y_min, x_max, y_max = extent

    width, height = size

    print("Loading country boundaries...")

    world = gpd.read_file(
        BOUNDARY_URL
    ).to_crs(IMAGE_CRS)

    clip = box(
        x_min,
        y_min,
        x_max,
        y_max
    )

    world = world[
        world.intersects(clip)
    ]

    pixel_lines = []

    for geometry in world.boundary.intersection(clip):

        for line in iter_lines(geometry):

            pixel_lines.append([
                (
                    (x - x_min)
                    / (x_max - x_min)
                    * width,

                    (y_max - y)
                    / (y_max - y_min)
                    * height
                )
                for x, y in line.coords
            ])

    return pixel_lines


def draw_lines(image, pixel_lines):
    """Draw country boundaries onto the satellite image."""

    draw = ImageDraw.Draw(image)

    for line in pixel_lines:

        if len(line) >= 2:

            draw.line(
                line,
                fill=LINE_COLOR,
                width=LINE_WIDTH
            )

    return image


# %% [markdown]
# ## 8. Save the satellite images and manifest
#
# The output folder contains:
#
# - The first satellite image.
# - The last satellite image.
# - manifest.csv with the requested and actual timestamps.


# %%
layer_name = LAYER.replace(":", "_")

output_dir = (
    OUTPUT_ROOT
    / f"{AREA}_{layer_name}"
)

extension = (
    "jpg"
    if IMAGE_FORMAT.lower() == "jpeg"
    else "png"
)

manifest = []


if DRY_RUN:

    print("\nDRY_RUN is enabled. Nothing downloaded.")

elif plan_df.empty:

    print("\nNo suitable satellite images were found.")

else:

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Prepare country lines once, not once per image.
    pixel_lines = (
        prepare_pixel_lines(extent, size)
        if DRAW_LINES
        else []
    )

    for number, row in enumerate(
        plan,
        start=1
    ):

        timestamp = row["time"]

        requested = row["requested"]

        filename = (
            f"{AREA}_{layer_name}_"
            f"{timestamp:%Y-%m-%d_%H-%M}.{extension}"
        )

        path = output_dir / filename

        label = (
            f"[{number}/{len(plan)}] "
            f"{timestamp:%Y-%m-%d %H:%M} UTC"
        )

        if SKIP_EXISTING and path.exists():

            print(f"{label}: already exists")

            status = "exists"

        else:

            try:

                image = download_image(
                    LAYER,
                    extent,
                    size,
                    timestamp
                )

                if DRAW_LINES:

                    image = draw_lines(
                        image,
                        pixel_lines
                    )

                image.save(path)

                print(f"{label}: saved")

                status = "downloaded"

            except Exception as error:

                print(
                    f"{label}: FAILED ({error})"
                )

                status = "failed"

            time.sleep(REQUEST_DELAY)

        manifest.append({
            "requested_dmi_timestamp": requested,
            "satellite_timestamp": timestamp,
            "difference": row["difference"],
            "file": str(path),
            "status": status,
            "layer": LAYER,
            "area": AREA,
            "bbox": str(bbox),
        })


    manifest_df = pd.DataFrame(manifest)

    if SAVE_MANIFEST:

        manifest_path = (
            output_dir / "manifest.csv"
        )

        manifest_df.to_csv(
            manifest_path,
            index=False
        )

        print(
            f"\nManifest saved: {manifest_path}"
        )


    print("\nExtraction finished.")

    print(f"Output folder: {output_dir}")

    if not manifest_df.empty:

        print("\nDownload status:")

        print(
            manifest_df["status"]
            .value_counts()
            .to_string()
        )


# %% [markdown]
# ## 9. Preview downloaded images


# %%
if PREVIEW_IMAGES and not DRY_RUN:

    if not output_dir.exists():

        print("No output folder found.")

    else:

        image_files = sorted(
            [
                path
                for path in output_dir.iterdir()
                if path.suffix.lower() in (".png", ".jpg", ".jpeg")
            ]
        )

        if not image_files:

            print("No satellite images available to preview.")

        else:

            for path in image_files:

                print(f"\n{path.name}")

                preview = Image.open(path)

                preview.thumbnail((1000, 800))

                preview.show()


print("\nScript completed.")
