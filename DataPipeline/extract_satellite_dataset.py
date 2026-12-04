"""
Download EUMETView MTG GeoColour images every 10 minutes and make a CSV
with two columns: timestamp, img_file.

Each run continues where the last one stopped: images that already exist are
skipped, and at the end the CSV is rebuilt from ALL images in the image folder.
Requires: pandas, requests, tqdm
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm


# ============================== Settings ==============================

WMS_URL = "https://view.eumetsat.int/geoserver/wms"
LAYER = "mtg_fd:rgb_geocolour"

START = "2025-01-01 00:00"   # UTC
END = "2025-01-31 23:59"     # UTC
STEP = "10min"

# Square area around Denmark (about 460 x 460 km): lon_min, lat_min, lon_max, lat_max
BBOX = (7.79, 54.03, 15.21, 58.17)
SIZE = 256                   # image is SIZE x SIZE pixels

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "Data" / "EUMETSAT"
IMAGE_DIR = OUT_DIR / "images"
CSV_FILE = OUT_DIR / "satellite_images.csv"

MAX_IMAGES = 1000            # max NEW images per run. Use None to download everything left
MAX_WORKERS = 4              # parallel downloads


# ============================== Download ==============================

def image_path(timestamp):
    return IMAGE_DIR / f"{timestamp:%Y%m%d_%H%M}.png"


def download_image(timestamp):
    """Download the image for one timestamp. Returns None if OK, else an error text."""

    params = {
        "SERVICE": "WMS",
        "VERSION": "1.1.1",
        "REQUEST": "GetMap",
        "LAYERS": LAYER,
        "STYLES": "",
        "SRS": "EPSG:4326",
        "BBOX": ",".join(map(str, BBOX)),
        "WIDTH": SIZE,
        "HEIGHT": SIZE,
        "FORMAT": "image/png",
        "TIME": timestamp.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    try:
        response = requests.get(WMS_URL, params=params, timeout=60)
    except requests.RequestException as error:
        return f"{timestamp}: {error}"

    # When something is wrong the server sends an XML message instead of an image.
    if not response.headers.get("Content-Type", "").startswith("image"):
        return f"{timestamp}: {response.text[:200]}"

    # Save as .part first, so a stopped run never leaves a half-written .png behind.
    path = image_path(timestamp)
    temp_path = path.with_suffix(".part")
    temp_path.write_bytes(response.content)
    temp_path.replace(path)

    return None


# ============================== Main ==============================

def main():

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Every 10 minutes between START and END, minus what we already have.
    times = pd.date_range(START, END, freq=STEP, tz="UTC")
    missing = [t for t in times if not image_path(t).exists()]
    todo = missing[:MAX_IMAGES]

    print(
        f"{len(times) - len(missing):,} of {len(times):,} images already downloaded, "
        f"downloading {len(todo):,} more."
    )

    # 2. Download. If you stop the run (Ctrl-C / interrupt), the queue is cancelled
    #    and we still go on to update the CSV with what has been downloaded.
    pool = ThreadPoolExecutor(MAX_WORKERS)
    results = []

    try:
        results = list(tqdm(pool.map(download_image, todo), total=len(todo)))
    except KeyboardInterrupt:
        print("\nStopped. Run again to continue.")
    finally:
        pool.shutdown(wait=True, cancel_futures=True)

    errors = [result for result in results if result]

    if errors:
        print(f"\n{len(errors)} downloads failed. First error:\n{errors[0]}")

    # 3. Rebuild the CSV from ALL images in the folder (file names are the timestamps).
    files = sorted(IMAGE_DIR.glob("*.png"))

    df = pd.DataFrame({
        "timestamp": pd.to_datetime([f.stem for f in files], format="%Y%m%d_%H%M", utc=True),
        "img_file": [f"{IMAGE_DIR.name}/{f.name}" for f in files],
    })

    df.to_csv(CSV_FILE, index=False)
    print(f"\n{len(df):,} images in dataset, saved to {CSV_FILE}")

    return df


if __name__ == "__main__":
    df = main()