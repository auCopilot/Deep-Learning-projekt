import json
from pathlib import Path

import pandas as pd
from tqdm import tqdm

# ============================== Settings ==============================
DATA_DIR = Path("/Users/mathias/Documents/GitHub/Deep-Learning-projekt/Data/DMI/2025")
METADATA_FILE = DATA_DIR / "metadata.json"

PARAMETERS = ["temp_dry", "humidity", "wind_speed", "pressure"]
COUNTRY = "DNK"

REQUIRE_ALL_PARAMETERS = True   # only keep stations that measure every parameter

WINDOW = 1                      # rolling mean window (in observations)
STEP = 1                        # keep every STEP-th rolling value

MAX_NAN_FRACTION = 0.5          # NaN share above this counts as "too many missing values"
DROP_ABOVE_THRESHOLD = False    # drop stations that exceed MAX_NAN_FRACTION

WIDE_FORMAT = True              # one column per parameter (True) or long format (False)
# ======================================================================

PARAMETERS = list(dict.fromkeys(PARAMETERS))  # remove duplicates, keep order
GROUP_COLS = ["station_id", "parameter"]


# ---------------- 1. Find stations from metadata ----------------
# Find the stations in COUNTRY that measure each parameter. If
# REQUIRE_ALL_PARAMETERS is set, only stations measuring all parameters are kept.

with METADATA_FILE.open("r", encoding="utf-8") as file:
    metadata_features = json.load(file)["features"]

# For every parameter, the set of stations in COUNTRY that measure it
stations_by_param = {
    param: {
        feature["properties"]["stationId"]
        for feature in metadata_features
        if feature["properties"].get("country") == COUNTRY
        and param in feature["properties"].get("parameterId", [])
    }
    for param in PARAMETERS
}

for param, stations in stations_by_param.items():
    print(f"{param}: {len(stations)} {COUNTRY} stations")

if REQUIRE_ALL_PARAMETERS:
    # Stations present in every parameter's set
    common_stations = set.intersection(*stations_by_param.values())
    print(f"\n{len(common_stations)} stations measure all of {PARAMETERS}")

    if not common_stations:
        raise SystemExit("No station measures all parameters.")

    stations_by_param = {param: common_stations for param in PARAMETERS}


# ---------------- 2. Read raw measurement files ----------------
# Scan every .txt file line by line and collect the measurements that belong
# to the selected parameters and stations.

# Cheap string check used to skip lines before parsing them as JSON
needles = [f'"{param}"' for param in PARAMETERS]

rows = []

for file in tqdm(sorted(DATA_DIR.rglob("*.txt")), desc="Reading files"):
    with file.open("r", encoding="utf-8") as handle:
        for line in handle:
            # Skip lines that do not mention any of our parameters
            if not any(needle in line for needle in needles):
                continue

            document = json.loads(line)

            # A line is either a collection of features or a single feature
            if document.get("type") == "FeatureCollection":
                features = document["features"]
            elif document.get("type") == "Feature":
                features = [document]
            else:
                continue

            for feature in features:
                properties = feature.get("properties", {})
                parameter_id = properties.get("parameterId")
                station_id = properties.get("stationId")

                # Keep only measurements from the selected stations/parameters
                if station_id not in stations_by_param.get(parameter_id, ()):
                    continue

                longitude, latitude = feature["geometry"]["coordinates"][:2]

                rows.append({
                    "station_id": station_id,
                    "parameter": parameter_id,
                    "value": properties["value"],
                    "longitude": longitude,
                    "latitude": latitude,
                    "observed": properties["observed"],
                })

df = pd.DataFrame(rows)
df["observed"] = pd.to_datetime(df["observed"], utc=True)

print(f"Loaded {len(df):,} raw measurements")


# ---------------- 3. Sort and remove duplicate timestamps ----------------
# Order each station/parameter series in time and keep only the first
# measurement if the same timestamp appears more than once.

df = (
    df.sort_values(GROUP_COLS + ["observed"])
      .drop_duplicates(subset=GROUP_COLS + ["observed"], keep="first")
      .reset_index(drop=True)
)


# ---------------- 4. NaN share per station and parameter ----------------
# Compute the share of missing values in each station/parameter series and
# optionally drop stations with too many missing values.

# Share of NaN values in the row's own station/parameter series
df["nan_share"] = (
    df["value"].isna()
    .groupby([df["station_id"], df["parameter"]])
    .transform("mean")
)

# Summary of the NaN share across stations, one line per parameter
print("\nNaN share per parameter (across stations):")
print(
    df.drop_duplicates(GROUP_COLS)
      .groupby("parameter")["nan_share"]
      .agg(["min", "mean", "max"])
      .reindex(PARAMETERS)
      .round(3)
      .to_string()
)

if DROP_ABOVE_THRESHOLD:
    # A station is kept only if all its parameters are under the threshold
    keep = df.groupby("station_id")["nan_share"].transform("max") <= MAX_NAN_FRACTION

    print(
        f"\nDropping {df.loc[~keep, 'station_id'].nunique()} stations with "
        f"> {MAX_NAN_FRACTION:.0%} NaN in some parameter"
    )

    df = df[keep].reset_index(drop=True)


# ---------------- 5. Rolling mean and step ----------------
# Smooth each station/parameter series with a rolling mean, then keep only
# every STEP-th value.

grouped = df.groupby(GROUP_COLS, sort=False)

# Rolling mean per series (NaN until the window is full)
df["value"] = grouped["value"].transform(
    lambda s: s.rolling(WINDOW, min_periods=WINDOW).mean()
)

# Position of each row within its series (0, 1, 2, ...)
position = grouped.cumcount()

# Drop incomplete leading windows and keep every STEP-th row
df = df[(position >= WINDOW - 1) & (position % STEP == STEP - 1)]


# ---------------- 6. Create wide table ----------------
# Pivot to one row per observation and station with one column per parameter.

wide = (
    df.set_index(["observed", "station_id", "longitude", "latitude", "parameter"])["value"]
      .unstack("parameter")                    # parameters become columns
      .reindex(columns=PARAMETERS)             # fixed column order
      .reset_index()
      .sort_values(["observed", "station_id"])
      .reset_index(drop=True)
)
wide.columns.name = None  # remove the leftover "parameter" label


# ---------------- 7. Check that stations have all parameters ----------------
# Remove stations that ended up with no data at all for some parameter.

if REQUIRE_ALL_PARAMETERS:
    # True per station if every parameter has at least one value
    has_all = (
        wide[PARAMETERS].notna()
        .groupby(wide["station_id"]).any()
        .all(axis=1)
    )

    if (~has_all).any():
        print(
            f"Removing {(~has_all).sum()} stations with "
            "no data for at least one parameter"
        )

    wide = wide[wide["station_id"].map(has_all)].reset_index(drop=True)


# ---------------- 8. Choose output format ----------------
# Either keep the wide table or convert it to long format (one row per value).

if WIDE_FORMAT:
    result = wide
else:
    result = (
        wide.melt(
            id_vars=["observed", "station_id", "longitude", "latitude"],
            value_vars=PARAMETERS,
            var_name="parameter",
            value_name="value",
        )
        .dropna(subset=["value"])  # long format has no empty rows
        .sort_values(["observed", "station_id", "parameter"])
        .reset_index(drop=True)
    )

print(f"{len(result):,} rows, {result['station_id'].nunique()} stations")


# ---------------- 9. Save to CSV ----------------
# Write the result next to the data folder, with the parameters in the name.

suffix = "_allparams" if REQUIRE_ALL_PARAMETERS else ""
out_file = DATA_DIR.parent / f"danish_{'_'.join(PARAMETERS)}_raw{suffix}.csv"

result.to_csv(out_file, index=False)

print(f"Saved to {out_file}")