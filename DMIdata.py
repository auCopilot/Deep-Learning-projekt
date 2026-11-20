
import json
from pathlib import Path
import pandas as pd
from tqdm import tqdm  # pip3 install tqdm

# ----------------------------- Settings -----------------------------
data_dir = Path("/Users/mathias/Documents/GitHub/Deep-Learning-projekt/Data/DMI/2025")
metadata_file = data_dir / "metadata.json"

PARAMETERS = ["temp_dry", "humidity", "wind_speed", "pressure"]
COUNTRY = "DNK"

REQUIRE_ALL_PARAMETERS = True

WINDOW = 1
STEP = 1

MAX_NAN_FRACTION = 0.3
FFILL_LIMIT = 2
DROP_ABOVE_THRESHOLD = False

WIDE_FORMAT = True
# --------------------------------------------------------------------

PARAMETERS = list(dict.fromkeys(PARAMETERS))
group_cols = ["station_id", "parameter"]

with metadata_file.open("r", encoding="utf-8") as file:
    metadata = json.load(file)

# ---------------- Find stations from metadata ----------------
stations_by_param = {
    param: {
        feature["properties"]["stationId"]
        for feature in metadata["features"]
        if (
            feature["properties"].get("country") == COUNTRY
            and param in feature["properties"].get("parameterId", [])
        )
    }
    for param in PARAMETERS
}

for param, stations in stations_by_param.items():
    print(f"{param}: {len(stations)} {COUNTRY} stations")

if REQUIRE_ALL_PARAMETERS:
    common_stations = set.intersection(*stations_by_param.values())
    print(f"\n{len(common_stations)} stations measure all of {PARAMETERS}")

    if not common_stations:
        raise SystemExit("No station measures all parameters.")

    stations_by_param = {
        param: common_stations for param in PARAMETERS
    }

# ---------------- Read raw measurement files ----------------
needles = [f'"{param}"' for param in PARAMETERS]
parameter_set = set(PARAMETERS)

rows = []

files = sorted(data_dir.rglob("*.txt"))

for file in tqdm(files, desc="Reading files"):
    with file.open("r", encoding="utf-8") as handle:
        for line in handle:

            if not any(needle in line for needle in needles):
                continue

            document = json.loads(line)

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

                if (
                    parameter_id in parameter_set
                    and station_id in stations_by_param[parameter_id]
                ):
                    coordinates = feature["geometry"]["coordinates"]

                    rows.append({
                        "station_id": station_id,
                        "parameter": parameter_id,
                        "value": properties["value"],
                        "longitude": coordinates[0],
                        "latitude": coordinates[1],
                        "observed": properties["observed"],
                    })

df = pd.DataFrame(rows)
df["observed"] = pd.to_datetime(df["observed"], utc=True)

print(f"Loaded {len(df):,} raw measurements")

# ---------------- Sort and remove duplicate timestamps ----------------
df = (
    df.sort_values(group_cols + ["observed"])
      .drop_duplicates(
          subset=group_cols + ["observed"],
          keep="first"
      )
      .reset_index(drop=True)
)

# ---------------- NaN share per station and parameter ----------------
nan_fraction = (
    df.groupby(group_cols)["value"]
      .apply(lambda s: s.isna().mean())
      .unstack("parameter")
      .reindex(columns=PARAMETERS)
)

print("\nNaN share per parameter (across stations):")
print(
    nan_fraction.describe()
                .loc[["min", "mean", "max"]]
                .round(3)
                .to_string()
)

fillable = nan_fraction <= MAX_NAN_FRACTION

if DROP_ABOVE_THRESHOLD:
    keep_stations = fillable.all(axis=1)
    dropped = (~keep_stations).sum()

    print(
        f"\nDropping {dropped} stations with "
        f"> {MAX_NAN_FRACTION:.0%} NaN in some parameter"
    )

    df = df[df["station_id"].isin(
        keep_stations[keep_stations].index
    )].reset_index(drop=True)

    fillable = fillable.loc[keep_stations]

# ---------------- Forward fill BEFORE rolling mean ----------------
nan_before = int(df["value"].isna().sum())

# Forward fill within each station and parameter
filled = (
    df.groupby(group_cols, sort=False)["value"]
      .ffill(limit=FFILL_LIMIT)
)

# Only fill stations/parameters under the NaN threshold
allow = (
    fillable.stack()
            .reindex(
                pd.MultiIndex.from_frame(df[group_cols])
            )
            .to_numpy()
)

df["value"] = df["value"].where(~allow, filled)

nan_after = int(df["value"].isna().sum())

print(
    f"\nForward filled {nan_before - nan_after:,} values "
    f"({nan_after:,} NaN remain, "
    f"threshold {MAX_NAN_FRACTION:.0%})"
)

# ---------------- Calculate rolling mean ----------------
grouped = df.groupby(group_cols, sort=False)

df["value"] = grouped["value"].transform(
    lambda s: s.rolling(
        WINDOW,
        min_periods=WINDOW
    ).mean()
)

# Drop incomplete leading windows and apply STEP
position = grouped.cumcount()

df = df[
    (position >= WINDOW - 1)
    & (position % STEP == STEP - 1)
].copy()

# ---------------- Create wide table ----------------
wide = (
    df.set_index([
        "observed",
        "station_id",
        "longitude",
        "latitude",
        "parameter"
    ])["value"]
    .unstack("parameter")
    .reindex(columns=PARAMETERS)
    .reset_index()
    .sort_values(["station_id", "observed"])
    .reset_index(drop=True)
)

wide.columns.name = None

# ---------------- Check that stations have all parameters ----------------
if REQUIRE_ALL_PARAMETERS:
    has_all = (
        wide[PARAMETERS]
        .notna()
        .groupby(wide["station_id"])
        .any()
        .all(axis=1)
    )

    n_removed = int((~has_all).sum())

    if n_removed:
        print(
            f"Removing {n_removed} stations with "
            "no data for at least one parameter"
        )

    wide = wide[
        wide["station_id"].isin(has_all[has_all].index)
    ].reset_index(drop=True)

# ---------------- Sort and save ----------------
wide = wide.sort_values(
    ["observed", "station_id"]
).reset_index(drop=True)

if WIDE_FORMAT:
    result = wide
else:
    result = (
        wide.melt(
            id_vars=[
                "observed",
                "station_id",
                "longitude",
                "latitude"
            ],
            value_vars=PARAMETERS,
            var_name="parameter",
            value_name="value",
        )
        .dropna(subset=["value"])
        .sort_values([
            "observed",
            "station_id",
            "parameter"
        ])
        .reset_index(drop=True)
    )

print(
    f"{len(result):,} rows, "
    f"{result['station_id'].nunique()} stations"
)

suffix = "_allparams" if REQUIRE_ALL_PARAMETERS else ""

out_file = (
    data_dir.parent
    / f"danish_{'_'.join(PARAMETERS)}_raw{suffix}.csv"
)

result.to_csv(out_file, index=False)

print(f"Saved to {out_file}")
