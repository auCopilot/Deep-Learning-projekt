
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ----------------------------- Settings -----------------------------
data_dir = Path("/Users/mathias/Documents/GitHub/Deep-Learning-projekt/Data/DMI/2025")
CSV_FILE = data_dir.parent / "danish_temp_dry_humidity_wind_speed_pressure_mean6_allparams.csv"

PARAMETERS = ["temp_dry", "humidity", "wind_speed", "pressure"]

# Use the raw data from the latest processing script
CSV_FILE = (
    data_dir.parent
    / f"danish_{'_'.join(PARAMETERS)}_raw_allparams.csv"
)

# Rough physical limits
LIMITS = {
    "temp_dry": (-40, 40),
    "humidity": (0, 100),
    "wind_speed": (0, 50),
    "pressure": (940, 1060),
}

MIN_FLAT_RUN = 6
# --------------------------------------------------------------------

ID_COLS = ["observed", "station_id", "longitude", "latitude"]

# ----------------------------- Load data -----------------------------
print(f"Loading: {CSV_FILE}")

if not CSV_FILE.exists():
    raise FileNotFoundError(
        f"Could not find CSV file:\n{CSV_FILE}\n"
        "Run the raw data-processing script first."
    )

df = pd.read_csv(CSV_FILE, dtype={"station_id": str})

df["observed"] = pd.to_datetime(df["observed"], utc=True)
df["value"] = pd.to_numeric(df["value"], errors="coerce") if "value" in df.columns else np.nan

# Handle long format
if "parameter" in df.columns:
    df = df.pivot_table(
        index=ID_COLS,
        columns="parameter",
        values="value"
    ).reset_index()

    df.columns.name = None

# Check parameters
missing_params = [p for p in PARAMETERS if p not in df.columns]

if missing_params:
    raise ValueError(
        f"Missing parameters: {missing_params}\n"
        f"Available columns: {df.columns.tolist()}"
    )

PARAMS = PARAMETERS.copy()

df = (
    df.sort_values(["station_id", "observed"])
      .drop_duplicates(["station_id", "observed"])
      .reset_index(drop=True)
)

print("\nDataset loaded:")
print(f"Rows: {len(df):,}")
print(f"Stations: {df['station_id'].nunique():,}")
print(f"Period: {df['observed'].min()} -> {df['observed'].max()}")
print(f"Parameters: {PARAMS}")


# ------------------------------ Text checks ------------------------------
def text_report(df):

    print("\n================ DATA SUMMARY ================")

    print(f"Rows: {len(df):,}")
    print(f"Stations: {df['station_id'].nunique():,}")
    print(f"Period: {df['observed'].min()} -> {df['observed'].max()}")

    print("\nSummary per parameter:")
    print(df[PARAMS].describe().round(2).T.to_string())

    print("\nNaN share per parameter:")
    print(df[PARAMS].isna().mean().round(4).to_string())

    print("\nShare outside plausible limits:")

    for p, (lo, hi) in LIMITS.items():

        if p in PARAMS:
            bad = ((df[p] < lo) | (df[p] > hi)).mean()

            print(f"  {p}: {bad:.4%} outside [{lo}, {hi}]")

    print("\nDuplicate station/time rows:")
    print(df.duplicated(["station_id", "observed"]).sum())

    print("\nCoordinate consistency:")

    n_coords = df.groupby("station_id")[
        ["longitude", "latitude"]
    ].nunique().max()

    print(
        f"Max distinct coordinates per station: "
        f"lon={n_coords['longitude']}, "
        f"lat={n_coords['latitude']}"
    )

    print("\nMost common time intervals:")

    step = df.groupby("station_id")["observed"].diff()

    print(step.value_counts().head(10).to_string())


# ------------------------------ Flat runs ------------------------------
def longest_flat_runs(df, top=15):

    print("\n================ FLAT MEASUREMENTS ================")

    for p in PARAMS:

        results = []

        for sid, group in df.groupby("station_id"):

            values = group[p].dropna()

            if values.empty:
                continue

            # Identify consecutive identical values
            run_id = values.ne(values.shift()).cumsum()

            runs = values.groupby(run_id).size()

            results.append({
                "station_id": sid,
                "longest_run": runs.max()
            })

        result = pd.DataFrame(results)

        print(f"\n{p} - longest identical runs:")

        print(
            result.nlargest(top, "longest_run")
                  .to_string(index=False)
        )


# -------------------------------- Plots --------------------------------

# 1. Histograms using all stations
def plot_histograms(df):

    fig, axes = plt.subplots(
        1, len(PARAMS),
        figsize=(4 * len(PARAMS), 3.5)
    )

    for ax, p in zip(np.atleast_1d(axes), PARAMS):

        ax.hist(df[p].dropna(), bins=80)

        ax.set_title(p)
        ax.set_xlabel("Value")

        if p in LIMITS:
            for v in LIMITS[p]:
                ax.axvline(v, color="red", ls="--", lw=1)

    fig.suptitle("Value distributions - all stations")
    fig.tight_layout()


# 2. Missing values per station
def plot_missing(df):

    nan_share = (
        df[PARAMS]
        .isna()
        .groupby(df["station_id"])
        .mean()
    )

    fig, ax = plt.subplots(
        figsize=(1.5 * len(PARAMS) + 3,
                 max(4, 0.2 * len(nan_share)))
    )

    im = ax.imshow(
        nan_share.values,
        aspect="auto",
        vmin=0,
        vmax=1
    )

    ax.set_xticks(range(len(PARAMS)), PARAMS)
    ax.set_yticks(range(len(nan_share)), nan_share.index, fontsize=6)

    ax.set_title("Missing values per station")

    fig.colorbar(im, label="NaN share")
    fig.tight_layout()


# 3. Number of reporting stations over time
def plot_station_count(df):

    counts = (
        df.groupby("observed")["station_id"]
          .nunique()
    )

    fig, ax = plt.subplots(figsize=(11, 3))

    ax.plot(counts.index, counts.values, lw=0.5)

    ax.set_ylabel("Number of stations")
    ax.set_title("Stations reporting per timestamp")

    fig.tight_layout()


# 4. Daily statistics across all stations
def plot_network_daily(df):

    temp = df.copy()
    temp["day"] = temp["observed"].dt.floor("D")

    # First calculate daily mean for each individual station
    station_daily = (
        temp.groupby(["day", "station_id"])[PARAMS]
            .mean()
            .reset_index()
    )

    # Then calculate statistics across stations
    daily = (
        station_daily.groupby("day")[PARAMS]
                     .agg(["mean", "min", "max"])
    )

    fig, axes = plt.subplots(
        len(PARAMS), 1,
        figsize=(11, 2.6 * len(PARAMS)),
        sharex=True
    )

    for ax, p in zip(np.atleast_1d(axes), PARAMS):

        ax.fill_between(
            daily.index,
            daily[(p, "min")],
            daily[(p, "max")],
            alpha=0.25,
            label="Station min-max"
        )

        ax.plot(
            daily.index,
            daily[(p, "mean")],
            lw=1,
            label="Mean across stations"
        )

        ax.set_ylabel(p)

    np.atleast_1d(axes)[0].legend(
        loc="upper right",
        fontsize=8
    )

    np.atleast_1d(axes)[0].set_title(
        "Daily weather statistics - all stations"
    )

    fig.tight_layout()


# 5. Individual station lines, all stations on one graph
def plot_all_stations(df):

    temp = df.copy()

    # Daily mean for each station to make the graph easier to read
    temp["day"] = temp["observed"].dt.floor("D")

    station_daily = (
        temp.groupby(["day", "station_id"])[PARAMS]
            .mean()
            .reset_index()
    )

    fig, axes = plt.subplots(
        len(PARAMS), 1,
        figsize=(13, 3 * len(PARAMS)),
        sharex=True
    )

    for ax, p in zip(np.atleast_1d(axes), PARAMS):

        for sid, group in station_daily.groupby("station_id"):

            ax.plot(
                group["day"],
                group[p],
                lw=0.5,
                alpha=0.35
            )

        # Network average
        network_mean = (
            station_daily.groupby("day")[p]
                         .mean()
        )

        ax.plot(
            network_mean.index,
            network_mean.values,
            color="black",
            lw=1.5,
            label="Network mean"
        )

        ax.set_ylabel(p)
        ax.set_title(f"{p} - all stations")
        ax.legend(fontsize=8)

    fig.suptitle("Daily measurements by individual station")
    fig.tight_layout()


# 6. Average daily pattern by hour
def plot_diurnal(df):

    temp = df.copy()

    temp["hour"] = temp["observed"].dt.hour
    temp["month"] = temp["observed"].dt.month

    fig, axes = plt.subplots(
        1, len(PARAMS),
        figsize=(4 * len(PARAMS), 3)
    )

    seasons = {
        "Winter (Dec-Feb)": [12, 1, 2],
        "Summer (Jun-Aug)": [6, 7, 8]
    }

    for ax, p in zip(np.atleast_1d(axes), PARAMS):

        for name, months in seasons.items():

            selected = temp[temp["month"].isin(months)]

            hourly = (
                selected.groupby("hour")[p]
                        .mean()
            )

            ax.plot(
                hourly.index,
                hourly.values,
                label=name
            )

        ax.set_title(p)
        ax.set_xlabel("Hour of day (UTC)")

    np.atleast_1d(axes)[0].legend(fontsize=8)

    fig.suptitle("Diurnal patterns - all stations")
    fig.tight_layout()


# 7. Map of all stations
def plot_station_map(df, param="temp_dry"):

    if param not in PARAMS:
        raise ValueError(f"{param} is not in PARAMETERS")

    st = (
        df.groupby("station_id")
          .agg(
              lon=("longitude", "first"),
              lat=("latitude", "first"),
              mean=(param, "mean")
          )
    )

    fig, ax = plt.subplots(figsize=(8, 7))

    sc = ax.scatter(
        st["lon"],
        st["lat"],
        c=st["mean"],
        s=35
    )

    fig.colorbar(sc, label=f"Mean {param}")

    if len(st) <= 60:

        for sid, r in st.iterrows():

            ax.annotate(
                sid,
                (r["lon"], r["lat"]),
                fontsize=6,
                xytext=(3, 3),
                textcoords="offset points"
            )

    ax.set_aspect(
        1 / np.cos(np.deg2rad(st["lat"].mean()))
    )

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(f"All station locations - {param}")

    fig.tight_layout()


# --------------------------------- Run ---------------------------------
text_report(df)
longest_flat_runs(df)

plot_histograms(df)
plot_missing(df)
plot_station_count(df)
plot_network_daily(df)
plot_all_stations(df)
plot_diurnal(df)
plot_station_map(df, "temp_dry")

plt.show()
