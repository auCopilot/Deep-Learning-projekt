"""
Forecast figure with several cities in the same plot, for any trained model.

The script loads a trained model (a .pth checkpoint), runs it on the validation
and test sets, and draws a figure where all chosen cities share each panel:

    line        observed temperature before the forecast (the model's input)
    circles     observed temperature in the forecast window (the truth)
    triangles   the model's forecast for each lead hour (+1 h ... +PREDICT_HOURS h).
                They are not joined by a line: every triangle is predicted from
                the same forecast hour, it is not a continued time series.

Each city has its own colour; the legend at the top says which city is which.
By default there is one panel per season (a typical test-set forecast made at
12 UTC), so the whole comparison fits in one PDF.

The script only needs the project's own building blocks:
    PARAMETERS.py   settings (the model is rebuilt from these)
    dataloader.py   the same validation/test split and normalisation as training
    Model/          the model class (Model.model.FullModel unless --model-class)
It does not use forecast_output.py.

Usage (from the repository root, after preprocess.py):
    python forecast_multi_city.py                                   # Model/Run<RUN>/best_model.pth
    python forecast_multi_city.py --model Model/Run34/best_model.pth
    python forecast_multi_city.py --run 29                          # same as --model Model/Run29/best_model.pth
    python forecast_multi_city.py --cities 06030 06188              # choose the cities
    python forecast_multi_city.py --times "2026-03-25 12:00" "2026-07-04 12:00"
    python forecast_multi_city.py --band                            # add the +-validation RMSE band
    python forecast_multi_city.py --out Report/figures/my_figure    # output name (.pdf and .png)

A new model
    The model is rebuilt from PARAMETERS.py, so PARAMETERS.py must have the
    settings the model was trained with. If a hyperparameters.json lies next to
    the checkpoint (written by training), the most important settings are
    checked against it. A model with another class can be given with
    --model-class, e.g. --model-class Model.my_model:MyModel. The class must be
    created without arguments and be called as model(images, weather) like
    FullModel.

Running the model takes a while, so its predictions are cached in
Data/processed/ (one file per checkpoint). The cache is made again by itself
when the checkpoint file changes, or when --recompute is given.
"""

import argparse
import hashlib
import importlib
import json
import math
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.lines import Line2D

from PARAMETERS import (
    DEVICE, DMI_DATA_DIR, DMI_STATIONS, FEATURE_COLUMNS, HISTORY_HOURS,
    PREDICT_HOURS, PREDICT_TEMPERATURE_CHANGE, PROCESSED_DATA_DIR, PROJECT_ROOT,
    RUN, USE_IMAGES,
)


# ================================ Settings ================================
# Defaults; most of them can also be given on the command line.

# Cities shown in every panel (DMI station IDs, any from DMI_STATIONS). 2-5 stays readable.
CITIES = ["06030", "06070", "06120", "06188"]

# Short names used in the legend. Stations not listed here get their name
# from Data/DMI/metadata.json (or their ID if that file is missing).
CITY_LABELS = {
    "06030": "Aalborg",
    "06070": "Aarhus",
    "06120": "Odense",
    "06188": "Sjælsmark",
}

# Hours of observed input drawn before the forecast (at most HISTORY_HOURS).
# Fewer hours give the forecast more room in the panel.
SHOW_HISTORY_HOURS = 12

# Without --times: per season, the forecast made at this hour (UTC) whose error
# on the chosen cities is the median, i.e. a typical case, not the best one.
EXAMPLE_HOUR_UTC = 12

# One colour per city, used in this fixed order (a colour-blind-safe palette).
# At most this many cities per figure.
CITY_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600",
               "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

# City names in the legend are written in the city's colour, darkened by this
# factor (0 = same as the line, 1 = black) so light colours such as yellow are
# still readable as text.
LABEL_DARKEN = 0.25

TEXT_COLOR = "#191919"   # titles and axis labels
MUTED_COLOR = "#666666"  # tick labels and the line-style legend

OUTPUT_DIR = PROJECT_ROOT / "Report" / "figures"
STATION_METADATA = DMI_DATA_DIR / "metadata.json"

# Index of the temperature in the dataset's weather tensor
TEMPERATURE_INDEX = FEATURE_COLUMNS.index("temp_dry")
SEASONS = ["Winter", "Spring", "Summer", "Autumn"]


# ============================ Loading the model ============================

def load_model_class(spec):
    """Import a model class from "module:ClassName", e.g. "Model.model:FullModel"."""
    module_name, _, class_name = spec.partition(":")
    if not class_name:
        raise ValueError(f'--model-class must look like "module:ClassName", got "{spec}"')
    return getattr(importlib.import_module(module_name), class_name)


def read_hyperparameters(checkpoint):
    """The hyperparameters.json next to the checkpoint (written by training), or None."""
    path = checkpoint.parent / "hyperparameters.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def check_settings(settings, checkpoint):
    """
    Stop with a clear message if PARAMETERS.py differs from what the model was
    trained with. The model is rebuilt from PARAMETERS.py, so a difference would
    either fail to load or give wrong predictions. Settings missing from the
    json (older runs) are not checked.
    """
    if settings is None:
        print(f"Note: no hyperparameters.json next to {checkpoint}, settings not checked")
        return

    training = settings.get("training", {})
    dmi = settings.get("data", {}).get("dmi", {})
    expected = {
        "HISTORY_HOURS": (training.get("history_hours"), HISTORY_HOURS),
        "PREDICT_HOURS": (training.get("predict_hours"), PREDICT_HOURS),
        "USE_IMAGES": (training.get("use_images"), USE_IMAGES),
        "FEATURE_COLUMNS": (dmi.get("features"), FEATURE_COLUMNS),
        "DMI_STATIONS": (dmi.get("stations"), DMI_STATIONS),
    }
    mismatches = [f"  {name}: model used {saved}, PARAMETERS.py has {current}"
                  for name, (saved, current) in expected.items()
                  if saved is not None and saved != current]
    if mismatches:
        raise ValueError("PARAMETERS.py does not match the model's hyperparameters.json:\n"
                         + "\n".join(mismatches)
                         + "\nChange PARAMETERS.py to the model's settings (or use --skip-check).")


def load_weights(model, checkpoint):
    """
    Load the checkpoint into the model.

    Older checkpoints were trained with a different number of dropout layers in
    the prediction head (model.fully_connected), which shifts the layer numbers
    in its nn.Sequential. If loading fails, the Linear layers of the head are
    matched in order instead; anything else that differs still gives an error.
    """
    state = torch.load(checkpoint, map_location=DEVICE)
    try:
        model.load_state_dict(state)
        return
    except RuntimeError:
        pass

    def head_layers(state_dict):
        # e.g. "fully_connected.fc.0", "fully_connected.fc.3", sorted by number
        prefixes = {k.rsplit(".", 1)[0] for k in state_dict if k.startswith("fully_connected.fc.")}
        return sorted(prefixes, key=lambda prefix: int(prefix.rsplit(".", 1)[1]))

    mapping = dict(zip(head_layers(state), head_layers(model.state_dict())))
    renamed = {}
    for key, value in state.items():
        prefix, name = key.rsplit(".", 1)
        renamed[f"{mapping.get(prefix, prefix)}.{name}"] = value
    model.load_state_dict(renamed)
    print("Note: prediction head layers renumbered to match the local code (dropout layers differ)")


# ============================== Predictions ==============================

def predict_split(dataloader, model):
    """
    Run the model on one split (validation or test).

    Returns, with S samples, N stations, P lead hours and H history hours:
        times     [S]        forecast time of each sample (UTC)
        history   [S, N, H]  observed temperature for t-H+1 ... t (degrees C)
        output    [S, N, P]  raw model output for t+1 ... t+P
        observed  [S, N, P]  observed temperature for t+1 ... t+P (degrees C)

    Temperatures are read from the dataset's (not normalised) weather tensor, so
    they are in degrees C whatever the model's labels are.
    """
    subset = dataloader.dataset   # torch Subset of the split
    dataset = subset.dataset      # the WeatherDataset with all hours
    # The dataloader does not shuffle, so the batches come in the order of subset.indices
    hours = torch.tensor([dataset.valid_indices[i] for i in subset.indices])

    outputs = []
    model.eval()
    with torch.no_grad():
        for batch, (_, images, weather, _) in enumerate(dataloader):
            outputs.append(model(images.to(DEVICE), weather.to(DEVICE)).float().cpu())
            if batch % 50 == 0:
                print(f"  batch {batch}/{len(dataloader)}", flush=True)

    temperature = dataset.weather[:, :, TEMPERATURE_INDEX]                    # [T, N]
    past = hours.unsqueeze(1) + torch.arange(-HISTORY_HOURS + 1, 1)          # [S, H]
    future = hours.unsqueeze(1) + torch.arange(1, PREDICT_HOURS + 1)          # [S, P]

    return {
        "times": dataset.timestamps[hours.numpy()],
        "history": temperature[past].permute(0, 2, 1).numpy(),               # [S, N, H]
        "output": torch.cat(outputs).numpy(),
        "observed": temperature[future].permute(0, 2, 1).numpy(),            # [S, N, P]
    }


def compute_predictions(checkpoint, model_class, predicts_change, skip_check):
    """
    Run the model on the validation and test sets.

    Returns a dict with the test-set arrays (see predict_split, plus "forecast"
    in degrees C), the validation RMSE per lead hour and the station IDs.
    """
    # Imported here, so plotting from the cache does not need the dataset code
    from dataloader import create_dataloaders

    settings = read_hyperparameters(checkpoint)
    if not skip_check:
        check_settings(settings, checkpoint)

    # Does the model output the temperature change since the forecast hour, or
    # the temperature itself? Command line > hyperparameters.json > PARAMETERS.py
    if predicts_change is None and settings is not None:
        predicts_change = settings.get("training", {}).get("predict_temperature_change")
    if predicts_change is None:
        predicts_change = PREDICT_TEMPERATURE_CHANGE
    print(f"Treating the model output as the {'temperature change' if predicts_change else 'temperature'}")

    # Same split and normalisation as in training
    _, val_dataloader, test_dataloader = create_dataloaders()

    model = model_class().to(DEVICE)
    load_weights(model, checkpoint)
    print(f"Loaded {checkpoint} ({DEVICE})")

    print("\nPredicting validation set")
    val = predict_split(val_dataloader, model)
    print("Predicting test set")
    test = predict_split(test_dataloader, model)

    # Forecast in degrees C: add the temperature at the forecast hour if the
    # model predicts the change
    for split in (val, test):
        now = split["history"][:, :, -1:]                                     # [S, N, 1]
        split["forecast"] = split["output"] + (now if predicts_change else 0)

    # RMSE per lead hour over all samples and stations; validation is used for the band
    val_rmse = np.sqrt(np.mean((val["forecast"] - val["observed"]) ** 2, axis=(0, 1)))
    test_rmse = np.sqrt(np.mean((test["forecast"] - test["observed"]) ** 2, axis=(0, 1)))
    print("Validation RMSE per lead hour:", np.round(val_rmse, 2))
    print("Test RMSE per lead hour:      ", np.round(test_rmse, 2))

    # Station order of the data (and of the model's output), written by preprocess.py
    metadata = torch.load(PROCESSED_DATA_DIR / "metadata.pt", weights_only=False)
    stations = [str(s) for s in metadata["stations"]]

    return {"test": test, "val_rmse": val_rmse, "stations": stations,
            "predicts_change": predicts_change}


def cache_path(checkpoint):
    """
    Cache file for one checkpoint. The name includes a hash of the checkpoint's
    path, size and modification time, so a retrained model is never mixed up
    with the cache of an older one.
    """
    info = checkpoint.stat()
    key = f"{checkpoint.resolve()}|{info.st_size}|{info.st_mtime_ns}"
    digest = hashlib.sha1(key.encode()).hexdigest()[:10]
    # In Data/, so git ignores it
    return PROCESSED_DATA_DIR / f"multicity_{checkpoint.parent.name}_{checkpoint.stem}_{digest}.pt"


def load_predictions(checkpoint, model_class, predicts_change=None, recompute=False, skip_check=False):
    """Predictions for the checkpoint, from the cache if possible."""
    path = cache_path(checkpoint)
    if path.exists() and not recompute:
        print(f"Using cached predictions from {path} (--recompute runs the model again)")
        return torch.load(path, weights_only=False)

    results = compute_predictions(checkpoint, model_class, predicts_change, skip_check)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(results, path)
    print(f"Predictions saved to {path}")
    return results


# ========================== Choosing what to plot ==========================

def load_station_names(stations):
    """Station ID -> name. CITY_LABELS first, then metadata.json, then the ID itself."""
    names = {}
    try:
        with STATION_METADATA.open("r", encoding="utf-8") as file:
            for feature in json.load(file)["features"]:
                properties = feature.get("properties", {})
                if properties.get("name"):
                    names[str(properties.get("stationId"))] = properties["name"]
    except (OSError, ValueError, KeyError) as error:
        print(f"Could not read station names from {STATION_METADATA} ({error}), using IDs")
    return {s: CITY_LABELS.get(s, names.get(s, s)) for s in stations}


def season_of(timestamp):
    """Season of a timestamp, decided by its week's Wednesday (same as the dataset split)."""
    week_start = timestamp.normalize() - pd.Timedelta(days=timestamp.weekday())
    month = (week_start + pd.Timedelta(days=3)).month
    return SEASONS[(month % 12) // 3]


def typical_examples(test, city_index):
    """
    Per season, the index of the test forecast made at EXAMPLE_HOUR_UTC whose
    mean absolute error on the chosen cities is the median of that season.
    """
    times = test["times"]
    error = np.abs(test["forecast"] - test["observed"])[:, city_index, :].mean(axis=(1, 2))
    seasons = np.array([season_of(t) for t in times])

    examples = []
    for season in SEASONS:
        candidates = np.flatnonzero((seasons == season) & (times.hour == EXAMPLE_HOUR_UTC))
        if len(candidates):
            ordered = candidates[np.argsort(error[candidates])]
            examples.append(ordered[len(ordered) // 2])
    return examples


def examples_at(test, times):
    """Indices of the test forecasts made at the given times (UTC strings)."""
    examples = []
    for time in times:
        time = pd.Timestamp(time)
        time = time.tz_localize("UTC") if time.tz is None else time.tz_convert("UTC")
        matches = np.flatnonzero(test["times"] == time)
        if len(matches):
            examples.append(matches[0])
        else:
            print(f"{time:%Y-%m-%d %H:%M} UTC is not a forecast time in the test set, skipped")
    return examples


# ================================ Plotting ================================

def darker(color):
    """The colour darkened by LABEL_DARKEN, for text."""
    return tuple(c * (1 - LABEL_DARKEN) for c in mcolors.to_rgb(color))


def plot_panel(ax, sample, test, val_rmse, city_index, colors, band):
    """Draw one forecast (one test sample) for all chosen cities in one axes."""
    t = test["times"][sample]
    history_times = pd.date_range(end=t, periods=SHOW_HISTORY_HOURS, freq="h")
    future_times = pd.date_range(start=t + pd.Timedelta(hours=1), periods=PREDICT_HOURS, freq="h")

    for n, color in zip(city_index, colors):
        history = test["history"][sample, n, -SHOW_HISTORY_HOURS:]
        forecast = test["forecast"][sample, n]
        observed = test["observed"][sample, n]

        # Observed input
        ax.plot(history_times, history, color=color, lw=1.4)
        # Optional uncertainty band: forecast +- validation RMSE of that lead hour
        if band:
            ax.fill_between(future_times, forecast - val_rmse, forecast + val_rmse,
                            color=color, alpha=0.10, lw=0)
        # Observed truth: hollow circles, so the forecast triangles stand out
        ax.plot(future_times, observed, "o", ms=4.5, markerfacecolor="white",
                markeredgecolor=color, markeredgewidth=1.3)
        # Forecast: one triangle per lead hour, no line between them
        ax.plot(future_times, forecast, "^", color=color, ms=6.5,
                markeredgecolor="white", markeredgewidth=0.7)

    # Dashed line at the forecast hour
    ax.axvline(t, color="0.6", ls="--", lw=1)

    # Light grid, no box, time ticks every 4 hours
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xticks([time for time in [*history_times, *future_times] if time.hour % 4 == 0])
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.tick_params(labelsize=8.5, colors=MUTED_COLOR)
    ax.set_xlim(history_times[0] - pd.Timedelta(minutes=30),
                future_times[-1] + pd.Timedelta(minutes=30))
    ax.set_title(f"{season_of(t)}: forecast from {t:%Y-%m-%d %H:%M} UTC",
                 fontsize=10.5, loc="left", color=TEXT_COLOR)


def make_figure(samples, test, val_rmse, city_index, city_names, band):
    """One panel per sample (two per row) and two legends at the top."""
    colors = CITY_COLORS[: len(city_index)]

    ncols = min(2, len(samples))
    nrows = math.ceil(len(samples) / ncols)
    legend_cols = min(len(city_index), 4 if ncols == 2 else 3)
    legend_rows = math.ceil(len(city_index) / legend_cols)
    header = 0.3 * legend_rows + 0.45  # inches above the panels for the legends
    width = 5.2 * ncols if ncols == 2 else 6.5
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, 3.1 * nrows + header), squeeze=False)

    for ax, sample in zip(axes.flat, samples):
        plot_panel(ax, sample, test, val_rmse, city_index, colors, band)
    for ax in axes.flat[len(samples):]:  # odd number of panels: hide the empty one
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Temperature (°C)", color=TEXT_COLOR)
    for ax in axes[-1]:
        ax.set_xlabel("Time (UTC)", color=TEXT_COLOR)

    # Make room at the top for the legends
    height = fig.get_figheight()
    fig.tight_layout(rect=(0, 0, 1, 1 - (header - 0.1) / height))
    top = 1 - 0.08 / height

    # Legend 1: which colour is which city (names written in the city's colour)
    city_handles = [Line2D([], [], color=color, lw=2.2, label=name)
                    for name, color in zip(city_names, colors)]
    city_legend = fig.legend(handles=city_handles, loc="upper center", bbox_to_anchor=(0.5, top),
                             ncol=legend_cols, frameon=False, fontsize=9, handlelength=2.2)
    for text, color in zip(city_legend.get_texts(), colors):
        text.set_color(darker(color))
        text.set_fontweight("bold")

    # Legend 2: what the line and marker styles mean (grey, the same for all cities)
    style_handles = [
        Line2D([], [], color=MUTED_COLOR, lw=1.4, label="Observed (input)"),
        Line2D([], [], lw=0, marker="o", ms=4.5, markerfacecolor="white",
               markeredgecolor=MUTED_COLOR, markeredgewidth=1.3, label="Observed (truth)"),
        Line2D([], [], color=MUTED_COLOR, lw=0, marker="^", ms=6.5,
               label=f"Forecast, +1 to +{PREDICT_HOURS} h"),
    ]
    if band:
        style_handles.append(plt.Rectangle((0, 0), 1, 1, color=MUTED_COLOR, alpha=0.2,
                                           label="± validation RMSE"))
    fig.legend(handles=style_handles, loc="upper center",
               bbox_to_anchor=(0.5, top - 0.3 * legend_rows / height),
               ncol=len(style_handles), frameon=False, fontsize=8.5, labelcolor=MUTED_COLOR)
    return fig


# ================================== Main ==================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Forecast figure with several cities per panel, for any trained model.")
    parser.add_argument("--model", type=Path, default=None,
                        help="path to the model checkpoint (.pth). Default: Model/Run<RUN>/best_model.pth")
    parser.add_argument("--run", type=int, default=None,
                        help="shortcut for --model Model/Run<run>/best_model.pth")
    parser.add_argument("--model-class", default="Model.model:FullModel",
                        help='model class as "module:ClassName" (default: Model.model:FullModel)')
    parser.add_argument("--cities", nargs="+", default=CITIES, help="DMI station IDs to show together")
    parser.add_argument("--times", nargs="+", default=None,
                        help='forecast times in UTC, e.g. "2026-03-25 12:00" (default: one per season)')
    parser.add_argument("--band", action="store_true", help="draw the ± validation RMSE band")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--predicts-change", dest="predicts_change", action="store_true", default=None,
                        help="the model outputs the temperature change (default: from hyperparameters.json)")
    output.add_argument("--predicts-temperature", dest="predicts_change", action="store_false",
                        help="the model outputs the temperature itself")
    parser.add_argument("--skip-check", action="store_true",
                        help="do not compare PARAMETERS.py with hyperparameters.json")
    parser.add_argument("--recompute", action="store_true", help="run the model again instead of using the cache")
    parser.add_argument("--out", type=Path, default=None,
                        help="output file without extension (default: Report/figures/forecast_cities_<model folder>)")
    return parser.parse_args()


def main():
    args = parse_args()

    # Which checkpoint: --model, else --run, else RUN from PARAMETERS.py
    if args.model is not None and args.run is not None:
        raise ValueError("Give either --model or --run, not both")
    if args.model is not None:
        checkpoint = args.model.resolve()
    else:
        checkpoint = PROJECT_ROOT / "Model" / f"Run{RUN if args.run is None else args.run}" / "best_model.pth"
    if not checkpoint.exists():
        raise FileNotFoundError(f"{checkpoint} not found")

    if not 1 <= SHOW_HISTORY_HOURS <= HISTORY_HOURS:
        raise ValueError(f"SHOW_HISTORY_HOURS must be between 1 and {HISTORY_HOURS}")
    if len(args.cities) > len(CITY_COLORS):
        raise ValueError(f"At most {len(CITY_COLORS)} cities per figure")

    # Predictions (cached after the first time)
    results = load_predictions(checkpoint, load_model_class(args.model_class),
                               args.predicts_change, args.recompute, args.skip_check)
    test, val_rmse, stations = results["test"], results["val_rmse"], results["stations"]

    missing = [c for c in args.cities if c not in stations]
    if missing:
        raise ValueError(f"Stations not in the data: {missing}. Choose from: {stations}")
    city_index = [stations.index(c) for c in args.cities]
    names = load_station_names(args.cities)
    city_names = [f"{names[c]} ({c})" if names[c] != c else c for c in args.cities]

    # Which forecasts to draw
    samples = examples_at(test, args.times) if args.times else typical_examples(test, city_index)
    if not samples:
        raise ValueError("No forecast times to plot")

    fig = make_figure(samples, test, val_rmse, city_index, city_names, args.band)

    # Save as PDF (for the report) and PNG (for a quick look)
    path = args.out or OUTPUT_DIR / f"forecast_cities_{checkpoint.parent.name}"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=150)
    print(f"Saved {path.with_suffix('.pdf')} (and .png)")


if __name__ == "__main__":
    plt.switch_backend("Agg")  # only saves files, no window needed
    main()
