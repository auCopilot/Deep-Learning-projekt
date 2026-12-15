"""
Forecast output for the report: graphs for a few stations and a list of all stations.

Runs a trained model (Model/Run<run>/best_model.pth, RUN from PARAMETERS.py unless
--run is given) on the validation and test sets and writes to Report/figures/:

    forecast_run<run>_<season>_<date>.pdf/.png   2x2 graph of HIGHLIGHT_STATIONS for one
                                        forecast time: the 24 observed input hours,
                                        the 10 h forecast with a +-RMSE band
                                        (validation RMSE per lead hour) and the
                                        observed truth.
    forecast_run<run>_<season>_<date>.csv   Forecast for ALL stations, all lead hours.
    forecast_run<run>_<season>_<date>.tex   Same list as a LaTeX table (TABLE_HOURS only).
    station_errors_run<run>.csv / .tex      Test MAE per station, by lead hour.

Predictions are cached in Data/processed/forecast_predictions_run<run>.pt, so changing the
plots afterwards does not require running the model again. Use --recompute to
run the model again (e.g. after training a new model with the same RUN number).

Usage (from the repository root, after preprocess.py):
    python forecast_output.py
    python forecast_output.py --recompute
    python forecast_output.py --run 29

forecast_explorer.ipynb uses the functions here to choose stations interactively.
"""

import argparse
import json

import math

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from PARAMETERS import *


# ============================== Settings ==============================

# Stations shown as graphs, spread over the country (north Jutland, east
# Jutland, Funen, Zealand). Any IDs from DMI_STATIONS can be used.
HIGHLIGHT_STATIONS = ["06030", "06070", "06120", "06188"]

# Lead hours shown in the LaTeX list (the CSV always has all PREDICT_HOURS)
TABLE_HOURS = sorted({h for h in [1, 3, 6, 12, 24] if h <= PREDICT_HOURS} | {PREDICT_HOURS})

# Whether the model outputs the temperature change since the forecast hour (True)
# or the temperature itself (False). None: decide from which of the two fits the
# validation set better (both are printed). The checkpoint does not record this.
MODEL_PREDICTS_CHANGE = None

# Forecast times to plot, as UTC strings, e.g. ["2026-03-14 12:00"].
# Leave empty to pick one typical test-set forecast per season automatically.
EXAMPLE_TIMES = []

# Automatic examples are chosen among forecasts made at this hour (UTC)
EXAMPLE_HOUR_UTC = 12

def model_path(run):
    return PROJECT_ROOT / "Model" / f"Run{run}" / "best_model.pth"


def predictions_path(run):
    # In Data/, so git ignores it
    return PROCESSED_DATA_DIR / f"forecast_predictions_run{run}.pt"

OUTPUT_DIR = PROJECT_ROOT / "Report" / "figures"
STATION_METADATA = DMI_DATA_DIR / "metadata.json"

# Used when metadata.json is not available
FALLBACK_NAMES = {
    "06030": "Flyvestation Aalborg",
    "06070": "Aarhus Lufthavn",
    "06120": "Odense Lufthavn",
    "06188": "Sjælsmark",
}

TEMPERATURE_INDEX = FEATURE_COLUMNS.index("temp_dry")
SEASONS = ["Winter", "Spring", "Summer", "Autumn"]

COLOR_OBSERVED = "0.35"
COLOR_FORECAST = "#2a6fdb"


# ============================== Predictions ==============================

def predict_split(dataloader, model):
    """
    Run the model on one split.

    Returns numpy arrays:
        hours     [S]        index t of the forecast hour in weather.pt
        now       [S, N]     observed temperature at hour t (degrees C)
        output    [S, N, P]  raw model output for t+1 ... t+P
        observed  [S, N, P]  observed temperature for t+1 ... t+P (degrees C)

    The observed values are taken from the raw weather data, not from the
    dataloader's labels, so they are in degrees C whatever the labels are.
    """
    subset = dataloader.dataset            # torch Subset
    dataset = subset.dataset               # WeatherDataset
    # shuffle=False, so batches come in the same order as subset.indices
    hours = torch.tensor([dataset.valid_indices[i] for i in subset.indices])

    outputs = []
    model.eval()
    with torch.no_grad():
        for batch, (_, images, weather, _) in enumerate(dataloader):
            outputs.append(model(images.to(DEVICE), weather.to(DEVICE)).float().cpu())
            if batch % 50 == 0:
                print(f"  batch {batch}/{len(dataloader)}", flush=True)

    temperature = dataset.weather[:, :, TEMPERATURE_INDEX]                  # [T, N] raw
    future = hours.unsqueeze(1) + torch.arange(1, PREDICT_HOURS + 1)        # [S, P]

    return {
        "hours": hours.numpy(),
        "now": temperature[hours].numpy(),
        "output": torch.cat(outputs).numpy(),
        "observed": temperature[future].permute(0, 2, 1).numpy(),          # [S, N, P]
    }


def load_weights(model, path):
    """
    Load a checkpoint. If it was trained with dropout layers in the prediction
    head and the local code has none (or the other way round), the layer numbers
    in nn.Sequential differ; the Linear layers are then matched in order.
    """
    state = torch.load(path, map_location=DEVICE)
    try:
        model.load_state_dict(state)
        return
    except RuntimeError:
        pass

    def head_layers(state_dict):
        prefixes = {k.rsplit(".", 1)[0] for k in state_dict if k.startswith("fully_connected.fc.")}
        return sorted(prefixes, key=lambda prefix: int(prefix.rsplit(".", 1)[1]))

    mapping = dict(zip(head_layers(state), head_layers(model.state_dict())))
    state = {
        f"{mapping[k.rsplit('.', 1)[0]]}.{k.rsplit('.', 1)[1]}" if k.rsplit(".", 1)[0] in mapping else k: v
        for k, v in state.items()
    }
    model.load_state_dict(state)  # still fails with a clear message if anything else differs
    print("Note: prediction head layers renumbered to match the local code (dropout layers differ)")


def saved_settings(run):
    """The run's hyperparameters.json (written by training since Run 29), or None."""
    path = model_path(run).parent / "hyperparameters.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def decide_predicts_change(val, run):
    mse_change = np.mean((val["output"] + val["now"][:, :, None] - val["observed"]) ** 2)
    mse_absolute = np.mean((val["output"] - val["observed"]) ** 2)
    print(f"Validation MSE if the output is the change: {mse_change:.2f}, "
          f"if it is the temperature: {mse_absolute:.2f}")
    if MODEL_PREDICTS_CHANGE is not None:
        return MODEL_PREDICTS_CHANGE
    # Newer runs record it in hyperparameters.json; older ones are guessed
    settings = saved_settings(run)
    if settings is not None and "predict_temperature_change" in settings.get("training", {}):
        return settings["training"]["predict_temperature_change"]
    return mse_change < mse_absolute


def compute_predictions(run):
    from dataloader import create_dataloaders
    from Model.model import FullModel
    # test.py is loaded by its path: "import test" can find Python's own test
    # package instead (it does in Jupyter)
    import importlib.util
    spec = importlib.util.spec_from_file_location("project_test", PROJECT_ROOT / "test.py")
    project_test = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(project_test)
    check_settings = project_test.check_settings

    if not model_path(run).exists():
        raise FileNotFoundError(f"{model_path(run)} not found")
    # Stops with a clear message if PARAMETERS.py differs from what the run was
    # trained with (only for runs that saved hyperparameters.json, Run 29 on)
    check_settings(model_path(run).parent)

    _, val_dataloader, test_dataloader = create_dataloaders()

    model = FullModel().to(DEVICE)
    load_weights(model, model_path(run))

    print("\nPredicting validation set")
    val = predict_split(val_dataloader, model)
    print("Predicting test set")
    test = predict_split(test_dataloader, model)

    predicts_change = decide_predicts_change(val, run)
    print(f"Treating the model output as the {'temperature change' if predicts_change else 'temperature'}")
    for split in (val, test):
        split["forecast"] = split["output"] + (split["now"][:, :, None] if predicts_change else 0)

    # RMSE per lead hour on the validation set, used as the uncertainty band
    val_rmse = np.sqrt(np.mean((val["forecast"] - val["observed"]) ** 2, axis=(0, 1)))
    print("Validation RMSE per lead hour:", np.round(val_rmse, 2))

    results = {"run": run, "predicts_change": predicts_change, "val_rmse": val_rmse, "test": test}
    torch.save(results, predictions_path(run))
    print(f"Predictions saved to {predictions_path(run)}")
    return results


# ============================== Helpers ==============================

def load_station_names(stations):
    names = dict(FALLBACK_NAMES)
    try:
        with STATION_METADATA.open("r", encoding="utf-8") as file:
            features = json.load(file)["features"]
        for feature in features:
            properties = feature.get("properties", {})
            station_id = str(properties.get("stationId"))
            if station_id in stations and properties.get("name"):
                names[station_id] = properties["name"]
    except (OSError, ValueError, KeyError) as error:
        print(f"Could not read station names from {STATION_METADATA} ({error}), using IDs")
    return {s: names.get(s, s) for s in stations}


def season_of(timestamp):
    """Same season definition as the dataset split (decided by the week's Wednesday)."""
    week_start = timestamp.normalize() - pd.Timedelta(days=timestamp.weekday())
    month = (week_start + pd.Timedelta(days=3)).month
    return SEASONS[(month % 12) // 3]


def choose_examples(test, timestamps, highlight_index):
    """
    Sample indices (into the test arrays) of the forecasts to plot.

    Without EXAMPLE_TIMES: per season, the forecast made at EXAMPLE_HOUR_UTC whose
    error on the highlighted stations is the median, i.e. a typical case rather
    than the best one.
    """
    test_times = timestamps[test["hours"]]

    if EXAMPLE_TIMES:
        examples = []
        for time in EXAMPLE_TIMES:
            time = pd.Timestamp(time, tz="UTC") if pd.Timestamp(time).tz is None else pd.Timestamp(time)
            matches = np.flatnonzero(test_times == time)
            if len(matches) == 0:
                print(f"{time} is not a forecast time in the test set, skipped")
            else:
                examples.append(matches[0])
        return examples

    error = np.abs(test["forecast"] - test["observed"])[:, highlight_index, :].mean(axis=(1, 2))
    seasons = np.array([season_of(t) for t in test_times])
    examples = []
    for season in SEASONS:
        candidates = np.flatnonzero((seasons == season) & (test_times.hour == EXAMPLE_HOUR_UTC))
        if len(candidates) == 0:
            continue
        order = candidates[np.argsort(error[candidates])]
        examples.append(order[len(order) // 2])
    return examples


def latex_escape(text):
    for char, replacement in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"),
                              ("_", r"\_"), ("#", r"\#"), ("$", r"\$")]:
        text = text.replace(char, replacement)
    return text


def write_latex_table(df, path, caption, label):
    """Plain LaTeX table spanning both columns (no extra packages needed)."""
    columns = "ll" + "r" * (df.shape[1] - 2)
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        rf"\begin{{tabular}}{{{columns}}}",
        r"\hline",
        " & ".join(latex_escape(str(c)) for c in df.columns) + r" \\",
        r"\hline",
    ]
    for row in df.itertuples(index=False):
        cells = [latex_escape(str(v)) if isinstance(v, str) else f"{v:.1f}" for v in row]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table*}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ============================== Outputs ==============================

def plot_example(sample, test, val_rmse, weather, timestamps, stations, names,
                 path=None, highlight=None):
    """
    Graph of one forecast for the stations in highlight (default HIGHLIGHT_STATIONS),
    two per row. Saved as .pdf and .png when path is given. Returns the figure.
    """
    highlight = list(highlight or HIGHLIGHT_STATIONS)
    if not highlight:
        raise ValueError("Choose at least one station")

    t = test["hours"][sample]
    history_times = timestamps[t - HISTORY_HOURS + 1 : t + 1]
    future_times = timestamps[t + 1 : t + PREDICT_HOURS + 1]

    ncols = min(2, len(highlight))
    nrows = math.ceil(len(highlight) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3 * nrows + 0.6),
                             sharex=True, sharey=True, squeeze=False)

    for ax, station in zip(axes.flat, highlight):
        n = stations.index(station)
        history = weather[t - HISTORY_HOURS + 1 : t + 1, n, TEMPERATURE_INDEX]
        forecast = test["forecast"][sample, n]
        observed = test["observed"][sample, n]

        ax.plot(history_times, history, color=COLOR_OBSERVED, lw=1.6, label="Observed (input)")
        ax.plot(future_times, observed, "o", color=COLOR_OBSERVED, ms=3.5, label="Observed")
        # Start the forecast line at the current observation so it connects
        ax.plot([history_times[-1], *future_times], [history[-1], *forecast],
                color=COLOR_FORECAST, lw=2, label="Forecast")
        ax.fill_between(future_times, forecast - val_rmse, forecast + val_rmse,
                        color=COLOR_FORECAST, alpha=0.15, lw=0, label="± validation RMSE")

        ax.axvline(history_times[-1], color="0.6", ls="--", lw=1)
        ax.set_title(f"{names[station]} ({station})", fontsize=11, loc="left")
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))

    # Hide empty panels (odd number of stations)
    # and show the time axis on the panel above instead
    for ax in axes[-1]:
        if ax in axes.flat[len(highlight):]:
            ax.set_visible(False)
            ax = axes[-2, ax.get_subplotspec().colspan.start]
            ax.xaxis.set_tick_params(labelbottom=True)
        ax.set_xlabel("Time (UTC)")

    for ax in axes[:, 0]:
        ax.set_ylabel("Temperature (°C)")
    axes[0, 0].legend(fontsize=8, frameon=False, loc="best")

    fig.suptitle(f"{PREDICT_HOURS} h forecast from {timestamps[t]:%Y-%m-%d %H:%M} UTC", fontsize=12)
    fig.tight_layout()
    if path is not None:
        fig.savefig(path.with_suffix(".pdf"))
        fig.savefig(path.with_suffix(".png"), dpi=150)
    return fig


def forecast_table(sample, test, stations, names):
    """All stations for one forecast: current temperature, forecast and observed per lead hour."""
    full = pd.DataFrame({
        "station": stations,
        "name": [names[s] for s in stations],
        "now": test["now"][sample],
    })
    for h in range(1, PREDICT_HOURS + 1):
        full[f"+{h}h"] = test["forecast"][sample, :, h - 1]
    for h in range(1, PREDICT_HOURS + 1):
        full[f"observed_+{h}h"] = test["observed"][sample, :, h - 1]
    return full


def write_forecast_list(sample, test, timestamps, stations, names, path):
    t = test["hours"][sample]

    full = forecast_table(sample, test, stations, names)
    full.round(2).to_csv(path.with_suffix(".csv"), index=False)

    table = full[["station", "name", "now", *[f"+{h}h" for h in TABLE_HOURS]]]
    table = table.rename(columns={"station": "ID", "name": "Station", "now": "Now"})
    write_latex_table(
        table,
        path.with_suffix(".tex"),
        caption=f"Forecast temperature ($^\\circ$C) for all stations, made at "
                f"{timestamps[t]:%Y-%m-%d %H:%M} UTC.",
        label=f"tab:{path.stem}",
    )


def write_station_errors(test, stations, names, run):
    abs_error = np.abs(test["forecast"] - test["observed"])  # [S, N, P]

    errors = pd.DataFrame({"station": stations, "name": [names[s] for s in stations]})
    for h in TABLE_HOURS:
        errors[f"MAE +{h}h"] = abs_error[:, :, h - 1].mean(axis=0)
    errors["MAE all"] = abs_error.mean(axis=(0, 2))
    errors.round(3).to_csv(OUTPUT_DIR / f"station_errors_run{run}.csv", index=False)

    write_latex_table(
        errors.rename(columns={"station": "ID", "name": "Station"}),
        OUTPUT_DIR / f"station_errors_run{run}.tex",
        caption=f"Test-set mean absolute error ($^\\circ$C) per station by lead hour (run {run}).",
        label=f"tab:station_errors_run{run}",
    )

    print("\nTest MAE per lead hour (all stations):")
    for h, mae in enumerate(abs_error.mean(axis=(0, 1)), start=1):
        print(f"  +{h:>2}h: {mae:.2f} °C")


def load_data(recompute=False, run=None):
    """
    Everything the outputs need: predictions of the given run (cached unless
    recompute), raw weather, timestamps, station IDs and names.
    """
    run = RUN if run is None else run
    cache = predictions_path(run)
    if cache.exists() and not recompute:
        print(f"Using cached predictions from {cache} (use recompute to run the model again)")
        results = torch.load(cache, weights_only=False)
    else:
        results = compute_predictions(run)

    # Raw weather and timestamps, for the observed input hours in the graphs
    weather = torch.load(PROCESSED_DATA_DIR / "weather.pt").numpy()
    metadata = torch.load(PROCESSED_DATA_DIR / "metadata.pt", weights_only=False)
    stations = list(metadata["stations"])

    return {
        "run": run,
        "test": results["test"],
        "val_rmse": results["val_rmse"],
        "weather": weather,
        "timestamps": pd.to_datetime(metadata["timestamps"], utc=True),
        "stations": stations,
        "names": load_station_names(stations),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--recompute", action="store_true", help="run the model again instead of using cached predictions")
    parser.add_argument("--run", type=int, default=RUN, help="model run to use (default: RUN in PARAMETERS.py)")
    args = parser.parse_args()

    data = load_data(args.recompute, args.run)
    test, val_rmse, weather = data["test"], data["val_rmse"], data["weather"]
    timestamps, stations, names = data["timestamps"], data["stations"], data["names"]

    missing = [s for s in HIGHLIGHT_STATIONS if s not in stations]
    if missing:
        raise ValueError(f"HIGHLIGHT_STATIONS not in the data: {missing}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    highlight_index = [stations.index(s) for s in HIGHLIGHT_STATIONS]

    for sample in choose_examples(test, timestamps, highlight_index):
        time = timestamps[test["hours"][sample]]
        path = OUTPUT_DIR / f"forecast_run{args.run}_{season_of(time).lower()}_{time:%Y-%m-%d_%H%M}"
        fig = plot_example(sample, test, val_rmse, weather, timestamps, stations, names, path)
        plt.close(fig)
        write_forecast_list(sample, test, timestamps, stations, names, path)
        print(f"Saved {path.name} (.pdf, .png, .csv, .tex)")

    write_station_errors(test, stations, names, args.run)
    print(f"\nOutputs in {OUTPUT_DIR}")


if __name__ == "__main__":
    plt.switch_backend("Agg")  # only saves files, no window needed
    main()
