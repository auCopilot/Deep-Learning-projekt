"""
Simple baselines for the temperature forecast, on exactly the same
train/validation/test samples as the neural network (same dataset class and
split as dataloader.py). Run after preprocess.py:

    python baselines.py

Baselines:
    - Persistence: the temperature stays the same (predicted change = 0).
    - Diurnal climatology: the average training change for the same station,
      hour of day and lead time.
    - Ridge regression: linear model on the last 3 hours of all weather
      features for all stations plus time features. The regularisation
      strength is chosen on the validation set.

The loss is MSE in degrees C squared, the same as the model's validation
loss. Results are printed and saved to Report/baselines.csv, including the
RMSE for each lead hour.
"""

import numpy as np
import pandas as pd

from PARAMETERS import *
from dataloader import WeatherDataset, split_timestamps, TEMPERATURE_INDEX


RIDGE_LAGS = 3                         # Hours of history used by the ridge model
RIDGE_LAMBDAS = [1, 10, 100, 1000]     # Regularisation strengths to try
OUTPUT_FILE = PROJECT_ROOT / "Report" / "baselines.csv"


def main():
    dataset = WeatherDataset(HISTORY_HOURS, PREDICT_HOURS)
    weather = dataset.weather.numpy()   # [T, N, F] unnormalised, time features included
    valid = np.array(dataset.valid_indices)
    sample_timestamps = [dataset.timestamps[t] for t in valid]

    train, val, test, _ = split_timestamps(sample_timestamps, dataset.eval_year)
    splits = {}
    for name, split in [("train", train), ("val", val), ("test", test)]:
        split = set(split)
        splits[name] = valid[[i for i, t in enumerate(sample_timestamps) if t in split]]

    def targets(t):
        """Temperature change from hour t, shape [S, N, P]."""
        future = np.stack([weather[t + h, :, TEMPERATURE_INDEX] for h in range(1, PREDICT_HOURS + 1)], axis=2)
        return future - weather[t, :, TEMPERATURE_INDEX][:, :, None]

    Y = {name: targets(t) for name, t in splits.items()}
    hour_of_day = {name: dataset.timestamps[t].hour.to_numpy() for name, t in splits.items()}

    predictions = {}

    # Persistence
    predictions["Persistence"] = {name: np.zeros_like(y) for name, y in Y.items()}

    # Diurnal climatology from the training samples
    climatology = np.stack([
        Y["train"][hour_of_day["train"] == h].mean(axis=0) for h in range(24)
    ])  # [24, N, P]
    predictions["Diurnal climatology"] = {name: climatology[hours] for name, hours in hour_of_day.items()}

    # Ridge regression, lambda chosen on the validation set
    def features(t):
        return np.concatenate([weather[t - lag].reshape(len(t), -1) for lag in range(RIDGE_LAGS)], axis=1)

    X = {name: features(t) for name, t in splits.items()}
    mean, std = X["train"].mean(axis=0), X["train"].std(axis=0) + 1e-6
    X = {name: (x - mean) / std for name, x in X.items()}
    y_train = Y["train"].reshape(len(X["train"]), -1)
    y_mean = y_train.mean(axis=0)

    best = None
    for lam in RIDGE_LAMBDAS:
        A = X["train"].T @ X["train"] + lam * np.eye(X["train"].shape[1])
        coef = np.linalg.solve(A, X["train"].T @ (y_train - y_mean))
        pred = {name: (x @ coef + y_mean).reshape(Y[name].shape) for name, x in X.items()}
        val_mse = ((pred["val"] - Y["val"]) ** 2).mean()
        if best is None or val_mse < best[0]:
            best = (val_mse, lam, pred)
    predictions[f"Ridge regression (lambda={best[1]})"] = best[2]

    # Results
    rows = []
    for method, pred in predictions.items():
        for name in ("train", "val", "test"):
            squared_error = (pred[name] - Y[name]) ** 2
            row = {"method": method, "split": name, "mse": squared_error.mean()}
            lead_rmse = np.sqrt(squared_error.mean(axis=(0, 1)))
            row.update({f"rmse_+{h}h": r for h, r in enumerate(lead_rmse, start=1)})
            rows.append(row)
    results = pd.DataFrame(rows)

    print("\nBASELINES (MSE in degrees C squared, comparable to the model's loss)")
    print("------------------------------")
    print(results.pivot(index="method", columns="split", values="mse")[["train", "val", "test"]].round(3))
    print("\nValidation RMSE per lead hour (degrees C)")
    lead_columns = [c for c in results.columns if c.startswith("rmse_")]
    print(results[results["split"] == "val"].set_index("method")[lead_columns].round(2).to_string())

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_FILE, index=False)
    print(f"\nSaved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
