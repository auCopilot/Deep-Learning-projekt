"""
Evaluate a trained run on the test split.

Usage (from the repository root):
    python -m TestAndTraining.test            # tests Model/Run29
    python -m TestAndTraining.test --run 28   # tests another run

The model is rebuilt from PARAMETERS.py, so PARAMETERS.py must have
the same settings the run was trained with. They are checked against
the run's hyperparameters.json before testing.
"""

import argparse
import json
import sys
from pathlib import Path

# Put the project root (one folder up) on the import path, so
# PARAMETERS.py and the Model, DataPipeline and TestAndTraining
# packages are found both when this file is run directly and when it
# is run as a module with python -m.
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

import pandas as pd
import torch

from PARAMETERS import (
    DEVICE,
    DMI_LSTM_HIDDEN_SIZE,
    DMI_STATIONS,
    EUMETSAT_CNN_LSTM_HIDDEN_SIZE,
    FC_HIDDEN_SIZE_1,
    FEATURE_COLUMNS,
    HISTORY_HOURS,
    IMAGE_HISTORY_HOURS,
    LOSS_FUNCTION,
    N_LOCATIONS,
    PREDICT_HOURS,
    PREDICT_TEMPERATURE_CHANGE,
    PROJECT_ROOT,
    USE_IMAGES,
)
from Model.model import FullModel
from TestAndTraining.dataloader import create_dataloaders

DEFAULT_RUN = 29


def test(dataloader, model):
    """
    Return the average test MSE, the test MAE and the RMSE per lead
    hour (degrees C).
    """
    model.eval()
    total_loss = 0.0
    total_samples = 0
    squared_error_sum = torch.zeros(PREDICT_HOURS)
    absolute_error_sum = 0.0

    with torch.no_grad():
        for batch, (timestamps, images, weather, labels) in enumerate(
            dataloader
        ):
            images = images.to(DEVICE)
            weather = weather.to(DEVICE)
            labels = labels.to(DEVICE)

            # (B, N, PREDICT_HOURS)
            pred = model(images, weather)
            if pred.shape != labels.shape:
                raise ValueError(
                    f"Prediction shape {pred.shape} does not match "
                    f"target shape {labels.shape}"
                )

            batch_size = labels.shape[0]
            total_loss += LOSS_FUNCTION(pred, labels).item() * batch_size
            total_samples += batch_size

            error = (pred - labels).cpu()
            squared_error_sum += (error ** 2).sum(dim=(0, 1))
            absolute_error_sum += error.abs().sum().item()

    n_values_per_hour = total_samples * N_LOCATIONS
    test_mse = total_loss / total_samples
    lead_rmse = torch.sqrt(squared_error_sum / n_values_per_hour)
    test_mae = absolute_error_sum / (n_values_per_hour * PREDICT_HOURS)
    return test_mse, test_mae, lead_rmse


def check_settings(run_directory):
    """
    Stop if PARAMETERS.py differs from the settings the run was trained
    with.
    """
    path = run_directory / "hyperparameters.json"
    if not path.exists():
        print(f"Warning: {path} not found, settings not checked")
        return
    saved = json.loads(path.read_text(encoding="utf-8"))
    training, model = saved["training"], saved["model"]
    expected = {
        "HISTORY_HOURS": (training["history_hours"], HISTORY_HOURS),
        "IMAGE_HISTORY_HOURS": (
            training["image_history_hours"], IMAGE_HISTORY_HOURS
        ),
        "USE_IMAGES": (training["use_images"], USE_IMAGES),
        "PREDICT_HOURS": (training["predict_hours"], PREDICT_HOURS),
        "PREDICT_TEMPERATURE_CHANGE": (
            training["predict_temperature_change"],
            PREDICT_TEMPERATURE_CHANGE,
        ),
        "FEATURE_COLUMNS": (
            saved["data"]["dmi"]["features"], FEATURE_COLUMNS
        ),
        "DMI_STATIONS": (saved["data"]["dmi"]["stations"], DMI_STATIONS),
        "DMI_LSTM_HIDDEN_SIZE": (
            model["dmi_lstm"]["hidden_size"], DMI_LSTM_HIDDEN_SIZE
        ),
        "EUMETSAT_CNN_LSTM_HIDDEN_SIZE": (
            model["eumetsat_cnn_lstm"]["hidden_size"],
            EUMETSAT_CNN_LSTM_HIDDEN_SIZE,
        ),
        "FC_HIDDEN_SIZE_1": (
            model["prediction_head"]["hidden_size"], FC_HIDDEN_SIZE_1
        ),
    }
    mismatches = [
        f"  {name}: run used {run_value}, PARAMETERS.py has {current}"
        for name, (run_value, current) in expected.items()
        if run_value != current
    ]
    if mismatches:
        raise ValueError(
            f"PARAMETERS.py does not match {path}:\n"
            + "\n".join(mismatches)
        )


def main():
    parser = argparse.ArgumentParser(
        description="Test a trained run on the test split"
    )
    parser.add_argument(
        "--run",
        type=int,
        default=DEFAULT_RUN,
        help=f"run number (default {DEFAULT_RUN})",
    )
    args = parser.parse_args()

    run_directory = PROJECT_ROOT / "Model" / f"Run{args.run}"
    weights_path = run_directory / "best_model.pth"
    if not weights_path.exists():
        raise FileNotFoundError(f"{weights_path} not found")

    check_settings(run_directory)

    # Same split and normalisation as in training (computed from the
    # training set).
    _, _, test_dataloader = create_dataloaders()

    model = FullModel().to(DEVICE)
    # map_location lets a model trained on CUDA be tested on MPS or
    # CPU.
    model.load_state_dict(torch.load(weights_path, map_location=DEVICE))
    print(f"\nLoaded {weights_path}")
    print(f"Testing on {len(test_dataloader.dataset)} samples ({DEVICE})")

    test_mse, test_mae, lead_rmse = test(test_dataloader, model)

    print(f"\nRun {args.run} test results")
    print("------------------------------")
    print(f"Test MSE (loss): {test_mse:.4f} degrees C squared")
    print(f"Test RMSE:       {test_mse ** 0.5:.4f} degrees C")
    print(f"Test MAE:        {test_mae:.4f} degrees C")
    print("\nTest RMSE per lead hour (degrees C)")
    for hour, rmse in enumerate(lead_rmse.tolist(), start=1):
        print(f"  +{hour:>2}h: {rmse:.3f}")

    # Compare with the baselines from baselines.py, if they have been
    # computed.
    baselines_path = PROJECT_ROOT / "Report" / "baselines.csv"
    if baselines_path.exists():
        baselines = pd.read_csv(baselines_path)
        baselines = baselines[baselines["split"] == "test"]
        if len(baselines):
            print("\nTest MSE compared with the baselines")
            for _, row in baselines.iterrows():
                print(f"  {row['method']:<20} {row['mse']:.4f}")
            print(f"  {'Run ' + str(args.run):<20} {test_mse:.4f}")

    results = {
        "run": args.run,
        "test_samples": len(test_dataloader.dataset),
        "test_mse": test_mse,
        "test_rmse": test_mse ** 0.5,
        "test_mae": test_mae,
        "test_rmse_per_lead_hour": {
            f"+{h}h": r for h, r in enumerate(lead_rmse.tolist(), start=1)
        },
    }
    results_path = run_directory / "test_results.json"
    results_path.write_text(json.dumps(results, indent=4), encoding="utf-8")
    print(f"\nSaved to {results_path}")


if __name__ == "__main__":
    main()
