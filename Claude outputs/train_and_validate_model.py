"""
Train the model, validate it after every epoch and save the run.

Usage (from the repository root):
    python -m TestAndTraining.train_and_validate_model

Everything is saved in Model/Run<RUN>: hyperparameters.json (before
training starts), losses.csv (after every epoch) and best_model.pth
(the weights with the lowest validation loss). The script stops if the
folder already exists, so an earlier run is never overwritten.
"""

import json

import numpy as np
import pandas as pd
import torch

from PARAMETERS import (
    BATCH_SIZE,
    CONV1_INPUT_CHANNELS,
    CONV1_KERNEL_SIZE,
    CONV1_MAXPOOL_KERNEL_SIZE,
    CONV1_MAXPOOL_STRIDE,
    CONV1_OUTPUT_CHANNELS,
    CONV1_PADDING,
    CONV1_STRIDE,
    CONV2_INPUT_CHANNELS,
    CONV2_KERNEL_SIZE,
    CONV2_MAXPOOL_KERNEL_SIZE,
    CONV2_MAXPOOL_STRIDE,
    CONV2_OUTPUT_CHANNELS,
    CONV2_PADDING,
    CONV2_STRIDE,
    CONV3_INPUT_CHANNELS,
    CONV3_KERNEL_SIZE,
    CONV3_MAXPOOL_KERNEL_SIZE,
    CONV3_MAXPOOL_STRIDE,
    CONV3_OUTPUT_CHANNELS,
    CONV3_PADDING,
    CONV3_STRIDE,
    CONV_ADAPTIVEAVGPOOL2D_OUTPUT_SIZE,
    CONV_EMBEDDING_SIZE,
    CONV_IMAGE_SIZE,
    CONV_PROJECTION,
    DEVICE,
    DMI_COUNTRY,
    DMI_DATA,
    DMI_EXCLUDED_REGIONS,
    DMI_EXCLUDED_STATION_COUNT,
    DMI_LSTM_HIDDEN_SIZE,
    DMI_LSTM_INPUT_SIZE,
    DMI_LSTM_NUM_LAYERS,
    DMI_PARAMETERS,
    DMI_REQUIRE_ALL_PARAMETERS,
    DMI_STATIONS,
    DROPOUT,
    EPOCHS,
    EUMETSAT_CNN_LSTM_HIDDEN_SIZE,
    EUMETSAT_CNN_LSTM_INPUT_SIZE,
    EUMETSAT_CNN_LSTM_NUM_LAYERS,
    EUMETSAT_DATA,
    EUMETSAT_IMAGE_ROOT,
    FC_HIDDEN_SIZE_1,
    FC_INPUT_SIZE,
    FC_OUT_FEATURES,
    FEATURE_COLUMNS,
    GRAD_CLIP_NORM,
    HISTORY_HOURS,
    IMAGE_HISTORY_HOURS,
    LEARNING_RATE,
    LOSS_FUNCTION,
    LR_SCHEDULER_FACTOR,
    LR_SCHEDULER_PATIENCE,
    N_LOCATIONS,
    PATIENCE,
    PREDICT_HOURS,
    PREDICT_TEMPERATURE_CHANGE,
    PROJECT_ROOT,
    RE_SIZE,
    RUN,
    SHUFFLE,
    USE_IMAGES,
    VALID_HUMIDITY_RANGE,
    VALID_PRESSURE_RANGE,
    VALID_TEMPERATURE_RANGE,
    VALID_WIND_SPEED_RANGE,
    WEIGHT_DECAY,
)
from Model.model import FullModel
from TestAndTraining.dataloader import create_dataloaders
from TestAndTraining.train import train
from TestAndTraining.validate import validate


def main():
    # Create a folder for this run. Stop if it already exists.
    run_directory = PROJECT_ROOT / "Model" / f"Run{RUN}"
    if run_directory.exists():
        raise FileExistsError(
            f"{run_directory} already exists, specify a new RUN"
        )

    run_directory.mkdir(parents=True)

    # Build the datasets and DataLoaders only in the main process.
    train_dataloader, val_dataloader, test_dataloader = create_dataloaders()

    # Create the model and the optimizer.
    model = FullModel().to(DEVICE)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    # Lower the learning rate when the validation loss stops improving.
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=LR_SCHEDULER_FACTOR,
        patience=LR_SCHEDULER_PATIENCE,
    )

    # Save the settings used for this run before training starts, so
    # they are kept even if the run is stopped early.
    hyperparameters = {
        "run": RUN,
        "training": {
            "learning_rate": LEARNING_RATE,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "shuffle": SHUFFLE,
            "loss_function": type(LOSS_FUNCTION).__name__,
            "patience": PATIENCE,
            "device": str(DEVICE),
            "history_hours": HISTORY_HOURS,
            "image_history_hours": IMAGE_HISTORY_HOURS,
            "use_images": USE_IMAGES,
            "predict_hours": PREDICT_HOURS,
            "predict_temperature_change": PREDICT_TEMPERATURE_CHANGE,
            "dropout": DROPOUT,
            "grad_clip_norm": GRAD_CLIP_NORM,
            "lr_scheduler": {
                "name": "ReduceLROnPlateau",
                "factor": LR_SCHEDULER_FACTOR,
                "patience": LR_SCHEDULER_PATIENCE,
            },
        },
        "optimizer": {
            "name": "AdamW",
            "settings": optimizer.defaults,
        },
        "data": {
            "dmi": {
                "files": [str(path) for path in DMI_DATA],
                "features": FEATURE_COLUMNS,
                "stations": DMI_STATIONS,
                "station_count": N_LOCATIONS,
                "country": DMI_COUNTRY,
                "require_all_parameters": DMI_REQUIRE_ALL_PARAMETERS,
                "excluded_regions": DMI_EXCLUDED_REGIONS,
                "excluded_station_count": DMI_EXCLUDED_STATION_COUNT,
                "raw_parameters": DMI_PARAMETERS,
                "valid_ranges": {
                    "temperature": list(VALID_TEMPERATURE_RANGE),
                    "humidity": list(VALID_HUMIDITY_RANGE),
                    "wind_speed": list(VALID_WIND_SPEED_RANGE),
                    "pressure": list(VALID_PRESSURE_RANGE),
                },
            },
            "samples": {
                "train": len(train_dataloader.dataset),
                "validation": len(val_dataloader.dataset),
                "test": len(test_dataloader.dataset),
            },
            "eumetsat": {
                "metadata_file": str(EUMETSAT_DATA),
                "image_directory": str(EUMETSAT_IMAGE_ROOT),
                "image_size": list(CONV_IMAGE_SIZE),
                "resize": RE_SIZE,
            },
        },
        "model": {
            "dmi_lstm": {
                "input_size": DMI_LSTM_INPUT_SIZE,
                "hidden_size": DMI_LSTM_HIDDEN_SIZE,
                "num_layers": DMI_LSTM_NUM_LAYERS,
            },
            "eumetsat_cnn": {
                "input_channels": CONV1_INPUT_CHANNELS,
                "embedding_size": CONV_EMBEDDING_SIZE,
                "blocks": [
                    {
                        "in_channels": CONV1_INPUT_CHANNELS,
                        "out_channels": CONV1_OUTPUT_CHANNELS,
                        "kernel_size": CONV1_KERNEL_SIZE,
                        "stride": CONV1_STRIDE,
                        "padding": CONV1_PADDING,
                        "pool_kernel_size": CONV1_MAXPOOL_KERNEL_SIZE,
                        "pool_stride": CONV1_MAXPOOL_STRIDE,
                    },
                    {
                        "in_channels": CONV2_INPUT_CHANNELS,
                        "out_channels": CONV2_OUTPUT_CHANNELS,
                        "kernel_size": CONV2_KERNEL_SIZE,
                        "stride": CONV2_STRIDE,
                        "padding": CONV2_PADDING,
                        "pool_kernel_size": CONV2_MAXPOOL_KERNEL_SIZE,
                        "pool_stride": CONV2_MAXPOOL_STRIDE,
                    },
                    {
                        "in_channels": CONV3_INPUT_CHANNELS,
                        "out_channels": CONV3_OUTPUT_CHANNELS,
                        "kernel_size": CONV3_KERNEL_SIZE,
                        "stride": CONV3_STRIDE,
                        "padding": CONV3_PADDING,
                        "pool_kernel_size": CONV3_MAXPOOL_KERNEL_SIZE,
                        "pool_stride": CONV3_MAXPOOL_STRIDE,
                    },
                ],
                "global_average_pool_size": (
                    CONV_ADAPTIVEAVGPOOL2D_OUTPUT_SIZE
                ),
                "projection": CONV_PROJECTION,
            },
            "eumetsat_cnn_lstm": {
                "input_size": EUMETSAT_CNN_LSTM_INPUT_SIZE,
                "hidden_size": EUMETSAT_CNN_LSTM_HIDDEN_SIZE,
                "num_layers": EUMETSAT_CNN_LSTM_NUM_LAYERS,
            },
            "prediction_head": {
                "input_size": FC_INPUT_SIZE,
                "hidden_size": FC_HIDDEN_SIZE_1,
                "output_size": FC_OUT_FEATURES,
            },
        },
    }

    hyperparameters_path = run_directory / "hyperparameters.json"
    with hyperparameters_path.open("w", encoding="utf-8") as json_file:
        json.dump(hyperparameters, json_file, indent=4, ensure_ascii=False)

    print(f"Hyperparameters saved to {hyperparameters_path}")

    train_losses = []
    val_losses = []
    learning_rates = []
    best_val_loss = np.inf
    consecutive = 0

    print()
    print("Starting Training...")

    losses_path = run_directory / "losses.csv"

    try:
        for epoch in range(EPOCHS):
            print(f"Epoch {epoch + 1}\n-------------------------------")
            train_loss = train(train_dataloader, model, optimizer)

            print("Validating")
            val_loss = validate(val_dataloader, model)
            scheduler.step(val_loss)
            learning_rate = optimizer.param_groups[0]["lr"]
            print(f"Learning rate: {learning_rate:.2e}")

            train_losses.append(train_loss)
            val_losses.append(val_loss)
            learning_rates.append(learning_rate)

            # Save the losses after every epoch, so they survive an
            # interrupted run.
            pd.DataFrame({
                "epoch": range(1, len(train_losses) + 1),
                "train_loss": train_losses,
                "val_loss": val_losses,
                "learning_rate": learning_rates,
            }).to_csv(losses_path, index=False)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                consecutive = 0
                torch.save(
                    model.state_dict(), run_directory / "best_model.pth"
                )
                print("New best validation loss, model saved")
            else:
                consecutive += 1
                if consecutive >= PATIENCE:
                    print("Early Stopping")
                    break

    except KeyboardInterrupt:
        # Ctrl+C stops training but keeps everything saved so far.
        print("\nTraining stopped by user")

    print(f"Losses saved to {losses_path}")
    print(f"Best validation loss: {best_val_loss:.6f}")
    print("Done!")


if __name__ == "__main__":
    main()
