from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from PARAMETERS import *
from torchvision import transforms
from PIL import Image
from pathlib import Path

# Image transformation: Resize images to to CONV_IMAGE_SIZE (height, width) and convert to a tensor of shape [channel, height, width] 
# with pixel values scaled to [0, 1].
image_transform = transforms.Compose([
    transforms.Resize(CONV_IMAGE_SIZE),
    transforms.ToTensor(), 
])

# Loads an image from the given path, converts it to RGB, and applies the image transformation defined above.
def decode_image(path):
    image = Image.open(path).convert("RGB")
    image = image_transform(image)
    return image

import pandas as pd
import torch
from torch.utils.data import Dataset


class WeatherDataset(Dataset):
    """
    PyTorch Dataset for multimodal weather forecasting using DMI weather
    station observations and EUMETSAT satellite imagery.

    The dataset automatically determines valid prediction timestamps
    from the provided DataFrame.

    Args:
        data (pd.DataFrame):
            Preprocessed hourly dataset containing timestamps, station IDs,
            weather observations, satellite image paths, and future
            temperature targets.

        feature_columns (list[str]):
            Columns containing historical weather features.

        target_columns (list[str]):
            Columns containing future temperature targets.

        history_hours (int):
            Number of historical hourly observations to include.

    Returns:
        tuple:
            - timestamp (str): Prediction timestamp.
            - images (torch.Tensor): Satellite image sequence,
              shape [T, C, H, W].
            - weather (torch.Tensor): Historical weather observations,
              shape [N, T, F].
            - station_ids (numpy.ndarray): Station identifiers,
              shape [N].
            - labels (torch.Tensor): Future temperature targets,
              shape [N, P].

    Dimensions:
        T: Number of historical hours.
        N: Number of weather stations.
        F: Number of weather features.
        P: Number of prediction hours.
        C, H, W: Image channels, height, and width.
    """

    def __init__(
        self,
        data,
        feature_columns,
        target_columns,
        history_hours
    ):
        self.data = data.copy()
        self.feature_columns = feature_columns
        self.target_columns = target_columns
        self.history_hours = history_hours

        # Ensure timestamps are datetime objects
        self.data["timestamp"] = pd.to_datetime(self.data["timestamp"])

        # Sort data chronologically
        self.data = self.data.sort_values(
            ["timestamp", "station_id"]
        )

        # Group data by timestamp
        self.groups = {
            timestamp: group
            for timestamp, group in self.data.groupby("timestamp")
        }

        # Index weather observations by station and timestamp
        self.history_data = (
            self.data
            .set_index(["station_id", "timestamp"]) # firstly by station_id, secondly by timestamp
            .sort_index()
        )

        # Get satellite image paths
        self.image_paths = (
            self.data.groupby("timestamp")["img_file"]
            .first()
            .to_dict()
        )

        # Automatically identify timestamps with complete targets.
        target_complete = (
            self.data.groupby("timestamp")[self.target_columns] # group by timestamp and select the target columns
            .apply(lambda group: group.notna().all().all()) # Check if all target columns are not NaN for all stations at that timestamp
        )

        # Timestamps where every station has every input feature
        input_complete = (
            self.data[self.feature_columns].notna().all(axis=1) # Check if all feature columns are not NaN for each row (station)
            .groupby(self.data["timestamp"]).all() # Group by timestamp and check if all stations have complete input features
        )

        # Keep timestamps with sufficient historical data
        available_timestamps = set(self.groups.keys()) 

        self.timestamps = []

        for timestamp in sorted(self.groups.keys()):
            # Generate timestamps up until the current timestamp, going back history_hours
            history_timestamps = pd.date_range( 
                end=timestamp, 
                periods=self.history_hours, # number of periods to generate
                freq="h" # hourly frequency
            )

            # Check that all historical timestamps exist
            history_exists = all(
                t in available_timestamps
                for t in history_timestamps
            )

            # Check that all future targets exist
            targets_exist = target_complete.loc[timestamp] 

            # Check that all historical satellite images exist
            images_exist = all(
                t in self.image_paths
                and pd.notna(self.image_paths[t])
                for t in history_timestamps
            )

            # Check that no historical input value is missing
            inputs_exist = all(
                input_complete.get(t, False)
                for t in history_timestamps
            )

            if history_exists and targets_exist and images_exist and inputs_exist:
                self.timestamps.append(timestamp)

    def __len__(self):
        return len(self.timestamps)

    def __getitem__(self, idx):

        timestamp = self.timestamps[idx]

        # Get current timestamp data
        group = self.groups[timestamp]

        station_ids = group["station_id"].to_numpy()
        N = len(station_ids)

        # Get historical timestamps
        history_timestamps = pd.date_range(
            end=timestamp,
            periods=self.history_hours,
            freq="h"
        )

        # Retrieve historical weather observations for every station
        history_index = pd.MultiIndex.from_product(
            [station_ids, history_timestamps],
            names=["station_id", "timestamp"]
        )

        history = self.history_data.reindex(history_index)

        weather_array = history[self.feature_columns].to_numpy()

        # Normalise with training statistics (from the split in the main script)
        weather_array = (weather_array - self.feature_mean) / self.feature_std

        weather = torch.tensor(
            weather_array.reshape(
                N,
                self.history_hours,
                len(self.feature_columns)
            ),
            dtype=torch.float32
        )

        # Load historical satellite images
        image_paths = [
            self.image_paths[t]
            for t in history_timestamps
        ]

        images = torch.stack([
            decode_image(path)
            for path in image_paths
        ])

        # Retrieve future temperature targets
        labels = torch.tensor(
            group[self.target_columns].to_numpy(),
            dtype=torch.float32
        )

        return (
            timestamp.isoformat(),
            images,
            weather,
            labels
        )

# Load data
DMI_dataset = pd.concat(
    [pd.read_csv(path, dtype={"station_id": str}) for path in DMI_DATA],
    ignore_index=True,
)
EUMETSAT_dataset = pd.read_csv(EUMETSAT_DATA)
# img_file paths ("images/...png") are relative to this folder
image_root = Path(EUMETSAT_IMAGE_ROOT)
EUMETSAT_dataset["img_file"] = EUMETSAT_dataset["img_file"].map(
    lambda f: str(image_root / f)
)
print("First image exists:", Path(EUMETSAT_dataset["img_file"].iloc[0]).exists())

DMI_dataset["timestamp"] = pd.to_datetime(DMI_dataset["timestamp"], utc = True)
EUMETSAT_dataset["timestamp"] = pd.to_datetime(EUMETSAT_dataset["timestamp"], utc = True)

print(EUMETSAT_dataset["timestamp"].min(), EUMETSAT_dataset["timestamp"].max(), len(EUMETSAT_dataset))
# Merge on timestamp
print("Merging DMI and EUMETSAT datasets... \n")
X = DMI_dataset.merge(EUMETSAT_dataset,
                      on= "timestamp",
                      how = "left",
                      validate="many_to_one")

print(f"Rows without satellite image: {X['img_file'].isna().mean():.3f}")

X["timestamp"] = pd.to_datetime(X["timestamp"])

# Sort chronologically
X = X.sort_values("timestamp").reset_index(drop=True)
# --------------------------------------------------
# GENERATE TARGETS
# --------------------------------------------------

# Sort by station and timestamp
X = X.sort_values(
    ["station_id", "timestamp"]
).reset_index(drop=True)

# Check that observations are exactly one hour apart
time_diffs = X.groupby("station_id")["timestamp"].diff().dropna()

# if not (time_diffs == pd.Timedelta(hours=1)).all():
#     raise ValueError(
#         "Some stations do not have continuous hourly observations."
#     )

# Generate future temperature targets
for hour in range(1, PREDICT_HOURS + 1):
    X[f"target_{hour}"] = (
        X.groupby("station_id")["temp_dry"].shift(-hour)
    )

# IMPORTANT:
# Do not drop rows with missing targets here.
# They may still be needed as historical weather observations.


# --------------------------------------------------
# CREATE FULL DATASET
# --------------------------------------------------

full_dataset = WeatherDataset(
    X,
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
    HISTORY_HOURS
)


# --------------------------------------------------
# SPLIT INTO TRAINING AND VALIDATION
# --------------------------------------------------

# Use only timestamps that the Dataset considers valid
timestamps = sorted(full_dataset.timestamps)

train_timestamps, val_timestamps = train_test_split(
    timestamps,
    test_size=TRAIN_VALIDATION_SPLIT[1],
    shuffle=False
)

# Avoid training samples whose future targets overlap
# the validation period.
val_start = val_timestamps[0]

train_timestamps = [
    t for t in train_timestamps
    if t + pd.Timedelta(hours=PREDICT_HOURS) < val_start
]

# Normalisation statistics for the input features, from the training period only
train_rows = X["timestamp"] < val_start
feature_mean = X.loc[train_rows, FEATURE_COLUMNS].mean()
feature_std = X.loc[train_rows, FEATURE_COLUMNS].std()

full_dataset.feature_mean = feature_mean.to_numpy()
full_dataset.feature_std = feature_std.to_numpy()

print("Feature mean (train):\n", feature_mean.round(2))
print("Feature std (train):\n", feature_std.round(2))

# Convert timestamps to sets for quick lookup
train_timestamp_set = set(train_timestamps)
val_timestamp_set = set(val_timestamps)

# Find the corresponding indices in the full dataset
train_indices = [
    i for i, t in enumerate(full_dataset.timestamps)
    if t in train_timestamp_set
]

val_indices = [
    i for i, t in enumerate(full_dataset.timestamps)
    if t in val_timestamp_set
]

# Create subsets referencing the same full dataset
train_dataset = torch.utils.data.Subset(
    full_dataset,
    train_indices
)

val_dataset = torch.utils.data.Subset(
    full_dataset,
    val_indices
)


# --------------------------------------------------
# CREATE DATALOADERS
# --------------------------------------------------

train_dataloader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_dataloader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print(f"Training samples: {len(train_dataset)}")
print(f"Validation samples: {len(val_dataset)}")

_, _, w, _ = full_dataset[train_indices[0]]
print(torch.isnan(w).any().item(), round(w.mean().item(), 2), round(w.std().item(), 2))