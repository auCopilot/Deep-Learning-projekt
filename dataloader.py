from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from PARAMETERS import *
from torchvision import transforms
from PIL import Image

image_transform = transforms.Compose([
    transforms.Resize(CONV_IMAGE_SIZE),
    transforms.ToTensor(),
])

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
            .set_index(["station_id", "timestamp"])
            .sort_index()
        )

        # Get satellite image paths
        self.image_paths = (
            self.data.groupby("timestamp")["img_file"]
            .first()
            .to_dict()
        )

        # Automatically identify timestamps with complete targets
        target_complete = (
            self.data.groupby("timestamp")[self.target_columns]
            .apply(lambda group: group.notna().all().all())
        )

        # Keep timestamps with sufficient historical data
        available_timestamps = set(self.groups.keys())

        self.timestamps = []

        for timestamp in sorted(self.groups.keys()):

            history_timestamps = pd.date_range(
                end=timestamp,
                periods=self.history_hours,
                freq="h"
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

            if history_exists and targets_exist and images_exist:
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
            station_ids,
            labels
        )

# Load data
DMI_dataset = pd.read_csv(DMI_DATA)
EUMETSAT_dataset = pd.read_csv(EUMETSAT_DATA)

# Merge on timestamp
print("Merging DMI and EUMETSAT datasets... \n")
X = DMI_dataset.merge(EUMETSAT_dataset,
                      on= "timestamp",
                      how = "left",
                      validate="many_to_one")

# Sort chronologically
X = X.sort_values("timestamp").reset_index(drop=True)

# --------------------------------------------------
# GENERATE TARGETS
# --------------------------------------------------

X["timestamp"] = pd.to_datetime(X["timestamp"])

# Generate future temperature targets
X = X.sort_values(
    ["station_id", "timestamp"]
).reset_index(drop=True)

for hour in range(1, PREDICT_HOURS + 1):

    X[f"target_{hour}"] = (
        X.groupby("station_id")["temp_dry"].shift(-hour)
    )

# Split to train and validation set
X = X.dropna(subset=TARGET_COLUMNS).reset_index(drop=True)
# Get unique timestamps
timestamps = X["timestamp"].unique()

train_timestamps, val_timestamps = train_test_split(
    timestamps,
    test_size=TRAIN_VALIDATION_SPLIT[1],
    random_state=0,
    shuffle=False
)

train_data = X[X["timestamp"].isin(train_timestamps)].copy()
val_data = X[X["timestamp"].isin(val_timestamps)].copy()

# Converto to pytroch datasets

train_dataset = WeatherDataset(train_data, FEATURE_COLUMNS, TARGET_COLUMNS, HISTORY_HOURS)
val_dataset = WeatherDataset(val_data, FEATURE_COLUMNS, TARGET_COLUMNS, HISTORY_HOURS)

# Create dataloadersa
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