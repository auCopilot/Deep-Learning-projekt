from torch.utils.data import Dataset
from PARAMETERS import *

class WeatherDataset(Dataset):

    def __init__(
        self,
        X, # Full dataset of features
        y, # Labels (Shifted temps)
        feature_columns # The features we use to predict
    ):
        self.X = X[feature_columns].copy()
        self.y = y.copy()
    # Create Tensors
        self.X = torch.tensor(
            self.X.values,
            dtype=torch.float32
        )

        self.y = torch.tensor(
            self.y.values,
            dtype=torch.float32
        )

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):

        weather_features = self.X[idx]
        targets = self.y[idx]

        return weather_features, targets

# Create instance
X = pd.read_csv(DMI_DATA)
# Labels are temperature shifted

y = X["temp_dry"].shift(-PREDICT_HOURS)  # Shift the temperature column to create labels for prediction
DMI_dataset = WeatherDataset(X, y, FEATURE_COLUMNS)

DMI_dataloader = DataLoader(
        DMI_dataset,
        batch_size=BATCH_SIZE,
        shuffle=SHUFFLE
    )

class WeatherDataset(Dataset):

    def __init__(self, data, feature_columns, target_columns):

        self.data = data
        self.feature_columns = feature_columns
        self.target_columns = target_columns

        # One sample per timestamp
        self.timestamps = sorted(data["timestamp"].unique())

    def __len__(self):
        return len(self.timestamps)

    def __getitem__(self, idx):

        timestamp = self.timestamps[idx]

        # Get all stations at this timestamp
        group = self.data[
            self.data["timestamp"] == timestamp
        ].sort_values("station_id")

        # Load the corresponding satellite image once
        image_path = group["image_path"].iloc[0]
        image = decode_image(image_path)

        # Extract meteorological features
        weather = torch.tensor(
            group[self.feature_columns].to_numpy(),
            dtype=torch.float32
        )

        # Extract future temperature labels
        labels = torch.tensor(
            group[self.target_columns].to_numpy(),
            dtype=torch.float32
        )

        return image, weather, labels

# Load data
DMI_dataset = pd.read_csv(DMI_DATA)
EUMETSAT_dataset = pd.read_csv(EUMETSAT_DATA)

# Merge on timestamp
X = DMI_dataset.merge(EUMETSAT_dataset,
                      on="timestamp",
                      how = "left" )

y = X["temp_dry"].shift(-PREDICT_HOURS)