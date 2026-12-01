from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from PARAMETERS import *
from torchvision import transforms
from PIL import Image

image_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

def decode_image(path):
    image = Image.open(path).convert("RGB")
    image = image_transform(image)
    return image

class WeatherDataset(Dataset):
    """
    PyTorch Dataset for multimodal weather forecasting using DMI weather
    station observations and EUMETSAT satellite imagery.

    Each sample represents one prediction timestamp and contains:
      - A sequence of historical satellite images.
      - Historical weather observations for all weather stations.
      - Station IDs identifying the weather stations.
      - Future temperature targets for each weather station.

    Args:
        data (pd.DataFrame):
            Preprocessed hourly dataset containing weather observations,
            satellite image file paths, station IDs, timestamps, and
            precomputed future temperature targets.

        sample_timestamps (list):
            Timestamps to use as prediction samples. Each timestamp
            represents the time at which the forecast is made.

        feature_columns (list[str]):
            Names of the columns containing historical weather features,
            e.g. ["temp_dry", "humidity", "wind_speed", "pressure"].

        target_columns (list[str]):
            Names of the columns containing future temperature targets,
            e.g. ["target_1", "target_2", ..., "target_10"].

        history_hours (int):
            Number of historical hourly observations to include for each
            weather station and satellite image sequence.

    Returns:
        tuple:
            A sample containing:

            - timestamp (str):
                Prediction timestamp.

            - images (torch.Tensor):
                Historical satellite images with shape
                [T, C, H, W], where T is the number of historical
                images, C is the number of image channels, and H and W
                are the image height and width.

            - weather (torch.Tensor):
                Historical weather observations with shape
                [N, T, F], where N is the number of weather stations,
                T is the number of historical observations, and F is
                the number of weather features.

            - station_ids (numpy.ndarray):
                Station identifiers with shape [N].

            - labels (torch.Tensor):
                Future temperature targets with shape [N, P], where
                P is the number of prediction hours.

    """
    def __init__(
        self,
        data,
        sample_timestamps,
        feature_columns,
        target_columns,
        history_hours
    ):

        self.data = data.copy()

        self.feature_columns = feature_columns
        self.target_columns = target_columns
        self.history_hours = history_hours

        self.timestamps = sorted(sample_timestamps)

        # Group observations by timestamp
        self.groups = {
            timestamp: group.sort_values("station_id")
            for timestamp, group in data.groupby("timestamp")
        }

        # Index for historical weather lookup
        self.history_data = (
            data.set_index(["station_id", "timestamp"])
                .sort_index()
        )

        # Image paths indexed by timestamp
        self.image_paths = (
            data.groupby("timestamp")["img_file"]
                .first()
                .to_dict()
        )

    def __len__(self):
        return len(self.timestamps)

    def __getitem__(self, idx):

        timestamp = self.timestamps[idx]

        # Get stations at prediction timestamp
        group = self.groups[timestamp]

        station_ids = group["station_id"].to_numpy()

        # --------------------------------
        # HISTORICAL WEATHER
        # --------------------------------

        history_timestamps = pd.date_range(
            end=timestamp,
            periods=self.history_hours,
            freq="h"
        )

        history_index = pd.MultiIndex.from_product(
            [station_ids, history_timestamps],
            names=["station_id", "timestamp"]
        )

        history = self.history_data.reindex(history_index)

        weather_array = history[
            self.feature_columns
        ].to_numpy()

        weather_array = weather_array.reshape(
            len(station_ids),
            self.history_hours,
            len(self.feature_columns)
        )

        weather = torch.tensor(
            weather_array,
            dtype=torch.float32
        )

        # --------------------------------
        # HISTORICAL SATELLITE IMAGES
        # --------------------------------

        image_paths = [
            self.image_paths[t]
            for t in history_timestamps
        ]

        images = torch.stack([
            decode_image(path)
            for path in image_paths
        ])

        # --------------------------------
        # TARGETS
        # --------------------------------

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
    shuffle=True
)

train_data = X[X["timestamp"].isin(train_timestamps)].copy()
val_data = X[X["timestamp"].isin(val_timestamps)].copy()

# Converto to pytroch datasets

train_dataset = WeatherDataset(train_data, FEATURE_COLUMNS, TARGET_COLUMNS)
val_dataset = WeatherDataset(val_data, FEATURE_COLUMNS, TARGET_COLUMNS)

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