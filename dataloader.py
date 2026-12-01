from PARAMETERS import *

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

        group = self.data[
            self.data["timestamp"] == timestamp
            ].sort_values("station_id")

        # Satellite image
        image_path = group["image_path"].iloc[0]
        image = decode_image(image_path)

        # Weather features
        weather = torch.tensor(
            group[self.feature_columns].to_numpy(),
            dtype=torch.float32
        )

        # Station IDs
        station_ids = group["station_id"].to_numpy()

        # Future temperature labels
        labels = torch.tensor(
            group[self.target_columns].to_numpy(),
            dtype=torch.float32
        )

        return timestamp, image, weather, station_ids, labels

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