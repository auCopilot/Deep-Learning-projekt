# ============================================================
# IMPORTS
# ============================================================
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from PIL import Image
from PARAMETERS import *


# ============================================================
# IMAGE TRANSFORMATIONS
# ============================================================

image_transform = transforms.Compose([
    transforms.Resize(CONV_IMAGE_SIZE),
    transforms.ToTensor(),
])


def decode_image(path):
    with Image.open(path) as image:
        return image_transform(image.convert("RGB"))


# ============================================================
# LOAD DMI AND EUMETSAT DATA
# ============================================================

print("Loading DMI data...")
DMI_dataset = pd.read_csv(DMI_DATA)

print("Loading EUMETSAT data...")
EUMETSAT_dataset = pd.read_csv(EUMETSAT_DATA)


# Convert timestamps to UTC datetime
DMI_dataset["timestamp"] = pd.to_datetime(
    DMI_dataset["timestamp"], utc=True
)

EUMETSAT_dataset["timestamp"] = pd.to_datetime(
    EUMETSAT_dataset["timestamp"], utc=True
)


# ============================================================
# GENERATE FUTURE TEMPERATURE TARGETS
# ============================================================

DMI_dataset = DMI_dataset.sort_values(
    ["station_id", "timestamp"]
).reset_index(drop=True)

# Generate future targets BEFORE merging
for hour in range(1, PREDICT_HOURS + 1):
    DMI_dataset[f"target_{hour}"] = (
        DMI_dataset.groupby("station_id")["temp_dry"]
        .shift(-hour)
    )


# ============================================================
# PREPARE EUMETSAT DATA
# ============================================================

print("Preparing EUMETSAT satellite images...")

EUMETSAT_images = EUMETSAT_dataset[
    ["timestamp", "img_file"]
].copy()

# Remove missing image paths
EUMETSAT_images = EUMETSAT_images.dropna(
    subset=["img_file"]
)

# Remove empty paths
EUMETSAT_images = EUMETSAT_images[
    EUMETSAT_images["img_file"].str.strip() != ""
]

# Remove duplicate records
EUMETSAT_images = EUMETSAT_images.drop_duplicates()

# Rename timestamp to preserve the actual satellite timestamp
EUMETSAT_images = EUMETSAT_images.rename(
    columns={"timestamp": "satellite_timestamp"}
)

# Sort chronologically
EUMETSAT_images = EUMETSAT_images.sort_values(
    "satellite_timestamp"
).reset_index(drop=True)


# ============================================================
# MATCH DMI WITH NEAREST SATELLITE IMAGE
# ============================================================

print("Matching DMI observations with satellite images...")

DMI_sorted = DMI_dataset.sort_values(
    "timestamp"
).reset_index(drop=True)

X = pd.merge_asof(
    DMI_sorted,
    EUMETSAT_images,
    left_on="timestamp",
    right_on="satellite_timestamp",
    direction="nearest",
    tolerance=pd.Timedelta(minutes=30)
)

# Remove DMI observations without a matching satellite image
X = X.dropna(subset=["img_file"]).copy()

# Calculate time difference between DMI and satellite observations
X["image_offset_minutes"] = (
    X["satellite_timestamp"] - X["timestamp"]
).dt.total_seconds() / 60

# Sort chronologically
X = X.sort_values(
    ["station_id", "timestamp"]
).reset_index(drop=True)


# ============================================================
# MERGE STATISTICS
# ============================================================

original_timestamps = DMI_dataset["timestamp"].nunique()
matched_timestamps = X["timestamp"].nunique()

print("\nMerge completed!")

print(f"Original DMI timestamps: {original_timestamps}")
print(f"Matched timestamps: {matched_timestamps}")
print(f"Removed timestamps: {original_timestamps - matched_timestamps}")

print(
    f"Retained: "
    f"{matched_timestamps / original_timestamps * 100:.2f}%"
)

print(
    f"Average image time difference: "
    f"{X['image_offset_minutes'].abs().mean():.2f} minutes"
)

class WeatherDataset(Dataset):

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

        self.station_ids = np.sort(
            self.data["station_id"].unique()
        )

        # Group weather observations by timestamp
        self.groups = {
            t: group.set_index("station_id").reindex(self.station_ids)
            for t, group in self.data.groupby("timestamp")
        }

        # Index weather data by station and timestamp
        self.history_data = (
            self.data
            .set_index(["station_id", "timestamp"])
            .sort_index()
        )

        # One satellite image per timestamp
        self.image_paths = (
            self.data.groupby("timestamp")["img_file"]
            .first()
            .to_dict()
        )

        # Find usable prediction timestamps
        self.timestamps = []

        for t, group in self.groups.items():

            # Historical timestamps
            history_times = pd.date_range(
                end=t,
                periods=self.history_hours,
                freq="h"
            )

            # Every historical hour must have an image
            if not all(
                ht in self.image_paths
                for ht in history_times
            ):
                continue

            # Future temperature targets must exist
            targets = group[self.target_columns].to_numpy(
                dtype=np.float32
            )

            if not np.isfinite(targets).all():
                continue

            self.timestamps.append(t)

        self.timestamps.sort()

        print(
            f"Valid prediction timestamps: {len(self.timestamps)}"
        )

    def __len__(self):
        return len(self.timestamps)

    def __getitem__(self, idx):

        t = self.timestamps[idx]

        group = self.groups[t]

        N = len(self.station_ids)

        # ----------------------------------------------------
        # WEATHER HISTORY
        # ----------------------------------------------------

        history_times = pd.date_range(
            end=t,
            periods=self.history_hours,
            freq="h"
        )

        history_index = pd.MultiIndex.from_product(
            [self.station_ids, history_times],
            names=["station_id", "timestamp"]
        )

        history = self.history_data.reindex(history_index)

        weather = torch.tensor(
            history[self.feature_columns].to_numpy(
                dtype=np.float32
            ).reshape(
                N,
                self.history_hours,
                len(self.feature_columns)
            ),
            dtype=torch.float32
        )

        # ----------------------------------------------------
        # SATELLITE IMAGE HISTORY
        # ----------------------------------------------------

        image_paths = [
            self.image_paths[ht]
            for ht in history_times
        ]

        images = torch.stack([
            decode_image(path)
            for path in image_paths
        ])

        # ----------------------------------------------------
        # FUTURE TEMPERATURE TARGETS
        # ----------------------------------------------------

        labels = torch.tensor(
            group[self.target_columns].to_numpy(
                dtype=np.float32
            ),
            dtype=torch.float32
        )

        station_ids = torch.as_tensor(
            pd.to_numeric(
                pd.Series(self.station_ids)
            ).to_numpy(dtype=np.int64),
            dtype=torch.long
        )

        return (
            t.isoformat(),
            images,
            weather,
            station_ids,
            labels
        )


# ============================================================
# CREATE DATASET
# ============================================================

full_dataset = WeatherDataset(
    X,
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
    HISTORY_HOURS
)

if len(full_dataset) == 0:
    raise ValueError(
        "No valid lookback windows. Check HISTORY_HOURS "
        "and the timestamps available in X."
    )


# ============================================================
# TRAIN / VALIDATION SPLIT
# ============================================================

timestamps = full_dataset.timestamps

n_val = max(
    1,
    int(np.ceil(
        len(timestamps) * TRAIN_VALIDATION_SPLIT[1]
    ))
)

val_timestamps = timestamps[-n_val:]
train_timestamps = timestamps[:-n_val]

# Prevent overlapping future targets
val_start = val_timestamps[0]

train_timestamps = [
    t for t in train_timestamps
    if t + pd.Timedelta(hours=PREDICT_HOURS) < val_start
]

train_set = set(train_timestamps)
val_set = set(val_timestamps)

train_indices = [
    i for i, t in enumerate(timestamps)
    if t in train_set
]

val_indices = [
    i for i, t in enumerate(timestamps)
    if t in val_set
]

train_dataset = Subset(full_dataset, train_indices)
val_dataset = Subset(full_dataset, val_indices)


# ============================================================
# DATALOADERS
# ============================================================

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


# ============================================================
# DONE
# ============================================================

print("\nDATASET READY")
print("------------------------------")
print("Training samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))
print("History hours:", HISTORY_HOURS)
print("Prediction hours:", PREDICT_HOURS)
print("------------------------------")