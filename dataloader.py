import numpy as np
import pandas as pd
import torch
from pathlib import Path
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from PARAMETERS import *


# Image transformation: Resize images to to CONV_IMAGE_SIZE (height, width) and convert to a tensor of shape [channel, height, width] 
# with pixel values scaled to [0, 1].

if RE_SIZE:
    image_transform = transforms.Compose([
        transforms.Resize(CONV_IMAGE_SIZE),
        transforms.ToTensor(),
    ])
else:
    image_transform = transforms.Compose([
        transforms.ToTensor(),
    ])

# Loads an image from the given path, converts it to RGB, and applies the image transformation defined above.
def decode_image(path):
    image = Image.open(path).convert("RGB")
    image = image_transform(image)
    return image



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


def create_dataloaders():
    # Load data
    DMI_dataset = pd.concat(
        [pd.read_csv(path, dtype={"station_id": str}) for path in DMI_DATA],
        ignore_index=True,
    )
    # Keep only the stations in DMI_STATIONS
    DMI_dataset = DMI_dataset[DMI_dataset["station_id"].isin(DMI_STATIONS)].copy()

    # Ensure all feature columns are numeric
    DMI_dataset[FEATURE_COLUMNS] = DMI_dataset[FEATURE_COLUMNS].apply(
        pd.to_numeric, errors="coerce"
    )
    # Humidity slightly above 100 is sensor saturation; clip to the physical maximum
    DMI_dataset["humidity"] = DMI_dataset["humidity"].clip(upper=100)

    # Create a filter for sensible feature values
    valid_mask = (
        DMI_dataset["temp_dry"].between(*VALID_TEMPERATURE_RANGE)
        & DMI_dataset["humidity"].between(*VALID_HUMIDITY_RANGE)
        & DMI_dataset["wind_speed"].between(*VALID_WIND_SPEED_RANGE)
        & DMI_dataset["pressure"].between(*VALID_PRESSURE_RANGE)
        & DMI_dataset["wind_dir_sin"].between(-1, 1)
        & DMI_dataset["wind_dir_cos"].between(-1, 1)
    )

    # Mark invalid values as missing, but keep the rows so every timestamp has all stations
    DMI_dataset.loc[~valid_mask, FEATURE_COLUMNS] = np.nan
    EUMETSAT_dataset = pd.read_csv(EUMETSAT_DATA)

    # Image folder and CSV file
    image_root = EUMETSAT_IMAGE_ROOT
    csv_path = EUMETSAT_DATA

    # Find existing PNG images
    existing_images = {
        p.name for p in image_root.glob("*.png")
        if p.is_file()
    }

    # Update image paths
    EUMETSAT_dataset["img_file"] = EUMETSAT_dataset["img_file"].map(
        lambda f: str(image_root / Path(str(f)).name)
    )

    # Keep only rows referencing images that exist
    EUMETSAT_dataset = EUMETSAT_dataset[
        EUMETSAT_dataset["img_file"].map(
            lambda f: Path(f).name in existing_images
        )
    ].copy()

    # Update the CSV
    EUMETSAT_dataset.to_csv(csv_path, index=False)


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

    # We need random to distribute complete weeks between
    # validation and testing in a reproducible way.
    import random

    #---------------------------------------------------
    # SPLIT DATASET INTO TRAIN, VALIDATION, AND TEST
    #---------------------------------------------------


    # --------------------------------------------------
    # 1. IDENTIFY AVAILABLE YEARS
    # --------------------------------------------------

    # Get all valid prediction timestamps from our WeatherDataset.
    # These timestamps have already passed the dataset's checks for
    # historical observations, satellite images and future targets.
    timestamps = sorted(full_dataset.timestamps)

    # Find every year represented in the valid timestamps.
    # For example: [2022, 2023, 2024, 2025]
    available_years = sorted({
        timestamp.year for timestamp in timestamps
    })

    # We need at least two years:
    # one or more years for training and one year for evaluation.
    if len(available_years) < 2:
        raise ValueError(
            "At least two years of valid data are required."
        )

    # Automatically reserve the newest year for validation/testing.
    # All earlier years will be used for training.
    TRAIN_YEARS = available_years[:-1]
    EVAL_YEAR = available_years[-1]

    print(f"Training years: {TRAIN_YEARS}")
    print(f"Evaluation year: {EVAL_YEAR}")


    # --------------------------------------------------
    # 2. DEFINE THE TRAINING AND EVALUATION PERIODS
    # --------------------------------------------------

    # The first instant of the evaluation year.
    # Our timestamps are UTC, as established earlier in dataloader.py.
    eval_start = pd.Timestamp(
        year=EVAL_YEAR,
        month=1,
        day=1,
        tz="UTC"
    )

    # The maximum number of hours into the future that we predict.
    horizon = pd.Timedelta(hours=PREDICT_HOURS)

    # TRAINING:
    # Include all valid timestamps from every training year.
    #
    # IMPORTANT:
    # The future targets of a training sample must also belong
    # entirely to the training period.
    #
    # For example, if we predict 6 hours ahead, a prediction at
    # 22:00 on December 31 would be excluded because some targets
    # would fall in the evaluation year.

    train_timestamps = [
        t for t in timestamps
        if t.year in TRAIN_YEARS
        and t + horizon < eval_start
    ]

    # EVALUATION:
    # All valid prediction timestamps in the newest year.
    # We will later distribute these timestamps into complete weeks.
    eval_timestamps = [
        t for t in timestamps
        if t.year == EVAL_YEAR
    ]

    # Check that we have enough data for both periods.
    if not train_timestamps or not eval_timestamps:
        raise ValueError(
            "Training or evaluation dataset is empty."
        )


    # --------------------------------------------------
    # 3. GROUP EVALUATION TIMESTAMPS INTO WEEKS
    # --------------------------------------------------

    # This function finds the Monday belonging to the week
    # in which a particular timestamp occurs.
    #
    # For example:
    # Wednesday 2025-06-11 -> Monday 2025-06-09

    def get_week_start(timestamp):

        return (
            timestamp.normalize()
            - pd.Timedelta(days=timestamp.weekday())
        )


    # Find every unique week represented in the evaluation year.
    #
    # Using a set ensures that a week is only included once,
    # even though it contains many hourly timestamps.

    eval_weeks = sorted({
        get_week_start(t)
        for t in eval_timestamps
    })


    # --------------------------------------------------
    # 4. GROUP WEEKS BY SEASON
    # --------------------------------------------------

    # Create four separate lists to hold the weeks.
    season_weeks = {
        "Winter": [],
        "Spring": [],
        "Summer": [],
        "Autumn": []
    }

    # Assign each week to a season.
    #
    # We use Wednesday (the middle of the week) to determine
    # the season. This avoids assigning a week to two seasons
    # when it crosses a month or season boundary.

    for week in eval_weeks:

        middle_of_week = week + pd.Timedelta(days=3)
        month = middle_of_week.month

        if month in [12, 1, 2]:
            season = "Winter"

        elif month in [3, 4, 5]:
            season = "Spring"

        elif month in [6, 7, 8]:
            season = "Summer"

        else:
            season = "Autumn"

        season_weeks[season].append(week)


    # --------------------------------------------------
    # 5. SPLIT EACH SEASON INTO VALIDATION AND TEST WEEKS
    # --------------------------------------------------

    # We use a fixed random seed so that the same weeks
    # are assigned to validation and testing every time
    # we run the dataloader.
    rng = random.Random(42)

    val_weeks = set()
    test_weeks = set()

    # Split each season independently.
    #
    # This ensures that both validation and testing contain
    # weeks from winter, spring, summer and autumn.

    for season, weeks in season_weeks.items():

        # Work on a copy so that the original list is unchanged.
        weeks = weeks.copy()

        # Randomly shuffle the weeks within this season.
        rng.shuffle(weeks)

        # We need at least two weeks to put at least one week
        # into each dataset.
        if len(weeks) < 2:
            raise ValueError(
                f"Not enough weeks in {season} to split "
                "between validation and testing."
            )

        # Allocate approximately half of the weeks to testing.
        # The remaining weeks will be used for validation.
        n_test = len(weeks) // 2

        # Assign the first half to testing.
        test_weeks.update(weeks[:n_test])

        # Assign the remaining weeks to validation.
        val_weeks.update(weeks[n_test:])


    # --------------------------------------------------
    # 6. ASSIGN TIMESTAMPS TO VALIDATION AND TESTING
    # --------------------------------------------------

    # Every timestamp belongs to the dataset assigned to
    # its corresponding week.
    #
    # We split using the prediction timestamp, not the
    # timestamps of the future temperature targets.

    val_timestamps = [
        t for t in eval_timestamps
        if get_week_start(t) in val_weeks
    ]

    test_timestamps = [
        t for t in eval_timestamps
        if get_week_start(t) in test_weeks
    ]


    # --------------------------------------------------
    # 7. NORMALISATION
    # --------------------------------------------------

    # Calculate the mean and standard deviation using
    # ONLY observations from the training period.
    #
    # We must not use evaluation-year weather statistics,
    # since that would introduce information from the
    # evaluation period into preprocessing.

    train_rows = X["timestamp"] < eval_start

    feature_mean = X.loc[
        train_rows, FEATURE_COLUMNS
    ].mean()

    feature_std = X.loc[
        train_rows, FEATURE_COLUMNS
    ].std()

    # Avoid division by zero for constant features.
    # Replace undefined standard deviations with 1 as well.
    feature_std = feature_std.replace(0, 1).fillna(1)

    # Assign the training statistics to the full dataset.
    # All three subsets will therefore use identical
    # normalisation parameters.
    full_dataset.feature_mean = feature_mean.to_numpy()
    full_dataset.feature_std = feature_std.to_numpy()


    # --------------------------------------------------
    # 8. CREATE DATASET INDICES
    # --------------------------------------------------

    # WeatherDataset contains all valid timestamps.
    # We need to find which indices correspond to each split.

    def get_indices(target_timestamps):

        timestamp_set = set(target_timestamps)

        return [
            i
            for i, t in enumerate(full_dataset.timestamps)
            if t in timestamp_set
        ]


    train_indices = get_indices(train_timestamps)
    val_indices = get_indices(val_timestamps)
    test_indices = get_indices(test_timestamps)


    # --------------------------------------------------
    # 9. CREATE PYTORCH SUBSETS
    # --------------------------------------------------

    # Each Subset references the same WeatherDataset,
    # but only accesses the indices belonging to its split.

    train_dataset = torch.utils.data.Subset(
        full_dataset,
        train_indices
    )

    val_dataset = torch.utils.data.Subset(
        full_dataset,
        val_indices
    )

    test_dataset = torch.utils.data.Subset(
        full_dataset,
        test_indices
    )


    # --------------------------------------------------
    # 10. CREATE DATALOADERS
    # --------------------------------------------------

    # Training:
    # Shuffle the samples during training to avoid learning
    # from the order in which the samples are presented.

    # Shared multiprocessing settings for all DataLoaders.
    # prefetch_factor=1 limits queued image batches and helps control RAM usage.
    loader_options = {
        "num_workers": NUM_WORKERS,
        "persistent_workers": NUM_WORKERS > 0,
        "pin_memory": torch.cuda.is_available(),
    }

    if NUM_WORKERS > 0:
        loader_options["prefetch_factor"] = 1

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        **loader_options,
    )

    # Validation:
    # No shuffling is necessary because we only evaluate
    # the model and do not update its weights.

    val_dataloader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        **loader_options,
    )

    # Testing:
    # Keep the order unchanged for easier evaluation
    # and comparison of predictions.

    test_dataloader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        **loader_options,
    )


    # --------------------------------------------------
    # 11. PRINT DATASET INFORMATION
    # --------------------------------------------------

    print("\nDATASET SPLIT")
    print("------------------------------")

    print(f"Training years: {TRAIN_YEARS}")
    print(f"Evaluation year: {EVAL_YEAR}")

    print(f"\nTraining samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Testing samples: {len(test_dataset)}")

    print(f"\nTraining weeks: {len(set(get_week_start(t) for t in train_timestamps))}")
    print(f"Validation weeks: {len(val_weeks)}")
    print(f"Testing weeks: {len(test_weeks)}")

    print("\nWEEK DISTRIBUTION")
    print("------------------------------")

    for season in season_weeks:

        print(
            f"{season}: "
            f"{len(season_weeks[season])} total weeks, "
            f"{sum(1 for w in val_weeks if w in season_weeks[season])} validation, "
            f"{sum(1 for w in test_weeks if w in season_weeks[season])} testing"
        )

    return train_dataloader, val_dataloader, test_dataloader
