"""
Dataset and DataLoaders for multimodal weather forecasting.

Reads the tensors written by preprocess.py (run that first).
"""

import random

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from PARAMETERS import *


TEMPERATURE_INDEX = FEATURE_COLUMNS.index("temp_dry")


def image_index_from_metadata(metadata):
    """
    Row in images.pt for every hour in metadata["timestamps"], -1 for hours
    without an image. preprocess.py now stores only the hours that have an
    image (metadata["image_index"]); older versions stored one image for every
    hour (zeros when missing), which is still read correctly here.
    """
    if "image_index" in metadata:
        return torch.as_tensor(metadata["image_index"], dtype=torch.long)
    has_image = torch.as_tensor(metadata["has_image"], dtype=torch.bool)
    return torch.where(has_image, torch.arange(len(has_image)), -1)


def choose_eval_year(timestamps):
    """
    EVAL_YEAR if it is set, otherwise the newest complete year: a year with
    samples in both January and December. If no year is complete, the newest year.
    """
    years = sorted({t.year for t in timestamps})
    if EVAL_YEAR is not None:
        if EVAL_YEAR not in years:
            raise ValueError(f"EVAL_YEAR {EVAL_YEAR} has no samples with images, years with images: {years}")
        return EVAL_YEAR
    months = {}
    for t in timestamps:
        months.setdefault(t.year, set()).add(t.month)
    complete = [year for year in years if {1, 12} <= months[year]]
    return complete[-1] if complete else years[-1]


def time_features(timestamps, n_stations):
    """
    Hour of day and day of year as sine and cosine, so 23:00 is close to 00:00
    and 31 December is close to 1 January. The same values for every station.

    Returns a tensor of shape [T, N, 4] in the order of TIME_FEATURE_COLUMNS.
    """
    hour = 2 * np.pi * timestamps.hour.to_numpy() / 24
    day = 2 * np.pi * (timestamps.dayofyear.to_numpy() - 1) / 365.25
    features = np.stack([np.sin(hour), np.cos(hour), np.sin(day), np.cos(day)], axis=1)
    features = torch.tensor(features, dtype=torch.float32)  # [T, 4]
    return features.unsqueeze(1).expand(-1, n_stations, -1)


class WeatherDataset(Dataset):
    """
    One sample per valid prediction hour t.

    Returns:
        tuple:
            - timestamp (str): Prediction timestamp.
            - images (torch.Tensor): Satellite images for the last
              image_history_hours hours, shape [T_img, C, H, W], values in
              [0, 1]. An empty tensor when USE_IMAGES is False.
            - weather (torch.Tensor): Normalised weather observations for the
              last history_hours hours, shape [N, T, F].
            - labels (torch.Tensor): Temperature for the next predict_hours
              hours, shape [N, P].

    Dimensions:
        T: Number of historical hours.
        N: Number of weather stations.
        F: Number of weather features.
        P: Number of prediction hours.
        C, H, W: Image channels, height, and width.
    """

    def __init__(self, history_hours, predict_hours, image_history_hours=IMAGE_HISTORY_HOURS):
        self.history_hours = history_hours
        self.predict_hours = predict_hours

        self.weather = torch.load(PROCESSED_DATA_DIR / "weather.pt")  # [hours, N, all stored features]
        metadata = torch.load(PROCESSED_DATA_DIR / "metadata.pt")
        self.timestamps = pd.to_datetime(metadata["timestamps"], utc=True)
        self.image_index = image_index_from_metadata(metadata)
        has_image = self.image_index >= 0

        # weather.pt holds every feature in WEATHER_PT_COLUMNS; keep the ones the model uses
        stored_columns = list(metadata["feature_columns"])
        missing = [c for c in RAW_FEATURE_COLUMNS if c not in stored_columns]
        if missing:
            raise ValueError(f"weather.pt has no feature(s) {missing}, run preprocess.py again")
        # Hours where every station has every stored feature
        stored_complete = ~self.weather.isnan().any(dim=(1, 2))
        self.weather = self.weather[:, :, [stored_columns.index(c) for c in RAW_FEATURE_COLUMNS]]

        # Add time features after the raw weather features: [T, N, F_raw] -> [T, N, F]
        if USE_TIME_FEATURES:
            self.weather = torch.cat(
                [self.weather, time_features(self.timestamps, self.weather.shape[1])], dim=2
            )

        # The image file is large, so it is opened lazily with memory mapping
        # (see self.images). This way each DataLoader worker opens the file
        # itself instead of receiving a copy of all images.
        self._images = None

        # Normalisation statistics are set by create_dataloaders()
        self.feature_mean = torch.zeros(len(FEATURE_COLUMNS))
        self.feature_std = torch.ones(len(FEATURE_COLUMNS))

        if not 1 <= image_history_hours <= history_hours:
            raise ValueError("IMAGE_HISTORY_HOURS must be between 1 and HISTORY_HOURS")
        self.image_history_hours = image_history_hours

        # Hours where every station has every feature (see REQUIRE_ALL_STORED_FEATURES)
        if REQUIRE_ALL_STORED_FEATURES:
            weather_complete = stored_complete
        else:
            weather_complete = ~self.weather.isnan().any(dim=(1, 2))
        # Hours where every station has a temperature (used as target)
        target_complete = ~self.weather[:, :, TEMPERATURE_INDEX].isnan().any(dim=1)

        # Hour t has complete data if the weather window [t - history_hours + 1, t]
        # is complete and the target window [t + 1, t + predict_hours] has
        # complete temperatures.
        complete = [
            t
            for t in range(history_hours - 1, len(self.timestamps) - predict_hours)
            if weather_complete[t - history_hours + 1 : t + 1].all()
            and target_complete[t + 1 : t + predict_hours + 1].all()
        ]
        # ... and has images if the image window [t - image_history_hours + 1, t]
        # has an image for every hour
        with_images = {
            t for t in complete if has_image[t - image_history_hours + 1 : t + 1].all()
        }
        if not with_images:
            raise ValueError(
                "No hour has satellite images for all IMAGE_HISTORY_HOURS hours, run preprocess.py again"
            )

        # The evaluation (validation and test) year is chosen among the years with
        # images, so it is the same for the image and the weather-only model
        self.eval_year = choose_eval_year([self.timestamps[t] for t in with_images])

        # Samples need images, except training samples of the weather-only model
        # when TRAIN_WITHOUT_IMAGES is set (then years without satellite data,
        # for example DMI years before 2025, are also used for training).
        images_optional = TRAIN_WITHOUT_IMAGES and not USE_IMAGES
        self.valid_indices = [
            t
            for t in complete
            if t in with_images or (images_optional and self.timestamps[t].year != self.eval_year)
        ]

        years = sorted({self.timestamps[t].year for t in self.valid_indices})
        print(f"\nDMI files: {[path.name for path in DMI_DATA]}")
        print(f"Years with samples: {years} (evaluation year {self.eval_year})")
        print(f"Samples without satellite images: {len(self.valid_indices) - len(with_images)}")

    @property
    def images(self):
        if self._images is None:
            self._images = torch.load(PROCESSED_DATA_DIR / "images.pt", mmap=True)
        return self._images

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        t = self.valid_indices[idx]
        history = slice(t - self.history_hours + 1, t + 1)
        future = slice(t + 1, t + self.predict_hours + 1)

        # [T, N, F] -> [N, T, F]
        weather = (self.weather[history] - self.feature_mean) / self.feature_std
        weather = weather.permute(1, 0, 2)

        if USE_IMAGES:
            # Only the last image_history_hours images (rows of images.pt)
            # uint8 [T_img, C, H, W] -> float in [0, 1]
            rows = self.image_index[t - self.image_history_hours + 1 : t + 1]
            images = self.images[rows].float() / 255
        else:
            # Weather-only model: skip reading images (the model ignores them)
            images = torch.zeros(0)

        # [P, N] -> [N, P]
        labels = self.weather[future, :, TEMPERATURE_INDEX].T
        if PREDICT_TEMPERATURE_CHANGE:
            # Change from the temperature at the forecast hour t
            labels = labels - self.weather[t, :, TEMPERATURE_INDEX].unsqueeze(1)

        return self.timestamps[t].isoformat(), images, weather, labels


def get_week_start(timestamp):
    """Monday 00:00 of the week the timestamp belongs to."""
    return timestamp.normalize() - pd.Timedelta(days=timestamp.weekday())


def get_season(week_start):
    """Season of a week, decided by its Wednesday (avoids weeks spanning two seasons)."""
    month = (week_start + pd.Timedelta(days=3)).month
    if month in [12, 1, 2]:
        return "Winter"
    if month in [3, 4, 5]:
        return "Spring"
    if month in [6, 7, 8]:
        return "Summer"
    return "Autumn"


def split_timestamps(timestamps, eval_year=None):
    """
    Split prediction timestamps into train, validation and test.

    - Validation/test: the evaluation year (see choose_eval_year, normally
      WeatherDataset.eval_year), split into whole weeks. Within each season,
      the weeks are shuffled (fixed seed) and divided roughly in half.
    - Training: every other year, before and after the evaluation year. No hour
      of a training sample (input or target) may be an hour that an evaluation
      sample uses, so a gap of about HISTORY_HOURS + PREDICT_HOURS hours is left
      on each side of the evaluation year.

    Returns train, val, test and (first, last): the first and last hour used by
    evaluation samples. Hours in between are left out of the normalisation.
    """
    if eval_year is None:
        eval_year = choose_eval_year(timestamps)
    hour = pd.Timedelta(hours=1)
    eval_start = pd.Timestamp(year=eval_year, month=1, day=1, tz="UTC")
    eval_end = pd.Timestamp(year=eval_year + 1, month=1, day=1, tz="UTC")
    # From the first input hour of the first evaluation sample to the last
    # target hour of the last one
    eval_first = eval_start - (HISTORY_HOURS - 1) * hour
    eval_last = eval_end - hour + PREDICT_HOURS * hour

    def overlaps_evaluation(t):
        return t + PREDICT_HOURS * hour >= eval_first and t - (HISTORY_HOURS - 1) * hour <= eval_last

    train = [t for t in timestamps if t.year != eval_year and not overlaps_evaluation(t)]
    evaluation = [t for t in timestamps if t.year == eval_year]
    if not train or not evaluation:
        raise ValueError("Training or evaluation dataset is empty.")
    train_years = sorted({t.year for t in train})

    # Group evaluation weeks by season
    season_weeks = {"Winter": [], "Spring": [], "Summer": [], "Autumn": []}
    for week in sorted({get_week_start(t) for t in evaluation}):
        season_weeks[get_season(week)].append(week)

    # Split each season's weeks between validation and test
    rng = random.Random(42)
    val_weeks, test_weeks = set(), set()

    for season, weeks in season_weeks.items():
        if len(weeks) < 2:
            raise ValueError(f"Not enough weeks in {season} to split between validation and testing.")

        weeks = weeks.copy()
        rng.shuffle(weeks)
        n_test = len(weeks) // 2
        test_weeks.update(weeks[:n_test])
        val_weeks.update(weeks[n_test:])

    val = [t for t in evaluation if get_week_start(t) in val_weeks]
    test = [t for t in evaluation if get_week_start(t) in test_weeks]

    print("\nDATASET SPLIT")
    print("------------------------------")
    print(f"Training years: {train_years}")
    print(f"Evaluation year: {eval_year}")
    print(f"\nTraining weeks: {len({get_week_start(t) for t in train})}")
    print(f"Validation weeks: {len(val_weeks)}")
    print(f"Testing weeks: {len(test_weeks)}")
    print("\nWEEK DISTRIBUTION")
    print("------------------------------")
    for season, weeks in season_weeks.items():
        print(
            f"{season}: {len(weeks)} total weeks, "
            f"{sum(w in val_weeks for w in weeks)} validation, "
            f"{sum(w in test_weeks for w in weeks)} testing"
        )

    return train, val, test, (eval_first, eval_last)


def create_dataloaders():
    dataset = WeatherDataset(HISTORY_HOURS, PREDICT_HOURS)

    # Prediction timestamp of every sample, in dataset order
    sample_timestamps = [dataset.timestamps[t] for t in dataset.valid_indices]
    train, val, test, (eval_first, eval_last) = split_timestamps(sample_timestamps, dataset.eval_year)

    # Normalise with statistics from outside the evaluation period only, so no
    # information from the evaluation year leaks into preprocessing.
    train_hours = torch.tensor((dataset.timestamps < eval_first) | (dataset.timestamps > eval_last))
    train_weather = dataset.weather[train_hours]
    train_weather = train_weather.reshape(-1, len(FEATURE_COLUMNS)).double().numpy()
    feature_mean = np.nanmean(train_weather, axis=0)
    feature_std = np.nanstd(train_weather, axis=0, ddof=1)
    feature_std = np.where((feature_std == 0) | np.isnan(feature_std), 1, feature_std)

    dataset.feature_mean = torch.tensor(feature_mean, dtype=torch.float32)
    dataset.feature_std = torch.tensor(feature_std, dtype=torch.float32)

    # Indices into the dataset for each split
    def get_indices(split_timestamps):
        split_timestamps = set(split_timestamps)
        return [i for i, t in enumerate(sample_timestamps) if t in split_timestamps]

    train_dataset = Subset(dataset, get_indices(train))
    val_dataset = Subset(dataset, get_indices(val))
    test_dataset = Subset(dataset, get_indices(test))

    print(f"\nTraining samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Testing samples: {len(test_dataset)}")

    # prefetch_factor=1 limits queued image batches and helps control RAM usage.
    loader_options = {
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "persistent_workers": NUM_WORKERS > 0,
        "pin_memory": torch.cuda.is_available(),
    }
    if NUM_WORKERS > 0:
        loader_options["prefetch_factor"] = 1

    # Shuffle with the seed the run was started with (torch.manual_seed), so the
    # shuffle order changes with the seed and a run can still be repeated
    generator = torch.Generator().manual_seed(torch.initial_seed())
    train_dataloader = DataLoader(train_dataset, shuffle=True, generator=generator, **loader_options)
    val_dataloader = DataLoader(val_dataset, shuffle=False, **loader_options)
    test_dataloader = DataLoader(test_dataset, shuffle=False, **loader_options)

    return train_dataloader, val_dataloader, test_dataloader
