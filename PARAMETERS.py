
"""
Shared configuration for data processing, training, and model architecture.
"""

import re
import torch
from torch import nn
from pathlib import Path
import numpy as np
# ---------------------------------------------------------------------------
# Training and validation
# ---------------------------------------------------------------------------
RUN = 46  # Run40: as Run38 but PATIENCE 10, WEIGHT_DECAY 1e-3, DROPOUT 0.3. Run38: DMI 2022-2026 (2022 added). Run36: 30 stations (06019, 06031, 06082, 06109 removed) and DMI 2023-2026. Run30: first run with the extra DMI features (EXTRA_FEATURE_COLUMNS). Run29: base features only. # Run27 (Colab) and Run28: 24 image hours, no seed. Run24: test run, 5 epochs
SEED = None  # None: a new random seed every run (printed and saved in hyperparameters.json). A number (e.g. 42) repeats a run exactly
LEARNING_RATE = 0.001
EPOCHS = 100
BATCH_SIZE = 64
SHUFFLE = True
LOSS_FUNCTION = nn.MSELoss()
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)
NUM_WORKERS = 2
PATIENCE = 6  # Number of epochs to wait for improvement before early stopping

# Regularisation and optimisation
DROPOUT = 0.2              # Dropout between the LSTM layers and in the prediction head
WEIGHT_DECAY = 1e-2          # AdamW weight decay, discourages large weights (overfitting)
GRAD_CLIP_NORM = 1.0         # Clip gradients to this norm, keeps LSTM training stable
LR_SCHEDULER_FACTOR = 0.5    # Multiply the learning rate by this ...
LR_SCHEDULER_PATIENCE = 3    # ... after this many epochs without validation improvement

# Predict the change in temperature from the current hour instead of the
# temperature itself. The loss is still in degrees C squared and comparable
# between runs, because the prediction error is the same either way.
PREDICT_TEMPERATURE_CHANGE = True
HISTORY_HOURS = 2 #number of hours of DMI weather to use as input for prediction
PREDICT_HOURS = 10 #number of hours to predict ahead

# Number of most recent hours of satellite images given to the model (at most
# HISTORY_HOURS). Fewer images make training faster, and since a sample needs an
# image for each of these hours, fewer hours also gives more valid samples.
IMAGE_HISTORY_HOURS = 2

# False trains a weather-only model (no satellite branch), for the ablation study.
# Validation and test samples always need images, so the two models are
# compared on exactly the same validation/test hours.
USE_IMAGES = False

# Satellite images only exist for some years (EUMETSAT from 2025), but DMI data
# can go further back. True: the weather-only model (USE_IMAGES = False) also
# trains on hours without images, so every DMI year is used for training.
# False: every sample needs images, as up to Run35 (same training hours as the
# image model). Has no effect when USE_IMAGES is True.
TRAIN_WITHOUT_IMAGES = True

# Year used for validation and test (split into whole weeks, see dataloader.py).
# Every other year is used for training, also years after it. None picks the
# newest complete year with satellite images (one with samples in both January
# and December), so an unfinished current year is used for training instead.
EVAL_YEAR = None


# ---------------------------------------------------------------------------
# Dataset paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "Data"
DMI_DATA_DIR = DATA_DIR / "DMI"
EUMETSAT_DATA_DIR = DATA_DIR / "EUMETSAT"

def find_dmi_files():
    """
    Every weather_hourly_YEAR.csv, sorted by year, so a newly downloaded year is
    used without changing any code. Searched in Data/DMI (with subfolders) and in
    the project root. If a year is in both places, the file in Data/DMI is used.
    """
    candidates = sorted(DMI_DATA_DIR.rglob("weather_hourly_*.csv")) + sorted(
        PROJECT_ROOT.glob("weather_hourly_*.csv")
    )
    files = {}
    for path in candidates:
        # fullmatch also skips macOS "._weather_hourly_..." files
        match = re.fullmatch(r"weather_hourly_(\d{4})\.csv", path.name)
        if match:
            files.setdefault(int(match.group(1)), path)
    return [files[year] for year in sorted(files)]


# DMI data: one weather_hourly_YEAR.csv per year (made by DataPipeline/dmi_data.py)
DMI_DATA = find_dmi_files()
DMI_YEARS = [int(re.search(r"\d{4}", path.name).group()) for path in DMI_DATA]

# EUMETSAT data
EUMETSAT_DATA = EUMETSAT_DATA_DIR / "satellite_images.csv"
EUMETSAT_IMAGE_ROOT = EUMETSAT_DATA_DIR / "images"

# Tensors written by preprocess.py and read by dataloader.py
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# ---------------------------------------------------------------------------
# DMI data
# ---------------------------------------------------------------------------
# Raw measurement fields extracted from DMI files.
DMI_PARAMETERS = [
    "temp_dry", "humidity", "wind_speed", "pressure", "wind_dir",
    "pressure_at_sea",           # pressure reduced to sea level, comparable between stations
    "wind_gust_always_past1h",   # strongest gust in the past hour
    "radia_glob",                # global (solar) radiation, only some stations
    "precip_past1h",             # precipitation in the past hour, only some stations
]
VALID_TEMPERATURE_RANGE = (-40, 40) # Celcius
VALID_HUMIDITY_RANGE = (0, 100) # Percent
VALID_WIND_SPEED_RANGE = (0, 55) # m/s
VALID_PRESSURE_RANGE = (900, 1100) # hPa
VALID_WIND_GUST_RANGE = (0, 70) # m/s
VALID_RADIATION_RANGE = (-20, 1400) # W/m², small negative night values are set to 0
VALID_PRECIPITATION_RANGE = (0, 100) # kg/m² (= mm) per hour
# Valid range of every DMI parameter except wind_dir; values outside become NaN
VALID_RANGES = {
    "temp_dry": VALID_TEMPERATURE_RANGE,
    "humidity": VALID_HUMIDITY_RANGE,
    "wind_speed": VALID_WIND_SPEED_RANGE,
    "pressure": VALID_PRESSURE_RANGE,
    "pressure_at_sea": VALID_PRESSURE_RANGE,
    "wind_gust_always_past1h": VALID_WIND_GUST_RANGE,
    "radia_glob": VALID_RADIATION_RANGE,
    "precip_past1h": VALID_PRECIPITATION_RANGE,
}
# Gaps in a station's data of at most this many hours are filled by linear interpolation
MAX_INTERPOLATION_GAP_HOURS = 3

# Features in weather.pt, built by preprocess.py from the DMI CSV files.
# Base features (the inputs up to Run29), wind direction as sine and cosine.
# temp_dry must stay first: forecast_output.py reads it from weather.pt at index 0.
BASE_FEATURE_COLUMNS = ["temp_dry", "humidity", "wind_speed", "pressure", "wind_dir_sin", "wind_dir_cos"]
# Extra features that every station measures
STATION_EXTRA_COLUMNS = ["pressure_at_sea", "wind_gust_always_past1h"]
# Change in sea-level pressure over the last PRESSURE_TENDENCY_HOURS hours, per
# station. Falling pressure often means a front is on its way.
PRESSURE_TENDENCY_HOURS = 3
PRESSURE_TENDENCY_COLUMN = f"pressure_tendency_{PRESSURE_TENDENCY_HOURS}h"
# Parameters only some stations measure (radiation about 19, precipitation about
# 25 of the original 34). Every hour they are averaged over the stations that report them,
# and that average is given to every station, so no station has to be dropped.
NATIONAL_MEAN_PARAMETERS = ["radia_glob", "precip_past1h"]
NATIONAL_MEAN_COLUMNS = [f"{p}_mean" for p in NATIONAL_MEAN_PARAMETERS]
NATIONAL_MEAN_MIN_STATIONS = 5  # an hour with fewer reporting stations gets NaN
# Every feature preprocess.py stores in weather.pt
WEATHER_PT_COLUMNS = (
    BASE_FEATURE_COLUMNS + STATION_EXTRA_COLUMNS + [PRESSURE_TENDENCY_COLUMN] + NATIONAL_MEAN_COLUMNS
)

# Extra features given to the model on top of the base features. Remove names to
# leave them out (ablation study); [] gives the Run29 inputs. preprocess.py does
# not need to be run again after changing this list.
EXTRA_FEATURE_COLUMNS = [
    "pressure_at_sea",
    PRESSURE_TENDENCY_COLUMN,
    "wind_gust_always_past1h",
    "radia_glob_mean",
    "precip_past1h_mean",
]
# True: a sample needs every feature in weather.pt, also those the model does not
# use, so runs with different EXTRA_FEATURE_COLUMNS use exactly the same hours.
REQUIRE_ALL_STORED_FEATURES = True
# Weather features given to the model (the time features are added after these)
RAW_FEATURE_COLUMNS = BASE_FEATURE_COLUMNS + EXTRA_FEATURE_COLUMNS
_unknown = [c for c in EXTRA_FEATURE_COLUMNS if c not in WEATHER_PT_COLUMNS]
if _unknown:
    raise ValueError(f"EXTRA_FEATURE_COLUMNS has features preprocess.py does not make: {_unknown}")
# Hour of day and day of year as sine and cosine (UTC), computed by the dataloader
# from the timestamps and given to every station. Set to False to turn off.
USE_TIME_FEATURES = True
TIME_FEATURE_COLUMNS = ["hour_sin", "hour_cos", "day_of_year_sin", "day_of_year_cos"]
# Model input features
FEATURE_COLUMNS = RAW_FEATURE_COLUMNS + (TIME_FEATURE_COLUMNS if USE_TIME_FEATURES else [])
# Excluded because of many long gaps in their data: 06032, 06049, 06108
# Excluded from Run36 because they did not measure pressure before 2024-2025
# (06019 until November 2024), so 2023-2024 had almost no complete hours:
# 06019, 06031, 06082, 06109
DMI_STATIONS = [
    "06030", "06041", "06056", "06058",
    "06060", "06065", "06068", "06070", "06072", "06073", "06080",
    "06081", "06096", "06102", "06104", "06110",
    "06116", "06118", "06119", "06120", "06123", "06124", "06126", "06135",
    "06138", "06141", "06147", "06149", "06151", "06188",
]


DMI_STATIONS_BY_PARAM = {param: list(DMI_STATIONS) for param in DMI_PARAMETERS}

DMI_STATION_COORDINATES = {
    "06019": {"longitude": 8.6412,  "latitude": 56.93},
    "06030": {"longitude": 9.8505,  "latitude": 57.0963},
    "06031": {"longitude": 9.9527,  "latitude": 57.1852},
    "06032": {"longitude": 10.3349, "latitude": 57.3828},
    "06041": {"longitude": 10.6316, "latitude": 57.7364},
    "06049": {"longitude": 10.0929, "latitude": 56.5604},
    "06056": {"longitude": 8.6705,  "latitude": 56.383},
    "06058": {"longitude": 8.1413,  "latitude": 56.0072},
    "06060": {"longitude": 9.1138,  "latitude": 56.2935},
    "06065": {"longitude": 9.5067,  "latitude": 56.7558},
    "06068": {"longitude": 9.1811,  "latitude": 56.0939},
    "06070": {"longitude": 10.6254, "latitude": 56.3083},
    "06072": {"longitude": 10.1272, "latitude": 56.3027},
    "06073": {"longitude": 10.5135, "latitude": 56.0955},
    "06080": {"longitude": 8.5626,  "latitude": 55.5281},
    "06081": {"longitude": 8.0828,  "latitude": 55.5575},
    "06082": {"longitude": 8.6242,  "latitude": 55.9591},
    "06096": {"longitude": 8.5599,  "latitude": 55.1904},
    "06102": {"longitude": 9.7872,  "latitude": 55.868},
    "06104": {"longitude": 9.1674,  "latitude": 55.7379},
    "06108": {"longitude": 9.3338,  "latitude": 55.4376},
    "06109": {"longitude": 9.1124,  "latitude": 55.4715},
    "06110": {"longitude": 9.2634,  "latitude": 55.2251},
    "06116": {"longitude": 9.1284,  "latitude": 54.8977},
    "06118": {"longitude": 9.793,   "latitude": 54.9616},
    "06119": {"longitude": 9.988,   "latitude": 54.8528},
    "06120": {"longitude": 10.3304, "latitude": 55.4748},
    "06123": {"longitude": 9.8882,  "latitude": 55.2444},
    "06124": {"longitude": 10.5693, "latitude": 55.0144},
    "06126": {"longitude": 10.4398, "latitude": 55.3088},
    "06135": {"longitude": 11.3879, "latitude": 55.3224},
    "06138": {"longitude": 10.9939, "latitude": 54.8205},
    "06141": {"longitude": 11.3292, "latitude": 54.8275},
    "06147": {"longitude": 12.1841, "latitude": 54.879},
    "06149": {"longitude": 11.9435, "latitude": 54.5687},
    "06151": {"longitude": 11.1348, "latitude": 55.1593},
    "06188": {"longitude": 12.4121, "latitude": 55.8764},
}

N_LOCATIONS = len(DMI_STATIONS)
DMI_N_FEATURES = len(FEATURE_COLUMNS)
TARGET_COLUMNS = [
    f"target_{hour}"
    for hour in range(1, PREDICT_HOURS + 1)
]

# DMI station selection
DMI_COUNTRY = "DNK" # removes stations from danish territories outside of Denmark (e.g., Greenland, Faroe Islands)
DMI_REQUIRE_ALL_PARAMETERS = True # requires that all parameters are present for a station to be included in the dataset
DMI_EXCLUDED_REGIONS = ["Bornholm", "Anholt"] # excludes the islands of Bornholm and Anholt from the dataset, as they are far from mainland Denmark
DMI_EXCLUDED_STATION_COUNT = 6


# ---------------------------------------------------------------------------
# DMI LSTM
# ---------------------------------------------------------------------------
DMI_LSTM_INPUT_SIZE = DMI_N_FEATURES * N_LOCATIONS
DMI_LSTM_HIDDEN_SIZE = 64
DMI_LSTM_NUM_LAYERS = 2
DMI_LSTM_PARAMS = {
    "input_size": DMI_LSTM_INPUT_SIZE,
    "hidden_size": DMI_LSTM_HIDDEN_SIZE,
    "num_layers": DMI_LSTM_NUM_LAYERS,
    "dropout": DROPOUT,
}


# ---------------------------------------------------------------------------
# EUMETSAT CNN
# ---------------------------------------------------------------------------

# The CNN feature map is average pooled to an s x s grid before the projection.
# s = 1 is global average pooling (keeps no information about where in the image
# features are); s = 4 keeps a coarse 4x4 map of the image.
CONV_ADAPTIVEAVGPOOL2D_OUTPUT_SIZE = 4
CONV_EMBEDDING_SIZE = 128

# Block 1: 3 -> 32 channels
CONV1_INPUT_CHANNELS = 3
CONV1_OUTPUT_CHANNELS = 32
CONV1_KERNEL_SIZE = 3
CONV1_STRIDE = 1
CONV1_PADDING = 1
CONV1_MAXPOOL_KERNEL_SIZE = 2
CONV1_MAXPOOL_STRIDE = 2

# Block 2: 32 -> 64 channels
CONV2_INPUT_CHANNELS = CONV1_OUTPUT_CHANNELS
CONV2_OUTPUT_CHANNELS = 64
CONV2_KERNEL_SIZE = 3
CONV2_STRIDE = 1
CONV2_PADDING = 1
CONV2_MAXPOOL_KERNEL_SIZE = 2
CONV2_MAXPOOL_STRIDE = 2

# Block 3: 64 -> 128 channels
CONV3_INPUT_CHANNELS = CONV2_OUTPUT_CHANNELS
CONV3_OUTPUT_CHANNELS = 128
CONV3_KERNEL_SIZE = 3
CONV3_STRIDE = 1
CONV3_PADDING = 1
CONV3_MAXPOOL_KERNEL_SIZE = 2
CONV3_MAXPOOL_STRIDE = 2

# Adaptive average pooling to an s x s grid
CONV_GLOBAL_POOL = {
    "output_size": CONV_ADAPTIVEAVGPOOL2D_OUTPUT_SIZE
}

# Projection from the flattened pooled grid (channels * s * s) to the embedding
CONV_PROJECTION = {
    "in_features": CONV3_OUTPUT_CHANNELS * CONV_ADAPTIVEAVGPOOL2D_OUTPUT_SIZE ** 2,
    "out_features": CONV_EMBEDDING_SIZE
}

# Size preprocess.py resizes the images to, only used when RE_SIZE is True.
# With RE_SIZE = False the images keep their downloaded size (128 x 128).
CONV_IMAGE_SIZE = (128, 128)
RE_SIZE = False

# Layer 1
CONV_LAYER_1 = {
    "in_channels": CONV1_INPUT_CHANNELS,
    "out_channels": CONV1_OUTPUT_CHANNELS,
    "kernel_size": CONV1_KERNEL_SIZE,
    "stride": CONV1_STRIDE,
    "padding": CONV1_PADDING,
}

CONV_LAYER_1_POOL = {
    "kernel_size": CONV1_MAXPOOL_KERNEL_SIZE,
    "stride": CONV1_MAXPOOL_STRIDE,
}

# Layer 2
CONV_LAYER_2 = {
    "in_channels": CONV2_INPUT_CHANNELS,
    "out_channels": CONV2_OUTPUT_CHANNELS,
    "kernel_size": CONV2_KERNEL_SIZE,
    "stride": CONV2_STRIDE,
    "padding": CONV2_PADDING,
}

CONV_LAYER_2_POOL = {
    "kernel_size": CONV2_MAXPOOL_KERNEL_SIZE,
    "stride": CONV2_MAXPOOL_STRIDE,
}

# Layer 3
CONV_LAYER_3 = {
    "in_channels": CONV3_INPUT_CHANNELS,
    "out_channels": CONV3_OUTPUT_CHANNELS,
    "kernel_size": CONV3_KERNEL_SIZE,
    "stride": CONV3_STRIDE,
    "padding": CONV3_PADDING,
}

CONV_LAYER_3_POOL = {
    "kernel_size": CONV3_MAXPOOL_KERNEL_SIZE,
    "stride": CONV3_MAXPOOL_STRIDE,
}


# ---------------------------------------------------------------------------
# EUMETSAT CNN-LSTM
# ---------------------------------------------------------------------------
EUMETSAT_CNN_LSTM_INPUT_SIZE = CONV_EMBEDDING_SIZE
EUMETSAT_CNN_LSTM_HIDDEN_SIZE = 64
EUMETSAT_CNN_LSTM_NUM_LAYERS = 2

EUMETSAT_LSTM_PARAMS = {
    "input_size": EUMETSAT_CNN_LSTM_INPUT_SIZE,
    "hidden_size": EUMETSAT_CNN_LSTM_HIDDEN_SIZE,
    "num_layers": EUMETSAT_CNN_LSTM_NUM_LAYERS,
    "dropout": DROPOUT,
}


# ---------------------------------------------------------------------------
# Fully connected prediction head
# ---------------------------------------------------------------------------
# The satellite embedding is only part of the input when USE_IMAGES is True
FC_INPUT_SIZE = DMI_LSTM_HIDDEN_SIZE + (EUMETSAT_CNN_LSTM_HIDDEN_SIZE if USE_IMAGES else 0)
FC_HIDDEN_SIZE_1 = 128
FC_OUT_FEATURES = N_LOCATIONS * PREDICT_HOURS
FC_LAYER_1 = {
    "in_features": FC_INPUT_SIZE,
    "out_features": FC_HIDDEN_SIZE_1,
}

FC_OUTPUT_LAYER = {
    "in_features": FC_HIDDEN_SIZE_1,
    "out_features": FC_OUT_FEATURES,
}