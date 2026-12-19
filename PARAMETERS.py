"""
Shared configuration for data processing, training, and model architecture.
"""

import torch
from torch import nn
from pathlib import Path
import numpy as np

# ----------------------------------------------------------------------
# Training and validation
# ----------------------------------------------------------------------
# Earlier runs: Run24 was a 5-epoch test run. Run27 (Colab) and Run28
# used 24 image hours and no seed.
RUN = 29
LEARNING_RATE = 0.001
EPOCHS = 100
BATCH_SIZE = 16
SHUFFLE = True
LOSS_FUNCTION = nn.MSELoss()
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)
NUM_WORKERS = 2

# Number of epochs to wait for improvement before early stopping.
PATIENCE = 12

# Regularisation and optimisation.
# Dropout between the LSTM layers and in the prediction head.
DROPOUT = 0.2
# AdamW weight decay, discourages large weights (overfitting).
WEIGHT_DECAY = 1e-4
# Clip gradients to this norm, keeps LSTM training stable.
GRAD_CLIP_NORM = 1.0
# Multiply the learning rate by LR_SCHEDULER_FACTOR after
# LR_SCHEDULER_PATIENCE epochs without validation improvement.
LR_SCHEDULER_FACTOR = 0.5
LR_SCHEDULER_PATIENCE = 3

# Predict the change in temperature from the current hour instead of
# the temperature itself. The loss is still in degrees C squared and
# comparable between runs, because the prediction error is the same
# either way.
PREDICT_TEMPERATURE_CHANGE = True

# Number of hours of DMI weather used as input for a prediction.
HISTORY_HOURS = 24
# Number of hours to predict ahead.
PREDICT_HOURS = 10

# Number of most recent hours of satellite images given to the model
# (at most HISTORY_HOURS). Fewer images make training faster, and since
# a sample needs an image for each of these hours, fewer hours also
# gives more valid samples.
IMAGE_HISTORY_HOURS = 6

# False trains a weather-only model (no satellite branch) for the
# ablation study. The samples are the same either way (they still need
# images), so the two models are compared on exactly the same
# train/validation/test hours.
USE_IMAGES = True


# ----------------------------------------------------------------------
# Dataset paths
# ----------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "Data"
DMI_DATA_DIR = DATA_DIR / "DMI"
EUMETSAT_DATA_DIR = DATA_DIR / "EUMETSAT"

# DMI data: one weather_hourly_YEAR.csv per year in Data/DMI. The years
# are listed explicitly, so other years in the folder are not used.
DMI_YEARS = [2025, 2026]
DMI_DATA = [DMI_DATA_DIR / f"weather_hourly_{year}.csv" for year in DMI_YEARS]

# EUMETSAT data.
EUMETSAT_DATA = EUMETSAT_DATA_DIR / "satellite_images.csv"
EUMETSAT_IMAGE_ROOT = EUMETSAT_DATA_DIR / "images"

# Tensors written by preprocess.py and read by dataloader.py.
PROCESSED_DATA_DIR = DATA_DIR / "processed"


# ----------------------------------------------------------------------
# DMI data
# ----------------------------------------------------------------------
# Raw measurement fields extracted from the DMI files.
DMI_PARAMETERS = ["temp_dry", "humidity", "wind_speed", "pressure", "wind_dir"]

# Valid range of each parameter; values outside become NaN.
VALID_TEMPERATURE_RANGE = (-40, 40)  # Celsius
VALID_HUMIDITY_RANGE = (0, 100)  # Percent
VALID_WIND_SPEED_RANGE = (0, 55)  # m/s
VALID_PRESSURE_RANGE = (900, 1100)  # hPa

# Gaps in a station's data of at most this many hours are filled by
# linear interpolation.
MAX_INTERPOLATION_GAP_HOURS = 3

# Features stored in weather.pt by preprocess.py (read from the DMI CSV
# files), with wind direction represented as sine and cosine.
RAW_FEATURE_COLUMNS = ["temp_dry", "humidity", "wind_speed", "pressure", "wind_dir_sin", "wind_dir_cos"]

# Hour of day and day of year as sine and cosine (UTC), computed by the
# dataloader from the timestamps and given to every station. Set to
# False to turn off.
USE_TIME_FEATURES = True
TIME_FEATURE_COLUMNS = ["hour_sin", "hour_cos", "day_of_year_sin", "day_of_year_cos"]

# Model input features.
FEATURE_COLUMNS = RAW_FEATURE_COLUMNS + (TIME_FEATURE_COLUMNS if USE_TIME_FEATURES else [])

# Excluded because of many long gaps in their data: 06032, 06049, 06108.
DMI_STATIONS = [
    "06019", "06030", "06031", "06041", "06056", "06058",
    "06060", "06065", "06068", "06070", "06072", "06073", "06080",
    "06081", "06082", "06096", "06102", "06104", "06109", "06110",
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

# DMI station selection.
# Removes stations in Danish territories outside Denmark (e.g.
# Greenland and the Faroe Islands).
DMI_COUNTRY = "DNK"
# A station is only included if it measures every parameter.
DMI_REQUIRE_ALL_PARAMETERS = True
# Bornholm and Anholt are excluded, as they are far from mainland
# Denmark.
DMI_EXCLUDED_REGIONS = ["Bornholm", "Anholt"]
DMI_EXCLUDED_STATION_COUNT = 6


# ----------------------------------------------------------------------
# DMI LSTM
# ----------------------------------------------------------------------
DMI_LSTM_INPUT_SIZE = DMI_N_FEATURES * N_LOCATIONS
DMI_LSTM_HIDDEN_SIZE = 64
DMI_LSTM_NUM_LAYERS = 2
DMI_LSTM_PARAMS = {
    "input_size": DMI_LSTM_INPUT_SIZE,
    "hidden_size": DMI_LSTM_HIDDEN_SIZE,
    "num_layers": DMI_LSTM_NUM_LAYERS,
    "dropout": DROPOUT,
}


# ----------------------------------------------------------------------
# EUMETSAT CNN
# ----------------------------------------------------------------------
# The CNN feature map is average pooled to an s x s grid before the
# projection. s = 1 is global average pooling (keeps no information
# about where in the image features are); s = 4 keeps a coarse 4 x 4
# map of the image.
CONV_ADAPTIVEAVGPOOL2D_OUTPUT_SIZE = 4
CONV_EMBEDDING_SIZE = 128

# Block 1: 3 -> 32 channels.
CONV1_INPUT_CHANNELS = 3
CONV1_OUTPUT_CHANNELS = 32
CONV1_KERNEL_SIZE = 3
CONV1_STRIDE = 1
CONV1_PADDING = 1
CONV1_MAXPOOL_KERNEL_SIZE = 2
CONV1_MAXPOOL_STRIDE = 2

# Block 2: 32 -> 64 channels.
CONV2_INPUT_CHANNELS = CONV1_OUTPUT_CHANNELS
CONV2_OUTPUT_CHANNELS = 64
CONV2_KERNEL_SIZE = 3
CONV2_STRIDE = 1
CONV2_PADDING = 1
CONV2_MAXPOOL_KERNEL_SIZE = 2
CONV2_MAXPOOL_STRIDE = 2

# Block 3: 64 -> 128 channels.
CONV3_INPUT_CHANNELS = CONV2_OUTPUT_CHANNELS
CONV3_OUTPUT_CHANNELS = 128
CONV3_KERNEL_SIZE = 3
CONV3_STRIDE = 1
CONV3_PADDING = 1
CONV3_MAXPOOL_KERNEL_SIZE = 2
CONV3_MAXPOOL_STRIDE = 2

# Adaptive average pooling to an s x s grid.
CONV_GLOBAL_POOL = {
    "output_size": CONV_ADAPTIVEAVGPOOL2D_OUTPUT_SIZE
}

# Projection from the flattened pooled grid (channels * s * s) to the
# embedding.
CONV_PROJECTION = {
    "in_features": CONV3_OUTPUT_CHANNELS * CONV_ADAPTIVEAVGPOOL2D_OUTPUT_SIZE ** 2,
    "out_features": CONV_EMBEDDING_SIZE
}

# Size preprocess.py resizes the images to, only used when RE_SIZE is
# True. With RE_SIZE = False the images keep their downloaded size
# (128 x 128).
CONV_IMAGE_SIZE = (128, 128)
RE_SIZE = False

# Layer 1.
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

# Layer 2.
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

# Layer 3.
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


# ----------------------------------------------------------------------
# EUMETSAT CNN-LSTM
# ----------------------------------------------------------------------
EUMETSAT_CNN_LSTM_INPUT_SIZE = CONV_EMBEDDING_SIZE
EUMETSAT_CNN_LSTM_HIDDEN_SIZE = 64
EUMETSAT_CNN_LSTM_NUM_LAYERS = 2

EUMETSAT_LSTM_PARAMS = {
    "input_size": EUMETSAT_CNN_LSTM_INPUT_SIZE,
    "hidden_size": EUMETSAT_CNN_LSTM_HIDDEN_SIZE,
    "num_layers": EUMETSAT_CNN_LSTM_NUM_LAYERS,
    "dropout": DROPOUT,
}


# ----------------------------------------------------------------------
# Fully connected prediction head
# ----------------------------------------------------------------------
# The satellite embedding is only part of the input when USE_IMAGES is
# True.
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
