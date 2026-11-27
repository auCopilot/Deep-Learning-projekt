
"""
One file to specify parameters for each script in project
"""
from torch.utils.data import Dataset
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import torch
from torch import nn

### Training and Validation Parameters ###
RUN = 1
LEARNING_RATE = 0.001
EPOCHS = 100
BATCH_SIZE = 32
SHUFFLE = True
TRAIN_VALIDATION_SPLIT = (0.9,0.1)
LOSS_FUNCTION = nn.MSELoss()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PATIENCE = 10  # Number of epochs to wait for improvement before early stopping

# Number of hours we predict ahead - defines the output of dense network
PREDICT_HOURS = 10

### DMI ###
# Features we need for prediction
DMI_DATA = 'Data/DMI/data.csv'

EUMETSAT_DATA = 'Data/EUMESAT/data.csv'
FEATURE_COLUMNS = ["temp_dry", "humidity", "wind_speed", "pressure", "wind_dir"]
N_LOCATIONS = None  # set when data cleaning is done
DMI_N_FEATURES = len(FEATURE_COLUMNS)
TARGET_COLUMNS = [
    f"target_{hour}"
    for hour in range(1, PREDICT_HOURS + 1)
]




### DMI LSTM Parameters ###
DMI_LSTM_INPUT_SIZE =  DMI_N_FEATURES * N_LOCATIONS
DMI_LSTM_HIDDEN_SIZE = None
DMI_LSTM_NUM_LAYERS = None
DMI_LSTM_PARAMS = {
    "input_size" : DMI_LSTM_INPUT_SIZE,
    "hidden_size" : DMI_LSTM_HIDDEN_SIZE,
    "num_layers" : DMI_LSTM_NUM_LAYERS
}

### EUMETSATConv Parameters ###
CONV_ADAPTIVEAVGPOOL2D_OUTPUT_SIZE = 1
CONV_EMBEDDING_SIZE = None

# Block 1
CONV1_INPUT_CHANNELS = None
CONV1_OUTPUT_CHANNELS = 32
CONV1_KERNEL_SIZE = 3
CONV1_STRIDE = 1
CONV1_PADDING = 1

CONV1_MAXPOOL_KERNEL_SIZE = 2
CONV1_MAXPOOL_STRIDE = 2

# Block 2
CONV2_INPUT_CHANNELS = CONV1_OUTPUT_CHANNELS
CONV2_OUTPUT_CHANNELS = 64
CONV2_KERNEL_SIZE = 3
CONV2_STRIDE = 1
CONV2_PADDING = 1

CONV2_MAXPOOL_KERNEL_SIZE = 2
CONV2_MAXPOOL_STRIDE = 2

# Global average pooling layer
CONV_GLOBAL_POOL = {"output_size" : CONV_ADAPTIVEAVGPOOL2D_OUTPUT_SIZE}

#Projection Layer
CONV_PROJECTION = {"in_features" : CONV2_OUTPUT_CHANNELS * CONV_ADAPTIVEAVGPOOL2D_OUTPUT_SIZE**2,
                   "out_features" : CONV_EMBEDDING_SIZE}
# Compress satellite images
CONV_IMAGE_SIZE = (None, None)

CONV_LAYER_1 = {"in_channels" : CONV1_INPUT_CHANNELS,
                "out_channels" : CONV1_OUTPUT_CHANNELS,
                "kernel_size" : CONV1_KERNEL_SIZE,
                "stride" : CONV1_STRIDE,
                "padding" : CONV1_PADDING,
                }
CONV_LAYER_1_POOL = {"kernel_size" : CONV1_MAXPOOL_KERNEL_SIZE,
                     "stride" : CONV1_MAXPOOL_STRIDE}

CONV_LAYER_2 = {"in_channels" : CONV2_INPUT_CHANNELS,
                "out_channels" : CONV2_OUTPUT_CHANNELS,
                "kernel_size" : CONV2_KERNEL_SIZE,
                "stride" : CONV2_STRIDE,
                "padding" : CONV2_PADDING,
                }
CONV_LAYER_2_POOL = {"kernel_size" : CONV2_MAXPOOL_KERNEL_SIZE,
                     "stride" : CONV2_MAXPOOL_STRIDE}


### EUMETSAT LSTM Parameters###
EUMETSAT_CNN_LSTM_INPUT_SIZE = CONV_EMBEDDING_SIZE
EUMETSAT_CNN_LSTM_HIDDEN_SIZE = None
EUMETSAT_CNN_LSTM_NUM_LAYERS = None

EUMETSAT_LSTM_PARAMS = {
    "input_size" : EUMETSAT_CNN_LSTM_INPUT_SIZE,
    "hidden_size" : EUMETSAT_CNN_LSTM_HIDDEN_SIZE,
    "num_layers" : EUMETSAT_CNN_LSTM_NUM_LAYERS
}

### FC model Parameters ###
FC_INPUT_SIZE = DMI_LSTM_HIDDEN_SIZE + EUMETSAT_CNN_LSTM_HIDDEN_SIZE
FC_HIDDEN_SIZE_1 = None
FC_OUT_FEATURES = N_LOCATIONS * PREDICT_HOURS
FC_LAYER_1 = {
    "in_features" : FC_INPUT_SIZE,
    "out_features" : FC_HIDDEN_SIZE_1
}

FC_OUTPUT_LAYER = {
    "in_features" : FC_HIDDEN_SIZE_1,
    "out_features" : FC_OUT_FEATURES
}