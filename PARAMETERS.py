
"""
One file to specify parameters for each script in project
"""
import numpy as np
import pandas as pd
import torch
from torch import nn

### Training and Validation Parameters ###
RUN = 1
LEARNING_RATE = 0.001
EPOCHS = 100
BATCH_SIZE = 32
TRAIN_VALIDATION_SPLIT = (0.9,0.1)
LOSS_FUNCTION = nn.MSELoss()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


### LSTM Parameters ###
LSTM_INPUT_SIZE = None
LSTM_HIDDEN_SIZE = None
LSTM_NUM_LAYERS = None

### ConvLSTM Parameters ###
CONV_LSTM_INPUT_CHANNELS = None
CONV_HIDDEN_SIZE = None
CONV_NUM_LAYERS = None
CONV_LSTM_PADDING = None
# Compress satellite images
CONV_LSTM_IMAGE_SIZE = (None, None)

CONV_LAYER_1 = {"input_channels" : CONV_LSTM_INPUT_CHANNELS,
                "padding" : CONV_LSTM_PADDING,
                }


