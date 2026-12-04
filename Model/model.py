"""Model architecture for the Deep Learning final project."""

import torch
import torch.nn as nn

from PARAMETERS import *
from Model.eumetsat_cnn_lstm import EUMETSAT_CNN_LSTM
from DMI_LSTM import DMI_LSTM
from Model.fully_connected_model import FullyConnectedModel


class FullModel(nn.Module):

    def __init__(self):
        super(FullModel, self).__init__()

        # Initialize the two branches
        self.cnn_lstm = EUMETSAT_CNN_LSTM()
        self.dmi_lstm = DMI_LSTM()

        # Initialize the fusion and prediction network
        self.fully_connected = FullyConnectedModel()

    # Feed
    def forward(self, images, weather):

        # Extract satellite image embeddings
        x = self.cnn_lstm(images)

        # Weather embedding for all stations together
        B, N, H, F = weather.shape
        weather = weather.permute(0, 2, 1, 3)    # (B, H, N, F): time before stations
        weather = weather.reshape(B, H, N * F)   # (B, H, N*F): one vector per hour
        y = self.dmi_lstm(weather)               # (B, DMI hidden)

        # Concatenate satellite and weather embeddings
        combined = torch.cat((x, y), dim=1)      # (B, 64 + 64)

        # Predict future temperatures for every station
        output = self.fully_connected(combined)  # (B, N, PREDICT_HOURS)

        return output