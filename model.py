"""Model architecture for the Deep Learning final project."""

import torch
import torch.nn as nn

from PARAMETERS import *
from EUMETSAT_CNN_LSTM import EUMETSAT_CNN_LSTM
from DMI_LSTM import DMI_LSTM
from Fully_Connected_model import FullyConnectedModel


class FullModel(nn.Module):

    def __init__(self):
        super(FullModel, self).__init__()

        # Initialize the two branches
        self.cnn_lstm = EUMETSAT_CNN_LSTM()
        self.dmi_lstm = DMI_LSTM()

        # Initialize the fusion and prediction network
        self.fully_connected = FullyConnectedModel()

    # Feed
    def forward(self, images, weather, station_ids):

        # Extract satellite image embeddings
        x = self.cnn_lstm(images)

        # Extract weather embeddings for each station
        y = self.dmi_lstm(weather, station_ids)

        # Repeat satellite embedding for every weather station
        x = x.unsqueeze(1).expand(-1, y.size(1), -1)

        # Concatenate satellite and weather embeddings
        combined = torch.cat((x, y), dim=2)

        # Predict future temperatures for every station
        output = self.fully_connected(combined)

        return output