"""Model architecture for the Deep Learning final project."""

import torch
from torch import nn

from Model.dmi_lstm import DMI_LSTM
from Model.eumetsat_cnn_lstm import EUMETSAT_CNN_LSTM
from Model.fully_connected_model import FullyConnectedModel
from PARAMETERS import USE_IMAGES


class FullModel(nn.Module):
    """
    Full model that combines the EUMETSAT CNN-LSTM branch and the DMI
    LSTM branch, and outputs the predicted future temperatures for all
    stations. With USE_IMAGES = False the satellite branch is left out
    (weather-only model).

    Input:
        images:  (B, IMAGE_HISTORY_HOURS, CONV1_INPUT_CHANNELS, height,
                 width)
        weather: (B, N, H, F)
    Output: (B, N, PREDICT_HOURS)

    Dimensions:
        B: batch size
        N: number of stations
        H: sequence length (number of lookback hours)
        F: number of features per station
    """

    def __init__(self, use_images=USE_IMAGES):
        super().__init__()
        self.use_images = use_images

        # Initialize the two branches (the satellite branch only if
        # images are used).
        if self.use_images:
            self.cnn_lstm = EUMETSAT_CNN_LSTM()
        self.dmi_lstm = DMI_LSTM()

        # Initialize the fusion and prediction network.
        self.fully_connected = FullyConnectedModel()

    def forward(self, images, weather):
        # Weather embedding for all stations together.
        B, N, H, F = weather.shape
        # (B, H, N, F): time before stations.
        weather = weather.permute(0, 2, 1, 3)
        # (B, H, N * F): one vector per hour.
        weather = weather.reshape(B, H, N * F)
        # (B, DMI_LSTM_HIDDEN_SIZE)
        y = self.dmi_lstm(weather)

        if self.use_images:
            # Satellite image embedding:
            # (B, EUMETSAT_CNN_LSTM_HIDDEN_SIZE).
            x = self.cnn_lstm(images)
            # Concatenate the satellite and weather embeddings:
            # (B, EUMETSAT_CNN_LSTM_HIDDEN_SIZE + DMI_LSTM_HIDDEN_SIZE).
            combined = torch.cat((x, y), dim=1)
        else:
            # Weather-only model: the images are ignored.
            combined = y

        # Predict future temperatures for every station:
        # (B, N, PREDICT_HOURS).
        output = self.fully_connected(combined)

        return output
