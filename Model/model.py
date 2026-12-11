"""Model architecture for the Deep Learning final project."""

from PARAMETERS import *
from Model.eumetsat_cnn_lstm import EUMETSAT_CNN_LSTM
from Model.dmi_lstm import DMI_LSTM
from Model.fully_connected_model import FullyConnectedModel


class FullModel(nn.Module):
    '''
    Full model that combines the EUMETSAT CNN-LSTM branch and the DMI LSTM branch, and outputs the predicted future temperatures for all stations.
    Input:  (batch_size, CONV1_INPUT_CHANNELS, height, width) for satellite images, and (batch_size, sequence_length, DMI_LSTM_INPUT_SIZE) for weather data.
    Output: (batch_size, N, PREDICT_HOURS) where N is the number of stations and PREDICT_HOURS is the number of hours to predict.
    
    Dimensions:
    - B: batch size
    - N: number of stations
    - H: sequence length (number of lookback hours)
    - F: number of features per station
    '''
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
        combined = torch.cat((x, y), dim=1)      # (B, EUMETSAT_CNN_LSTM_HIDDEN_SIZE + DMI_LSTM_HIDDEN_SIZE)

        # Predict future temperatures for every station
        output = self.fully_connected(combined)  # (B, N, PREDICT_HOURS)

        return output