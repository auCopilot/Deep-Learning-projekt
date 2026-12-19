"""Fully connected prediction head of the multimodal model."""

from torch import nn

from PARAMETERS import (
    DROPOUT,
    FC_LAYER_1,
    FC_OUTPUT_LAYER,
    N_LOCATIONS,
    PREDICT_HOURS,
)


class FullyConnectedModel(nn.Module):
    """
    Fully connected model that takes the embeddings from the DMI and
    EUMETSAT branches and outputs a predicted temperature for each hour
    up to PREDICT_HOURS for all locations in the dataset.

    Input:  (batch_size, FC_INPUT_SIZE), i.e. DMI_LSTM_HIDDEN_SIZE plus
            EUMETSAT_CNN_LSTM_HIDDEN_SIZE when USE_IMAGES is True
    Output: (batch_size, N_LOCATIONS, PREDICT_HOURS)
    """

    def __init__(self):
        super().__init__()
        # Sequential is used, as the output of each layer is passed
        # directly as input to the next (the same structure as in the
        # CNN).
        self.fc = nn.Sequential(
            nn.Linear(**FC_LAYER_1),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(**FC_OUTPUT_LAYER),
        )

    def forward(self, x):
        x = self.fc(x)
        # Reshape to (batch_size, N_LOCATIONS, PREDICT_HOURS).
        x = x.reshape(x.size(0), N_LOCATIONS, PREDICT_HOURS)
        return x
