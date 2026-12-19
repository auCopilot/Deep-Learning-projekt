"""LSTM for the DMI weather data branch."""

from torch import nn

from PARAMETERS import DMI_LSTM_PARAMS


class DMI_LSTM(nn.Module):
    """
    Long Short-Term Memory (LSTM) model for the DMI data branch.

    It takes a sequence of the weather features specified in
    PARAMETERS.py for all locations as input and outputs a fixed-size
    embedding.

    Input:  (batch_size, sequence_length, DMI_LSTM_INPUT_SIZE)
    Output: (batch_size, DMI_LSTM_HIDDEN_SIZE)
    """

    def __init__(self):
        super().__init__()
        # **DMI_LSTM_PARAMS unpacks the LSTM settings from
        # PARAMETERS.py.
        # batch_first=True gives the input shape (batch, seq, feature).
        self.lstm = nn.LSTM(**DMI_LSTM_PARAMS, batch_first=True)

    def forward(self, x):
        # Pass the input through the LSTM layer.
        output, _ = self.lstm(x)
        # Return the hidden state of the top layer at the last time
        # step.
        return output[:, -1, :]
