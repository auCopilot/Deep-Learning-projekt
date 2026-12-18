"""Model of the LSTM for the DMI data branch"""
from PARAMETERS import *

## LSTM for the DMI data branch
class DMI_LSTM(nn.Module):
    """
    Long Short-Term Memory (LSTM) model for the DMI data branch.
    It takes a sequence of the weather features specified in PARAMETERS.py
    as input for all locations and outputs a fixed-size embedding.

    Input: (batch_size, sequence_length, DMI_LSTM_INPUT_SIZE)
    Output: (batch_size, DMI_LSTM_HIDDEN_SIZE)
    """
    def __init__(self):
        super().__init__()
        # **DMI_LSTM_PARAMS unpacks the parameters defined in PARAMETERS.py for the LSTM layer
        self.lstm = nn.LSTM(**DMI_LSTM_PARAMS, batch_first=True, dropout=0.2)  #batch_first=True ensures input shape is (batch, seq, feature)
           

    def forward(self, x):
        # Pass the input through the LSTM layer
        output, _ = self.lstm(x)
        # Return the hidden state of top layer at the last time step
        return output[:, -1, :]


