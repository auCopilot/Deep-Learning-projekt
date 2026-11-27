"""Model of the LSTM for the DMI data branch"""
import torch.nn as nn

from PARAMETERS import DMI_LSTM_PARAMS

## LSTM for the DMI data branch
class DMI_LSTM(nn.Module):
    """
    Long Short-Term Memory (LSTM) model for the DMI data branch.
    It takes a sequence of the weather features
    - temperature
    - wind speed
    - wind direction
    - humidity 
    as input 
    and outputs a fixed-size embedding.
    """
    def __init__(self):
        super().__init__()
        self.lstm =nn.LSTM(**DMI_LSTM_PARAMS, batch_first=True)  #batch_first=True ensures input shape is (batch, seq, feature)
           

    def forward(self, x):
        # Pass the input through the LSTM layer
        output, _ = self.lstm(x)
        # Return the hidden state of top layer at the last time step
        return output[:, -1, :]


