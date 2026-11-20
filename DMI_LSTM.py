"""Model of the LSTM for the DMI data branch"""
import torch.nn as nn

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
    def __init__(self, input_size, hidden_size, num_layers):
        super().__init__()
        self.lstm =nn.LSTM(
            # We have 4 features: temp_dry, wind_speed, wind_direction, and humidity
            input_size = input_size,
            # Dimension size of the hidden state
            hidden_size = hidden_size,
            # Number of LSTM layers
            num_layers = num_layers,
            # input shape (batch, T, features)
            batch_first = True
            )

    def forward(self, x):
        # Pass the input through the LSTM layer
        output, _ = self.lstm(x)
        # Return the hidden state of top layer at the last time step
        return output[:, -1, :]


