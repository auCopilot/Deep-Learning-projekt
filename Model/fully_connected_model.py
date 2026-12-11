from PARAMETERS import *

class FullyConnectedModel(nn.Module):
    """
    Fully connected model that takes the embeddings from the DMI and EUMETSAT branches
    and outputs a predicted temperature value for each hour up to PREDICT_HOURS for all locations in the dataset.

    Input: (batch_size, DMI_LSTM_HIDDEN_SIZE + EUMETSAT_LSTM_HIDDEN_SIZE)
    Output: (batch_size, N_LOCATIONS, PREDICT_HOURS)
    """

    def __init__(self):
        super().__init__()
        # Sequential is used as the output of each layer is passed directly as input to the next.
        # Same structure as in the CNN.
        self.fc = nn.Sequential(
            nn.Linear(**FC_LAYER_1),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(**FC_OUTPUT_LAYER)
        )

    def forward(self, x):
        x = self.fc(x)
        # Reshape to (batch_size, N_LOCATIONS, PREDICT_HOURS)
        x = x.reshape(x.size(0), N_LOCATIONS, PREDICT_HOURS)  
        return x