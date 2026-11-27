import torch
import torch.nn as nn

from EUMETSAT_CNN import EUMETSAT_CNN
from PARAMETERS import EUMETSAT_LSTM_PARAMS

class EUMETSAT_CNN_LSTM(nn.Module):
    '''
    EUMETSAT CNN-LSTM model to be used in the multimodal model:

    The CNN embeds each image in the sequence. See EUMETSAT_CNN.py for details.
    These embeddings are passed to the LSTM.
    The LSTM takes embeddings from the CNN
    sequentially to capture temporal dependencies in the satellite image data.

    Input: (batch_size, sequence_length, CONV1_INPUT_CHANNELS, height, width)
    Output: (batch_size, EUMETSAT_LSTM_HIDDEN_SIZE)
    '''
    def __init__(self):
        super().__init__()
        # Initialize the CNN and LSTM components
        self.cnn = EUMETSAT_CNN()
        self.eumetsatlstm = nn.LSTM(**EUMETSAT_LSTM_PARAMS, batch_first=True)  #batch_first=True ensures input shape is (batch, seq, feature)

    def forward(self, x):
        # The dimensions of x are saved
        batch_size, seq_len, channels, height, width = x.size()
        # Reshape x as the CNN does not accept sequences of images, but a batch of images. 
        # Then the CNN is applied to each image in the sequence.
        x = x.reshape(batch_size * seq_len, channels, height, width)
        # Pass the reshaped input through the CNN to get embeddings for each image in the sequence.
        x = self.cnn(x)
        # Reshape x back to have the sequence dimension for the LSTM as it needs the temporal dimension to capture dependencies across time steps.
        x = x.reshape(batch_size, seq_len, -1)
        # Pass the sequence of embeddings through the LSTM
        output, _ = self.eumetsatlstm(x)
        # Return the hidden state of top layer at the last time step
        return output[:, -1, :]
