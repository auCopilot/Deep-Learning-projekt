"""CNN-LSTM for the EUMETSAT satellite image data branch."""

from torch import nn

from Model.eumetsat_cnn import EUMETSAT_CNN
from PARAMETERS import EUMETSAT_LSTM_PARAMS


class EUMETSAT_CNN_LSTM(nn.Module):
    """
    EUMETSAT CNN-LSTM model to be used in the multimodal model.

    The CNN embeds each image in the sequence (see eumetsat_cnn.py for
    details). The LSTM takes these embeddings sequentially to capture
    temporal dependencies in the satellite image data.

    Input:  (batch_size, sequence_length, CONV1_INPUT_CHANNELS, height,
            width)
    Output: (batch_size, EUMETSAT_CNN_LSTM_HIDDEN_SIZE)
    """

    def __init__(self):
        super().__init__()
        # Initialize the CNN and LSTM components. batch_first=True gives
        # the input shape (batch, seq, feature).
        self.cnn = EUMETSAT_CNN()
        self.eumetsatlstm = nn.LSTM(**EUMETSAT_LSTM_PARAMS, batch_first=True)

    def forward(self, x):
        # Save the dimensions of x.
        batch_size, seq_len, channels, height, width = x.size()

        # The CNN takes a batch of images, not sequences of images, so
        # every image in every sequence is put in one batch.
        x = x.reshape(batch_size * seq_len, channels, height, width)

        # Embed each image with the CNN.
        x = self.cnn(x)

        # Restore the sequence dimension, as the LSTM needs it to
        # capture dependencies across time steps.
        x = x.reshape(batch_size, seq_len, -1)

        # Pass the sequence of embeddings through the LSTM.
        output, _ = self.eumetsatlstm(x)

        # Return the hidden state of the top layer at the last time
        # step.
        return output[:, -1, :]
