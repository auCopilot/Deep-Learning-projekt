"""CNN for the EUMETSAT satellite image data branch."""

import torch
from torch import nn

from PARAMETERS import (
    CONV_GLOBAL_POOL,
    CONV_LAYER_1,
    CONV_LAYER_1_POOL,
    CONV_LAYER_2,
    CONV_LAYER_2_POOL,
    CONV_LAYER_3,
    CONV_LAYER_3_POOL,
    CONV_PROJECTION,
)


class EUMETSAT_CNN(nn.Module):
    """
    Encodes EUMETSAT satellite images into a fixed-size embedding to be
    used in the multimodal model.

    All layer sizes are specified in PARAMETERS.py.

    Input:  (batch_size, CONV1_INPUT_CHANNELS, height, width)
    Output: (batch_size, CONV_EMBEDDING_SIZE)
    """

    def __init__(self):
        super().__init__()

        # Feature extractor. Each block consists of a convolutional
        # layer, a ReLU activation function and a max pooling layer.
        # **CONV_LAYER_1 etc. unpack the layer settings from
        # PARAMETERS.py.
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(**CONV_LAYER_1),
            nn.ReLU(),
            nn.MaxPool2d(**CONV_LAYER_1_POOL),

            # Block 2
            nn.Conv2d(**CONV_LAYER_2),
            nn.ReLU(),
            nn.MaxPool2d(**CONV_LAYER_2_POOL),

            # Block 3
            nn.Conv2d(**CONV_LAYER_3),
            nn.ReLU(),
            nn.MaxPool2d(**CONV_LAYER_3_POOL),
        )

        # Adaptive average pooling to an s x s grid
        # (s = CONV_ADAPTIVEAVGPOOL2D_OUTPUT_SIZE):
        # (batch_size, 128, H3, W3) -> (batch_size, 128, s, s).
        self.pool = nn.AdaptiveAvgPool2d(**CONV_GLOBAL_POOL)

        # Projects the pooled features to the embedding size:
        # (batch_size, 128 * s * s)
        # -> (batch_size, CONV_EMBEDDING_SIZE).
        self.projection = nn.Linear(**CONV_PROJECTION)

    def forward(self, x):
        # Extract image features.
        x = self.features(x)

        # Average pool to an s x s grid, so the embedding keeps a coarse
        # map of where in the image the features are.
        x = self.pool(x)

        # Flatten all dimensions except batch.
        x = torch.flatten(x, 1)

        # Project to the embedding size.
        x = self.projection(x)

        return x
