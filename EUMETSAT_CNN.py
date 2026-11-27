## CNN for the EUMETSAT satellite image data branch
import torch
import torch.nn as nn

from PARAMETERS import CONV_GLOBAL_POOL, CONV_LAYER_1, CONV_LAYER_1_POOL, CONV_LAYER_2, CONV_LAYER_2_POOL, CONV_PROJECTION

class EUMETSAT_CNN(nn.Module):
    """
    Encodes EUMETSAT satellite images into a fixed-size embedding to be used in the multimodal model.
    All layer sizes are specified in PARAMETERS.py.

    Input:  (batch_size, CONV1_INPUT_CHANNELS, height, width)
    Output: (batch_size, CONV_EMBEDDING_SIZE)
    """
    def __init__(self):
        super().__init__()
        # The feature extractor:
        # Each block consists of a convolutional layer, a ReLU activation function and a max pooling layer.
        # The conv layer changes the number of channels (with kernel 3, stride 1, padding 1 it preserves H, W),
        # and the max pooling layer reduces the spatial dimensions of the feature maps
        # (with kernel 2, stride 2 it halves H, W).
        self.features = nn.Sequential(
            # Block 1: (batch_size, CONV1_INPUT_CHANNELS, H, W) -> (batch_size, CONV1_OUTPUT_CHANNELS, H1, W1)
            nn.Conv2d(**CONV_LAYER_1),
            nn.ReLU(),
            nn.MaxPool2d(**CONV_LAYER_1_POOL),

            # Block 2: (batch_size, CONV1_OUTPUT_CHANNELS, H1, W1) -> (batch_size, CONV2_OUTPUT_CHANNELS, H2, W2)
            nn.Conv2d(**CONV_LAYER_2),
            nn.ReLU(),
            nn.MaxPool2d(**CONV_LAYER_2_POOL)
        )

        # Adaptive average pooling: reduces the spatial dimensions to s x s regardless of input size,
        # where s = CONV_ADAPTIVEAVGPOOL2D_OUTPUT_SIZE (s = 1 gives global average pooling).
        # (batch_size, CONV2_OUTPUT_CHANNELS, H2, W2) -> (batch_size, CONV2_OUTPUT_CHANNELS, s, s)
        self.pool = nn.AdaptiveAvgPool2d(**CONV_GLOBAL_POOL)

        # Projects the pooled features to the embedding size.
        # (batch_size, CONV2_OUTPUT_CHANNELS * s * s) -> (batch_size, CONV_EMBEDDING_SIZE)
        self.projection = nn.Linear(**CONV_PROJECTION)

    def forward(self, x):
        # Pass the input through the feature extractor
        x = self.features(x)        # (batch_size, CONV2_OUTPUT_CHANNELS, H2, W2)
        # Pass the extracted features through the adaptive average pooling layer
        x = self.pool(x)            # (batch_size, CONV2_OUTPUT_CHANNELS, s, s)
        # Flatten everything except the batch dimension
        x = torch.flatten(x, 1)     # (batch_size, CONV2_OUTPUT_CHANNELS * s * s)
        # Project the features to the embedding size
        x = self.projection(x)      # (batch_size, CONV_EMBEDDING_SIZE)
        return x