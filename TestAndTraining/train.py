"""Training loop for one epoch."""

import torch

from PARAMETERS import DEVICE, GRAD_CLIP_NORM, LOSS_FUNCTION


def train(dataloader, model, optimizer):
    """Train the model for one epoch and return the average loss."""
    model.train()

    total_loss = 0.0
    total_samples = 0

    for batch, (timestamps, images, weather, labels) in enumerate(dataloader):

        # Move inputs and targets to the device.
        images = images.to(DEVICE)
        weather = weather.to(DEVICE)
        labels = labels.to(DEVICE)

        # Reset gradients.
        optimizer.zero_grad()

        # Forward pass.
        pred = model(images, weather)

        # Check the output dimensions.
        if pred.shape != labels.shape:
            raise ValueError(
                f"Prediction shape {pred.shape} does not match "
                f"target shape {labels.shape}"
            )

        # Calculate the loss.
        loss = LOSS_FUNCTION(pred, labels)

        # Backpropagation.
        loss.backward()
        # Clip large gradients, keeps LSTM training stable.
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
        optimizer.step()

        # Accumulate the loss.
        batch_size = labels.shape[0]
        total_loss += loss.item() * batch_size
        total_samples += batch_size

        if batch % 100 == 0:
            print(
                f"Loss: {loss.item():.6f} "
                f"[{total_samples}/{len(dataloader.dataset)}]"
            )

    # Average loss across all samples.
    avg_loss = total_loss / total_samples

    print(f"Train loss: {avg_loss:.6f}")

    return avg_loss
