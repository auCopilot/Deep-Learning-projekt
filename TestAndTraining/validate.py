"""Validation loop for one epoch."""

import torch

from PARAMETERS import DEVICE, LOSS_FUNCTION


def validate(val_dataloader, model):
    """Evaluate the model on the validation set and return the loss."""
    model.eval()

    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():

        for batch, (timestamps, images, weather, labels) in enumerate(
            val_dataloader
        ):

            # Move inputs and targets to the device.
            images = images.to(DEVICE)
            weather = weather.to(DEVICE)
            labels = labels.to(DEVICE)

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

            # Accumulate the loss.
            batch_size = labels.shape[0]
            total_loss += loss.item() * batch_size
            total_samples += batch_size

            if batch % 100 == 0:
                print(
                    f"Loss: {loss.item():.6f} "
                    f"[{total_samples}/{len(val_dataloader.dataset)}]"
                )

    # Average loss across all samples.
    avg_loss = total_loss / total_samples

    print(f"Validation loss: {avg_loss:.6f}")

    return avg_loss
