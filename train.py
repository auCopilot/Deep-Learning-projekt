import torch
from PARAMETERS import LOSS_FUNCTION, DEVICE, GRAD_CLIP_NORM


def train(dataloader, model, optimizer):

    model.train()

    total_loss = 0.0
    total_samples = 0

    for batch, (timestamps, images, weather, labels) in enumerate(dataloader):

        # Move inputs and targets to device
        images = images.to(DEVICE)
        weather = weather.to(DEVICE)
        labels = labels.to(DEVICE)

        # Reset gradients
        optimizer.zero_grad()

        # Forward pass
        pred = model(images, weather)

        # Check output dimensions
        if pred.shape != labels.shape:
            raise ValueError(
                f"Prediction shape {pred.shape} does not match "
                f"target shape {labels.shape}"
            )

        # Calculate loss
        loss = LOSS_FUNCTION(pred, labels)

        # Backpropagation
        loss.backward()
        # Clip large gradients, keeps LSTM training stable
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
        optimizer.step()

        # Accumulate loss
        batch_size = labels.shape[0]
        total_loss += loss.item() * batch_size
        total_samples += batch_size

        if batch % 100 == 0:
            print(
                f"Loss: {loss.item():.6f} "
                f"[{total_samples}/{len(dataloader.dataset)}]"
            )

    # Average loss across all samples
    avg_loss = total_loss / total_samples

    print(f"Train loss: {avg_loss:.6f}")

    return avg_loss