from PARAMETERS import *

def validate(val_dataloader, model):

    model.eval()

    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():

        for batch, (timestamps, images, weather, station_ids, labels) in enumerate(val_dataloader):

            # Move inputs and targets to device
            images = images.to(DEVICE)
            weather = weather.to(DEVICE)
            station_ids = station_ids.to(DEVICE, dtype=torch.long)
            labels = labels.to(DEVICE)

            # Forward pass
            pred = model(images, weather, station_ids)

            # Check output dimensions
            if pred.shape != labels.shape:
                raise ValueError(
                    f"Prediction shape {pred.shape} does not match "
                    f"target shape {labels.shape}"
                )

            # Calculate loss
            loss = LOSS_FUNCTION(pred, labels)

            # Accumulate loss
            batch_size = labels.shape[0]
            total_loss += loss.item() * batch_size
            total_samples += batch_size

            if batch % 100 == 0:
                print(
                    f"Loss: {loss.item():.6f} "
                    f"[{total_samples}/{len(val_dataloader.dataset)}]"
                )

    # Average loss across all samples
    avg_loss = total_loss / total_samples

    print(f"Validation loss: {avg_loss:.6f}")

    return avg_loss