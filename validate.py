from PARAMETERS import LOSS_FUNCTION, DEVICE

def validate(val_dataloader, model):
    size = len(val_dataloader.dataset)
    model.eval()
    total_loss, correct = 0, 0  # Track the total loss for the epoch
    with torch.no_grad():
        for batch, (X, y) in enumerate(val_dataloader):
            X, y = X.to(DEVICE), y.to(DEVICE)

            # Compute prediction error
            pred = model(X)
            loss = LOSS_FUNCTION(pred, y)
            total_loss += loss.item()  # Accumulate loss

            if batch % 100 == 0:
                loss, current = loss.item(), (batch + 1) * len(X)
                print(f"loss: {loss:>7f}  [{current:>5d}/{size:>5d}]")

    avg_loss = total_loss / len(val_dataloader)  # Calculate average loss for the epoch

    print(f"Validation loss: {avg_loss:>7f}")
    return avg_loss