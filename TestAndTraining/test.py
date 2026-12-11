from PARAMETERS import *


test_losses = []
test_accuracies = []

def test(dataloader, model):

    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    model.eval()
    test_loss, correct = 0, 0

    with torch.no_grad():
        # X Input features, y actual
        for batch, (timestamps, images, weather, labels) in enumerate(dataloader):

            images = images.to(DEVICE)
            weather = weather.to(DEVICE)
            labels = labels.to(DEVICE)

            pred = model(images, weather)
            test_loss += LOSS_FUNCTION(pred, labels).item()

    test_loss /= num_batches
    correct /= size
    test_losses.append(test_loss)  # Store the test loss for the epoch
    print(f"Test Error: \n Avg loss: {test_loss:>8f}")