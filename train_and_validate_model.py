from train import train
from validate import validate
from PARAMETERS import *
import os


# TO BE IMPLEMENTED
# from model import create_model_instance

# CREATE MODEL INSTANCE
model = create_model_instance(PARAMS)

from dataloader import val_dataloader, train_dataloader

# Losses and "accuracies" for training and validation
train_losses = []

val_losses = []

# Initialize best loss as infinite
best_val_loss = np.inf


# Define optimizer and loss from torch:
loss_fn = LOSS_FUNCTION
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE) # EDUCATED GUESS


print()
print("Starting Training...")

# Check if "Model" dir exists, if not create it
if not os.path.exists('Model'):
    os.makedirs('Model')

# Create folder for RUN #, if it already exists, abort training
if os.path.exists(f'Model/Run{RUN}'):
    raise FileExistsError(f'Model/Run{RUN} already exists, specify new run')

# Check if already trained model exsist in directory
for t in range(EPOCHS):
    print(f"Epoch {t + 1}\n-------------------------------")
    train_loss = train(train_dataloader, model, optimizer)
    print("Validating")

    val_loss = validate(val_dataloader, model)
    val_losses.append(val_loss)

    train_losses.append(train_loss)
    val_losses.append(val_loss)
    # Check validation losses, if better, set consecutive to 0
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        consecutive = 0
        # Save the best model's parameters
        torch.save(model.state_dict(), f"Model/Run{RUN}/best_model.pth")

    else:
        consecutive += 1
        if consecutive >= PATIENCE:
            print("Early Stopping")
            break

# Save training and validation losses
losses_df = pd.DataFrame({
    "epoch": range(1, len(train_losses) + 1),
    "train_loss": train_losses,
    "val_loss": val_losses[-len(train_losses):]
})

losses_df.to_csv(f"Model/Run{RUN}/losses.csv", index=False)

print(f"Losses saved to Model/Run{RUN}/losses.csv")
print("Done!")