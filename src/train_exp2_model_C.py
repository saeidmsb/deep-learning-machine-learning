
from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# ----------------------------------
# 1. Project settings
# ----------------------------------

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

RESULTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

SEED = 42
EPOCHS = 100
BATCH_SIZE = 16
LEARNING_RATE = 0.001

MODEL_NAME = "exp2_model_C"

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cpu")

# ----------------------------------
# 2. Load prepared MNIST data
# ----------------------------------

data = torch.load(
    RESULTS / "prepared_data.pt",
    map_location=DEVICE,
    weights_only=True
)

X_train = data["X_train_500"]
y_train = data["y_train_500"]

X_val = data["X_val"]
y_val = data["y_val"]

X_test = data["X_test"]
y_test = data["y_test"]

train_loader = DataLoader(
    TensorDataset(X_train, y_train),
    batch_size=BATCH_SIZE,
    shuffle=True
)

print("\n--- DATASET INFORMATION ---")
print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))

# ----------------------------------
# 3. Define Fully Connected Network
# ----------------------------------

class FeedForwardNN(nn.Module):

    def __init__(self, hidden_layers):
        super().__init__()

        layers = []
        input_size = 784

        for hidden_size in hidden_layers:
            layers.append(nn.Linear(input_size, hidden_size))
            layers.append(nn.ReLU())
            input_size = hidden_size

        layers.append(nn.Linear(input_size, 10))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


# Model C: 784 -> 30 -> 30 -> 10
model = FeedForwardNN([30, 30]).to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

print("\n--- EXPERIMENT 2 - MODEL C ---")
print(model)

total_parameters = sum(
    p.numel() for p in model.parameters()
)

print("Total parameters:", total_parameters)

# ----------------------------------
# 4. Evaluation function
# ----------------------------------

def evaluate(model, X, y):
    model.eval()

    with torch.no_grad():
        outputs = model(X)

        loss = criterion(outputs, y).item()

        predictions = outputs.argmax(dim=1)

        accuracy = (
            predictions == y
        ).float().mean().item()

    return loss, accuracy


# ----------------------------------
# 5. Training loop
# ----------------------------------

history = {
    "epoch": [],
    "train_loss": [],
    "train_accuracy": [],
    "val_loss": [],
    "val_accuracy": []
}

print("\n--- TRAINING STARTED ---")

for epoch in range(1, EPOCHS + 1):

    model.train()

    for batch_X, batch_y in train_loader:

        optimizer.zero_grad()

        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)

        loss.backward()
        optimizer.step()

    train_loss, train_acc = evaluate(
        model, X_train, y_train
    )

    val_loss, val_acc = evaluate(
        model, X_val, y_val
    )

    history["epoch"].append(epoch)
    history["train_loss"].append(train_loss)
    history["train_accuracy"].append(train_acc)
    history["val_loss"].append(val_loss)
    history["val_accuracy"].append(val_acc)

    if epoch == 1 or epoch % 10 == 0:
        print(
            f"Epoch {epoch:3d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f}"
        )

# ----------------------------------
# 6. Save training history
# ----------------------------------

history_df = pd.DataFrame(history)

history_df.to_csv(
    RESULTS / f"{MODEL_NAME}_history.csv",
    index=False
)

# ----------------------------------
# 7. Plot Accuracy and Loss
# ----------------------------------

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

axes[0].plot(
    history["epoch"],
    history["train_accuracy"],
    label="Training"
)

axes[0].plot(
    history["epoch"],
    history["val_accuracy"],
    label="Validation"
)

axes[0].set_title("Model C (n=500) - Accuracy vs Epoch")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(
    history["epoch"],
    history["train_loss"],
    label="Training"
)

axes[1].plot(
    history["epoch"],
    history["val_loss"],
    label="Validation"
)

axes[1].set_title("Model C (n=500) - Loss vs Epoch")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    FIGURES / f"{MODEL_NAME}_curves.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# ----------------------------------
# 8. Final test evaluation
# ----------------------------------

test_loss, test_acc = evaluate(
    model, X_test, y_test
)

print("\n--- FINAL MODEL C RESULTS (n=500) ---")

print(f"Train Accuracy: {train_acc:.4f}")
print(f"Validation Accuracy: {val_acc:.4f}")
print(f"Test Accuracy: {test_acc:.4f}")
print(f"Test Loss: {test_loss:.4f}")

# ----------------------------------
# 9. Confusion Matrix
# ----------------------------------

model.eval()

with torch.no_grad():
    outputs = model(X_test)
    test_predictions = outputs.argmax(dim=1).cpu().numpy()

cm = confusion_matrix(
    y_test.cpu().numpy(),
    test_predictions,
    labels=list(range(10))
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=list(range(10))
)

fig, ax = plt.subplots(figsize=(8, 7))

disp.plot(
    ax=ax,
    cmap="Blues",
    values_format="d",
    colorbar=False
)

ax.set_title("Model C (n=500) - Test Confusion Matrix")

plt.tight_layout()

plt.savefig(
    FIGURES / f"{MODEL_NAME}_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# ----------------------------------
# 10. Save model and final metrics
# ----------------------------------

torch.save(
    model.state_dict(),
    RESULTS / f"{MODEL_NAME}.pth"
)

pd.DataFrame([{
    "model": MODEL_NAME,
    "train_samples": len(X_train),
    "hidden_layers": "[30, 30]",
    "total_parameters": total_parameters,
    "epochs": EPOCHS,
    "learning_rate": LEARNING_RATE,
    "batch_size": BATCH_SIZE,
    "train_loss": train_loss,
    "val_loss": val_loss,
    "train_accuracy": train_acc,
    "val_accuracy": val_acc,
    "test_accuracy": test_acc,
    "test_loss": test_loss
}]).to_csv(
    RESULTS / f"{MODEL_NAME}_metrics.csv",
    index=False
)

print("\nExperiment 2 - Model C completed successfully!")
