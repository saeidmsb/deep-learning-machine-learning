
from pathlib import Path
import argparse
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# ----------------------------------------
# 1. Experiment arguments and settings
# ----------------------------------------

parser = argparse.ArgumentParser()

parser.add_argument(
    "--regularization",
    choices=["l1", "l2"],
    required=True
)

parser.add_argument(
    "--n",
    type=int,
    choices=[50, 500],
    required=True
)

args = parser.parse_args()

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

RESULTS.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

SEED = 42
EPOCHS = 100
BATCH_SIZE = 16
LEARNING_RATE = 0.001
LAMBDA_REG = 0.0001

DEVICE = torch.device("cpu")

REG_TYPE = args.regularization
N_SAMPLES = args.n

MODEL_NAME = f"exp3_{REG_TYPE}_n{N_SAMPLES}"

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ----------------------------------------
# 2. Load prepared MNIST data
# ----------------------------------------

data = torch.load(
    RESULTS / "prepared_data.pt",
    map_location=DEVICE,
    weights_only=True
)

X_train = data[f"X_train_{N_SAMPLES}"]
y_train = data[f"y_train_{N_SAMPLES}"]

X_val = data["X_val"]
y_val = data["y_val"]

X_test = data["X_test"]
y_test = data["y_test"]

train_loader = DataLoader(
    TensorDataset(X_train, y_train),
    batch_size=BATCH_SIZE,
    shuffle=True
)

print("\n--- EXPERIMENT 3 ---")
print("Regularization:", REG_TYPE.upper())
print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Test samples:", len(X_test))
print("Lambda:", LAMBDA_REG)

# ----------------------------------------
# 3. Define the neural network
# ----------------------------------------

class FeedForwardNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(784, 30),
            nn.ReLU(),
            nn.Linear(30, 30),
            nn.ReLU(),
            nn.Linear(30, 10)
        )

    def forward(self, x):
        return self.network(x)


model = FeedForwardNN().to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

print("\n--- MODEL ARCHITECTURE ---")
print(model)

total_parameters = sum(
    p.numel() for p in model.parameters()
)

print("Total parameters:", total_parameters)

# ----------------------------------------
# 4. Regularization penalty
# ----------------------------------------

def regularization_penalty(model, reg_type):

    penalty = torch.zeros((), device=DEVICE)

    # Penalize weights, not biases
    for name, parameter in model.named_parameters():

        if not name.endswith("weight"):
            continue

        if reg_type == "l1":
            penalty = penalty + parameter.abs().sum()

        elif reg_type == "l2":
            penalty = penalty + parameter.pow(2).sum()

    return penalty


# ----------------------------------------
# 5. Evaluation function
# ----------------------------------------

def evaluate(model, X, y):

    model.eval()

    with torch.no_grad():

        outputs = model(X)

        # Classification loss only
        ce_loss = criterion(outputs, y).item()

        predictions = outputs.argmax(dim=1)

        accuracy = (
            predictions == y
        ).float().mean().item()

    return ce_loss, accuracy


# ----------------------------------------
# 6. Training loop
# ----------------------------------------

history = {
    "epoch": [],
    "train_loss": [],
    "train_accuracy": [],
    "val_loss": [],
    "val_accuracy": [],
    "train_objective": []
}

print("\n--- TRAINING STARTED ---")

for epoch in range(1, EPOCHS + 1):

    model.train()

    for batch_X, batch_y in train_loader:

        optimizer.zero_grad()

        outputs = model(batch_X)

        ce_loss = criterion(outputs, batch_y)

        penalty = regularization_penalty(
            model, REG_TYPE
        )

        total_loss = (
            ce_loss + LAMBDA_REG * penalty
        )

        total_loss.backward()
        optimizer.step()

    train_loss, train_acc = evaluate(
        model, X_train, y_train
    )

    val_loss, val_acc = evaluate(
        model, X_val, y_val
    )

    # Full training objective for reference
    with torch.no_grad():
        penalty_value = regularization_penalty(
            model, REG_TYPE
        ).item()

    train_objective = (
        train_loss + LAMBDA_REG * penalty_value
    )

    history["epoch"].append(epoch)
    history["train_loss"].append(train_loss)
    history["train_accuracy"].append(train_acc)
    history["val_loss"].append(val_loss)
    history["val_accuracy"].append(val_acc)
    history["train_objective"].append(train_objective)

    if epoch == 1 or epoch % 10 == 0:

        print(
            f"Epoch {epoch:3d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.4f}"
        )

# ----------------------------------------
# 7. Save training history
# ----------------------------------------

history_df = pd.DataFrame(history)

history_df.to_csv(
    RESULTS / f"{MODEL_NAME}_history.csv",
    index=False
)

# ----------------------------------------
# 8. Plot accuracy and loss
# ----------------------------------------

fig, axes = plt.subplots(
    1, 2, figsize=(12, 4.5)
)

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

axes[0].set_title(
    f"{REG_TYPE.upper()} (n={N_SAMPLES}) - Accuracy"
)

axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(
    history["epoch"],
    history["train_loss"],
    label="Training CE Loss"
)

axes[1].plot(
    history["epoch"],
    history["val_loss"],
    label="Validation CE Loss"
)

axes[1].set_title(
    f"{REG_TYPE.upper()} (n={N_SAMPLES}) - Loss"
)

axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Cross-Entropy Loss")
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

# ----------------------------------------
# 9. Final test evaluation
# ----------------------------------------

test_loss, test_acc = evaluate(
    model, X_test, y_test
)

print("\n--- FINAL RESULTS ---")

print("Model:", MODEL_NAME)
print(f"Train Accuracy: {train_acc:.4f}")
print(f"Validation Accuracy: {val_acc:.4f}")
print(f"Test Accuracy: {test_acc:.4f}")

print(f"Train CE Loss: {train_loss:.4f}")
print(f"Validation CE Loss: {val_loss:.4f}")
print(f"Test CE Loss: {test_loss:.4f}")
print(f"Training Objective: {train_objective:.4f}")

# ----------------------------------------
# 10. Confusion matrix
# ----------------------------------------

model.eval()

with torch.no_grad():

    outputs = model(X_test)

    test_predictions = (
        outputs.argmax(dim=1).cpu().numpy()
    )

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

ax.set_title(
    f"{REG_TYPE.upper()} (n={N_SAMPLES}) - Confusion Matrix"
)

plt.tight_layout()

plt.savefig(
    FIGURES / f"{MODEL_NAME}_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

# ----------------------------------------
# 11. Save model and metrics
# ----------------------------------------

torch.save(
    model.state_dict(),
    RESULTS / f"{MODEL_NAME}.pth"
)

pd.DataFrame([{
    "model": MODEL_NAME,
    "train_samples": N_SAMPLES,
    "hidden_layers": "[30, 30]",
    "regularization": REG_TYPE,
    "lambda": LAMBDA_REG,
    "total_parameters": total_parameters,
    "epochs": EPOCHS,
    "learning_rate": LEARNING_RATE,
    "batch_size": BATCH_SIZE,
    "train_accuracy": train_acc,
    "val_accuracy": val_acc,
    "test_accuracy": test_acc,
    "train_ce_loss": train_loss,
    "val_ce_loss": val_loss,
    "test_ce_loss": test_loss,
    "train_objective": train_objective
}]).to_csv(
    RESULTS / f"{MODEL_NAME}_metrics.csv",
    index=False
)

print("\nExperiment completed successfully!")
