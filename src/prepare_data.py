
from pathlib import Path

import numpy as np
import torch
from torchvision import datasets

# ----------------------------------------
# 1. Project settings
# ----------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
rng = np.random.default_rng(SEED)

# ----------------------------------------
# 2. Load the MNIST dataset
# ----------------------------------------

train_dataset = datasets.MNIST(
    root=str(DATA_DIR),
    train=True,
    download=False
)

test_dataset = datasets.MNIST(
    root=str(DATA_DIR),
    train=False,
    download=False
)

print("Original training samples:", len(train_dataset))
print("Original testing samples:", len(test_dataset))

# ----------------------------------------
# 3. Random data splitting
# ----------------------------------------

# Select 500 random training samples
train_indices_500 = rng.choice(
    len(train_dataset),
    size=500,
    replace=False
)

# Select the first 50 from the 500 samples
train_indices_50 = train_indices_500[:50]

# Select 2000 distinct evaluation samples
evaluation_indices = rng.choice(
    len(test_dataset),
    size=2000,
    replace=False
)

# Separate validation and test sets
val_indices = evaluation_indices[:1000]
test_indices = evaluation_indices[1000:]

# ----------------------------------------
# 4. Image preprocessing
# ----------------------------------------

def preprocess(dataset, indices):

    # Convert images to float and normalize
    images = dataset.data[indices].float() / 255.0

    # Read class labels
    labels = dataset.targets[indices].long()

    # Convert 28x28 images into 784 features
    images = images.reshape(-1, 784)

    return images, labels


X_train_50, y_train_50 = preprocess(
    train_dataset, train_indices_50
)

X_train_500, y_train_500 = preprocess(
    train_dataset, train_indices_500
)

X_val, y_val = preprocess(
    test_dataset, val_indices
)

X_test, y_test = preprocess(
    test_dataset, test_indices
)

# ----------------------------------------
# 5. Check data shapes
# ----------------------------------------

print("\n--- DATA SHAPES ---")

print("Train 50:", X_train_50.shape)
print("Train 500:", X_train_500.shape)
print("Validation:", X_val.shape)
print("Test:", X_test.shape)

# ----------------------------------------
# 6. Check pixel values
# ----------------------------------------

print("\n--- PIXEL VALUES ---")

print("Minimum:", X_train_500.min().item())
print("Maximum:", X_train_500.max().item())

# ----------------------------------------
# 7. Check class distributions
# ----------------------------------------

def print_distribution(name, labels):
    counts = torch.bincount(
        labels, minlength=10
    ).tolist()

    print(f"{name}: {counts}")


print("\n--- CLASS DISTRIBUTIONS ---")

print_distribution("Train 50", y_train_50)
print_distribution("Train 500", y_train_500)
print_distribution("Validation", y_val)
print_distribution("Test", y_test)

# ----------------------------------------
# 8. Check dataset separation
# ----------------------------------------

overlap = np.intersect1d(
    val_indices,
    test_indices
)

print("\n--- OVERLAP CHECK ---")
print("Shared Validation/Test samples:", len(overlap))

assert len(overlap) == 0, "Validation and Test overlap!"

assert set(train_indices_50).issubset(
    set(train_indices_500)
), "Train 50 is not a subset of Train 500!"

# ----------------------------------------
# 9. Save prepared data
# ----------------------------------------

torch.save(
    {
        "X_train_50": X_train_50,
        "y_train_50": y_train_50,
        "X_train_500": X_train_500,
        "y_train_500": y_train_500,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "train_indices_50": train_indices_50.tolist(),
        "train_indices_500": train_indices_500.tolist(),
        "val_indices": val_indices.tolist(),
        "test_indices": test_indices.tolist(),
        "seed": SEED
    },
    RESULTS_DIR / "prepared_data.pt"
)

print("\nData preparation completed successfully!")
