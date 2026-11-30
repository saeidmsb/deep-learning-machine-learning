
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from torchvision import datasets

# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
FIGURES_DIR = PROJECT_ROOT / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Load downloaded MNIST dataset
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

# -----------------------------
# 1. Display 20 random images
# -----------------------------

rng = np.random.default_rng(42)

indices = rng.choice(
    len(train_dataset),
    size=20,
    replace=False
)

fig, axes = plt.subplots(4, 5, figsize=(10, 8))

for ax, idx in zip(axes.flat, indices):
    image, label = train_dataset[int(idx)]
    ax.imshow(image, cmap="gray")
    ax.set_title(f"Label: {label}")
    ax.axis("off")

plt.suptitle("Random Samples from MNIST", fontsize=15)
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "mnist_samples.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# -----------------------------
# 2. Class distribution
# -----------------------------

train_labels = train_dataset.targets.numpy()

class_counts = np.bincount(
    train_labels,
    minlength=10
)

print("\nTraining class distribution:")

for digit, count in enumerate(class_counts):
    print(f"Digit {digit}: {count} samples")

plt.figure(figsize=(9, 5))

plt.bar(range(10), class_counts)

plt.xticks(range(10))
plt.xlabel("Digit")
plt.ylabel("Number of Samples")
plt.title("MNIST Training Class Distribution")

plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "mnist_class_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# -----------------------------
# 3. Pixel value analysis
# -----------------------------

image_array = train_dataset.data.numpy()

print("\nImage array shape:", image_array.shape)
print("Minimum pixel value:", image_array.min())
print("Maximum pixel value:", image_array.max())
print("Data type:", image_array.dtype)
