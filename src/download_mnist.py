
from pathlib import Path
from torchvision import datasets

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

# Download MNIST training dataset
train_dataset = datasets.MNIST(
    root=str(DATA_DIR),
    train=True,
    download=True
)

# Download MNIST testing dataset
test_dataset = datasets.MNIST(
    root=str(DATA_DIR),
    train=False,
    download=True
)

print("MNIST downloaded successfully!")
print("Training samples:", len(train_dataset))
print("Testing samples:", len(test_dataset))

image, label = train_dataset[0]
print("Image dimensions:", image.size)
print("First image label:", label)
