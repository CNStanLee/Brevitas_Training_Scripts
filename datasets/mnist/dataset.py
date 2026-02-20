# Get MNIST dataset with DataLoader
import os

import torch
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision import transforms

# Default data directory: <project_root>/data/
_DEFAULT_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'data')


def get_mnist_dataset(batch_size: int, split: str, data_dir: str = None, num_workers: int = 4):
    """
    Get MNIST dataset wrapped in a DataLoader.

    Args:
        batch_size: Batch size for the DataLoader.
        split: 'train' or 'test'.
        data_dir: Directory to store/load MNIST data. Defaults to <project>/data/.
        num_workers: Number of data loading workers.
    Returns:
        DataLoader for the requested split.
    """
    if data_dir is None:
        data_dir = _DEFAULT_DATA_DIR

    transform = transforms.Compose([transforms.ToTensor()])

    if split == "train":
        dataset = datasets.MNIST(
            root=data_dir,
            train=True,
            download=True,
            transform=transform,
        )
    elif split == "test":
        dataset = datasets.MNIST(
            root=data_dir,
            train=False,
            download=True,
            transform=transform,
        )
    else:
        raise ValueError(f"Invalid dataset split: '{split}'. Expected 'train' or 'test'.")

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=num_workers,
        pin_memory=True,
    )