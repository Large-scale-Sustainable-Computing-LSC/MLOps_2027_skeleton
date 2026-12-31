from pathlib import Path
from typing import Dict, Tuple

from torch.utils.data import DataLoader
from torchvision import transforms  # noqa: F401

from .amazon import AmazonDataset  # noqa: F401


def get_dataloaders(config: Dict) -> Tuple[DataLoader, DataLoader]:
    """
    Factory function to create Train and Validation DataLoaders
    using pre-split H5 files.
    """
    data_cfg = config["data"]
    base_path = Path(data_cfg["data_path"])  # noqa: F841

    # TODO: Define Transforms
    # train_transform = ...
    # val_transform = ...

    # TODO: Define Paths for X and Y (train and val)
    # Files are called amazon_products_{split}_x.h5 and amazon_products_{split}_y.h5

    # TODO: Instantiate AmazonDataset for train and val

    # TODO: Create DataLoaders
    # Is the training set balanced? If not, have a look at WeightedRandomSampler
    # train_loader = ...
    # val_loader = ...

    raise NotImplementedError("Implement get_dataloaders")
