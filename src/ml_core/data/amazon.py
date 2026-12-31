from pathlib import Path
from typing import Callable, Optional, Tuple

import h5py  # noqa: F401
import numpy as np  # noqa: F401
import torch
from torch.utils.data import Dataset


class AmazonDataset(Dataset):
    """
    Amazon product images (96x96x3) reader for H5 format.
    """

    def __init__(
        self,
        x_path: str,
        y_path: str,
        transform: Optional[Callable] = None,
        filter_data: bool = False,
        chunk_size: int = 1024,
    ):
        self.x_path = Path(x_path)
        self.y_path = Path(y_path)
        self.transform = transform

        # TODO: Initialize dataset
        # 1. Check if files exist
        # 2. Open h5 files in read mode
        # 3. Store the indices of the samples you keep in self.indices
        #    (tests/test_data_loader.py checks this attribute)
        # 4. If filter_data is True, keep only the indices of usable images
        #    (have a look at your EDA first, what does "usable" mean here?)
        #    Read the file in blocks of chunk_size images: reading HDF5
        #    image by image is very slow on Snellius.
        pass

    def __len__(self) -> int:
        # TODO: Return length of dataset
        # The dataloader will know hence how many batches to create
        return 0

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        # TODO: Implement data retrieval
        # 1. Read data at idx
        # 2. Make sure the values are valid before converting
        # 3. Convert to uint8 (for PIL compatibility if using transforms)
        # 4. Apply transforms if they exist
        # 5. Return tensor image and label (as long)

        raise NotImplementedError("Implement __getitem__ in AmazonDataset")
