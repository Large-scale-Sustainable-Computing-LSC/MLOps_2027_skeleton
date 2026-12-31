import h5py
import numpy as np
import pytest
import torch
from ml_core.data.amazon import AmazonDataset
from ml_core.data.loader import get_dataloaders


class TestAmazonPipeline:
    @pytest.fixture
    def mock_data_dir(self, tmp_path):
        """Creates dummy H5 files with the names expected by loader.py"""
        rng = np.random.default_rng(0)
        for split in ["train", "valid"]:
            x_path = tmp_path / f"amazon_products_{split}_x.h5"
            y_path = tmp_path / f"amazon_products_{split}_y.h5"

            with h5py.File(x_path, "w") as f_x, h5py.File(y_path, "w") as f_y:
                # 100 samples: textured "products" plus a few planted problems
                data = rng.uniform(50, 250, size=(100, 96, 96, 3)).astype("float32")
                data[0, 0:5, 0:5, :] = 1e5  # Numerical outlier
                data[1, :, :, :] = 0.0  # Blank (black)
                data[2, :, :, :] = 255.0  # Blank (white)
                data[3, 10:14, 10:14, :] = np.nan  # NaN patch

                # 75/25 class imbalance (0 = Clothing, 1 = Home & Kitchen)
                labels = np.zeros((100,), dtype="uint8")
                labels[75:] = 1

                f_x.create_dataset("x", data=data)
                f_y.create_dataset("y", data=labels)
        return tmp_path

    def _paths(self, d, split="train"):
        x_p = str(d / f"amazon_products_{split}_x.h5")
        y_p = str(d / f"amazon_products_{split}_y.h5")
        return x_p, y_p

    def test_numerical_stability(self, mock_data_dir):
        """Checks that 1e5 values are clipped to 255 before becoming uint8."""
        ds = AmazonDataset(*self._paths(mock_data_dir), filter_data=False)
        img, _ = ds[0]
        assert (
            img.max() <= 255
        ), "Image values > 255 found. Did you forget to clip before the uint8 cast?"
        assert (
            img[:, 0:5, 0:5].min() == 255
        ), "The 1e5 patch should become white (255), not wrap around."

    def test_nan_handling(self, mock_data_dir):
        """Checks that NaN pixels never reach the model."""
        ds = AmazonDataset(*self._paths(mock_data_dir), filter_data=False)
        img, _ = ds[3]
        assert not torch.isnan(img).any(), "NaN values found in the output tensor."

    def test_heuristic_filtering(self, mock_data_dir):
        """Checks that filtering drops the all-black and all-white samples."""
        ds = AmazonDataset(*self._paths(mock_data_dir), filter_data=True)
        # Expected 98 because index 1 (black) and 2 (white) should be dropped
        assert (
            len(ds.indices) == 98
        ), f"Filtering failed. Expected 98 samples, got {len(ds.indices)}"
        assert 1 not in ds.indices and 2 not in ds.indices

    def test_dataloader_output_logic(self, mock_data_dir):
        """Verifies shapes, types, and label squeezing."""
        config = {
            "data": {"data_path": str(mock_data_dir), "batch_size": 4, "num_workers": 0}
        }
        train_loader, _ = get_dataloaders(config)
        images, labels = next(iter(train_loader))

        assert images.shape == (4, 3, 96, 96)
        assert labels.dtype == torch.long
        assert labels.dim() == 1, "Labels should be 1D (batch_size,)"

    def test_weighted_sampling(self, mock_data_dir):
        """Verifies that the WeightedRandomSampler balances the 75/25 split."""
        torch.manual_seed(0)
        config = {
            "data": {
                "data_path": str(mock_data_dir),
                "batch_size": 40,
                "num_workers": 0,
            }
        }
        train_loader, _ = get_dataloaders(config)
        _, labels = next(iter(train_loader))

        positives = (labels == 1).sum().item()
        # Without sampling we expect ~10 of 40 to be class 1; with balancing ~20.
        assert (
            positives > 13
        ), f"WeightedSampler might not be working. Only {positives}/40 are class 1."
