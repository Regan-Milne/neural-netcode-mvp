"""
PyTorch Dataset class for loading training data.
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path


class PositionPredictionDataset(Dataset):
    def __init__(self, features_path, targets_path):
        """
        Initialize dataset from preprocessed numpy files.

        Args:
            features_path: Path to features .npy file
            targets_path: Path to targets .npy file
        """
        self.features = np.load(features_path).astype(np.float32)
        self.targets = np.load(targets_path).astype(np.float32)

        assert len(self.features) == len(self.targets), \
            "Features and targets must have same length"

        print(f"Loaded dataset: {len(self.features)} samples")
        print(f"  Feature shape: {self.features.shape}")
        print(f"  Target shape: {self.targets.shape}")

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        """
        Get a single sample.

        Returns:
            (features, target) tuple as torch tensors
        """
        features = torch.from_numpy(self.features[idx])
        target = torch.from_numpy(self.targets[idx])
        return features, target

    def get_input_dim(self):
        """Get input feature dimension."""
        return self.features.shape[1]

    def get_output_dim(self):
        """Get output dimension."""
        return self.targets.shape[1]


def create_dataloaders(network_preset='average', batch_size=64, train_split=0.8):
    """
    Create train and validation dataloaders.

    Args:
        network_preset: Network condition preset
        batch_size: Batch size
        train_split: Fraction of data for training

    Returns:
        (train_loader, val_loader, input_dim, output_dim)
    """
    # Load dataset
    features_path = f'data/processed/features_{network_preset}.npy'
    targets_path = f'data/processed/targets_{network_preset}.npy'

    dataset = PositionPredictionDataset(features_path, targets_path)

    # Split into train/val
    dataset_size = len(dataset)
    train_size = int(train_split * dataset_size)
    val_size = dataset_size - train_size

    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0  # Use 0 for Windows compatibility
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    input_dim = dataset.get_input_dim()
    output_dim = dataset.get_output_dim()

    print(f"\nDataLoader created:")
    print(f"  Train samples: {train_size}")
    print(f"  Val samples: {val_size}")
    print(f"  Batch size: {batch_size}")
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches: {len(val_loader)}")

    return train_loader, val_loader, input_dim, output_dim


def test_dataset():
    """Test the dataset class."""
    print("Testing Dataset")
    print("-" * 50)

    # Check if processed data exists
    features_path = 'data/processed/features_average.npy'
    targets_path = 'data/processed/targets_average.npy'

    if not Path(features_path).exists():
        print(f"\nWarning: {features_path} not found")
        print("Run sim/client_baseline.py first to generate training data")
        return

    # Load dataset
    dataset = PositionPredictionDataset(features_path, targets_path)

    # Test indexing
    features, target = dataset[0]
    print(f"\nSample 0:")
    print(f"  Features shape: {features.shape}")
    print(f"  Target shape: {target.shape}")
    print(f"  Features dtype: {features.dtype}")
    print(f"  Target dtype: {target.dtype}")

    # Create dataloaders
    train_loader, val_loader, input_dim, output_dim = create_dataloaders()

    # Test batch
    batch_features, batch_targets = next(iter(train_loader))
    print(f"\nFirst batch:")
    print(f"  Features shape: {batch_features.shape}")
    print(f"  Targets shape: {batch_targets.shape}")

    print("\n✓ Dataset test passed!")


if __name__ == "__main__":
    test_dataset()
