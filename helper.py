"""Utility functions for seeding and model construction."""

import random
from typing import Any, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from models.mlp import MLP


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility across all relevant libraries.

    Args:
        seed: Integer seed value to use.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_model(model_params: Any) -> MLP:
    """Instantiate and return the MLP model from an MLPParams dataclass.

    Args:
        model_params: MLPParams dataclass containing input_size, hidden_sizes,
            num_classes, dropout, and activation fields.

    Returns:
        An instantiated MLP model.
    """
    return MLP(
        input_size=model_params.input_size,
        hidden_sizes=model_params.hidden_sizes,
        num_classes=model_params.num_classes,
        dropout=model_params.dropout,
        activation=model_params.activation,
        use_bn=model_params.use_bn,
    )


def get_transforms(
    model_training_params: Any, data_params: Any, train: bool = True
) -> transforms.Compose:
    """Build a torchvision transform pipeline for the given dataset.

    Args:
        model_training_params: ModelTrainingConfig with a 'dataset' attribute.
        data_params: Dataset params (e.g. MNISTParams) with mean and std fields.
        train: Unused placeholder for future train-specific augmentations.

    Returns:
        A transforms.Compose pipeline.
    """
    if model_training_params.dataset == "mnist":
        return transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(data_params.mean, data_params.std),
            ]
        )

    raise ValueError(
        f"Unsupported dataset: {model_training_params.dataset!r} (expected 'mnist')."
    )


def get_loaders(
    model_training_params: Any, data_params: Any
) -> Tuple[DataLoader, DataLoader]:
    """Create and return training and validation DataLoaders.

    Args:
        model_training_params: ModelTrainingConfig with dataset, data_dir,
            num_workers, and device_config.batch_size attributes.
        data_params: Dataset params (e.g. MNISTParams) with mean and std fields.

    Returns:
        Tuple of (train_loader, val_loader).
    """
    train_tf = get_transforms(model_training_params, data_params, train=True)
    val_tf = get_transforms(model_training_params, data_params, train=False)

    if model_training_params.dataset == "mnist":
        train_ds = datasets.MNIST(
            model_training_params.data_dir,
            train=True,
            download=True,
            transform=train_tf,
        )
        val_ds = datasets.MNIST(
            model_training_params.data_dir, train=False, download=True, transform=val_tf
        )

    pin = model_training_params.device.startswith("cuda")
    train_loader = DataLoader(
        train_ds,
        batch_size=model_training_params.device_config.batch_size,
        shuffle=True,
        num_workers=model_training_params.num_workers,
        pin_memory=pin,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=model_training_params.device_config.batch_size,
        shuffle=False,
        num_workers=model_training_params.num_workers,
        pin_memory=pin,
    )
    return train_loader, val_loader
