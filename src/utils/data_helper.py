"""MNIST transforms and data loaders."""

from typing import Any, Tuple

from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def get_transforms(
    model_training_params: Any, data_params: Any, train: bool = True
) -> transforms.Compose:
    """Return the normalising transform; ``train`` is reserved for augmentation."""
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
    """Return ``(train_loader, val_loader)``; MNIST is downloaded on first use."""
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
