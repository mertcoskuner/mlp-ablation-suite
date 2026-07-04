"""Dataset and device configuration dataclasses and builders."""

from dataclasses import dataclass
from typing import Any, Union


@dataclass
class DeviceConfig:
    """Holds device and batch size settings shared across configs."""

    device: str
    batch_size: int


@dataclass
class MNISTParams:
    """Normalisation statistics for the MNIST dataset."""

    mean: tuple = (0.1307,)
    std: tuple = (0.3081,)


def get_mnist_params(args: Any) -> MNISTParams:
    """Return MNISTParams with standard normalisation constants.

    Args:
        args: Parsed argument namespace (unused; kept for uniform signature).

    Returns:
        MNISTParams with default mean and std values.
    """
    return MNISTParams()


DatasetParams = Union[MNISTParams]


def get_data_params(args: Any) -> DatasetParams:
    """Build and return the dataset parameter object for the chosen dataset.

    Args:
        args: Parsed argument namespace containing at least 'dataset',
            'device', and 'batch_size' fields.

    Returns:
        A dataset-specific params dataclass instance.

    Raises:
        ValueError: If the dataset name is not recognised.
    """
    dataset_builders = {
        "MNIST": get_mnist_params,
    }
    dataset_key = args.dataset.upper()
    if dataset_key not in dataset_builders:
        raise ValueError(
            f"Unknown dataset: {args.dataset}. "
            f"Available datasets: {', '.join(dataset_builders.keys())}"
        )
    return dataset_builders[dataset_key](args)
