"""Evaluation loop for the MLP classifier."""

from typing import Any

import torch
from torch.utils.data import DataLoader
from torchvision import datasets

from helper import get_transforms


@torch.no_grad()
def run_test(
    model: torch.nn.Module,
    model_training_params: Any,
    data_params: Any,
    model_params: Any,
) -> float:
    """Evaluate the model on the test set and print per-class accuracy.

    Args:
        model: The model to evaluate.
        model_training_params: ModelTrainingConfig with dataset, data_dir,
            save_path, num_workers, and device_config.batch_size attributes.
        data_params: Dataset params (e.g. MNISTParams) with mean and std fields.
        model_params: Model params (e.g. MLPParams) with a num_classes field.

    Returns:
        Overall test accuracy as a float in [0, 1].
    """
    device = model_training_params.device
    model = model.to(device)
    tf = get_transforms(model_training_params, data_params, train=False)

    test_ds = datasets.MNIST(
        model_training_params.data_dir, train=False, download=True, transform=tf
    )

    loader = DataLoader(
        test_ds,
        batch_size=model_training_params.device_config.batch_size,
        shuffle=False,
        num_workers=model_training_params.num_workers,
    )

    model.load_state_dict(
        torch.load(model_training_params.save_path, map_location=device)
    )
    model.eval()

    correct, n = 0, 0
    class_correct = [0] * model_params.num_classes
    class_total = [0] * model_params.num_classes

    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        preds = model(imgs).argmax(1)
        correct += preds.eq(labels).sum().item()
        n += imgs.size(0)
        for p, t in zip(preds, labels):
            class_correct[t] += (p == t).item()
            class_total[t] += 1

    print(f"\n=== Test Results ===")
    print(f"Overall accuracy: {correct/n:.4f}  ({correct}/{n})\n")
    for i in range(model_params.num_classes):
        acc = class_correct[i] / class_total[i]
        print(f"  Class {i}: {acc:.4f}  ({class_correct[i]}/{class_total[i]})")

    return correct / n
