"""Training loop utilities for the MLP classifier."""

import copy
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from helper import get_loaders


def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: str,
) -> Tuple[float, float]:
    """Evaluate model on a DataLoader and return average loss and accuracy.

    Args:
        model: The model to evaluate.
        loader: DataLoader for the validation set.
        criterion: Loss function.
        device: torch device to run evaluation on.

    Returns:
        Tuple of (avg_loss, accuracy).
    """
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            out = model(imgs)
            loss = criterion(out, labels)
            total_loss += loss.detach().item() * imgs.size(0)
            correct += out.argmax(1).eq(labels).sum().item()
            n += imgs.size(0)
    return total_loss / n, correct / n


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: str,
    log_interval: int,
    l1_lambda: float = 0.0,
) -> Tuple[float, float]:
    """Run one full pass over the training DataLoader.

    Args:
        model: The model to train.
        loader: DataLoader for the training set.
        optimizer: Optimizer instance.
        criterion: Loss function.
        device: torch device to run training on.
        log_interval: Print progress every this many batches.
        l1_lambda: Coefficient for L1 weight regularization (0 disables it).

    Returns:
        Tuple of (avg_loss, accuracy) over the epoch.
    """
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    for batch_idx, (imgs, labels) in enumerate(loader):
        imgs, labels = imgs.to(device), labels.to(device)

        optimizer.zero_grad()
        out = model(imgs)
        loss = criterion(out, labels)
        if l1_lambda > 0.0:
            l1_reg = sum(p.abs().sum() for p in model.parameters())
            loss = loss + l1_lambda * l1_reg
        loss.backward()
        optimizer.step()

        total_loss += loss.detach().item() * imgs.size(0)
        correct += out.argmax(1).eq(labels).sum().item()
        n += imgs.size(0)

        if (batch_idx + 1) % log_interval == 0:
            print(
                f"  [{batch_idx+1}/{len(loader)}] "
                f"loss: {total_loss/n:.4f}  acc: {correct/n:.4f}"
            )

    return total_loss / n, correct / n


def run_training(
    model: nn.Module, model_training_params: Any, data_params: Any
) -> Dict[str, List[float]]:
    """Train the model, saving the best checkpoint by validation loss.

    Uses early stopping: training halts if validation loss does not improve
    for ``model_training_params.patience`` consecutive epochs.

    Args:
        model: The model to train.
        model_training_params: ModelTrainingConfig containing lr, weight_decay,
            epochs, patience, log_interval, save_path, regularizer,
            l1_lambda, and device fields.
        data_params: Dataset params (e.g. MNISTParams) with mean and std fields
            used for normalisation.

    Returns:
        Dictionary with keys ``train_losses``, ``val_losses``,
        ``train_accs``, and ``val_accs`` — one value per epoch.
    """
    model = model.to(model_training_params.device)
    train_loader, val_loader = get_loaders(model_training_params, data_params)
    criterion = nn.CrossEntropyLoss()

    # L1 regularization is applied manually; L2 via Adam weight_decay.
    wd = (
        model_training_params.weight_decay
        if model_training_params.regularizer == "l2"
        else 0.0
    )
    optimizer = torch.optim.Adam(
        model.parameters(), lr=model_training_params.lr, weight_decay=wd
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    history: Dict[str, List[float]] = {
        "train_losses": [],
        "val_losses": [],
        "train_accs": [],
        "val_accs": [],
    }
    best_val_loss = float("inf")
    best_weights = None
    patience_counter = 0

    for epoch in range(1, model_training_params.epochs + 1):
        print(f"\nEpoch {epoch}/{model_training_params.epochs}")
        tr_loss, tr_acc = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            model_training_params.device,
            model_training_params.log_interval,
            l1_lambda=model_training_params.l1_lambda,
        )
        val_loss, val_acc = validate(
            model, val_loader, criterion, model_training_params.device
        )
        scheduler.step()

        history["train_losses"].append(tr_loss)
        history["val_losses"].append(val_loss)
        history["train_accs"].append(tr_acc)
        history["val_accs"].append(val_acc)

        print(f"  Train loss: {tr_loss:.4f}  acc: {tr_acc:.4f}")
        print(f"  Val   loss: {val_loss:.4f}  acc: {val_acc:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = copy.deepcopy(model.state_dict())
            torch.save(best_weights, model_training_params.save_path)
            print(f"  Saved best model (val_loss={best_val_loss:.4f})")
            patience_counter = 0
        else:
            patience_counter += 1
            print(
                f"  No improvement ({patience_counter}/{model_training_params.patience})"
            )
            if patience_counter >= model_training_params.patience:
                print("  Early stopping triggered.")
                break

    model.load_state_dict(best_weights)
    print(f"\nTraining done. Best val loss: {best_val_loss:.4f}")
    return history
