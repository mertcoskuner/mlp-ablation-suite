"""Multi-layer perceptron model definition."""

from typing import List

import torch
import torch.nn as nn


class MLP(nn.Module):
    """Fully-connected MLP with BatchNorm, activation, and Dropout after each hidden layer.

    Args:
        input_size: Number of input features (e.g. 784 for flattened MNIST).
        hidden_sizes: List of hidden layer widths.
        num_classes: Number of output classes.
        dropout: Dropout probability applied after each hidden layer.
        activation: Activation function to use; either "relu" or "gelu".
        use_bn: Whether to include BatchNorm1d after each linear layer.
    """

    def __init__(
        self,
        input_size: int,
        hidden_sizes: List[int],
        num_classes: int,
        dropout: float = 0.3,
        activation: str = "relu",
        use_bn: bool = True,
    ) -> None:
        super().__init__()
        act_cls = nn.GELU if activation == "gelu" else nn.ReLU

        self.hidden = nn.ModuleList()
        in_dim = input_size
        for h in hidden_sizes:
            block: List[nn.Module] = [nn.Linear(in_dim, h)]
            if use_bn:
                block.append(nn.BatchNorm1d(h))
            block += [act_cls(), nn.Dropout(dropout)]
            self.hidden.append(nn.Sequential(*block))
            in_dim = h

        self.flatten = nn.Flatten()
        self.classifier = nn.Linear(in_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Flatten input and pass through the network.

        Args:
            x: Input tensor of shape (B, C, H, W) or (B, input_size).

        Returns:
            Logits tensor of shape (B, num_classes).
        """
        x = self.flatten(x)
        for block in self.hidden:
            x = block(x)
        return self.classifier(x)
