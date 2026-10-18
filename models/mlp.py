"""Multi-layer perceptron model definition."""

from typing import List

import torch
import torch.nn as nn


class MLP(nn.Module):
    """MLP with BatchNorm, activation and dropout after each hidden layer."""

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
        """Return logits of shape ``(B, num_classes)``."""
        x = self.flatten(x)
        for block in self.hidden:
            x = block(x)
        return self.classifier(x)
