"""Model construction."""

from typing import Any

from models.mlp import MLP


def build_model(model_params: Any) -> MLP:
    """Build the MLP described by an ``MLPParams``."""
    return MLP(
        input_size=model_params.input_size,
        hidden_sizes=model_params.hidden_sizes,
        num_classes=model_params.num_classes,
        dropout=model_params.dropout,
        activation=model_params.activation,
        use_bn=model_params.use_bn,
    )
