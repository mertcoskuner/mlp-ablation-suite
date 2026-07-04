"""Model architecture configuration dataclasses and builders."""

from dataclasses import dataclass, field
from typing import Any, List, Union


@dataclass
class MLPParams:
    """Hyperparameters for the MLP model architecture."""

    input_size: int = 784
    hidden_sizes: List[int] = field(default_factory=lambda: [512, 256, 128])
    num_classes: int = 10
    dropout: float = 0.3
    activation: str = "relu"
    use_bn: bool = True


def get_mlp_params(args: Any) -> MLPParams:
    """Construct MLPParams from parsed command-line arguments.

    Args:
        args: Parsed argument namespace containing input_size, hidden_sizes,
            num_classes, dropout, and activation fields.

    Returns:
        MLPParams populated with values from args.
    """
    return MLPParams(
        input_size=args.input_size,
        hidden_sizes=args.hidden_sizes,
        num_classes=args.num_classes,
        dropout=args.dropout,
        activation=args.activation,
        use_bn=args.use_bn,
    )


ModelParams = Union[MLPParams]


def get_model_params(args: Any) -> ModelParams:
    """Build and return the model parameter object for the chosen model.

    Args:
        args: Parsed argument namespace containing at least a 'model' field.

    Returns:
        A model-specific params dataclass instance.

    Raises:
        ValueError: If the model name is not recognised.
    """
    model_builders = {
        "MLP": get_mlp_params,
    }
    model_key = args.model.upper()
    if model_key not in model_builders:
        raise ValueError(
            f"Unknown model name: {args.model}. "
            f"Available models: {', '.join(model_builders.keys())}"
        )
    return model_builders[model_key](args)
