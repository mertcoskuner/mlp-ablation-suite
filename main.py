"""Entry point for the MLP classifier training and evaluation pipeline."""

import json
import os

from parameters import arg_parser
from helper import build_model, set_seed
from params.data_params import get_data_params
from params.model_params import get_model_params
from params.model_training_params import get_model_training_params
from train import run_training
from test import run_test


def main() -> None:
    """Parse arguments, build configs, then run training and/or evaluation."""
    args = arg_parser()
    set_seed(args.seed)
    data_config     = get_data_params(args)
    model_config    = get_model_params(args)
    training_config = get_model_training_params(args)
    model           = build_model(model_config)

    result = {}

    if args.mode in ("train", "both"):
        history = run_training(model, training_config, data_config)
        result.update(history)

    if args.mode in ("test", "both"):
        test_acc = run_test(model, training_config, data_config, model_config)
        result["test_acc"] = test_acc

    # Save results JSON alongside the model checkpoint for visualize.py.
    if result and training_config.save_path:
        json_path = os.path.splitext(training_config.save_path)[0] + ".json"
        os.makedirs(os.path.dirname(json_path) or ".", exist_ok=True)
        with open(json_path, "w") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
