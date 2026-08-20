"""Command-line training for the default Food-101 101-class, 10% experiment."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from .config import DEFAULT_CONFIG, ProjectConfig
from .data import load_datasets
from .model import build_callbacks, build_foodvision_model, compile_model, enable_fine_tuning, set_reproducible_seed
from .predict import write_manifest


LOGGER = logging.getLogger(__name__)


def train(config: ProjectConfig, feature_epochs: int, fine_tune_epochs: int = 0):
    """Train feature extraction, optionally fine-tune, then save model and manifest."""
    if feature_epochs < 1:
        raise ValueError("feature_epochs must be at least 1.")
    if fine_tune_epochs < 0:
        raise ValueError("fine_tune_epochs cannot be negative.")

    set_reproducible_seed(config.seed)
    train_ds, validation_ds, _test_ds, class_names = load_datasets(config)
    model = build_foodvision_model(len(class_names), config.image_size, augment=True)
    compile_model(model)

    checkpoint = config.model_path.with_name(f"{config.model_path.stem}.best.keras")
    callbacks = build_callbacks(checkpoint, Path("training_logs") / "feature_extraction")
    LOGGER.info("Starting feature extraction for %s epochs", feature_epochs)
    model.fit(train_ds, validation_data=validation_ds, epochs=feature_epochs, callbacks=callbacks)

    if fine_tune_epochs:
        enable_fine_tuning(model, config.fine_tune_layers)
        compile_model(model, learning_rate=1e-4)
        callbacks = build_callbacks(checkpoint, Path("training_logs") / "fine_tuning")
        LOGGER.info("Starting fine-tuning for %s epochs", fine_tune_epochs)
        model.fit(train_ds, validation_data=validation_ds, epochs=fine_tune_epochs, callbacks=callbacks)

    config.model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(config.model_path)
    write_manifest(config.manifest_path, class_names, config.image_size)
    LOGGER.info("Saved model to %s and manifest to %s", config.model_path, config.manifest_path)
    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_CONFIG.data_dir)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_CONFIG.model_path)
    parser.add_argument("--epochs", type=int, default=5, help="Feature-extraction epochs.")
    parser.add_argument("--fine-tune", action="store_true", help="Run a conservative fine-tuning stage after feature extraction.")
    parser.add_argument("--fine-tune-epochs", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    config = ProjectConfig(data_dir=args.data_dir, model_path=args.model_path,
                           manifest_path=args.model_path.with_suffix(".manifest.json"))
    train(config, feature_epochs=args.epochs, fine_tune_epochs=args.fine_tune_epochs if args.fine_tune else 0)


if __name__ == "__main__":
    main()
