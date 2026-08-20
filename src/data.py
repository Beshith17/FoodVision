"""Food-101 data validation, loading, and image preprocessing."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import BinaryIO, Sequence

import numpy as np
from PIL import Image, UnidentifiedImageError

from .config import ProjectConfig


class DataValidationError(ValueError):
    """Raised when the dataset or an input image does not meet project assumptions."""


def list_class_names(directory: Path) -> list[str]:
    """Return sorted class directory names, validating a directory-based dataset split."""
    if not directory.is_dir():
        raise DataValidationError(f"Dataset split does not exist: {directory}")
    class_names = sorted(item.name for item in directory.iterdir() if item.is_dir())
    if not class_names:
        raise DataValidationError(f"No class directories found in: {directory}")
    return class_names


def validate_dataset(config: ProjectConfig) -> list[str]:
    """Ensure train/test splits exist and use exactly the same sorted labels."""
    train_classes = list_class_names(config.train_dir)
    test_classes = list_class_names(config.test_dir)
    if train_classes != test_classes:
        raise DataValidationError(
            "Train and test class directories differ. Both splits must use the same labels."
        )
    return train_classes


def build_augmentation():
    """Create augmentation layers used only while the model is training."""
    import tensorflow as tf

    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.2),
            tf.keras.layers.RandomZoom(0.2),
            tf.keras.layers.RandomHeight(0.2),
            tf.keras.layers.RandomWidth(0.2),
        ],
        name="data_augmentation",
    )


def load_datasets(config: ProjectConfig):
    """Load reproducible train/validation data plus an untouched test dataset.

    EfficientNetB0 includes its own rescaling layer, so tensors intentionally stay
    in the 0-255 range after TensorFlow decodes and resizes them. The validation
    split is made only from ``train_dir`` using ``config.seed``. ``test_dir`` is
    never passed to training and remains unshuffled for final evaluation.
    """
    import tensorflow as tf

    class_names = validate_dataset(config)
    if not 0 < config.validation_split < 1:
        raise DataValidationError("validation_split must be between 0 and 1.")
    common = {
        "labels": "inferred",
        "label_mode": "int",
        "image_size": (config.image_size, config.image_size),
        "batch_size": config.batch_size,
    }
    train_ds = tf.keras.utils.image_dataset_from_directory(
        config.train_dir,
        validation_split=config.validation_split,
        subset="training",
        shuffle=True,
        seed=config.seed,
        **common,
    )
    validation_ds = tf.keras.utils.image_dataset_from_directory(
        config.train_dir,
        validation_split=config.validation_split,
        subset="validation",
        shuffle=True,
        seed=config.seed,
        **common,
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        config.test_dir, shuffle=False, **common
    )
    if (
        list(train_ds.class_names) != class_names
        or list(validation_ds.class_names) != class_names
        or list(test_ds.class_names) != class_names
    ):
        raise DataValidationError("TensorFlow's inferred label order differs from directory order.")

    autotune = tf.data.AUTOTUNE
    return (
        train_ds.prefetch(autotune),
        validation_ds.prefetch(autotune),
        test_ds.prefetch(autotune),
        class_names,
    )


def preprocess_image(source: bytes | BinaryIO | str | Path, image_size: int) -> np.ndarray:
    """Validate an image and return an RGB float32 batch with raw EfficientNet pixels.

    The returned shape is ``(1, image_size, image_size, 3)``. Pillow is used so
    corrupt files and unsupported uploads raise a clear project-level exception.
    """
    try:
        if isinstance(source, (str, Path)):
            image = Image.open(source)
        elif isinstance(source, bytes):
            image = Image.open(BytesIO(source))
        else:
            image = Image.open(source)
        image.load()
        image = image.convert("RGB").resize((image_size, image_size))
    except (UnidentifiedImageError, OSError, ValueError, TypeError) as error:
        raise DataValidationError("Upload a valid image file (for example JPG, PNG, or WEBP).") from error

    pixels = np.asarray(image, dtype=np.float32)
    if pixels.shape != (image_size, image_size, 3):
        raise DataValidationError("Image preprocessing did not produce the expected RGB shape.")
    return np.expand_dims(pixels, axis=0)


def validate_class_names(class_names: Sequence[str]) -> list[str]:
    """Validate labels before persisting them beside a trained model."""
    labels = list(class_names)
    if not labels or any(not isinstance(label, str) or not label.strip() for label in labels):
        raise DataValidationError("Class names must be a non-empty sequence of non-empty strings.")
    if len(labels) != len(set(labels)):
        raise DataValidationError("Class names must be unique.")
    return labels
