"""Saved-model manifest handling and safe image prediction."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

from .data import DataValidationError, preprocess_image, validate_class_names


class ModelArtifactError(RuntimeError):
    """Raised when a saved model and its manifest are missing or incompatible."""


@dataclass(frozen=True)
class ModelManifest:
    """Metadata needed to use a saved classifier safely outside training."""

    class_names: list[str]
    image_size: int
    architecture: str = "EfficientNetB0"
    preprocessing: str = "RGB resize; raw 0-255 float32 pixels; EfficientNetB0 built-in rescaling"


def write_manifest(path: Path, class_names: list[str], image_size: int) -> None:
    """Persist label order and preprocessing assumptions next to a model artifact."""
    if image_size < 1:
        raise ValueError("image_size must be positive.")
    manifest = ModelManifest(class_names=validate_class_names(class_names), image_size=image_size)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(manifest), indent=2) + "\n", encoding="utf-8")


def load_manifest(path: Path) -> ModelManifest:
    """Load and validate model metadata without loading TensorFlow."""
    if not path.is_file():
        raise ModelArtifactError(f"Model manifest was not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        manifest = ModelManifest(**payload)
        manifest = ModelManifest(
            class_names=validate_class_names(manifest.class_names),
            image_size=int(manifest.image_size),
            architecture=manifest.architecture,
            preprocessing=manifest.preprocessing,
        )
    except (json.JSONDecodeError, TypeError, ValueError, DataValidationError) as error:
        raise ModelArtifactError(f"Model manifest is invalid: {path}") from error
    if manifest.image_size < 1:
        raise ModelArtifactError("Model manifest image_size must be positive.")
    return manifest


def load_model(model_path: Path):
    """Load a saved Keras model only when inference or evaluation requests it."""
    if not model_path.is_file():
        raise ModelArtifactError(
            f"Trained model was not found: {model_path}. Train the model first or set FOODVISION_MODEL_PATH."
        )
    import tensorflow as tf

    return tf.keras.models.load_model(model_path, compile=False)


def validate_model_manifest(model: Any, manifest: ModelManifest) -> None:
    """Ensure output width and image input shape agree with saved metadata."""
    output_shape = tuple(model.output_shape)
    input_shape = tuple(model.input_shape)
    if len(output_shape) != 2 or output_shape[-1] != len(manifest.class_names):
        raise ModelArtifactError(
            "Model output width does not match the number of manifest class names."
        )
    if len(input_shape) != 4 or input_shape[-1] != 3 or input_shape[1:3] != (manifest.image_size, manifest.image_size):
        raise ModelArtifactError("Model input shape does not match manifest image_size/RGB requirements.")


def predict_top_k(model: Any, manifest: ModelManifest, source: bytes | BinaryIO | str | Path, k: int = 5) -> list[dict[str, float | str]]:
    """Return descending class/confidence predictions for a validated upload."""
    validate_model_manifest(model, manifest)
    if not 1 <= k <= len(manifest.class_names):
        raise ValueError(f"k must be between 1 and {len(manifest.class_names)}.")
    batch = preprocess_image(source, manifest.image_size)
    probabilities = np.asarray(model.predict(batch, verbose=0), dtype=np.float32)
    expected_shape = (1, len(manifest.class_names))
    if probabilities.shape != expected_shape:
        raise ModelArtifactError(f"Model prediction shape {probabilities.shape} does not match {expected_shape}.")
    indices = np.argsort(probabilities[0])[-k:][::-1]
    return [
        {"class_name": manifest.class_names[int(index)], "confidence": float(probabilities[0, index])}
        for index in indices
    ]
