"""EfficientNetB0 transfer-learning model construction and training helpers."""

from __future__ import annotations

from pathlib import Path

from .data import build_augmentation


def set_reproducible_seed(seed: int) -> None:
    """Set TensorFlow/Keras random seeds for repeatable local experiments."""
    import tensorflow as tf

    tf.keras.utils.set_random_seed(seed)


def build_foodvision_model(num_classes: int, image_size: int = 224, augment: bool = True):
    """Build the existing EfficientNetB0 feature-extraction architecture.

    The backbone is initialized with ImageNet weights and frozen. EfficientNetB0
    contains its own rescaling layer, so inputs must be float pixel values in 0-255.
    """
    if num_classes < 2:
        raise ValueError("FoodVision requires at least two output classes.")
    import tensorflow as tf

    backbone = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=(image_size, image_size, 3),
    )
    backbone.trainable = False
    inputs = tf.keras.layers.Input(shape=(image_size, image_size, 3), name="input_image")
    x = build_augmentation()(inputs) if augment else inputs
    x = backbone(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pooling")(x)
    logits = tf.keras.layers.Dense(num_classes, name="classifier")(x)
    outputs = tf.keras.layers.Activation("softmax", dtype="float32", name="predictions")(logits)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name="foodvision_efficientnetb0")


def compile_model(model, learning_rate: float = 1e-3) -> None:
    """Compile a FoodVision classifier with sparse labels and Adam."""
    import tensorflow as tf

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy", tf.keras.metrics.SparseTopKCategoricalAccuracy(k=5, name="top_5_accuracy")],
    )


def enable_fine_tuning(model, fine_tune_layers: int = 5) -> None:
    """Unfreeze only the final EfficientNetB0 layers for conservative fine-tuning."""
    if fine_tune_layers < 1:
        raise ValueError("fine_tune_layers must be at least 1.")
    backbone = next((layer for layer in model.layers if layer.name.startswith("efficientnet")), None)
    if backbone is None:
        raise ValueError("The supplied model does not contain an EfficientNet backbone.")
    backbone.trainable = True
    for layer in backbone.layers[:-fine_tune_layers]:
        layer.trainable = False
    for layer in backbone.layers[-fine_tune_layers:]:
        layer.trainable = True


def build_callbacks(checkpoint_path: Path, log_dir: Path):
    """Create practical callbacks for checkpointing and stopping training."""
    import tensorflow as tf

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path), monitor="val_loss", save_best_only=True, verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=2, min_lr=1e-7),
        tf.keras.callbacks.TensorBoard(log_dir=str(log_dir)),
    ]
