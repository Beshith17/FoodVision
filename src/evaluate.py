"""Evaluate a saved FoodVision model and write fresh, reproducible reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .config import DEFAULT_CONFIG, ProjectConfig
from .data import load_datasets, validate_dataset
from .predict import load_manifest, load_model, validate_model_manifest


def evaluate(config: ProjectConfig) -> dict[str, float]:
    """Evaluate once over the complete test set and save metrics/visual artifacts."""
    import matplotlib.pyplot as plt
    from sklearn.metrics import (
        ConfusionMatrixDisplay,
        accuracy_score,
        classification_report,
        confusion_matrix,
        top_k_accuracy_score,
    )

    class_names = validate_dataset(config)
    manifest = load_manifest(config.manifest_path)
    if class_names != manifest.class_names:
        raise ValueError("Dataset class order differs from the saved model manifest.")
    model = load_model(config.model_path)
    validate_model_manifest(model, manifest)
    _, _, test_ds, _ = load_datasets(config)

    probabilities = np.asarray(model.predict(test_ds, verbose=1))
    labels = np.concatenate([batch_labels.numpy() for _, batch_labels in test_ds])
    predictions = probabilities.argmax(axis=1)
    metrics = {
        "top_1_accuracy": float(accuracy_score(labels, predictions)),
        "top_5_accuracy": float(top_k_accuracy_score(labels, probabilities, k=5, labels=np.arange(len(class_names)))),
        "test_examples": int(len(labels)),
    }

    config.reports_dir.mkdir(parents=True, exist_ok=True)
    (config.reports_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    report = classification_report(labels, predictions, target_names=class_names, output_dict=True, zero_division=0)
    (config.reports_dir / "classification_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    figure, axis = plt.subplots(figsize=(20, 20))
    ConfusionMatrixDisplay(confusion_matrix(labels, predictions), display_labels=class_names).plot(
        ax=axis, xticks_rotation="vertical", colorbar=False, include_values=False
    )
    figure.tight_layout()
    figure.savefig(config.reports_dir / "confusion_matrix.png", dpi=180)
    plt.close(figure)
    _save_sample_predictions(test_ds, probabilities, class_names, config.reports_dir / "sample_predictions.png")
    return metrics


def _save_sample_predictions(test_ds, probabilities: np.ndarray, class_names: list[str], output_path: Path) -> None:
    """Save a deterministic grid of test images annotated with model predictions."""
    import matplotlib.pyplot as plt
    images = np.concatenate([batch_images.numpy() for batch_images, _ in test_ds])[:12]
    labels = np.concatenate([batch_labels.numpy() for _, batch_labels in test_ds])[:12]
    figure, axes = plt.subplots(3, 4, figsize=(14, 10))
    for index, axis in enumerate(axes.flat):
        predicted = int(probabilities[index].argmax())
        correct = predicted == labels[index]
        axis.imshow(images[index].astype("uint8"))
        axis.set_title(f"actual: {class_names[labels[index]]}\npred: {class_names[predicted]} ({probabilities[index, predicted]:.1%})",
                       color="green" if correct else "red", fontsize=8)
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_CONFIG.data_dir)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_CONFIG.model_path)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_CONFIG.reports_dir)
    args = parser.parse_args()
    config = ProjectConfig(data_dir=args.data_dir, model_path=args.model_path,
                           manifest_path=args.model_path.with_suffix(".manifest.json"), reports_dir=args.reports_dir)
    metrics = evaluate(config)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
