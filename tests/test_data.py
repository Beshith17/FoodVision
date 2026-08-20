from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from src.config import ProjectConfig
from src.data import DataValidationError, load_datasets, preprocess_image, validate_class_names


def make_png(mode="RGB") -> bytes:
    image = Image.new(mode, (12, 8), color=(20, 40, 60) if mode == "RGB" else 20)
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def test_preprocess_image_returns_rgb_float32_batch():
    result = preprocess_image(make_png(), image_size=16)
    assert result.shape == (1, 16, 16, 3)
    assert result.dtype == np.float32
    assert result.min() >= 0 and result.max() <= 255


def test_preprocess_image_converts_grayscale_to_rgb():
    assert preprocess_image(make_png("L"), image_size=10).shape == (1, 10, 10, 3)


def test_preprocess_image_rejects_invalid_bytes():
    with pytest.raises(DataValidationError, match="valid image"):
        preprocess_image(b"not an image", image_size=16)


def test_class_names_must_be_unique_and_nonempty():
    assert validate_class_names(["pizza", "sushi"]) == ["pizza", "sushi"]
    with pytest.raises(DataValidationError):
        validate_class_names(["pizza", "pizza"])


def test_loader_uses_reproducible_training_validation_split_and_untouched_test(tmp_path, monkeypatch):
    """The validation split must come from train/; test must stay separate/unshuffled."""
    for split in ("train", "test"):
        for class_name in ("pizza", "sushi"):
            (tmp_path / split / class_name).mkdir(parents=True)

    calls = []

    class FakeDataset:
        class_names = ["pizza", "sushi"]

        def prefetch(self, _):
            return self

    def image_dataset_from_directory(directory, **kwargs):
        calls.append((Path(directory), kwargs))
        return FakeDataset()

    fake_tensorflow = SimpleNamespace(
        keras=SimpleNamespace(utils=SimpleNamespace(image_dataset_from_directory=image_dataset_from_directory)),
        data=SimpleNamespace(AUTOTUNE=object()),
    )
    monkeypatch.setitem(__import__("sys").modules, "tensorflow", fake_tensorflow)
    config = ProjectConfig(data_dir=tmp_path, seed=42, validation_split=0.20)

    train_ds, validation_ds, test_ds, class_names = load_datasets(config)
    repeated_calls = []
    calls_copy = calls.copy()
    load_datasets(config)
    repeated_calls.extend(calls[len(calls_copy):])

    assert train_ds is not validation_ds
    assert test_ds is not train_ds
    assert class_names == ["pizza", "sushi"]
    train_call, validation_call, test_call = calls_copy
    assert train_call[0] == config.train_dir
    assert validation_call[0] == config.train_dir
    assert train_call[1]["subset"] == "training"
    assert validation_call[1]["subset"] == "validation"
    assert train_call[1]["validation_split"] == validation_call[1]["validation_split"] == 0.20
    assert train_call[1]["seed"] == validation_call[1]["seed"] == 42
    assert test_call[0] == config.test_dir
    assert test_call[1]["shuffle"] is False
    assert "validation_split" not in test_call[1]
    assert [(path, options["subset"], options["seed"]) for path, options in calls_copy[:2]] == [
        (path, options["subset"], options["seed"]) for path, options in repeated_calls[:2]
    ]
