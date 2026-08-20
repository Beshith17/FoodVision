from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from src.predict import ModelArtifactError, load_manifest, predict_top_k, validate_model_manifest, write_manifest


class FakeModel:
    input_shape = (None, 8, 8, 3)
    output_shape = (None, 3)

    def predict(self, batch, verbose=0):
        assert batch.shape == (1, 8, 8, 3)
        return np.array([[0.1, 0.7, 0.2]], dtype=np.float32)


def image_bytes() -> bytes:
    output = BytesIO()
    Image.new("RGB", (4, 4), color="red").save(output, format="PNG")
    return output.getvalue()


def test_manifest_and_top_k_prediction_round_trip(tmp_path):
    manifest_path = tmp_path / "model.manifest.json"
    write_manifest(manifest_path, ["pizza", "sushi", "waffles"], image_size=8)
    manifest = load_manifest(manifest_path)
    prediction = predict_top_k(FakeModel(), manifest, image_bytes(), k=2)
    assert prediction == [
        {"class_name": "sushi", "confidence": pytest.approx(0.7)},
        {"class_name": "waffles", "confidence": pytest.approx(0.2)},
    ]


def test_model_manifest_dimension_mismatch_is_rejected(tmp_path):
    path = tmp_path / "model.manifest.json"
    write_manifest(path, ["pizza", "sushi"], image_size=8)
    with pytest.raises(ModelArtifactError, match="output width"):
        validate_model_manifest(FakeModel(), load_manifest(path))


def test_predict_rejects_corrupt_upload(tmp_path):
    path = tmp_path / "model.manifest.json"
    write_manifest(path, ["pizza", "sushi", "waffles"], image_size=8)
    with pytest.raises(ValueError, match="valid image"):
        predict_top_k(FakeModel(), load_manifest(path), b"broken image")
