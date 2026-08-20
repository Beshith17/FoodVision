import pytest

from src.model import build_foodvision_model, enable_fine_tuning


class FakeLayer:
    def __init__(self, name):
        self.name = name
        self.trainable = False


class FakeBackbone(FakeLayer):
    def __init__(self):
        super().__init__("efficientnetb0")
        self.layers = [FakeLayer(f"layer_{index}") for index in range(6)]


class FakeModel:
    def __init__(self):
        self.backbone = FakeBackbone()
        self.layers = [FakeLayer("input"), self.backbone]


def test_model_requires_at_least_two_classes_without_tensorflow():
    with pytest.raises(ValueError, match="at least two"):
        build_foodvision_model(num_classes=1)


def test_enable_fine_tuning_only_unfreezes_tail_layers():
    model = FakeModel()
    enable_fine_tuning(model, fine_tune_layers=2)
    assert model.backbone.trainable is True
    assert [layer.trainable for layer in model.backbone.layers] == [False, False, False, False, True, True]


def test_enable_fine_tuning_rejects_invalid_layer_count():
    with pytest.raises(ValueError, match="at least 1"):
        enable_fine_tuning(FakeModel(), fine_tune_layers=0)
