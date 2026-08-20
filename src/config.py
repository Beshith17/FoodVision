"""Central, path-portable configuration for FoodVision."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class ProjectConfig:
    """Settings shared by training, evaluation, and the Streamlit application."""

    data_dir: Path = Path(os.getenv("FOODVISION_DATA_DIR", PROJECT_ROOT / "data" / "101_food_classes_10_percent"))
    model_path: Path = Path(os.getenv("FOODVISION_MODEL_PATH", PROJECT_ROOT / "models" / "foodvision_efficientnetb0.keras"))
    manifest_path: Path = Path(os.getenv("FOODVISION_MANIFEST_PATH", PROJECT_ROOT / "models" / "foodvision_efficientnetb0.manifest.json"))
    reports_dir: Path = Path(os.getenv("FOODVISION_REPORTS_DIR", PROJECT_ROOT / "reports"))
    image_size: int = 224
    batch_size: int = 32
    seed: int = 42
    validation_split: float = 0.20
    fine_tune_layers: int = 5

    @property
    def train_dir(self) -> Path:
        return self.data_dir / "train"

    @property
    def test_dir(self) -> Path:
        return self.data_dir / "test"


DEFAULT_CONFIG = ProjectConfig()
