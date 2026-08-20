"""Streamlit interface for saved FoodVision model inference."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_CONFIG
from src.data import DataValidationError
from src.predict import ModelArtifactError, load_manifest, load_model, predict_top_k, validate_model_manifest


@st.cache_resource(show_spinner="Loading saved FoodVision model...")
def get_predictor(model_path: str, manifest_path: str):
    """Cache the saved model for the process lifetime; this function never trains."""
    manifest = load_manifest(Path(manifest_path))
    model = load_model(Path(model_path))
    validate_model_manifest(model, manifest)
    return model, manifest


def main() -> None:
    st.set_page_config(page_title="FoodVision", page_icon="🍽️")
    st.title("FoodVision")
    st.caption("Upload a food image to classify it with a saved EfficientNetB0 model.")
    try:
        model, manifest = get_predictor(str(DEFAULT_CONFIG.model_path), str(DEFAULT_CONFIG.manifest_path))
    except ModelArtifactError as error:
        st.error(str(error))
        st.info("Train a model with `python -m src.train --epochs 5` before starting the app.")
        return

    upload = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "webp"])
    if upload is None:
        return
    image_bytes = upload.getvalue()
    st.image(image_bytes, caption="Uploaded image", use_container_width=True)
    try:
        predictions = predict_top_k(model, manifest, image_bytes, k=min(5, len(manifest.class_names)))
    except (DataValidationError, ModelArtifactError, ValueError) as error:
        st.error(f"Could not classify this upload: {error}")
        return

    best = predictions[0]
    st.subheader(f"Prediction: {best['class_name'].replace('_', ' ').title()}")
    st.metric("Confidence", f"{best['confidence']:.1%}")
    st.subheader("Top predictions")
    st.table([
        {"Food class": item["class_name"].replace("_", " ").title(), "Confidence": f"{item['confidence']:.1%}"}
        for item in predictions
    ])


if __name__ == "__main__":
    main()
