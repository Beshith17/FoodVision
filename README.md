# FoodVision

FoodVision is an image-classification project that predicts one of 101 food categories from an uploaded image. It uses TensorFlow/Keras, EfficientNetB0, and transfer learning. The repository turns a Food-101 learning experiment into a small, explainable software project with training, evaluation, inference, tests, and a Streamlit interface.

## Status

The default experiment is designed for the Food-101 101-class, 10%-training subset. Its existing 7,575-image `train/` split is reproducibly divided into 6,060 training and 1,515 validation images with seed 42. The separate 25,250-image `test/` split is reserved exclusively for final evaluation. No trained model or accuracy is committed to this repository.

## Features

- EfficientNetB0 feature extraction and optional fine-tuning
- Reproducible directory-based data loading and augmentation
- Checkpointing, early stopping, learning-rate reduction, and TensorBoard logs
- Saved Keras model plus a class-label manifest
- Top-1/top-5 evaluation, classification report, confusion matrix, and sample predictions
- Streamlit image-upload interface with invalid-input handling
- Lightweight tests without Food-101 downloads or model training

## Tech stack

Python, TensorFlow/Keras, TensorFlow Datasets (optional full-data experiment), scikit-learn, Pillow, Matplotlib, Streamlit, and pytest.

## Architecture

```text
Image → resize/RGB validation → EfficientNetB0 → global average pooling
      → 101-class softmax → top-k predictions → Streamlit UI
```

## Machine-learning pipeline

The default experiment reads Food-101 images from `data/101_food_classes_10_percent/{train,test}`. The 7,575 files under `train/` are split reproducibly by TensorFlow into 80% training (6,060 images) and 20% validation (1,515 images), using seed 42. Training, checkpoint selection, early stopping, learning-rate scheduling, and fine-tuning decisions use only these training/validation datasets. The 25,250 files under `test/` stay unshuffled and are used only by `src.evaluate` after training. Images are resized to 224×224 pixels; EfficientNetB0 performs its own input rescaling. Training augmentation uses horizontal flip, small rotation, zoom, height, and width variation. First, the ImageNet-pretrained EfficientNet backbone is frozen. Fine-tuning then unfreezes only its final layers and uses a lower learning rate.

The original full Food-101 notebook is retained in `notebooks/foodvision_experiments.ipynb` as a reference experiment. It uses TensorFlow Datasets and is intentionally optional because it requires substantially more compute and data.

## Results

No current metrics are claimed. After running `python -m src.evaluate`, generated metrics are written under `reports/` and should be copied here only with the matching model and evaluation command documented.

## Setup and run

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Place the extracted `101_food_classes_10_percent` dataset at `data/101_food_classes_10_percent`, or set `FOODVISION_DATA_DIR` to its location. The expected structure is `train/<class>/*.jpg` and `test/<class>/*.jpg`.

```bash
python -m src.train --epochs 5
python -m src.train --epochs 5 --fine-tune
python -m src.evaluate
streamlit run app/app.py
pytest
```

Training writes `models/foodvision_efficientnetb0.keras` and its adjacent manifest. These local artifacts are intentionally ignored by Git. The app only loads that saved model; it never trains at startup.

## Project structure

```text
app/        Streamlit inference UI
src/        Reusable data, model, training, evaluation, and prediction code
notebooks/  Preserved experiment/reference notebook
tests/      Fast unit tests
models/     Local model artifacts (ignored except .gitkeep)
```

## Limitations and future improvements

Predictions are limited to the Food-101 label set, and softmax confidence is not a guarantee of correctness. A future improvement would be confidence calibration and a small curated test set of real user-uploaded photos. Deployment, databases, and large-scale serving are intentionally out of scope.

## Attribution

This project builds on FoodVision exercises from Daniel Bourke's TensorFlow Deep Learning course. The original notebook is retained as a reference; reusable code here was reorganized and rewritten for this project context. Food-101 is the underlying dataset.

## Interview discussion

See [INTERVIEW_GUIDE.md](INTERVIEW_GUIDE.md) for the project narrative, implementation-specific questions, and limitations.
