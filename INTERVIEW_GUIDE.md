# FoodVision interview guide

This guide describes the implementation in this repository. It deliberately does not claim a trained-model metric because model artifacts and fresh evaluation results are not committed.

## Project explanations

### 60 seconds

FoodVision is a food-image classifier built with TensorFlow/Keras. I used ImageNet-pretrained EfficientNetB0 as a feature extractor for the 101 Food-101 classes, then optionally fine-tuned its last five backbone layers at a lower learning rate. I moved the original notebook workflow into separate data, model, training, evaluation, and prediction modules. A saved model is paired with a manifest containing its exact class order and image size, which prevents a common inference bug where output indices map to the wrong labels. The Streamlit app validates uploads, loads the saved model once, and displays the predicted class, confidence, and top five choices.

### 2 minutes

The default experiment uses the practical Food-101 101-class, 10%-training subset. TensorFlow reproducibly splits the 7,575 images in `train/` into 6,060 fitting images and 1,515 validation images using seed 42. Checkpoints, early stopping, learning-rate scheduling, and fine-tuning decisions observe validation only. The separate 25,250-image `test/` split remains unshuffled and is used only by the final evaluator. The data module validates that both directory splits have identical sorted labels, then loads 224×224 images in batches with prefetching. EfficientNetB0 already includes the required rescaling, so the inference pipeline supplies RGB float32 pixels in the 0–255 range rather than applying inconsistent extra normalization.

The model is EfficientNetB0 without its ImageNet classifier, followed by global average pooling and a 101-output softmax layer. In feature extraction the backbone is frozen; optional fine-tuning unfreezes only the final five layers and recompiles with Adam at `1e-4`. Checkpoints, early stopping, learning-rate reduction, and TensorBoard are included. Evaluation writes newly calculated top-1/top-5 accuracy, a classification report, confusion matrix, and sample predictions. No result is asserted until that command is run. For serving, `predict.py` validates the model output width against the saved labels and validates uploads before prediction. The Streamlit UI only loads a model and never trains.

## Architecture and ML questions

1. **Why EfficientNetB0?** It is a compact pretrained image model with a strong accuracy/compute trade-off. It fits this undergraduate project without claiming a custom architecture.
2. **Why transfer learning?** Food-101 is sizable, but starting from ImageNet features reduces training time and data requirements compared with training a CNN from scratch.
3. **Feature extraction vs. fine-tuning?** Feature extraction freezes the whole backbone and trains the new classifier. This project then optionally unfreezes only the last five EfficientNet layers at a lower learning rate to adapt high-level features conservatively.
4. **Why 224×224?** It is EfficientNetB0's configured input shape in this project and keeps training/inference consistent.
5. **Why not divide pixels by 255?** Keras EfficientNetB0 includes its own rescaling layer. Applying another rescaling would change the pretrained model's expected input distribution.
6. **What augmentation is used?** Horizontal flip, rotation, zoom, height, and width variation, applied by Keras augmentation layers only during training.
7. **How do you reduce overfitting?** Pretraining, augmentation, validation monitoring, EarlyStopping, a best-model checkpoint, and lower-rate fine-tuning all help. They do not guarantee no overfitting.
8. **Loss and optimizer?** Sparse categorical cross-entropy matches integer directory labels; Adam is used at `1e-3` initially and `1e-4` during fine-tuning.
9. **What do callbacks do?** ModelCheckpoint saves the lowest-validation-loss model, EarlyStopping restores the best observed validation weights, ReduceLROnPlateau reduces LR after stalled validation loss, and TensorBoard records training curves. None observes the held-out test split.
10. **Top-1 vs. top-5?** Top-1 requires the highest-probability class to be correct. Top-5 gives credit when the correct label appears among the five highest probabilities.

## Engineering and application questions

11. **How is reproducibility handled?** `set_random_seed` uses the configured seed and the data loader uses that seed for training shuffle. Hardware kernels can still introduce small variation.
12. **How are model saving/loading handled?** Training saves a `.keras` model and a JSON manifest. The app and evaluator load both and validate model input/output shapes before use.
13. **Why is the manifest important?** Softmax index 17 has no meaning by itself. The manifest preserves the exact training label order, image size, and preprocessing expectation.
14. **What is the inference pipeline?** Pillow validates and converts the upload to RGB, resizes it, returns a `(1, 224, 224, 3)` float32 batch, invokes `model.predict`, then sorts probabilities for top-k results.
15. **How are invalid uploads handled?** Corrupt or unsupported image data raises `DataValidationError`; the app catches it and shows a clear message rather than crashing.
16. **What happens if the model is missing?** `load_model` raises `ModelArtifactError`; the app tells the user to train first or configure `FOODVISION_MODEL_PATH`.
17. **Does the app retrain?** No. Its cached resource function only loads and validates a saved model.
18. **How would you improve latency?** Keep the current model cached, reduce input/model size only after measuring accuracy trade-offs, batch server requests if applicable, or consider a measured TensorFlow Lite conversion.
19. **How would you scale it?** Put the same validated inference service behind a stateless API, store model versions in artifact storage, add request limits/monitoring, and load-test it. Those steps are not implemented here.
20. **Would you add a database?** Not for the current classifier. A database becomes useful only for an explicit product need such as user accounts or opt-in feedback history.
21. **Security considerations?** Restrict upload types and sizes at deployment, treat every upload as untrusted, avoid executing user files, do not store uploads by default, and keep secrets out of the repository.

## Evaluation questions

22. **Which metrics exist?** The evaluation command calculates fresh top-1 and top-5 accuracy, a per-class classification report, a confusion matrix, and a deterministic sample-prediction image.
23. **Why no accuracy is in the README?** The old notebook has historic outputs, but this project does not present them as fresh reproducible results. The evaluation command must be run against the saved model.
24. **Why does evaluation check labels again?** A model may load successfully but still be paired with a reordered dataset. Comparing dataset labels to the manifest prevents silently reporting meaningless metrics.

## Limitations, challenges, and follow-ups

25. **Biggest limitation?** The classifier only recognizes Food-101 labels, and softmax confidence can be overconfident on images outside that distribution.
26. **Biggest technical challenge?** Keeping training and inference preprocessing plus label order consistent. The manifest and shared preprocessing module address this directly.
27. **What would you improve next?** Evaluate a freshly trained model, inspect class-level errors, add confidence calibration if justified, and test on representative user photos.

Likely follow-ups: explain why sparse labels match the loader, show where the backbone is frozen/unfrozen, explain `prefetch`, and distinguish the reproducible training-derived validation split from the untouched final test split.

Difficult checks: What exact input range does EfficientNet receive? Why can a wrong label order invalidate an app with no exception? Which final five layers are trainable? Why is a high softmax score not proof of correctness? Be ready to point to `src/data.py`, `src/model.py`, and `src/predict.py` while answering.
