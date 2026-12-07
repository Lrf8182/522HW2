"""DSCI 552 final project: transfer learning for seven-scene classification.

The backbone of each network stays frozen. Its penultimate representation
(the layer that originally fed the 1,000-way ImageNet classifier) is the
feature vector. A new head is trained on this dataset:

    Dense(256, ReLU, L2) -> BatchNormalization -> Dropout(0.2) -> Dense(7, softmax, L2)

Keras does not ship a ResNet-100. The published residual depths nearest to
that request are 50, 101, and 152, so ResNet-101 fills the ResNet-100 slot.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

os.environ["KERAS_BACKEND"] = "torch"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import cv2
import keras
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageFile, ImageOps
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

ImageFile.LOAD_TRUNCATED_IMAGES = True

ROOT = Path(__file__).resolve().parent
TRAIN_DIR = ROOT / "seg_train" / "seg_train"
TEST_DIR = ROOT / "seg_test" / "seg_test"
CACHE_DIR = ROOT / "cache"
RESULT_DIR = ROOT / "results"
FIGURE_DIR = ROOT / "figures"

SEED = 42
IMAGE_SIZE = 256
CROP_SIZE = 224
VAL_FRACTION = 0.20
HEAD_UNITS = 256
L2_STRENGTH = 1e-3
DROPOUT = 0.20
LEARNING_RATE = 1e-3
BATCH_SIZE = 16
EPOCHS = 50
EARLY_STOP_PATIENCE = 8
EARLY_STOP_START = 20
CACHE_VERSION = 1

MODEL_SPECS = {
    "ResNet50": ("ResNet50", "caffe"),
    "ResNet101": ("ResNet101", "caffe"),
    "EfficientNetB0": ("EfficientNetB0", "efficientnet"),
    "VGG16": ("VGG16", "caffe"),
}


def log(message: str) -> None:
    print(message, flush=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    with (RESULT_DIR / "train.log").open("a", encoding="utf-8") as handle:
        handle.write(message + "\n")


def set_seeds(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    keras.utils.set_random_seed(seed)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")


def index_split(split_dir: Path) -> tuple[list[str], list[tuple[Path, int, int, int]]]:
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Missing image directory: {split_dir}")
    classes = sorted(path.name for path in split_dir.iterdir() if path.is_dir())
    if len(classes) != 7:
        raise RuntimeError(f"Expected 7 scene folders in {split_dir}, found {classes}")
    items: list[tuple[Path, int, int, int]] = []
    for label, name in enumerate(classes):
        paths = sorted(
            path
            for path in (split_dir / name).iterdir()
            if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        for path in paths:
            with Image.open(path) as image:
                width, height = image.size
            items.append((path, label, width, height))
    return classes, items


def square_pad_resize(path: Path, size: int = IMAGE_SIZE) -> np.ndarray:
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        width, height = image.size
        side = max(width, height)
        if width == height == size:
            return np.asarray(image, dtype=np.uint8)
        canvas = Image.new("RGB", (side, side), (0, 0, 0))
        canvas.paste(image, ((side - width) // 2, (side - height) // 2))
        if side != size:
            canvas = canvas.resize((size, size), Image.BILINEAR)
        return np.asarray(canvas, dtype=np.uint8)


def load_images(items: list[tuple[Path, int, int, int]], cache_stem: str) -> tuple[np.ndarray, np.ndarray]:
    images_path = CACHE_DIR / f"{cache_stem}_x.npy"
    labels_path = CACHE_DIR / f"{cache_stem}_y.npy"
    meta_path = CACHE_DIR / f"{cache_stem}_meta.json"
    expected = {
        "version": CACHE_VERSION,
        "count": len(items),
        "size": IMAGE_SIZE,
    }
    if images_path.exists() and labels_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta == expected:
            log(f"Loading cached {cache_stem} arrays ({len(items)} images)")
            return np.load(images_path), np.load(labels_path)

    log(f"Reading and resizing {len(items)} {cache_stem} images to {IMAGE_SIZE}x{IMAGE_SIZE}")
    images = np.empty((len(items), IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    labels = np.empty(len(items), dtype=np.int64)
    started = time.perf_counter()
    for index, (path, label, _width, _height) in enumerate(items):
        images[index] = square_pad_resize(path)
        labels[index] = label
        if (index + 1) % 1000 == 0 or index + 1 == len(items):
            log(f"  {cache_stem}: {index + 1}/{len(items)}")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(images_path, images)
    np.save(labels_path, labels)
    meta_path.write_text(json.dumps(expected), encoding="utf-8")
    log(f"  cached {cache_stem} in {time.perf_counter() - started:.1f}s")
    return images, labels


def stratified_indices(labels: np.ndarray, fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    for class_id in range(int(labels.max()) + 1):
        members = np.flatnonzero(labels == class_id)
        rng.shuffle(members)
        n_val = int(round(fraction * len(members)))
        n_val = min(max(n_val, 1), len(members) - 1)
        val_parts.append(np.sort(members[:n_val]))
        train_parts.append(np.sort(members[n_val:]))
    return np.sort(np.concatenate(train_parts)), np.sort(np.concatenate(val_parts))


def one_hot(labels: np.ndarray, n_classes: int) -> np.ndarray:
    encoded = np.zeros((len(labels), n_classes), dtype=np.float32)
    encoded[np.arange(len(labels)), labels] = 1.0
    return encoded


def size_histogram(items: list[tuple[Path, int, int, int]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for _path, _label, width, height in items:
        key = f"{width}x{height}"
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))


def prepare_data() -> dict:
    classes, train_items = index_split(TRAIN_DIR)
    _same_classes, test_items = index_split(TEST_DIR)
    train_x_all, train_y_all = load_images(train_items, "train")
    test_x, test_y = load_images(test_items, "test")
    train_index, val_index = stratified_indices(train_y_all, VAL_FRACTION, SEED)
    n_classes = len(classes)
    data = {
        "classes": classes,
        "train_x": train_x_all[train_index],
        "train_y": one_hot(train_y_all[train_index], n_classes),
        "train_labels": train_y_all[train_index],
        "val_x": train_x_all[val_index],
        "val_y": one_hot(train_y_all[val_index], n_classes),
        "val_labels": train_y_all[val_index],
        "test_x": test_x,
        "test_y": one_hot(test_y, n_classes),
        "test_labels": test_y,
        "train_items": train_items,
        "test_items": test_items,
    }
    del train_x_all
    gc.collect()
    counts = {
        "classes": classes,
        "train": np.bincount(data["train_labels"], minlength=n_classes).tolist(),
        "val": np.bincount(data["val_labels"], minlength=n_classes).tolist(),
        "test": np.bincount(data["test_labels"], minlength=n_classes).tolist(),
        "train_size_histogram": size_histogram(train_items),
        "test_size_histogram": size_histogram(test_items),
        "train_nonsquare": sum(w != h for _p, _y, w, h in train_items),
        "test_nonsquare": sum(w != h for _p, _y, w, h in test_items),
        "val_fraction": VAL_FRACTION,
        "seed": SEED,
    }
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    (RESULT_DIR / "split_counts.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    log("Class counts (train / val / test), val is 20% of each training class:")
    for name, tr, va, te in zip(classes, counts["train"], counts["val"], counts["test"]):
        log(f"  {name:10s}  {tr:5d}  {va:4d}  {te:4d}")
    return data


def augment_image(image: np.ndarray, rng: np.random.Generator, training: bool) -> np.ndarray:
    """Crop, zoom, rotate, flip, contrast, and translate one 256x256 image to 224x224."""
    canvas = np.ascontiguousarray(image, dtype=np.float32)
    height, width = canvas.shape[:2]
    if training:
        if rng.random() < 0.5:
            canvas = np.ascontiguousarray(canvas[:, ::-1, :])
        angle = float(rng.uniform(-30.0, 30.0))
        scale = float(rng.uniform(0.8, 1.2))
        shift_x = float(rng.uniform(-0.10, 0.10) * width)
        shift_y = float(rng.uniform(-0.10, 0.10) * height)
        matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, scale)
        matrix[0, 2] += shift_x
        matrix[1, 2] += shift_y
        canvas = cv2.warpAffine(
            canvas,
            matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        factor = float(rng.uniform(0.8, 1.2))
        mean = canvas.mean(axis=(0, 1), keepdims=True)
        canvas = np.clip((canvas - mean) * factor + mean, 0.0, 255.0)
        top = int(rng.integers(0, height - CROP_SIZE + 1))
        left = int(rng.integers(0, width - CROP_SIZE + 1))
    else:
        top = (height - CROP_SIZE) // 2
        left = (width - CROP_SIZE) // 2
    return canvas[top : top + CROP_SIZE, left : left + CROP_SIZE]


class NumpyBatches(keras.utils.PyDataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray, batch_size: int, training: bool, seed: int):
        super().__init__(workers=1, use_multiprocessing=False, max_queue_size=2)
        self.images = images
        self.labels = labels
        self.batch_size = batch_size
        self.training = training
        self.seed = seed
        self.epoch = 0
        self.indices = np.arange(len(images))
        self.on_epoch_end()

    def __len__(self) -> int:
        return int(np.ceil(len(self.images) / self.batch_size))

    def on_epoch_end(self) -> None:
        self.epoch += 1
        if self.training:
            np.random.default_rng(self.seed + self.epoch).shuffle(self.indices)

    def __getitem__(self, index: int):
        chosen = self.indices[index * self.batch_size : (index + 1) * self.batch_size]
        rng = np.random.default_rng(self.seed + self.epoch * 100003 + int(index))
        batch = np.stack([augment_image(self.images[i], rng, self.training) for i in chosen])
        return np.ascontiguousarray(batch, dtype=np.float32), self.labels[chosen]


@keras.saving.register_keras_serializable(package="final_project")
class ImageNetPreprocess(keras.layers.Layer):
    """Caffe BGR mean subtraction for ResNet and VGG. EfficientNet rescales internally."""

    def __init__(self, mode: str, **kwargs):
        super().__init__(**kwargs)
        self.mode = mode

    def call(self, inputs):
        images = keras.ops.cast(inputs, "float32")
        if self.mode == "efficientnet":
            return images
        if self.mode != "caffe":
            raise ValueError(self.mode)
        blue, green, red = images[..., 2], images[..., 1], images[..., 0]
        swapped = keras.ops.stack([blue, green, red], axis=-1)
        mean = keras.ops.convert_to_tensor(np.array([103.939, 116.779, 123.68], dtype=np.float32))
        return swapped - mean

    def get_config(self):
        config = super().get_config()
        config.update({"mode": self.mode})
        return config


class SceneClassifier(keras.Model):
    def __init__(self, feature_model: keras.Model, mode: str, n_classes: int, name: str):
        super().__init__(name=name)
        self.feature_model = feature_model
        self.feature_model.trainable = False
        for layer in self.feature_model.layers:
            layer.trainable = False
        self.preprocess = ImageNetPreprocess(mode)
        self.relu_fc = keras.layers.Dense(
            HEAD_UNITS,
            activation="relu",
            kernel_initializer="he_normal",
            kernel_regularizer=keras.regularizers.L2(L2_STRENGTH),
            name="relu_fc",
        )
        self.head_bn = keras.layers.BatchNormalization(name="head_bn")
        self.head_dropout = keras.layers.Dropout(DROPOUT, name="head_dropout")
        self.softmax = keras.layers.Dense(
            n_classes,
            activation="softmax",
            kernel_regularizer=keras.regularizers.L2(L2_STRENGTH),
            name="softmax",
        )

    def call(self, inputs, training=False):
        features = self.feature_model(self.preprocess(inputs), training=False)
        hidden = self.relu_fc(features)
        hidden = self.head_bn(hidden, training=training)
        hidden = self.head_dropout(hidden, training=training)
        return self.softmax(hidden)


def parameter_count(weights) -> int:
    return int(sum(int(np.prod(weight.shape)) for weight in weights))


def build_classifier(model_name: str, n_classes: int) -> SceneClassifier:
    builder_name, mode = MODEL_SPECS[model_name]
    builder = getattr(keras.applications, builder_name)
    log(f"Building {model_name} with ImageNet weights")
    backbone = builder(include_top=True, weights="imagenet")
    backbone.trainable = False
    penultimate = backbone.layers[-2].output
    features = keras.Model(backbone.inputs, penultimate, name=f"{model_name}_features")
    features.trainable = False
    model = SceneClassifier(features, mode, n_classes, name=model_name)
    dummy = np.zeros((2, CROP_SIZE, CROP_SIZE, 3), dtype=np.float32)
    _ = model(dummy, training=False)
    model.trainable = True
    model.feature_model.trainable = False
    for layer in model.feature_model.layers:
        layer.trainable = False
    feature_dim = int(features.output.shape[-1])
    trainable = parameter_count(model.trainable_weights)
    frozen = parameter_count(model.non_trainable_weights)
    log(f"  penultimate features: {feature_dim}-d from '{backbone.layers[-2].name}'")
    log(f"  trainable parameters: {trainable:,}    frozen parameters: {frozen:,}")
    if trainable > 1_200_000:
        raise RuntimeError(f"{model_name} has {trainable} trainable parameters; the backbone is not frozen.")
    if trainable <= 0:
        raise RuntimeError(f"{model_name} has no trainable head parameters.")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=[keras.metrics.CategoricalAccuracy(name="accuracy")],
    )
    summary_lines: list[str] = []
    model.summary(print_fn=summary_lines.append)
    (RESULT_DIR / f"summary_{model_name}.txt").write_text("\n".join(summary_lines), encoding="utf-8")
    return model


def assert_backbone_frozen(model: SceneClassifier, images: np.ndarray, labels: np.ndarray) -> None:
    before = [np.array(keras.ops.convert_to_numpy(weight), copy=True) for weight in model.feature_model.weights]
    model.train_on_batch(images, labels)
    changed = []
    for weight, previous in zip(model.feature_model.weights, before):
        current = np.array(keras.ops.convert_to_numpy(weight), copy=False)
        if not np.array_equal(current, previous):
            changed.append(getattr(weight, "path", weight.name))
    if changed:
        preview = ", ".join(changed[:8])
        raise RuntimeError(f"Frozen backbone changed during a training step: {preview}")
    log("  freeze check passed: backbone weights are unchanged after one optimizer step")


def class_weights(labels: np.ndarray, n_classes: int) -> dict[int, float]:
    counts = np.bincount(labels, minlength=n_classes).astype(np.float64)
    weights = counts.sum() / (n_classes * counts)
    return {class_id: float(weight) for class_id, weight in enumerate(weights)}


class KeepLowestValidationLoss(keras.callbacks.Callback):
    """Retain the epoch with the lowest validation loss, including epochs before early stopping starts."""

    def __init__(self):
        super().__init__()
        self.best = float("inf")
        self.best_epoch = 0
        self.weights = None

    def on_epoch_end(self, epoch, logs=None):
        value = None if logs is None else logs.get("val_loss")
        if value is None or not np.isfinite(value) or value >= self.best:
            return
        self.best = float(value)
        self.best_epoch = epoch + 1
        self.weights = self.model.get_weights()

    def on_train_end(self, logs=None):
        if self.weights is not None:
            self.model.set_weights(self.weights)


class EpochLogger(keras.callbacks.Callback):
    def __init__(self, model_name: str):
        super().__init__()
        self.model_name = model_name
        self.times: list[float] = []

    def on_epoch_begin(self, epoch, logs=None):
        self.started = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        elapsed = time.perf_counter() - self.started
        self.times.append(elapsed)
        logs = logs or {}
        log(
            f"  {self.model_name} epoch {epoch + 1}: {elapsed:.1f}s  "
            f"loss={logs.get('loss', float('nan')):.4f}  val_loss={logs.get('val_loss', float('nan')):.4f}  "
            f"acc={logs.get('accuracy', float('nan')):.4f}  val_acc={logs.get('val_accuracy', float('nan')):.4f}"
        )


def train_model(model_name: str, data: dict, epochs: int, batch_size: int, force: bool) -> dict:
    metrics_path = RESULT_DIR / f"metrics_{model_name}.json"
    if metrics_path.exists() and not force:
        log(f"Skipping {model_name}; {metrics_path.name} already exists")
        return json.loads(metrics_path.read_text(encoding="utf-8"))

    set_seeds(SEED)
    n_classes = len(data["classes"])
    model = build_classifier(model_name, n_classes)
    train_ds = NumpyBatches(data["train_x"], data["train_y"], batch_size, training=True, seed=SEED)
    val_ds = NumpyBatches(data["val_x"], data["val_y"], batch_size, training=False, seed=SEED)
    probe_x, probe_y = train_ds[0]
    assert_backbone_frozen(model, probe_x[: min(8, len(probe_x))], probe_y[: min(8, len(probe_y))])

    weights = class_weights(data["train_labels"], n_classes)
    log("  class weights: " + ", ".join(f"{name}={weights[i]:.2f}" for i, name in enumerate(data["classes"])))
    epoch_logger = EpochLogger(model_name)
    keeper = KeepLowestValidationLoss()
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=EARLY_STOP_PATIENCE,
            start_from_epoch=EARLY_STOP_START if epochs >= EARLY_STOP_START else 0,
            restore_best_weights=False,
            mode="min",
            verbose=1,
        ),
        epoch_logger,
        keeper,
    ]
    started = time.perf_counter()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        class_weight=weights,
        callbacks=callbacks,
        verbose=0,
    )
    elapsed = time.perf_counter() - started
    weights_path = RESULT_DIR / f"{model_name}.weights.h5"
    model.save_weights(weights_path)
    history_dict = {key: [float(value) for value in values] for key, values in history.history.items()}
    best_epoch = int(np.argmin(history_dict["val_loss"])) + 1
    if keeper.best_epoch != best_epoch:
        raise RuntimeError(
            f"{model_name} restored epoch {keeper.best_epoch}, but the lowest validation loss is at epoch {best_epoch}."
        )
    log(
        f"{model_name} finished in {elapsed / 60:.1f} min; "
        f"restored epoch {best_epoch} with validation loss {keeper.best:.4f}"
    )

    scores = {}
    predictions = {}
    for split in ("train", "val", "test"):
        probabilities = predict_probabilities(model, data[f"{split}_x"], batch_size)
        scores[split] = score_predictions(data[f"{split}_y"], probabilities, data["classes"])
        predictions[split] = probabilities
        line = scores[split]
        log(
            f"  {split:5s}  precision={line['precision_macro']:.4f}  recall={line['recall_macro']:.4f}  "
            f"f1={line['f1_macro']:.4f}  auc={line['auc_macro']:.4f}  acc={line['accuracy']:.4f}"
        )
    payload = {
        "model": model_name,
        "feature_note": MODEL_SPECS[model_name][1],
        "best_epoch": best_epoch,
        "epochs_ran": len(history_dict["loss"]),
        "seconds": elapsed,
        "seconds_per_epoch": epoch_logger.times,
        "batch_size": batch_size,
        "learning_rate": LEARNING_RATE,
        "history": history_dict,
        "scores": scores,
        "class_weights": {data["classes"][i]: weights[i] for i in weights},
    }
    metrics_path.write_text(json.dumps(payload), encoding="utf-8")
    np.savez_compressed(
        RESULT_DIR / f"predictions_{model_name}.npz",
        train=predictions["train"],
        val=predictions["val"],
        test=predictions["test"],
        test_labels=data["test_labels"],
        val_labels=data["val_labels"],
        train_labels=data["train_labels"],
    )
    plot_model_curves(model_name, history_dict, best_epoch)
    plot_confusion(model_name, data["test_labels"], predictions["test"], data["classes"])

    del model
    keras.backend.clear_session()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return payload


def predict_probabilities(model: keras.Model, images: np.ndarray, batch_size: int) -> np.ndarray:
    rng = np.random.default_rng(0)
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            chunk = images[start : start + batch_size]
            batch = np.stack([augment_image(image, rng, training=False) for image in chunk])
            batch = np.ascontiguousarray(batch, dtype=np.float32)
            predicted = model(batch, training=False)
            outputs.append(np.array(keras.ops.convert_to_numpy(predicted), copy=True))
    probabilities = np.concatenate(outputs, axis=0)
    probabilities = np.clip(probabilities, 1e-7, 1.0)
    return probabilities / probabilities.sum(axis=1, keepdims=True)


def score_predictions(y_true: np.ndarray, probabilities: np.ndarray, classes: list[str]) -> dict:
    labels = y_true.argmax(axis=1)
    predicted = probabilities.argmax(axis=1)
    label_ids = list(range(len(classes)))
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predicted, labels=label_ids, zero_division=0
    )
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        labels, predicted, average="macro", zero_division=0
    )
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        labels, predicted, average="weighted", zero_division=0
    )
    per_auc = roc_auc_score(labels, probabilities, multi_class="ovr", average=None, labels=label_ids)
    return {
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "f1_macro": float(f1_macro),
        "auc_macro": float(roc_auc_score(labels, probabilities, multi_class="ovr", average="macro", labels=label_ids)),
        "precision_weighted": float(precision_weighted),
        "recall_weighted": float(recall_weighted),
        "f1_weighted": float(f1_weighted),
        "accuracy": float(accuracy_score(labels, predicted)),
        "per_class": {
            name: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "auc": float(per_auc[i]),
                "support": int(support[i]),
            }
            for i, name in enumerate(classes)
        },
    }


def style_axes() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "font.size": 11,
        }
    )


def plot_model_curves(model_name: str, history: dict, best_epoch: int) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    epochs = np.arange(1, len(history["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
    axes[0].plot(epochs, history["loss"], color="#1f4e79", label="training")
    axes[0].plot(epochs, history["val_loss"], color="#c45911", label="validation")
    axes[0].axvline(best_epoch, color="#548235", ls="--", lw=1, label=f"best epoch {best_epoch}")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("cross-entropy")
    axes[0].set_title(f"{model_name}: training and validation error")
    axes[0].legend()
    axes[1].plot(epochs, 1.0 - np.array(history["accuracy"]), color="#1f4e79", label="training")
    axes[1].plot(epochs, 1.0 - np.array(history["val_accuracy"]), color="#c45911", label="validation")
    axes[1].axvline(best_epoch, color="#548235", ls="--", lw=1, label=f"best epoch {best_epoch}")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("classification error")
    axes[1].set_title(f"{model_name}: misclassification rate")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / f"error_{model_name}.png", dpi=150)
    plt.close(fig)


def plot_confusion(model_name: str, labels: np.ndarray, probabilities: np.ndarray, classes: list[str]) -> None:
    matrix = confusion_matrix(labels, probabilities.argmax(axis=1), labels=list(range(len(classes))))
    fig, ax = plt.subplots(figsize=(6.4, 5.5))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=40, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"{model_name} test confusion matrix")
    threshold = matrix.max() / 2 if matrix.max() else 0
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(
                col,
                row,
                str(matrix[row, col]),
                ha="center",
                va="center",
                fontsize=8,
                color="white" if matrix[row, col] > threshold else "black",
            )
    fig.colorbar(image, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / f"cm_{model_name}.png", dpi=150)
    plt.close(fig)


def make_exploration_figures(data: dict) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    style_axes()
    classes = data["classes"]
    counts = json.loads((RESULT_DIR / "split_counts.json").read_text(encoding="utf-8"))
    x = np.arange(len(classes))
    width = 0.25
    fig, ax = plt.subplots(figsize=(9.2, 4.2))
    ax.bar(x - width, counts["train"], width, label="train", color="#1f4e79")
    ax.bar(x, counts["val"], width, label="validation", color="#c45911")
    ax.bar(x + width, counts["test"], width, label="test", color="#548235")
    ax.set_xticks(x, classes, rotation=20, ha="right")
    ax.set_ylabel("images")
    ax.set_title("Images per scene")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "class_counts.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(len(classes), 4, figsize=(8.2, 12.2))
    for row, class_name in enumerate(classes):
        members = [item[0] for item in data["train_items"] if item[1] == row]
        chosen = [members[int(i)] for i in np.linspace(0, len(members) - 1, 4)]
        for col, path in enumerate(chosen):
            axes[row, col].imshow(Image.open(path).convert("RGB"))
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            if col == 0:
                axes[row, col].set_ylabel(class_name, rotation=0, ha="right", va="center", labelpad=28)
    fig.suptitle("Training examples from each scene", y=0.995)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "samples.png", dpi=140)
    plt.close(fig)

    sea_index = classes.index("sea")
    sea_positions = np.flatnonzero(data["train_labels"] == sea_index)
    source = data["train_x"][sea_positions[0]]
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(2, 4, figsize=(9.2, 4.8))
    panels = [augment_image(source, rng, training=False)]
    panels.extend(augment_image(source, rng, training=True) for _ in range(7))
    titles = ["center crop"] + ["augmented"] * 7
    for ax, image, title in zip(axes.ravel(), panels, titles):
        ax.imshow(np.clip(image, 0, 255).astype(np.uint8))
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.suptitle("Training augmentation: flip, rotate, zoom, translate, contrast, crop")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "augmentation.png", dpi=140)
    plt.close(fig)
    log(f"Exploration figures written to {FIGURE_DIR}")


def make_comparison_figures(classes: list[str]) -> list[dict]:
    payloads = []
    for model_name in MODEL_SPECS:
        path = RESULT_DIR / f"metrics_{model_name}.json"
        if path.exists():
            payloads.append(json.loads(path.read_text(encoding="utf-8")))
    if not payloads:
        return []
    style_axes()
    names = [item["model"] for item in payloads]
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.2), sharex=True)
    for ax, item in zip(axes.ravel(), payloads):
        epochs = np.arange(1, len(item["history"]["loss"]) + 1)
        ax.plot(epochs, item["history"]["loss"], color="#1f4e79", label="training")
        ax.plot(epochs, item["history"]["val_loss"], color="#c45911", label="validation")
        ax.axvline(item["best_epoch"], color="#548235", ls="--", lw=1)
        ax.set_title(item["model"])
        ax.set_xlabel("epoch")
        ax.set_ylabel("cross-entropy")
        ax.legend(fontsize=8)
    fig.suptitle("Training and validation error")
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "error_grid.png", dpi=150)
    plt.close(fig)

    metrics = ["precision_macro", "recall_macro", "f1_macro", "auc_macro"]
    metric_labels = ["Precision", "Recall", "F1", "AUC"]
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    x = np.arange(len(metric_labels))
    width = 0.18
    colors = ["#1f4e79", "#2e75b6", "#548235", "#c45911"]
    for offset, (item, color) in enumerate(zip(payloads, colors)):
        values = [item["scores"]["test"][key] for key in metrics]
        ax.bar(x + (offset - 1.5) * width, values, width, label=item["model"], color=color)
    ax.set_xticks(x, metric_labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel("macro score")
    ax.set_title("Test-set macro metrics")
    ax.legend(ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "test_metrics.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.0, 4.4))
    x = np.arange(len(classes))
    for offset, (item, color) in enumerate(zip(payloads, colors)):
        values = [item["scores"]["test"]["per_class"][name]["f1"] for name in classes]
        ax.bar(x + (offset - 1.5) * width, values, width, label=item["model"], color=color)
    ax.set_xticks(x, classes, rotation=20, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1")
    ax.set_title("Test F1 by scene")
    ax.legend(ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "per_class_f1.png", dpi=150)
    plt.close(fig)

    ranked = sorted(payloads, key=lambda item: item["scores"]["test"]["f1_macro"], reverse=True)
    summary = {
        "ranking_by_test_macro_f1": [
            {
                "model": item["model"],
                "test_f1_macro": item["scores"]["test"]["f1_macro"],
                "test_auc_macro": item["scores"]["test"]["auc_macro"],
                "best_epoch": item["best_epoch"],
            }
            for item in ranked
        ]
    }
    (RESULT_DIR / "comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log("Comparison figures written")
    return payloads


def take_stratified(images: np.ndarray, labels: np.ndarray, per_class: int, seed: int):
    rng = np.random.default_rng(seed)
    chosen = []
    class_ids = labels.argmax(axis=1)
    for class_id in range(labels.shape[1]):
        members = np.flatnonzero(class_ids == class_id)
        rng.shuffle(members)
        chosen.append(members[:per_class])
    index = np.concatenate(chosen)
    rng.shuffle(index)
    return images[index], labels[index], class_ids[index]


def run_smoke(data: dict) -> None:
    log("Smoke test: EfficientNetB0, one epoch, stratified handful of images")
    train_x, train_y, train_labels = take_stratified(data["train_x"], data["train_y"], 6, SEED)
    val_x, val_y, _val_labels = take_stratified(data["val_x"], data["val_y"], 2, SEED)
    tiny = dict(data)
    tiny.update({"train_x": train_x, "train_y": train_y, "train_labels": train_labels, "val_x": val_x, "val_y": val_y})
    model = build_classifier("EfficientNetB0", len(data["classes"]))
    batch = NumpyBatches(train_x, train_y, 6, training=True, seed=SEED)
    probe_x, probe_y = batch[0]
    assert probe_x.shape == (6, CROP_SIZE, CROP_SIZE, 3)
    assert_backbone_frozen(model, probe_x, probe_y)
    varied = np.std([augment_image(train_x[0], np.random.default_rng(i), True).mean() for i in range(6)])
    if varied < 1e-3:
        raise RuntimeError("Augmentation did not change the image.")
    log(f"  augmentation variation std={varied:.3f}")
    history = model.fit(
        NumpyBatches(train_x, train_y, 6, True, SEED),
        validation_data=NumpyBatches(val_x, val_y, 6, False, SEED),
        epochs=1,
        class_weight=class_weights(train_labels, len(data["classes"])),
        verbose=0,
    )
    loss = float(history.history["loss"][0])
    if not np.isfinite(loss):
        raise RuntimeError(f"Smoke loss is not finite: {loss}")
    probabilities = predict_probabilities(model, val_x, 6)
    scores = score_predictions(val_y, probabilities, data["classes"])
    log(f"  smoke loss={loss:.4f}  val macro F1={scores['f1_macro']:.4f}")
    del model
    keras.backend.clear_session()
    gc.collect()
    torch.cuda.empty_cache()
    log("Smoke test passed")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--models", nargs="*", default=list(MODEL_SPECS))
    parser.add_argument("--skip-figures", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    if not args.smoke:
        log("=" * 72)
        log(f"Start {time.strftime('%Y-%m-%d %H:%M:%S')}  device={torch.cuda.get_device_name(0)}")
    set_seeds(SEED)
    data = prepare_data()
    if not args.skip_figures:
        make_exploration_figures(data)
    if args.smoke:
        run_smoke(data)
        return
    unknown = [name for name in args.models if name not in MODEL_SPECS]
    if unknown:
        raise SystemExit(f"Unknown models: {unknown}")
    for model_name in args.models:
        train_model(model_name, data, args.epochs, args.batch_size, args.force)
    make_comparison_figures(data["classes"])
    log("All requested models are complete")


if __name__ == "__main__":
    main()
