#!/usr/bin/env python3
"""Train an on-device Arabic sign-alphabet classifier from the Kaggle image archive.

The untrusted pickle model included in the archive is deliberately ignored. Images
are converted to the same 21-point, wrist-relative features used at browser runtime.
The split holds out contiguous filename ranges per class; it is not signer-independent
because the dataset has no signer IDs and appears visually consistent in capture setup.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import random
import re
import subprocess
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

# tf-keras 2.18 can pass integral-valued floats to Python 3.12's stricter randint.
_python_randint = random.randint
def _python312_randint_compat(lower: int | float, upper: int | float) -> int:
    return _python_randint(math.ceil(lower), math.floor(upper))
random.randint = _python312_randint_compat
_random_method_randint = random.Random.randint
def _python312_random_method_randint(self: random.Random, lower: int | float, upper: int | float) -> int:
    return _random_method_randint(self, math.ceil(lower), math.floor(upper))
random.Random.randint = _python312_random_method_randint

import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf

SOURCE = "BIRAFANE Imane, Arabic Sign Language Alphabet (ArSL) Dataset, Kaggle"
SOURCE_URL = "https://www.kaggle.com/datasets/birafaneimane/arabic-sign-language-alphabet-arsl-dataset"
LICENSE = "CC BY 4.0"


def normalize(points: list[tuple[float, float, float]]) -> np.ndarray:
    values = np.asarray(points, dtype=np.float32)
    relative = values - values[0]
    scale = float(np.linalg.norm(relative, axis=1).max()) or 1.0
    return np.round(relative / scale, 5).reshape(-1)


def read_mapping(archive: zipfile.ZipFile) -> dict[int, str]:
    name = next((n for n in archive.namelist() if n.endswith("class_mapping.csv")), None)
    if name is None:
        raise ValueError("class_mapping.csv is missing from the dataset archive")
    mapping: dict[int, str] = {}
    rows = csv.DictReader(io.StringIO(archive.read(name).decode("utf-8-sig")))
    for row in rows:
        class_id = int(row["Class_ID"])
        letter = row["Arabic_Letter"].strip()
        if class_id in mapping or not letter:
            raise ValueError(f"Invalid duplicate/empty class mapping: {row}")
        mapping[class_id] = letter
    if set(mapping) != set(range(30)):
        raise ValueError(f"Expected class IDs 0..29; got {sorted(mapping)}")
    return mapping


def load_landmarks(archive_path: Path, hand_model: Path, progress_every: int = 300):
    with zipfile.ZipFile(archive_path) as archive:
        mapping = read_mapping(archive)
        image_entries = [
            name for name in archive.namelist()
            if name.lower().endswith(".jpg") and re.fullmatch(r"\d+", Path(name).parent.name)
        ]
        if len(image_entries) != 6000:
            raise ValueError(f"Expected 6000 JPG files from the published description, found {len(image_entries)}")
        by_class: dict[int, list[str]] = defaultdict(list)
        for name in image_entries:
            class_id = int(Path(name).parent.name)
            if class_id not in mapping:
                raise ValueError(f"Image has unknown class ID: {name}")
            by_class[class_id].append(name)
        if any(len(by_class[i]) != 200 for i in mapping):
            raise ValueError("Expected exactly 200 images in every class; refusing an unexpected archive shape")

        hand_options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(hand_model)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=0.35,
            min_hand_presence_confidence=0.35,
            min_tracking_confidence=0.35,
        )
        xs: list[np.ndarray] = []
        ys: list[int] = []
        raw_indices: list[int] = []
        missed = Counter()
        processed = 0
        with mp.tasks.vision.HandLandmarker.create_from_options(hand_options) as detector:
            for class_id in sorted(mapping):
                entries = sorted(by_class[class_id], key=lambda p: int(Path(p).stem))
                for entry in entries:
                    image_bytes = np.frombuffer(archive.read(entry), dtype=np.uint8)
                    bgr = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
                    if bgr is None:
                        missed[class_id] += 1
                        continue
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                    sample_index = int(Path(entry).stem)
                    if not result.hand_landmarks:
                        missed[class_id] += 1
                        continue
                    landmarks = result.hand_landmarks[0]
                    points = [(p.x, p.y, p.z) for p in landmarks]
                    if len(points) != 21:
                        missed[class_id] += 1
                        continue
                    xs.append(normalize(points))
                    ys.append(class_id)
                    raw_indices.append(sample_index)
                    processed += 1
                    if processed % progress_every == 0:
                        print(f"extracted hand landmarks: {processed}/6000", flush=True)
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int32), np.asarray(raw_indices, dtype=np.int32), mapping, missed


def split_by_capture_index(y: np.ndarray, source_index: np.ndarray):
    train, validation, test = [], [], []
    for class_id in range(30):
        rows = np.flatnonzero(y == class_id)
        train.extend(rows[source_index[rows] < 140])
        validation.extend(rows[(source_index[rows] >= 140) & (source_index[rows] < 170)])
        test.extend(rows[source_index[rows] >= 170])
    return np.asarray(train), np.asarray(validation), np.asarray(test)


def build_model() -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(63,), name="wrist_relative_hand_landmarks")
    x = tf.keras.layers.Dense(192, activation="relu")(inputs)
    x = tf.keras.layers.Dropout(0.30)(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.20)(x)
    x = tf.keras.layers.Dense(96, activation="relu")(x)
    outputs = tf.keras.layers.Dense(30, activation="softmax", name="arabic_sign_class_scores")(x)
    model = tf.keras.Model(inputs, outputs, name="ishara_kaggle_arsl30")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=8e-4),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="Kaggle ZIP archive (raw images are not copied to the site)")
    parser.add_argument("--hand-model", type=Path, default=Path("client/public/models/hand_landmarker.task"))
    parser.add_argument("--output", type=Path, default=Path("client/public/models/ishara-arsl30"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=3030)
    parser.add_argument("--cache", type=Path, default=Path("/tmp/ishara-kaggle-arsl30-features.npz"))
    args = parser.parse_args()
    if not args.archive.is_file() or not args.hand_model.is_file():
        parser.error("archive and hand-landmarker model must both exist")

    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.keras.utils.set_random_seed(args.seed)
    with zipfile.ZipFile(args.archive) as archive:
        mapping = read_mapping(archive)
    if args.cache.is_file():
        with np.load(args.cache, allow_pickle=False) as cache:
            x = cache["x"]
            y = cache["y"]
            source_index = cache["source_index"]
            missed = Counter(json.loads(str(cache["missed_json"])))
        print(f"loaded cached features: {len(y)} samples from {args.cache}", flush=True)
    else:
        x, y, source_index, mapping, missed = load_landmarks(args.archive, args.hand_model)
        args.cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.cache, x=x, y=y, source_index=source_index,
                            missed_json=json.dumps({str(k): int(v) for k, v in missed.items()}))
        print(f"cached extracted features at {args.cache}", flush=True)
    train_i, val_i, test_i = split_by_capture_index(y, source_index)
    if min(map(len, (train_i, val_i, test_i))) == 0:
        raise ValueError("A split is empty; inspect hand detection coverage")
    print(f"usable={len(y)} train={len(train_i)} validation={len(val_i)} test={len(test_i)}", flush=True)
    print("missed_by_class=" + json.dumps(dict(missed), ensure_ascii=False), flush=True)

    model = build_model()
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5),
    ]
    history = model.fit(x[train_i], y[train_i], validation_data=(x[val_i], y[val_i]),
                        epochs=args.epochs, batch_size=64, callbacks=callbacks, shuffle=True, verbose=2)
    test_loss, test_accuracy = model.evaluate(x[test_i], y[test_i], verbose=0)
    probabilities = model.predict(x[test_i], verbose=0)
    predicted = probabilities.argmax(axis=1)
    matrix = np.zeros((30, 30), dtype=np.int64)
    np.add.at(matrix, (y[test_i], predicted), 1)
    per_class = {}
    for class_id, letter in mapping.items():
        support = int(matrix[class_id].sum())
        per_class[str(class_id)] = {
            "letter": letter,
            "support": support,
            "accuracy": float(matrix[class_id, class_id] / support) if support else None,
            "predictions": matrix[class_id].tolist(),
        }

    args.output.mkdir(parents=True, exist_ok=True)
    classes = [{"index": i, "source_id": i, "ar": mapping[i]} for i in range(30)]
    (args.output / "classes.json").write_text(json.dumps(classes, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    metrics = {
        "source": SOURCE,
        "source_url": SOURCE_URL,
        "license": LICENSE,
        "license_text_in_archive": True,
        "mapping_source": "class_mapping.csv; the README's displayed class table conflicts with this CSV and should be verified by a sign-language educator before public claims",
        "input_features": "21 MediaPipe hand landmarks, wrist-relative and max-distance normalized to match the browser pipeline",
        "class_count": 30,
        "source_images": 6000,
        "images_with_detected_hand": int(len(y)),
        "missed_images": int(6000 - len(y)),
        "missed_by_class": {str(k): int(v) for k, v in missed.items()},
        "split": {"method": "contiguous source filename ranges per class", "train_range": "0-139", "validation_range": "140-169", "test_range": "170-199", "train": int(len(train_i)), "validation": int(len(val_i)), "test": int(len(test_i))},
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "best_validation_accuracy": float(max(history.history["val_accuracy"])),
        "epochs_run": len(history.history["loss"]),
        "per_class": per_class,
        "limitation": "No signer IDs are provided. A sample inspection shows a highly consistent scene and one visible capture style; this test does not establish signer-independent or in-the-wild camera performance. Dataset README mapping table conflicts with its CSV. This is an Arabic alphabet classifier, not an Egyptian vocabulary or continuous-translation model.",
    }
    (args.output / "training_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    h5_path = Path("/tmp/ishara-kaggle-arsl30-model.h5")
    model.save(str(h5_path), include_optimizer=False)
    print(json.dumps({"output": str(args.output), "h5": str(h5_path), "test_accuracy": test_accuracy, "best_validation_accuracy": max(history.history["val_accuracy"]), "usable": len(y)}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
