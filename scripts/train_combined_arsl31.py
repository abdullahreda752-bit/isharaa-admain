#!/usr/bin/env python3
"""Train a 31-label Arabic static-alphabet model from ArASL and RGB AASL images.

The browser still receives 21 MediaPipe hand landmarks, normalized to the same 63
wrist-relative values used at inference. Raw source images stay outside the project.
Exact repeated images with the same label are retained as training examples and grouped
into one split to prevent leakage. Exact images assigned to different labels are excluded.
Dataset IDs are anonymous, so splits are not signer-wise.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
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
from datetime import date
from pathlib import Path, PurePosixPath

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")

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

OLD_SOURCE = "BIRAFANE Imane, Arabic Sign Language Alphabet (ArSL) Dataset, Kaggle"
OLD_SOURCE_URL = "https://www.kaggle.com/datasets/birafaneimane/arabic-sign-language-alphabet-arsl-dataset"
RGB_SOURCE = "NOUR CHOCHARAH mirror of RGB Arabic Alphabets Sign Language Dataset (AASL), Kaggle"
RGB_SOURCE_URL = "https://www.kaggle.com/datasets/nourchocharah/rgb-arabic-alphabets-sign-language-dataset-jpg"
RGB_ORIGINAL_URL = "https://www.kaggle.com/datasets/muhammadalbrham/rgb-arabic-alphabets-sign-language-dataset"
RGB_PAPER_URL = "https://arxiv.org/abs/2301.11932"

OLD_LABEL_ORDER = [
    "ا", "ب", "ت", "ث", "ج", "ح", "خ", "د", "ذ", "ر",
    "ز", "س", "ش", "ص", "ض", "ط", "ظ", "ع", "غ", "ف",
    "ق", "ك", "ل", "م", "ن", "ه", "و", "ي", "ة", "لا",
]
CLASS_ORDER = OLD_LABEL_ORDER + ["ال"]
CLASS_NAMES = {
    "ا": "ألف", "ب": "باء", "ت": "تاء", "ث": "ثاء", "ج": "جيم",
    "ح": "حاء", "خ": "خاء", "د": "دال", "ذ": "ذال", "ر": "راء",
    "ز": "زاي", "س": "سين", "ش": "شين", "ص": "صاد", "ض": "ضاد",
    "ط": "طاء", "ظ": "ظاء", "ع": "عين", "غ": "غين", "ف": "فاء",
    "ق": "قاف", "ك": "كاف", "ل": "لام", "م": "ميم", "ن": "نون",
    "ه": "هاء", "و": "واو", "ي": "ياء", "ة": "تاء مربوطة",
    "لا": "لام ألف «لا»", "ال": "ألف لام «ال»",
}

# This mapping follows Table 2 of the primary AASL paper, not folder-name guesswork.
# In particular, paper label AL maps to Arabic "لا" and LAA maps to "ال".
RGB_FOLDER_TO_LABEL = {
    "ain": "ع", "al": "لا", "alef": "ا", "beh": "ب", "dad": "ض",
    "dal": "د", "feh": "ف", "ghain": "غ", "hah": "ح", "heh": "ه",
    "jeem": "ج", "kaf": "ك", "khah": "خ", "laa": "ال", "lam": "ل",
    "meem": "م", "noon": "ن", "qaf": "ق", "reh": "ر", "sad": "ص",
    "seen": "س", "sheen": "ش", "tah": "ط", "teh": "ت",
    "teh_marbuta": "ة", "thal": "ذ", "theh": "ث", "waw": "و",
    "yeh": "ي", "zah": "ظ", "zain": "ز",
}
RGB_EXPECTED_IMAGES = 7857
RGB_EXPECTED_CLASSES = 31
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def normalize(points: list[tuple[float, float, float]]) -> np.ndarray:
    values = np.asarray(points, dtype=np.float32)
    relative = values - values[0]
    scale = float(np.linalg.norm(relative, axis=1).max()) or 1.0
    return np.round(relative / scale, 5).reshape(-1)


def numeric_sort_key(name: str) -> tuple[int, int, str]:
    base = PurePosixPath(name).name
    stem = base.rsplit(".", 1)[0]
    match = re.search(r"(\d+)\D*$", stem)
    return (0, int(match.group(1)), base.casefold()) if match else (1, 0, base.casefold())


def image_infos(archive: zipfile.ZipFile):
    return [
        info for info in archive.infolist()
        if PurePosixPath(info.filename).suffix.casefold() in IMAGE_SUFFIXES
    ]


def read_old_mapping(archive: zipfile.ZipFile) -> dict[int, str]:
    name = next((n for n in archive.namelist() if n.endswith("class_mapping.csv")), None)
    if name is None:
        raise ValueError("ArASL archive is missing class_mapping.csv")
    text = archive.read(name).decode("utf-8-sig")
    mapping: dict[int, str] = {}
    for row in csv.DictReader(io.StringIO(text)):
        class_id = int(row["Class_ID"])
        label = row["Arabic_Letter"].strip()
        if class_id in mapping or not label:
            raise ValueError(f"Invalid ArASL mapping row: {row}")
        mapping[class_id] = label
    if set(mapping) != set(range(30)) or [mapping[i] for i in range(30)] != OLD_LABEL_ORDER:
        raise ValueError("ArASL class_mapping.csv differs from the reviewed 30-label order")
    return mapping


def load_old_features(archive_path: Path, hand_model: Path, cache_path: Path):
    with zipfile.ZipFile(archive_path) as archive:
        mapping = read_old_mapping(archive)
    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as cache:
            x = cache["x"].astype(np.float32, copy=False)
            y = cache["y"].astype(np.int32, copy=False)
            source_index = cache["source_index"].astype(np.int32, copy=False)
            missed = json.loads(str(cache["missed_json"]))
        if x.ndim != 2 or x.shape[1] != 63 or len(x) != len(y) or len(y) != len(source_index):
            raise ValueError(f"Invalid ArASL feature cache: {cache_path}")
        print(f"loaded ArASL MediaPipe cache: {len(y)} detected hands", flush=True)
        return x, y, source_index, mapping, missed

    # Reuse the reviewed baseline extractor if the cache is not present.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from train_kaggle_arsl import load_landmarks
    x, y, source_index, mapping, missed = load_landmarks(archive_path, hand_model)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path, x=x, y=y, source_index=source_index,
        missed_json=json.dumps({str(k): int(v) for k, v in missed.items()}),
    )
    print(f"cached ArASL features at {cache_path}", flush=True)
    return x, y, source_index, mapping, {str(k): int(v) for k, v in missed.items()}


def scan_old_image_hashes(
    archive_path: Path,
    mapping: dict[int, str],
    old_y: np.ndarray,
    old_source_index: np.ndarray,
):
    """Hash source images and map them back to cached feature rows for deduplication."""
    row_by_key = {(int(label), int(index)): row for row, (label, index) in enumerate(zip(old_y, old_source_index))}
    row_hashes = np.full(len(old_y), "", dtype="U64")
    seen: dict[str, dict] = {}
    excluded_rows: set[int] = set()
    same_label_duplicate_files = 0
    cross_label_groups: list[dict] = []
    raw_counts: Counter[int] = Counter()

    with zipfile.ZipFile(archive_path) as archive:
        infos = [
            info for info in image_infos(archive)
            if PurePosixPath(info.filename).parent.name.isdigit()
        ]
        if len(infos) != 6000:
            raise ValueError(f"Expected 6000 ArASL images, found {len(infos)}")
        by_class: dict[int, list] = defaultdict(list)
        for info in infos:
            class_id = int(PurePosixPath(info.filename).parent.name)
            if class_id not in mapping:
                raise ValueError(f"Unknown ArASL class folder: {info.filename}")
            by_class[class_id].append(info)
        if set(by_class) != set(range(30)) or any(len(by_class[i]) != 200 for i in range(30)):
            raise ValueError("ArASL folder counts do not match the reviewed 30 x 200 archive")

        for class_id in range(30):
            for info in sorted(by_class[class_id], key=lambda item: numeric_sort_key(item.filename)):
                source_index = int(PurePosixPath(info.filename).stem)
                raw_counts[class_id] += 1
                digest = hashlib.sha256(archive.read(info.filename)).hexdigest()
                row = row_by_key.get((class_id, source_index))
                if row is not None:
                    row_hashes[row] = digest
                if digest not in seen:
                    seen[digest] = {"labels": {class_id}, "rows": ([row] if row is not None else []), "paths": [info.filename]}
                    continue
                state = seen[digest]
                state["labels"].add(class_id)
                state["paths"].append(info.filename)
                if row is not None:
                    state["rows"].append(row)
                if len(state["labels"]) == 1:
                    same_label_duplicate_files += 1
                else:
                    excluded_rows.update(r for r in state["rows"] if r is not None)

    for state in seen.values():
        if len(state["labels"]) > 1:
            cross_label_groups.append({
                "labels": sorted(state["labels"]),
                "paths": state["paths"],
                "feature_rows_excluded": len([r for r in state["rows"] if r is not None]),
            })
            excluded_rows.update(r for r in state["rows"] if r is not None)

    digest_index = {
        digest: {"labels": set(state["labels"]), "rows": [r for r in state["rows"] if r is not None]}
        for digest, state in seen.items()
    }
    summary = {
        "source_images": sum(raw_counts.values()),
        "unique_image_hashes": len(seen),
        "same_label_duplicate_files": same_label_duplicate_files,
        "cross_label_conflict_groups": len(cross_label_groups),
        "cross_label_conflict_examples": cross_label_groups[:20],
        "feature_rows_excluded": len(excluded_rows),
    }
    return digest_index, excluded_rows, dict(raw_counts), summary, row_hashes


def rgb_archive_signature(path: Path) -> str:
    stat = path.stat()
    return f"{stat.st_size}:{stat.st_mtime_ns}"


def load_or_extract_rgb_features(
    archive_path: Path,
    hand_model: Path,
    cache_path: Path,
    force_rebuild: bool,
    max_dimension: int,
):
    signature = rgb_archive_signature(archive_path)
    if cache_path.is_file() and not force_rebuild:
        with np.load(cache_path, allow_pickle=False) as cache:
            metadata = json.loads(str(cache["metadata_json"]))
            if (metadata.get("feature_schema_version") == 2
                    and metadata.get("archive_signature") == signature
                    and metadata.get("class_order") == CLASS_ORDER
                    and metadata.get("max_detection_dimension") == max_dimension):
                x = cache["x"].astype(np.float32, copy=False)
                y = cache["y"].astype(np.int32, copy=False)
                rank = cache["rank"].astype(np.int32, copy=False)
                hashes = cache["hashes"].astype(str, copy=False)
                paths = cache["paths"].astype(str, copy=False)
                if x.ndim == 2 and x.shape[1] == 63 and len(x) == len(y) == len(rank) == len(hashes) == len(paths):
                    print(f"loaded cached RGB features: {len(y)} unique detected hands", flush=True)
                    return x, y, rank, hashes, paths, metadata
        print("RGB feature cache signature/schema mismatch; rebuilding", flush=True)

    if len(RGB_FOLDER_TO_LABEL) != RGB_EXPECTED_CLASSES or set(RGB_FOLDER_TO_LABEL.values()) != set(CLASS_ORDER):
        raise ValueError("Reviewed AASL folder map must cover each of the 31 output labels")
    label_to_index = {label: index for index, label in enumerate(CLASS_ORDER)}
    by_folder: dict[str, list] = defaultdict(list)
    with zipfile.ZipFile(archive_path) as archive:
        infos = image_infos(archive)
        if len(infos) != RGB_EXPECTED_IMAGES:
            raise ValueError(f"Expected {RGB_EXPECTED_IMAGES} AASL images in Kaggle mirror v1, found {len(infos)}")
        for info in infos:
            folder = PurePosixPath(info.filename).parent.name.casefold()
            if folder not in RGB_FOLDER_TO_LABEL:
                raise ValueError(f"Unmapped AASL image folder: {info.filename}")
            by_folder[folder].append(info)
        if set(by_folder) != set(RGB_FOLDER_TO_LABEL):
            missing = sorted(set(RGB_FOLDER_TO_LABEL) - set(by_folder))
            raise ValueError(f"AASL is missing mapped class folders: {missing}")

        raw_class_counts: dict[str, int] = {}
        for folder, entries in by_folder.items():
            label = RGB_FOLDER_TO_LABEL[folder]
            raw_class_counts[label] = raw_class_counts.get(label, 0) + len(entries)
        if sum(raw_class_counts.values()) != RGB_EXPECTED_IMAGES:
            raise ValueError("AASL class-folder count does not equal the expected archive total")

        xs: list[np.ndarray] = []
        ys: list[int] = []
        ranks: list[int] = []
        hashes: list[str] = []
        paths: list[str] = []
        missed_by_label: Counter[str] = Counter()
        same_label_duplicate_files = 0
        invalid_decode_files: list[str] = []
        seen_hashes: dict[str, dict] = {}
        conflict_groups: list[dict] = []
        cross_label_conflict_files = 0
        total = len(infos)

        hand_options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(hand_model)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=0.35,
            min_hand_presence_confidence=0.35,
            min_tracking_confidence=0.35,
        )
        processed = 0
        with mp.tasks.vision.HandLandmarker.create_from_options(hand_options) as detector:
            for folder in sorted(by_folder):
                label = RGB_FOLDER_TO_LABEL[folder]
                label_index = label_to_index[label]
                entries = sorted(by_folder[folder], key=lambda item: numeric_sort_key(item.filename))
                for rank, info in enumerate(entries):
                    processed += 1
                    data = archive.read(info.filename)  # full read also validates the ZIP CRC
                    digest = hashlib.sha256(data).hexdigest()
                    existing = seen_hashes.get(digest)
                    if existing is not None:
                        existing["paths"].append(info.filename)
                        if existing["label"] == label_index and not existing["conflict"]:
                            same_label_duplicate_files += 1
                            if existing["feature_row"] is not None:
                                feature_row = len(xs)
                                xs.append(xs[existing["feature_row"]].copy())
                                ys.append(label_index)
                                ranks.append(rank)
                                hashes.append(digest)
                                paths.append(info.filename)
                                existing["feature_rows"].append(feature_row)
                        else:
                            existing["labels"].add(label_index)
                            existing["conflict"] = True
                            cross_label_conflict_files += 1
                            if existing["feature_row"] is not None:
                                existing["exclude_row"] = True
                        continue
                    seen_hashes[digest] = {
                        "label": label_index, "labels": {label_index}, "paths": [info.filename],
                        "feature_row": None, "feature_rows": [], "conflict": False, "exclude_row": False,
                    }
                    buffer = np.frombuffer(data, dtype=np.uint8)
                    bgr = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
                    if bgr is None:
                        invalid_decode_files.append(info.filename)
                        continue
                    height, width = bgr.shape[:2]
                    if max_dimension > 0 and max(height, width) > max_dimension:
                        scale = max_dimension / float(max(height, width))
                        bgr = cv2.resize(
                            bgr,
                            (max(1, round(width * scale)), max(1, round(height * scale))),
                            interpolation=cv2.INTER_AREA,
                        )
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                    if not result.hand_landmarks:
                        missed_by_label[label] += 1
                        continue
                    landmarks = result.hand_landmarks[0]
                    points = [(point.x, point.y, point.z) for point in landmarks]
                    if len(points) != 21:
                        missed_by_label[label] += 1
                        continue
                    feature_row = len(xs)
                    seen_hashes[digest]["feature_row"] = feature_row
                    seen_hashes[digest]["feature_rows"].append(feature_row)
                    xs.append(normalize(points))
                    ys.append(label_index)
                    ranks.append(rank)
                    hashes.append(digest)
                    paths.append(info.filename)
                    if processed % 300 == 0:
                        print(f"RGB hand landmarks: {processed}/{total} source images", flush=True)

        excluded_rows: set[int] = set()
        for digest, state in seen_hashes.items():
            if state["conflict"]:
                excluded_rows.update(int(row) for row in state["feature_rows"])
                conflict_groups.append({"paths": state["paths"], "labels": sorted(state["labels"])})
        keep = np.ones(len(xs), dtype=bool)
        if excluded_rows:
            keep[list(excluded_rows)] = False
        x = np.asarray(xs, dtype=np.float32)[keep]
        y = np.asarray(ys, dtype=np.int32)[keep]
        rank = np.asarray(ranks, dtype=np.int32)[keep]
        hash_array = np.asarray(hashes, dtype="U64")[keep]
        path_array = np.asarray(paths, dtype=str)[keep]
        metadata = {
            "feature_schema_version": 2,
            "archive_signature": signature,
            "class_order": CLASS_ORDER,
            "source_images": len(infos),
            "raw_class_folder_counts": raw_class_counts,
            "rgb_unique_features_before_cross_source_dedup": int(len(y)),
            "same_label_duplicate_files_retained": same_label_duplicate_files,
            "cross_label_conflict_groups_removed": len(conflict_groups),
            "cross_label_conflict_extra_files": cross_label_conflict_files,
            "cross_label_conflict_files_excluded": sum(len(group["paths"]) for group in conflict_groups),
            "cross_label_conflict_examples": conflict_groups[:20],
            "invalid_decode_files": invalid_decode_files,
            "hand_not_detected_by_label": {label: int(count) for label, count in missed_by_label.items()},
            "max_detection_dimension": max_dimension,
        }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        x=x, y=y, rank=rank, hashes=hash_array, paths=path_array,
        metadata_json=json.dumps(metadata, ensure_ascii=False),
    )
    print(f"cached RGB hand features at {cache_path}", flush=True)
    return x, y, rank, hash_array, path_array, metadata


def build_model(class_count: int) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(63,), name="wrist_relative_hand_landmarks")
    x = tf.keras.layers.Dense(192, activation="relu")(inputs)
    x = tf.keras.layers.Dropout(0.30)(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.20)(x)
    x = tf.keras.layers.Dense(96, activation="relu")(x)
    outputs = tf.keras.layers.Dense(class_count, activation="softmax", name="arabic_sign_class_scores")(x)
    model = tf.keras.Model(inputs, outputs, name="ishara_combined_arabic_alphabet_31")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=8e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def make_split_indices(
    labels: np.ndarray,
    source_ids: np.ndarray,
    source_indices: np.ndarray,
    image_hashes: np.ndarray,
    raw_counts: dict[tuple[int, int], int],
):
    requested_split = np.full(len(labels), -1, dtype=np.int8)
    for source_id in (0, 1):
        for class_id in range(len(CLASS_ORDER)):
            rows = np.flatnonzero((source_ids == source_id) & (labels == class_id))
            if not len(rows):
                continue
            total = raw_counts.get((source_id, class_id), 0)
            if total < 1:
                raise ValueError(f"Missing raw source count for source={source_id}, class={class_id}")
            train_end = int(total * 0.70)
            validation_end = int(total * 0.85)
            indices = source_indices[rows]
            requested_split[rows[indices < train_end]] = 0
            requested_split[rows[(indices >= train_end) & (indices < validation_end)]] = 1
            requested_split[rows[indices >= validation_end]] = 2
    if np.any(requested_split < 0) or len(image_hashes) != len(labels) or np.any(image_hashes == ""):
        raise ValueError("Missing source index or exact-image hash while building grouped splits")
    # All exact same-label copies are useful only as extra training weight; keep the
    # entire duplicate group in train. Unique images keep their nominal split. This
    # prevents both leakage and duplicate copies inflating validation/test scores.
    group_split: dict[str, int] = {}
    for digest, split_id in zip(image_hashes, requested_split):
        key = str(digest)
        group_split[key] = min(group_split.get(key, int(split_id)), int(split_id))
    group_sizes = Counter(str(digest) for digest in image_hashes)
    assigned = np.asarray([
        0 if group_sizes[str(digest)] > 1 else group_split[str(digest)]
        for digest in image_hashes
    ], dtype=np.int8)
    return tuple(np.flatnonzero(assigned == split_id).astype(np.int32) for split_id in range(3))


def evaluate_predictions(y_true: np.ndarray, probabilities: np.ndarray, class_count: int):
    predictions = probabilities.argmax(axis=1)
    matrix = np.zeros((class_count, class_count), dtype=np.int64)
    np.add.at(matrix, (y_true, predictions), 1)
    support = matrix.sum(axis=1)
    per_class = {}
    accuracies = []
    for index, label in enumerate(CLASS_ORDER):
        count = int(support[index])
        correct = int(matrix[index, index])
        accuracy = float(correct / count) if count else None
        if accuracy is not None:
            accuracies.append(accuracy)
        per_class[str(index)] = {
            "label": label,
            "support": count,
            "correct": correct,
            "accuracy": accuracy,
            "predictions": matrix[index].tolist(),
        }
    nll = float(-np.log(np.clip(probabilities[np.arange(len(y_true)), y_true], 1e-7, 1.0)).mean()) if len(y_true) else None
    return {
        "support": int(len(y_true)),
        "accuracy": float((predictions == y_true).mean()) if len(y_true) else None,
        "macro_accuracy": float(np.mean(accuracies)) if accuracies else None,
        "loss": nll,
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-archive", type=Path, default=Path("/tmp/ishara-kaggle-arsl.zip"))
    parser.add_argument("--rgb-archive", type=Path, default=Path("/tmp/ishara-rgb-aasl-kaggle.zip"))
    parser.add_argument("--old-cache", type=Path, default=Path("/tmp/ishara-kaggle-arsl30-features.npz"))
    parser.add_argument("--rgb-cache", type=Path, default=Path("/tmp/ishara-rgb-arabic31-features.npz"))
    parser.add_argument("--hand-model", type=Path, default=Path("client/public/models/hand_landmarker.task"))
    parser.add_argument("--output", type=Path, default=Path("client/public/models/ishara-arabic31"))
    parser.add_argument("--labels-output", type=Path, default=Path("client/src/data/ishara-arabic31.json"))
    parser.add_argument("--epochs", type=int, default=70)
    parser.add_argument("--seed", type=int, default=3131)
    parser.add_argument("--max-dimension", type=int, default=1280, help="Downscale large training images before MediaPipe; 0 disables downscaling")
    parser.add_argument("--rebuild-rgb-cache", action="store_true")
    args = parser.parse_args()

    for path in (args.old_archive, args.rgb_archive, args.hand_model):
        if not path.is_file():
            parser.error(f"required input does not exist: {path}")
    if not 0 <= args.max_dimension <= 4096:
        parser.error("--max-dimension must be in 0..4096")
    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.keras.utils.set_random_seed(args.seed)
    cv2.setNumThreads(1)

    old_x, old_y, old_indices, old_mapping, old_missed = load_old_features(
        args.old_archive, args.hand_model, args.old_cache,
    )
    if [old_mapping[i] for i in range(30)] != OLD_LABEL_ORDER:
        raise ValueError("ArASL label order changed; refuse to mix incompatible models")

    old_hash_index, old_conflict_rows, old_raw_counts, old_hash_summary, old_row_hashes = scan_old_image_hashes(
        args.old_archive, old_mapping, old_y, old_indices,
    )
    rgb_x, rgb_y, rgb_indices, rgb_hashes, rgb_paths, rgb_metadata = load_or_extract_rgb_features(
        args.rgb_archive, args.hand_model, args.rgb_cache, args.rebuild_rgb_cache, args.max_dimension,
    )

    # Keep same-label duplicates across and within sources. Remove only exact image hashes
    # assigned to conflicting labels, rather than guessing which label is correct.
    old_rows_to_remove = set(old_conflict_rows)
    rgb_keep = np.ones(len(rgb_y), dtype=bool)
    cross_source_same_label = 0
    cross_source_conflicts: list[dict] = []
    for row, (label_id, digest, path) in enumerate(zip(rgb_y, rgb_hashes, rgb_paths)):
        old_match = old_hash_index.get(str(digest))
        if old_match is None:
            continue
        old_labels = old_match["labels"]
        if old_labels == {int(label_id)}:
            cross_source_same_label += 1
        else:
            rgb_keep[row] = False
            old_rows_to_remove.update(old_match["rows"])
            cross_source_conflicts.append({
                "rgb_path": str(path),
                "rgb_label": CLASS_ORDER[int(label_id)],
                "old_labels": [CLASS_ORDER[index] for index in sorted(old_labels)],
            })
    old_keep = np.ones(len(old_y), dtype=bool)
    if old_rows_to_remove:
        old_keep[list(old_rows_to_remove)] = False

    old_x_clean = old_x[old_keep]
    old_y_clean = old_y[old_keep]
    old_idx_clean = old_indices[old_keep]
    old_hashes_clean = old_row_hashes[old_keep]
    rgb_x_clean = rgb_x[rgb_keep]
    rgb_y_clean = rgb_y[rgb_keep]
    rgb_idx_clean = rgb_indices[rgb_keep]
    rgb_hashes_clean = rgb_hashes[rgb_keep]

    x = np.concatenate([old_x_clean, rgb_x_clean]).astype(np.float32, copy=False)
    y = np.concatenate([old_y_clean, rgb_y_clean]).astype(np.int32, copy=False)
    source_ids = np.concatenate([
        np.zeros(len(old_y_clean), dtype=np.int8),
        np.ones(len(rgb_y_clean), dtype=np.int8),
    ])
    source_indices = np.concatenate([old_idx_clean, rgb_idx_clean]).astype(np.int32, copy=False)
    image_hashes = np.concatenate([old_hashes_clean, rgb_hashes_clean]).astype("U64", copy=False)

    raw_counts: dict[tuple[int, int], int] = {}
    for class_id, count in old_raw_counts.items():
        raw_counts[(0, int(class_id))] = int(count)
    label_to_index = {label: index for index, label in enumerate(CLASS_ORDER)}
    for label, count in rgb_metadata["raw_class_folder_counts"].items():
        raw_counts[(1, label_to_index[label])] = int(count)

    train_i, val_i, test_i = make_split_indices(y, source_ids, source_indices, image_hashes, raw_counts)
    if min(len(train_i), len(val_i), len(test_i)) == 0:
        raise ValueError("A data split is empty; inspect source indices and hand coverage")
    if set(y[train_i]) != set(range(len(CLASS_ORDER))) or set(y[val_i]) != set(range(len(CLASS_ORDER))) or set(y[test_i]) != set(range(len(CLASS_ORDER))):
        raise ValueError("Every one of the 31 labels must have train, validation and test examples")

    split_sizes = {}
    for split_name, rows in (("train", train_i), ("validation", val_i), ("test", test_i)):
        split_sizes[split_name] = {
            "total": int(len(rows)),
            "ArASL": int(np.sum(source_ids[rows] == 0)),
            "RGB_AASL": int(np.sum(source_ids[rows] == 1)),
        }
    print(
        f"clean usable samples={len(y)}; train={len(train_i)} val={len(val_i)} test={len(test_i)}; "
        f"ArASL={len(old_y_clean)} RGB_AASL={len(rgb_y_clean)}",
        flush=True,
    )
    print("RGB metadata=" + json.dumps(rgb_metadata, ensure_ascii=False), flush=True)
    print("old duplicate scan=" + json.dumps(old_hash_summary, ensure_ascii=False), flush=True)
    print(f"cross-source same-label duplicate rows retained={cross_source_same_label}; cross-label conflicts={len(cross_source_conflicts)}", flush=True)
    print("missed ArASL hands=" + json.dumps(old_missed, ensure_ascii=False), flush=True)

    model = build_model(len(CLASS_ORDER))
    train_counts = np.bincount(y[train_i], minlength=len(CLASS_ORDER))
    if np.any(train_counts == 0):
        raise ValueError("At least one class has no training samples")
    class_weights = {
        index: float(len(train_i) / (len(CLASS_ORDER) * count))
        for index, count in enumerate(train_counts)
    }
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=9, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5),
    ]
    history = model.fit(
        x[train_i], y[train_i],
        validation_data=(x[val_i], y[val_i]),
        epochs=args.epochs,
        batch_size=64,
        class_weight=class_weights,
        callbacks=callbacks,
        shuffle=True,
        verbose=2,
    )

    test_loss, test_accuracy = model.evaluate(x[test_i], y[test_i], verbose=0)
    probabilities = model.predict(x[test_i], batch_size=256, verbose=0)
    test_metrics = evaluate_predictions(y[test_i], probabilities, len(CLASS_ORDER))
    per_source_test = {}
    for source_id, source_name in ((0, "ArASL"), (1, "RGB_AASL")):
        selected = np.flatnonzero(source_ids[test_i] == source_id)
        if not len(selected):
            per_source_test[source_name] = {"support": 0, "accuracy": None, "loss": None}
            continue
        source_probabilities = probabilities[selected]
        source_labels = y[test_i][selected]
        source_eval = evaluate_predictions(source_labels, source_probabilities, len(CLASS_ORDER))
        per_source_test[source_name] = {
            "support": source_eval["support"],
            "accuracy": source_eval["accuracy"],
            "macro_accuracy": source_eval["macro_accuracy"],
            "loss": source_eval["loss"],
            "per_class": source_eval["per_class"],
        }

    usable_by_source_class = {
        "ArASL": {label: int(np.sum((source_ids == 0) & (y == index))) for index, label in enumerate(CLASS_ORDER)},
        "RGB_AASL": {label: int(np.sum((source_ids == 1) & (y == index))) for index, label in enumerate(CLASS_ORDER)},
    }
    metrics = {
        "model": "ishara-arabic31",
        "training_date": date.today().isoformat(),
        "source_datasets": [
            {"name": OLD_SOURCE, "url": OLD_SOURCE_URL, "license": "CC BY 4.0 as stated by the archive"},
            {
                "name": RGB_SOURCE,
                "url": RGB_SOURCE_URL,
                "original_dataset_url": RGB_ORIGINAL_URL,
                "paper_url": RGB_PAPER_URL,
                "license_status": "Project owner confirmed permission to train and publish a derived model. License metadata conflicts: paper states CC BY-NC-SA 4.0, original Kaggle metadata may say CC BY-SA 4.0, and the mirror says Unknown. Attribution is retained; raw images are not redistributed.",
            },
        ],
        "mapping_source": "ArASL class_mapping.csv plus AASL Table 2 from the primary paper; ALEF normalized to ا, AL mapped to لا, and LAA mapped to ال.",
        "class_count": len(CLASS_ORDER),
        "classes": [{"index": index, "ar": label, "name": CLASS_NAMES[label]} for index, label in enumerate(CLASS_ORDER)],
        "source_image_counts": {
            "ArASL": int(sum(old_raw_counts.values())),
            "RGB_AASL": int(rgb_metadata["source_images"]),
            "RGB_AASL_by_folder_label": rgb_metadata["raw_class_folder_counts"],
        },
        "rgb_image_audit": {
            "all_archive_images_crc_and_decode_valid": 7857,
            "exact_same_label_duplicate_files_retained": int(rgb_metadata["same_label_duplicate_files_retained"]),
            "cross_label_conflict_groups_removed": int(rgb_metadata["cross_label_conflict_groups_removed"]),
            "cross_label_conflict_files_excluded": int(rgb_metadata["cross_label_conflict_files_excluded"]),
            "invalid_decode_files": rgb_metadata["invalid_decode_files"],
            "max_detection_dimension": int(rgb_metadata["max_detection_dimension"]),
        },
        "duplicate_controls": {
            "ArASL_same_label_duplicate_files_retained": int(old_hash_summary["same_label_duplicate_files"]),
            "ArASL_cross_label_conflict_groups": int(old_hash_summary["cross_label_conflict_groups"]),
            "ArASL_feature_rows_excluded_for_label_conflicts": int(len(old_rows_to_remove)),
            "RGB_same_label_duplicates_between_sources_retained": int(cross_source_same_label),
            "cross_source_cross_label_conflict_groups": int(len(cross_source_conflicts)),
            "cross_source_conflict_examples": cross_source_conflicts[:20],
        },
        "input_features": "21 MediaPipe hand landmarks, wrist-relative and max-distance normalized to match browser input shape [1,63].",
        "split": {
            "method": "Within each source and output class, sort images by source numeric filename (ArASL) or filename rank (RGB AASL); first 70% train, next 15% validation, final 15% test. Exact same-label copies are retained as training rows and grouped by SHA-256; their copies are excluded from validation/test to prevent leakage and score inflation. Unique images retain their nominal split.",
            "signer_independent": False,
            "counts": split_sizes,
        },
        "usable_feature_counts_by_source_and_class": usable_by_source_class,
        "images_with_detected_hand": {"total": int(len(y)), "ArASL": int(len(old_y_clean)), "RGB_AASL": int(len(rgb_y_clean))},
        "missed_hand_by_source_class": {
            "ArASL": {str(key): int(value) for key, value in old_missed.items()},
            "RGB_AASL": rgb_metadata["hand_not_detected_by_label"],
        },
        "best_validation_accuracy": float(max(history.history["val_accuracy"])),
        "test_accuracy": float(test_accuracy),
        "test_loss": float(test_loss),
        "test_metrics": test_metrics,
        "test_metrics_by_source": per_source_test,
        "epochs_run": len(history.history["loss"]),
        "class_weights": {CLASS_ORDER[index]: value for index, value in class_weights.items()},
        "limitations": [
            "Both source datasets contain static alphabet images, not video sequences or sentence-level labels.",
            "Neither dataset provides reliable signer IDs; filename splits are not signer-independent and do not establish generalization to new people, cameras or live settings.",
            "The classifier chooses one of 31 supported classes even for unsupported gestures; raw softmax scores are not calibrated confidence.",
            "The source AASL paper reports 7,857 images but its Table 2 counts sum to 7,773; the downloaded archive itself was audited at 7,857 readable images, with Teh=311 and Tah=226.",
            "This is a general Arabic alphabet classifier and spelling aid, not an Egyptian vocabulary, word or sentence translator.",
        ],
    }

    args.output.mkdir(parents=True, exist_ok=True)
    args.labels_output.parent.mkdir(parents=True, exist_ok=True)
    labels_data = [
        {"id": str(index), "ar": label, "name": CLASS_NAMES[label]}
        for index, label in enumerate(CLASS_ORDER)
    ]
    args.labels_output.write_text(json.dumps(labels_data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.output / "classes.json").write_text(json.dumps(metrics["classes"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.output / "training_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    h5_path = Path("/tmp/ishara-arabic31-model.h5")
    model.save(str(h5_path), include_optimizer=False)
    exporter = Path(__file__).with_name("export_arasl_tfjs.py")
    subprocess.run(
        [sys.executable, str(exporter), "--input", str(h5_path), "--output", str(args.output)],
        check=True,
        env=os.environ.copy(),
    )
    print(json.dumps({
        "output": str(args.output),
        "labels": str(args.labels_output),
        "classes": len(CLASS_ORDER),
        "usable": len(y),
        "test_accuracy": float(test_accuracy),
        "best_validation_accuracy": float(max(history.history["val_accuracy"])),
        "per_source_test_accuracy": {key: value["accuracy"] for key, value in per_source_test.items()},
    }, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
