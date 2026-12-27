#!/usr/bin/env python3
"""Extract two-hand MediaPipe landmarks from unique ARSL-video clips.

The archive is read in place. Exact duplicate content is grouped by SHA-256,
files with conflicting class labels are excluded, and unique videos are split
per class before any frames are extracted. Output is a temporary JSONL file;
raw videos and extracted features are not committed to the site.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

LABELS = [
    "Alhamdulillah",
    "Good bye",
    "Good evening",
    "Good morning",
    "How are you",
    "I am fine",
    "I am pleased to meet you",
    "I am sorry",
    "Not bad",
    "Salam aleikum",
    "Sorry",
    "Thanks",
]
SEED = 20261217
SAMPLE_INTERVAL_MS = 150
WINDOW_FRAMES = 8
FEATURES_PER_HAND = 66
FEATURE_SIZE = 2 * FEATURES_PER_HAND


def slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


def hash_member(zf: zipfile.ZipFile, name: str) -> str:
    digest = hashlib.sha256()
    with zf.open(name) as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def discover_unique_videos(zf: zipfile.ZipFile) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    groups: dict[str, dict[str, Any]] = {}
    for info in zf.infolist():
        name = info.filename
        parts = name.split("/")
        if not name.lower().endswith(".mp4") or len(parts) < 3 or parts[0] not in {"train", "val"}:
            continue
        label = parts[1]
        if label not in LABELS:
            continue
        digest = hash_member(zf, name)
        record = groups.get(digest)
        if record is None:
            groups[digest] = {"sha256": digest, "labels": {label}, "members": [name]}
        else:
            record["labels"].add(label)
            record["members"].append(name)
    conflicts = {digest: sorted(row["labels"]) for digest, row in groups.items() if len(row["labels"]) != 1}
    usable = []
    for digest, row in groups.items():
        if len(row["labels"]) != 1:
            continue
        label = next(iter(row["labels"]))
        preferred = sorted(row["members"], key=lambda item: (not item.startswith("train/"), item))[0]
        usable.append({"sha256": digest, "label": label, "archive_path": preferred, "duplicate_paths": row["members"]})
    return usable, conflicts


def split_videos(videos: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for class_index, label in enumerate(LABELS):
        class_videos = [video for video in videos if video["label"] == label]
        rng = random.Random(SEED + class_index)
        class_videos.sort(key=lambda row: row["sha256"])
        rng.shuffle(class_videos)
        if len(class_videos) < 3:
            raise RuntimeError(f"Need at least 3 unique non-conflicting videos for {label}; got {len(class_videos)}")
        n_test = max(1, round(len(class_videos) * 0.15))
        n_val = max(1, round(len(class_videos) * 0.15))
        for index, video in enumerate(class_videos):
            split = "test" if index < n_test else "validation" if index < n_test + n_val else "train"
            result.append({**video, "label_id": class_index, "split": split})
    return result


def encode_hand(hand: Any) -> list[float]:
    points = [(float(point.x), float(point.y), float(point.z)) for point in hand]
    wrist = points[0]
    relative = []
    scale = 0.0
    for x, y, z in points:
        dx, dy, dz = x - wrist[0], y - wrist[1], z - wrist[2]
        relative.extend((dx, dy, dz))
        scale = max(scale, (dx * dx + dy * dy + dz * dz) ** 0.5)
    scale = scale or 1.0
    return [1.0, wrist[0], wrist[1], *(round(value / scale, 5) for value in relative)]


def extract_video(video_path: Path, landmarker: Any, cv2: Any, mp: Any, timestamp_offset_ms: int = 0) -> list[list[float]]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS)) or 25.0
    interval_frames = max(1, round(fps * SAMPLE_INTERVAL_MS / 1000.0))
    frame_index = 0
    features: list[list[float]] = []
    while True:
        ok, bgr = capture.read()
        if not ok:
            break
        if frame_index % interval_frames == 0:
            timestamp_ms = timestamp_offset_ms + round(frame_index * 1000.0 / fps)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(image, timestamp_ms)
            hands = [encode_hand(hand) for hand in result.hand_landmarks]
            hands.sort(key=lambda row: row[1] if row[0] else 2.0)
            if len(hands) > 2:
                hands = hands[:2]
            while len(hands) < 2:
                hands.append([0.0] * FEATURES_PER_HAND)
            features.append(hands[0] + hands[1])
        frame_index += 1
    capture.release()
    return features


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", default="/tmp/ishara-arslv-videos.zip")
    parser.add_argument("--hand-model", default="client/public/models/hand_landmarker.task")
    parser.add_argument("--work-dir", default="/tmp/ishara-arslv12-training")
    parser.add_argument("--output", default="/tmp/ishara-arslv12-features.jsonl")
    args = parser.parse_args()

    archive = Path(args.archive)
    hand_model = Path(args.hand_model)
    work_dir = Path(args.work_dir)
    if not archive.is_file() or not hand_model.is_file():
        raise FileNotFoundError("The archive or the project's MediaPipe hand model is missing")

    import cv2
    import mediapipe as mp

    work_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        unique, conflicts = discover_unique_videos(zf)
        assigned = split_videos(unique)
        records = []
        for row in assigned:
            local_path = work_dir / "videos" / f"{slug(row['label'])}-{row['sha256'][:12]}.mp4"
            local_path.parent.mkdir(parents=True, exist_ok=True)
            if not local_path.exists():
                with zf.open(row["archive_path"]) as source, local_path.open("wb") as target:
                    shutil.copyfileobj(source, target, length=1024 * 1024)
            records.append({**row, "local_path": str(local_path)})

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(hand_model.resolve())),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.35,
        min_hand_presence_confidence=0.35,
        min_tracking_confidence=0.35,
    )
    counts: Counter[str] = Counter()
    split_counts: dict[str, Counter[str]] = {split: Counter() for split in ("train", "validation", "test")}
    with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
        with Path(args.output).open("w", encoding="utf-8") as output:
            header = {
                "meta": {
                    "dataset": "ARSLVideoDataset",
                    "source": "https://www.kaggle.com/datasets/mohamedsaeed823/arslvideodataset",
                    "license": "CC0 as stated on the dataset page",
                    "labels": LABELS,
                    "featureSize": FEATURE_SIZE,
                    "featureLayout": "two hands sorted by x; each hand: present, wrist x, wrist y, 21 wrist-relative xyz landmarks normalized by hand extent",
                    "sampleIntervalMs": SAMPLE_INTERVAL_MS,
                    "windowFrames": WINDOW_FRAMES,
                    "splitUnit": "unique SHA-256 video content, stratified per class; exact duplicates are assigned once",
                    "seed": SEED,
                    "warning": "The source has no signer identifiers; validation/test are video-disjoint only, not signer-independent.",
                    "conflictingHashes": conflicts,
                    "usableUniqueVideos": len(records),
                    "excludedConflictingHashes": len(conflicts),
                }
            }
            output.write(json.dumps(header, ensure_ascii=False) + "\n")
            for index, row in enumerate(records, start=1):
                frames = extract_video(Path(row["local_path"]), landmarker, cv2, mp, timestamp_offset_ms=(index - 1) * 1_000_000)
                if len(frames) < 2:
                    raise RuntimeError(f"Too few decoded frames in {row['archive_path']}")
                counts[row["label"]] += len(frames)
                split_counts[row["split"]][row["label"]] += 1
                sample = {
                    "video": row["sha256"],
                    "label": row["label"],
                    "labelId": row["label_id"],
                    "split": row["split"],
                    "frames": frames,
                    "frameCount": len(frames),
                    "landmarkFrames": sum(1 for frame in frames if frame[0] or frame[FEATURES_PER_HAND]),
                }
                output.write(json.dumps(sample, separators=(",", ":")) + "\n")
                print(f"[{index}/{len(records)}] {row['split']:10} {row['label']:28} frames={len(frames):3} hand_frames={sample['landmarkFrames']:3}", flush=True)

    report = {
        "uniqueVideos": len(records),
        "conflictingLabelHashesExcluded": len(conflicts),
        "frameCountsByLabel": dict(counts),
        "videoCountsBySplitAndLabel": {key: dict(value) for key, value in split_counts.items()},
        "featureFile": str(Path(args.output)),
        "caveat": "This feature extraction does not establish camera accuracy; the source has no signer-independent held-out set.",
    }
    report_path = Path(args.output).with_suffix(".extraction-report.json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
