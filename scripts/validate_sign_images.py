#!/usr/bin/env python3
"""Validate a user-collected still-image sign dataset without modifying files.

Manifest paths are relative to the repository root. The validator checks labels,
consent flags, readable image files, duplicate content, and signer coverage. It
never copies, deletes, uploads, or augments images.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path

try:
    from PIL import Image, UnidentifiedImageError
except ImportError as exc:  # pragma: no cover - environment-dependent
    raise SystemExit("Missing Pillow. Install it with: python3 -m pip install Pillow") from exc

REQUIRED = {
    "relative_path", "class_id", "display_ar", "signer_id",
    "consent_verified", "source", "notes",
}
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Project root (default: current directory)")
    parser.add_argument("--min-images-per-class", type=int, default=1, help="Fail if any class has fewer images")
    parser.add_argument("--min-signers-per-class", type=int, default=1, help="Warn if any class has fewer distinct signers")
    args = parser.parse_args()

    manifest = args.manifest if args.manifest.is_absolute() else args.root / args.manifest
    if not manifest.is_file():
        print(f"ERROR: manifest not found: {manifest}", file=sys.stderr)
        return 2

    errors: list[str] = []
    warnings: list[str] = []
    class_counts: Counter[str] = Counter()
    class_signers: dict[str, set[str]] = defaultdict(set)
    class_names: dict[str, set[str]] = defaultdict(set)
    seen_paths: set[str] = set()
    seen_hashes: dict[str, str] = {}
    valid_rows = 0

    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or [])
        missing = REQUIRED - fields
        if missing:
            errors.append("Missing CSV columns: " + ", ".join(sorted(missing)))
        for line, row in enumerate(reader, start=2):
            if missing:
                break
            rel = (row.get("relative_path") or "").strip()
            class_id = (row.get("class_id") or "").strip()
            display_ar = (row.get("display_ar") or "").strip()
            signer_id = (row.get("signer_id") or "").strip()
            consent = (row.get("consent_verified") or "").strip().lower()
            source = (row.get("source") or "").strip()
            if not all((rel, class_id, display_ar, signer_id, source)):
                errors.append(f"Line {line}: relative_path, class_id, display_ar, signer_id and source are required")
                continue
            if consent not in {"yes", "true", "1"}:
                errors.append(f"Line {line}: consent_verified must be yes/true/1 before training")
                continue
            normalized = Path(rel)
            if normalized.is_absolute() or ".." in normalized.parts:
                errors.append(f"Line {line}: path must be relative and stay inside the project: {rel}")
                continue
            key = normalized.as_posix()
            if key in seen_paths:
                errors.append(f"Line {line}: duplicate relative_path: {key}")
                continue
            seen_paths.add(key)
            image_path = args.root / normalized
            if not image_path.is_file():
                errors.append(f"Line {line}: image file not found: {key}")
                continue
            if image_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                errors.append(f"Line {line}: unsupported image extension: {key}")
                continue
            try:
                with Image.open(image_path) as image:
                    image.verify()
                with Image.open(image_path) as image:
                    width, height = image.size
                    if width < 32 or height < 32:
                        errors.append(f"Line {line}: image is too small ({width}x{height}): {key}")
                        continue
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                errors.append(f"Line {line}: unreadable image {key}: {exc}")
                continue
            file_hash = digest(image_path)
            if file_hash in seen_hashes:
                warnings.append(f"Exact duplicate image on line {line}: {key} duplicates {seen_hashes[file_hash]}")
            else:
                seen_hashes[file_hash] = key
            class_counts[class_id] += 1
            class_signers[class_id].add(signer_id)
            class_names[class_id].add(display_ar)
            valid_rows += 1

    for class_id in sorted(class_counts):
        if len(class_names[class_id]) != 1:
            errors.append(f"Class {class_id}: display_ar is inconsistent: {sorted(class_names[class_id])}")
        if class_counts[class_id] < args.min_images_per_class:
            errors.append(f"Class {class_id}: {class_counts[class_id]} images; minimum is {args.min_images_per_class}")
        if len(class_signers[class_id]) < args.min_signers_per_class:
            warnings.append(f"Class {class_id}: only {len(class_signers[class_id])} distinct signer(s); signer-independent evaluation needs multiple signers")

    print(f"Valid image rows: {valid_rows}")
    print("Classes:")
    for class_id in sorted(class_counts):
        print(f"  {class_id}: {class_counts[class_id]} images, {len(class_signers[class_id])} signer(s), {next(iter(class_names[class_id]))}")
    for message in warnings:
        print("WARNING: " + message)
    for message in errors:
        print("ERROR: " + message, file=sys.stderr)
    print("Result: " + ("FAILED" if errors else "READY FOR REVIEW (not yet trained)"))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
