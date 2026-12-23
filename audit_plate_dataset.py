from __future__ import annotations

import csv
import hashlib
import math
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image, ImageOps


ROOT = Path(r"D:\Plate-Data")
OUT = ROOT / "audit_report"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SPLIT_ALIASES = {"train": "train", "valid": "valid", "val": "valid", "test": "test"}
EXPECTED_CLASS_ID = 0
EXPECTED_CLASS_NAME = "license_plate"
SMALL_W = 256
SMALL_H = 256
ABNORMAL_ASPECT = 4.0
PHASH_BITS = 64
PHASH_MAX_DISTANCE = 6
CROP_PHASH_MAX_DISTANCE = 4
BLUR_LAPLACIAN_THRESHOLD = 30.0
KEYWORD_RE = re.compile(
    r"(?:^|[_\-.])(generated?|synthetic|synth|brightness|bright|dark|rotate[dn]?|rotation|"
    r"blur(?:red)?|noise|noisy|augment(?:ed|ation)?|aug|crop(?:ped)?|copy|duplicate|"
    r"resize[dn]?|preprocess(?:ed|ing)?)(?:$|[_\-.])",
    re.IGNORECASE,
)
RF_RE = re.compile(r"(?:_|\.)(?:jpg|jpeg|png|bmp|webp)\.rf\.[0-9a-f]{16,}\.(?:jpg|jpeg|png|bmp|webp)$", re.IGNORECASE)
ORIGINAL_KEY_RE = re.compile(r"_(?:jpg|jpeg|png|bmp|webp)\.rf\.[0-9a-f]{16,}$", re.IGNORECASE)


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT)).replace("\\", "/")


def split_from_path(path: Path) -> tuple[str | None, str | None]:
    raw = None
    for part in path.relative_to(ROOT).parts:
        low = part.lower()
        if low in SPLIT_ALIASES:
            raw = low
            return SPLIT_ALIASES[low], raw
    return None, None


def dataset_from_path(path: Path) -> str:
    return path.relative_to(ROOT).parts[0]


def logical_key(path: Path, kind: str) -> tuple[str, str, str] | None:
    parts = list(path.relative_to(ROOT).parts)
    dataset = parts[0]
    lows = [p.lower() for p in parts]
    split_idx = next((i for i, p in enumerate(lows) if p in SPLIT_ALIASES), None)
    if split_idx is None:
        return None
    split = SPLIT_ALIASES[lows[split_idx]]
    marker = "images" if kind == "image" else "labels"
    marker_idx = next((i for i, p in enumerate(lows) if p == marker), None)
    if marker_idx is None:
        tail = parts[split_idx + 1 :]
    elif marker_idx < split_idx:
        tail = parts[split_idx + 1 :]
    else:
        tail = parts[marker_idx + 1 :]
    if not tail:
        return None
    tail[-1] = str(Path(tail[-1]).with_suffix(""))
    return dataset, split, "/".join(tail).lower()


def phash64(gray: np.ndarray) -> int:
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(small)[:8, :8]
    flat = dct.flatten()
    median = float(np.median(flat[1:]))
    bits = flat > median
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def phash_variants(gray: np.ndarray) -> dict[str, int]:
    result = {
        "r0": phash64(gray),
        "r90": phash64(np.rot90(gray, 1)),
        "r180": phash64(np.rot90(gray, 2)),
        "r270": phash64(np.rot90(gray, 3)),
    }
    h, w = gray.shape[:2]
    for ratio, name in ((0.85, "crop85"), (0.70, "crop70")):
        nw, nh = max(1, int(w * ratio)), max(1, int(h * ratio))
        x0, y0 = (w - nw) // 2, (h - nh) // 2
        result[name] = phash64(gray[y0 : y0 + nh, x0 : x0 + nw])
    return result


def normalized_source_key(path: Path) -> str:
    stem = path.stem.lower()
    stem = ORIGINAL_KEY_RE.sub("", stem)
    stem = re.sub(
        r"(?:^|[_\-.])(generated?|synthetic|synth|brightness|bright|dark|rotate[dn]?|rotation|"
        r"blur(?:red)?|noise|noisy|augment(?:ed|ation)?|aug|crop(?:ped)?|copy|duplicate|"
        r"resize[dn]?|preprocess(?:ed|ing)?)(?:[_\-.]|$)",
        "_",
        stem,
        flags=re.IGNORECASE,
    )
    return re.sub(r"[_\-.]+", "_", stem).strip("_")


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=float), q))


def fmt_num(value: float | int | None, digits: int = 4) -> str:
    if value is None:
        return ""
    if isinstance(value, int):
        return str(value)
    return f"{value:.{digits}f}"


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def best_hash_match(a: dict[str, int], b: dict[str, int]) -> tuple[int, str]:
    candidates: list[tuple[int, str]] = []
    for key in ("r0", "r90", "r180", "r270"):
        candidates.append(((a[key] ^ b["r0"]).bit_count(), f"{key}-vs-r0"))
    for key in ("crop85", "crop70"):
        candidates.append(((a[key] ^ b["r0"]).bit_count(), f"{key}-vs-r0"))
        candidates.append(((a["r0"] ^ b[key]).bit_count(), f"r0-vs-{key}"))
    return min(candidates, key=lambda x: x[0])


def main() -> int:
    started = time.time()
    if not ROOT.is_dir():
        raise SystemExit(f"Dataset root does not exist: {ROOT}")
    OUT.mkdir(parents=True, exist_ok=True)

    all_files = [p for p in ROOT.rglob("*") if p.is_file() and OUT not in p.parents]
    image_paths = sorted((p for p in all_files if p.suffix.lower() in IMAGE_EXTS), key=lambda p: rel(p).lower())
    label_paths = sorted(
        (p for p in all_files if p.suffix.lower() == ".txt" and "labels" in [x.lower() for x in p.parts]),
        key=lambda p: rel(p).lower(),
    )
    yaml_paths = sorted(p for p in all_files if p.suffix.lower() in {".yaml", ".yml"})
    readme_paths = sorted(p for p in all_files if p.name.lower().startswith("readme") and p.suffix.lower() == ".txt")

    invalid_rows: list[dict] = []
    augmentation_rows: list[dict] = []
    images: list[dict] = []
    image_by_key: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    label_by_key: dict[tuple[str, str, str], list[Path]] = defaultdict(list)
    stats = defaultdict(lambda: defaultdict(int))
    dims = defaultdict(list)
    bbox_values = defaultdict(lambda: {"w": [], "h": [], "area": [], "aspect": [], "per_image": []})
    class_counts = defaultdict(Counter)
    raw_class_counts = defaultdict(Counter)
    token_count_counts = defaultdict(Counter)
    image_format_counts = defaultdict(Counter)
    dimension_counts = defaultdict(Counter)

    for idx, path in enumerate(image_paths, 1):
        dataset = dataset_from_path(path)
        split, raw_split = split_from_path(path)
        split = split or "unsplit"
        group = (dataset, split)
        rec = {
            "path": path,
            "relative_path": rel(path),
            "dataset": dataset,
            "split": split,
            "raw_split": raw_split or "",
            "readable": False,
            "sha256": "",
            "phashes": {},
            "source_key": normalized_source_key(path),
            "width": None,
            "height": None,
            "format": "",
            "exif_orientation": None,
            "blur_score": None,
            "signals": [],
        }
        stats[group]["images"] += 1
        stats[("ALL", split)]["images"] += 1
        try:
            with path.open("rb") as f:
                rec["sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
            with Image.open(path) as probe:
                probe.verify()
            with Image.open(path) as pil:
                rec["format"] = pil.format or path.suffix.lstrip(".").upper()
                exif = pil.getexif()
                orientation = exif.get(274) if exif else None
                rec["exif_orientation"] = orientation
                oriented = ImageOps.exif_transpose(pil).convert("RGB")
                oriented.load()
                w, h = oriented.size
                rec["width"], rec["height"] = w, h
                arr = np.asarray(oriented)
                gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
                rec["phashes"] = phash_variants(gray)
                rec["blur_score"] = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            rec["readable"] = True
            stats[group]["readable_images"] += 1
            stats[("ALL", split)]["readable_images"] += 1
            image_format_counts[group][rec["format"]] += 1
            image_format_counts[("ALL", split)][rec["format"]] += 1
            dimension_counts[group][f"{w}x{h}"] += 1
            dimension_counts[("ALL", split)][f"{w}x{h}"] += 1
            dims[group].append((w, h))
            dims[("ALL", split)].append((w, h))
            if w < SMALL_W or h < SMALL_H:
                rec["signals"].append("too_small")
                stats[group]["too_small"] += 1
                stats[("ALL", split)]["too_small"] += 1
            aspect = w / h if h else math.inf
            if aspect >= ABNORMAL_ASPECT or aspect <= 1 / ABNORMAL_ASPECT:
                rec["signals"].append("abnormal_aspect_ratio")
                stats[group]["abnormal_aspect"] += 1
                stats[("ALL", split)]["abnormal_aspect"] += 1
            if orientation not in (None, 1):
                rec["signals"].append(f"exif_orientation_{orientation}")
                stats[group]["exif_orientation"] += 1
                stats[("ALL", split)]["exif_orientation"] += 1
            if rec["blur_score"] < BLUR_LAPLACIAN_THRESHOLD:
                rec["signals"].append("pixel_blur_low_laplacian")
                stats[group]["blur_signal"] += 1
                stats[("ALL", split)]["blur_signal"] += 1
        except Exception as exc:
            stats[group]["corrupt_images"] += 1
            stats[("ALL", split)]["corrupt_images"] += 1
            invalid_rows.append(
                {
                    "dataset": dataset,
                    "split": split,
                    "image_path": str(path),
                    "label_path": "",
                    "line_number": "",
                    "severity": "error",
                    "issue_type": "unreadable_image",
                    "details": f"{type(exc).__name__}: {exc}",
                    "raw_line": "",
                }
            )

        name_hits = sorted({m.group(1).lower() for m in KEYWORD_RE.finditer(path.name)})
        if name_hits:
            rec["signals"].append("filename_keywords:" + "|".join(name_hits))
        if RF_RE.search(path.name.lower()):
            rec["signals"].append("roboflow_export_derivative_name")
        if rec["signals"]:
            augmentation_rows.append(
                {
                    "dataset": dataset,
                    "split": split,
                    "image_path": str(path),
                    "signals": ";".join(rec["signals"]),
                    "filename_keywords": "|".join(name_hits),
                    "source_key": rec["source_key"],
                    "width": rec["width"] if rec["width"] is not None else "",
                    "height": rec["height"] if rec["height"] is not None else "",
                    "exif_orientation": rec["exif_orientation"] if rec["exif_orientation"] is not None else "",
                    "blur_laplacian_variance": fmt_num(rec["blur_score"], 3),
                    "likely_cross_split_leakage": "",
                    "related_cross_split_paths": "",
                }
            )
        images.append(rec)
        key = logical_key(path, "image")
        if key:
            image_by_key[key].append(rec)
        if idx % 1000 == 0:
            print(f"Scanned images: {idx}/{len(image_paths)}", flush=True)

    for path in label_paths:
        key = logical_key(path, "label")
        if key:
            label_by_key[key].append(path)
            dataset, split, _ = key
        else:
            dataset = dataset_from_path(path)
            split, _ = split_from_path(path)
            split = split or "unsplit"
        stats[(dataset, split)]["labels"] += 1
        stats[("ALL", split)]["labels"] += 1

    all_keys = sorted(set(image_by_key) | set(label_by_key))
    valid_objects_by_key: dict[tuple[str, str, str], int] = {}
    for key in all_keys:
        dataset, split, _ = key
        imgs = image_by_key.get(key, [])
        labels = label_by_key.get(key, [])
        if len(imgs) > 1:
            for img in imgs:
                invalid_rows.append(
                    {
                        "dataset": dataset,
                        "split": split,
                        "image_path": str(img["path"]),
                        "label_path": str(labels[0]) if labels else "",
                        "line_number": "",
                        "severity": "error",
                        "issue_type": "ambiguous_duplicate_image_stem",
                        "details": f"{len(imgs)} images map to the same logical label key",
                        "raw_line": "",
                    }
                )
        if len(labels) > 1:
            for label in labels:
                invalid_rows.append(
                    {
                        "dataset": dataset,
                        "split": split,
                        "image_path": str(imgs[0]["path"]) if imgs else "",
                        "label_path": str(label),
                        "line_number": "",
                        "severity": "error",
                        "issue_type": "ambiguous_duplicate_label_stem",
                        "details": f"{len(labels)} labels map to the same logical image key",
                        "raw_line": "",
                    }
                )
        if not labels:
            for img in imgs:
                stats[(dataset, split)]["missing_labels"] += 1
                stats[("ALL", split)]["missing_labels"] += 1
                invalid_rows.append(
                    {
                        "dataset": dataset,
                        "split": split,
                        "image_path": str(img["path"]),
                        "label_path": "",
                        "line_number": "",
                        "severity": "error",
                        "issue_type": "missing_label",
                        "details": "No corresponding YOLO .txt label",
                        "raw_line": "",
                    }
                )
            continue
        if not imgs:
            for label in labels:
                stats[(dataset, split)]["orphan_labels"] += 1
                stats[("ALL", split)]["orphan_labels"] += 1
                invalid_rows.append(
                    {
                        "dataset": dataset,
                        "split": split,
                        "image_path": "",
                        "label_path": str(label),
                        "line_number": "",
                        "severity": "error",
                        "issue_type": "orphan_label",
                        "details": "No corresponding image",
                        "raw_line": "",
                    }
                )
            continue

        stats[(dataset, split)]["matched_pairs"] += min(len(imgs), len(labels))
        stats[("ALL", split)]["matched_pairs"] += min(len(imgs), len(labels))
        label = labels[0]
        try:
            content = label.read_text(encoding="utf-8-sig")
        except Exception as exc:
            invalid_rows.append(
                {
                    "dataset": dataset,
                    "split": split,
                    "image_path": str(imgs[0]["path"]),
                    "label_path": str(label),
                    "line_number": "",
                    "severity": "error",
                    "issue_type": "unreadable_label",
                    "details": f"{type(exc).__name__}: {exc}",
                    "raw_line": "",
                }
            )
            stats[(dataset, split)]["invalid_label_rows"] += 1
            stats[("ALL", split)]["invalid_label_rows"] += 1
            continue
        lines = content.splitlines()
        nonempty = [(i, line.strip()) for i, line in enumerate(lines, 1) if line.strip()]
        if not nonempty:
            stats[(dataset, split)]["empty_labels"] += 1
            stats[("ALL", split)]["empty_labels"] += 1
            invalid_rows.append(
                {
                    "dataset": dataset,
                    "split": split,
                    "image_path": str(imgs[0]["path"]),
                    "label_path": str(label),
                    "line_number": "",
                    "severity": "warning",
                    "issue_type": "empty_label",
                    "details": "Label file contains no objects; verify this is an intended negative image",
                    "raw_line": "",
                }
            )
        valid_count = 0
        seen_boxes: set[tuple[float, ...]] = set()
        for line_number, line in nonempty:
            tokens = line.split()
            for g in ((dataset, split), ("ALL", split)):
                token_count_counts[g][len(tokens)] += 1
            try:
                head_class = float(tokens[0])
                if math.isfinite(head_class) and head_class == int(head_class):
                    for g in ((dataset, split), ("ALL", split)):
                        raw_class_counts[g][int(head_class)] += 1
                    if len(tokens) != 5 and int(head_class) != EXPECTED_CLASS_ID:
                        invalid_rows.append(
                            {
                                "dataset": dataset,
                                "split": split,
                                "image_path": str(imgs[0]["path"]),
                                "label_path": str(label),
                                "line_number": line_number,
                                "severity": "error",
                                "issue_type": "invalid_class_id_for_one_class_task",
                                "details": f"Expected 0, found {int(head_class)} (row is also not 5-field detection format)",
                                "raw_line": line,
                            }
                        )
            except (ValueError, IndexError):
                pass
            issue = None
            details = ""
            values: list[float] = []
            if len(tokens) != 5:
                issue = "wrong_field_count"
                details = f"Expected 5 values, found {len(tokens)}"
            else:
                try:
                    values = [float(x) for x in tokens]
                except ValueError as exc:
                    issue = "non_numeric_value"
                    details = str(exc)
            if values and not all(math.isfinite(v) for v in values):
                issue = "non_finite_value"
                details = "NaN or infinity is not allowed"
            if issue:
                stats[(dataset, split)]["invalid_label_rows"] += 1
                stats[("ALL", split)]["invalid_label_rows"] += 1
                invalid_rows.append(
                    {
                        "dataset": dataset,
                        "split": split,
                        "image_path": str(imgs[0]["path"]),
                        "label_path": str(label),
                        "line_number": line_number,
                        "severity": "error",
                        "issue_type": issue,
                        "details": details,
                        "raw_line": line,
                    }
                )
                continue
            class_raw, xc, yc, bw, bh = values
            row_issues: list[tuple[str, str]] = []
            if class_raw != int(class_raw):
                row_issues.append(("non_integer_class_id", f"class_id={class_raw}"))
            class_id = int(class_raw)
            if class_id != EXPECTED_CLASS_ID:
                row_issues.append(("invalid_class_id_for_one_class_task", f"Expected 0, found {class_id}"))
            if not all(0 <= v <= 1 for v in (xc, yc, bw, bh)):
                row_issues.append(("coordinate_out_of_range", f"xc={xc}, yc={yc}, w={bw}, h={bh}"))
            if bw <= 0 or bh <= 0:
                row_issues.append(("non_positive_bbox_size", f"w={bw}, h={bh}"))
            x1, y1, x2, y2 = xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2
            if x1 < -1e-9 or y1 < -1e-9 or x2 > 1 + 1e-9 or y2 > 1 + 1e-9:
                row_issues.append(("bbox_exceeds_image_boundary", f"corners=({x1},{y1})-({x2},{y2})"))
            box_key = tuple(round(v, 10) for v in values)
            if box_key in seen_boxes:
                row_issues.append(("duplicate_bbox_line", "Exact duplicate annotation in the same label file"))
            seen_boxes.add(box_key)
            for issue_type, issue_details in row_issues:
                severity = "error" if issue_type != "duplicate_bbox_line" else "warning"
                invalid_rows.append(
                    {
                        "dataset": dataset,
                        "split": split,
                        "image_path": str(imgs[0]["path"]),
                        "label_path": str(label),
                        "line_number": line_number,
                        "severity": severity,
                        "issue_type": issue_type,
                        "details": issue_details,
                        "raw_line": line,
                    }
                )
                stats[(dataset, split)]["invalid_label_rows"] += int(severity == "error")
                stats[("ALL", split)]["invalid_label_rows"] += int(severity == "error")
            if row_issues:
                continue
            valid_count += 1
            for g in ((dataset, split), ("ALL", split)):
                stats[g]["objects"] += 1
                class_counts[g][class_id] += 1
                bbox_values[g]["w"].append(bw)
                bbox_values[g]["h"].append(bh)
                bbox_values[g]["area"].append(bw * bh)
                bbox_values[g]["aspect"].append(bw / bh)
        valid_objects_by_key[key] = valid_count
        bbox_values[(dataset, split)]["per_image"].append(valid_count)
        bbox_values[("ALL", split)]["per_image"].append(valid_count)

    sha_groups: dict[str, list[dict]] = defaultdict(list)
    for image in images:
        if image["sha256"]:
            sha_groups[image["sha256"]].append(image)
    duplicate_rows: list[dict] = []
    duplicate_group_id = 0
    for digest, group_images in sorted(sha_groups.items()):
        if len(group_images) < 2:
            continue
        duplicate_group_id += 1
        split_set = sorted({x["split"] for x in group_images})
        dataset_set = sorted({x["dataset"] for x in group_images})
        cross_split = len(split_set) > 1
        for image in group_images:
            duplicate_rows.append(
                {
                    "duplicate_group_id": duplicate_group_id,
                    "sha256": digest,
                    "group_size": len(group_images),
                    "dataset": image["dataset"],
                    "split": image["split"],
                    "image_path": str(image["path"]),
                    "cross_split": str(cross_split).lower(),
                    "all_splits": "|".join(split_set),
                    "all_datasets": "|".join(dataset_set),
                }
            )
            stats[(image["dataset"], image["split"])]["exact_duplicate_images"] += 1
            stats[("ALL", image["split"])]["exact_duplicate_images"] += 1
            if cross_split:
                stats[(image["dataset"], image["split"])]["cross_split_exact_duplicate_images"] += 1
                stats[("ALL", image["split"])]["cross_split_exact_duplicate_images"] += 1

    readable = [x for x in images if x["readable"]]
    by_split = defaultdict(list)
    for image in readable:
        by_split[image["split"]].append(image)
    cross_pairs = [("train", "valid"), ("train", "test"), ("valid", "test")]
    near_rows: list[dict] = []
    near_images_cross = defaultdict(set)
    exact_pair_set = set()
    for group_images in sha_groups.values():
        if len(group_images) > 1:
            for a in group_images:
                for b in group_images:
                    if a["relative_path"] < b["relative_path"]:
                        exact_pair_set.add((a["relative_path"], b["relative_path"]))

    for split_a, split_b in cross_pairs:
        list_a, list_b = by_split[split_a], by_split[split_b]
        print(f"Comparing perceptual hashes: {split_a}({len(list_a)}) vs {split_b}({len(list_b)})", flush=True)
        for a in list_a:
            for b in list_b:
                if a["sha256"] == b["sha256"]:
                    continue
                distance, method = best_hash_match(a["phashes"], b["phashes"])
                is_crop = "crop" in method
                threshold = CROP_PHASH_MAX_DISTANCE if is_crop else PHASH_MAX_DISTANCE
                if distance > threshold:
                    continue
                similarity = 100.0 * (1.0 - distance / PHASH_BITS)
                same_source = bool(a["source_key"] and a["source_key"] == b["source_key"])
                relationship = "rotation_or_visual_variant" if method.startswith(("r90", "r180", "r270")) else "crop_or_visual_variant" if is_crop else "near_duplicate"
                if same_source:
                    relationship += ";same_normalized_source_name"
                near_rows.append(
                    {
                        "pair_id": len(near_rows) + 1,
                        "dataset_a": a["dataset"],
                        "split_a": a["split"],
                        "image_a": str(a["path"]),
                        "dataset_b": b["dataset"],
                        "split_b": b["split"],
                        "image_b": str(b["path"]),
                        "phash_hamming_distance": distance,
                        "similarity_percent": f"{similarity:.3f}",
                        "comparison_variant": method,
                        "relationship": relationship,
                        "same_normalized_source_name": str(same_source).lower(),
                        "sha256_equal": "false",
                    }
                )
                near_images_cross[(a["dataset"], a["split"])].add(a["relative_path"])
                near_images_cross[(b["dataset"], b["split"])].add(b["relative_path"])
                near_images_cross[("ALL", a["split"])].add(a["relative_path"])
                near_images_cross[("ALL", b["split"])].add(b["relative_path"])

    source_groups = defaultdict(list)
    for image in images:
        if image["source_key"]:
            source_groups[image["source_key"]].append(image)
    source_cross = {}
    for source_key, group_images in source_groups.items():
        if len({x["split"] for x in group_images}) > 1:
            for image in group_images:
                related = [str(x["path"]) for x in group_images if x["split"] != image["split"]]
                if related:
                    source_cross[image["relative_path"]] = related
    augmentation_by_rel = {str(Path(r["image_path"]).relative_to(ROOT)).replace("\\", "/"): r for r in augmentation_rows}
    for image in images:
        related = source_cross.get(image["relative_path"], [])
        if not related:
            continue
        row = augmentation_by_rel.get(image["relative_path"])
        if row is None:
            row = {
                "dataset": image["dataset"],
                "split": image["split"],
                "image_path": str(image["path"]),
                "signals": "same_normalized_source_name_across_splits",
                "filename_keywords": "",
                "source_key": image["source_key"],
                "width": image["width"] if image["width"] is not None else "",
                "height": image["height"] if image["height"] is not None else "",
                "exif_orientation": image["exif_orientation"] if image["exif_orientation"] is not None else "",
                "blur_laplacian_variance": fmt_num(image["blur_score"], 3),
                "likely_cross_split_leakage": "true",
                "related_cross_split_paths": "|".join(related),
            }
            augmentation_rows.append(row)
        else:
            if "same_normalized_source_name_across_splits" not in row["signals"]:
                row["signals"] += ";same_normalized_source_name_across_splits"
            row["likely_cross_split_leakage"] = "true"
            row["related_cross_split_paths"] = "|".join(related)

    yaml_rows: list[dict] = []
    yaml_blockers: list[str] = []
    for path in yaml_paths:
        dataset = dataset_from_path(path)
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8-sig")) or {}
            nc = data.get("nc")
            names = data.get("names")
            if isinstance(names, dict):
                names_list = [str(names[k]) for k in sorted(names)]
            elif isinstance(names, list):
                names_list = [str(x) for x in names]
            else:
                names_list = []
            class_ok = nc == 1 and len(names_list) == 1 and names_list[0].lower().replace("-", "_") in {"license_plate", "plate"}
            if not class_ok:
                yaml_blockers.append(f"{rel(path)}: nc={nc}, names={names_list}")
            for yaml_key in ("train", "val", "test"):
                value = data.get(yaml_key)
                resolved = (path.parent / str(value)).resolve() if value else None
                exists = bool(resolved and resolved.exists())
                yaml_rows.append(
                    {
                        "dataset": dataset,
                        "yaml_path": str(path),
                        "key": yaml_key,
                        "configured_value": value if value is not None else "",
                        "resolved_path": str(resolved) if resolved else "",
                        "path_exists": exists,
                        "nc": nc if nc is not None else "",
                        "names": repr(names_list),
                        "one_class_license_plate_ok": class_ok,
                    }
                )
                if not exists:
                    yaml_blockers.append(f"{rel(path)}: {yaml_key} -> {resolved or '(missing key)'} does not exist")
        except Exception as exc:
            yaml_blockers.append(f"{rel(path)}: cannot parse ({type(exc).__name__}: {exc})")

    datasets = sorted({dataset_from_path(p) for p in image_paths + label_paths} | {dataset_from_path(p) for p in yaml_paths})
    for dataset in datasets:
        if not any(dataset_from_path(p) == dataset for p in yaml_paths):
            yaml_blockers.append(f"{dataset}: missing data.yaml/dataset.yaml")

    readme_text = {}
    for path in readme_paths:
        try:
            readme_text[rel(path)] = path.read_text(encoding="utf-8-sig", errors="replace")
        except Exception:
            pass
    preprocessing_lines = []
    for readme_rel, text in readme_text.items():
        for line in text.splitlines():
            if line.strip().startswith("*") or "augmentation" in line.lower():
                if any(word in line.lower() for word in ("orientation", "resize", "augmentation")):
                    preprocessing_lines.append(f"{readme_rel}: {line.strip()}")

    for g, items in near_images_cross.items():
        stats[g]["cross_split_near_duplicate_images"] = len(items)
    for row in augmentation_rows:
        g = (row["dataset"], row["split"])
        stats[g]["augmentation_signal_images"] += 1
        stats[("ALL", row["split"])]["augmentation_signal_images"] += 1

    split_rows: list[dict] = []
    row_groups = []
    for dataset in datasets:
        for split in ("train", "valid", "test"):
            row_groups.append((dataset, split))
    for split in ("train", "valid", "test"):
        row_groups.append(("ALL", split))
    for group in row_groups:
        dataset, split = group
        st = stats[group]
        group_dims = dims[group]
        widths = [x[0] for x in group_dims]
        heights = [x[1] for x in group_dims]
        boxes = bbox_values[group]
        split_rows.append(
            {
                "dataset": dataset,
                "split": split,
                "image_count": st["images"],
                "label_count": st["labels"],
                "matched_pairs": st["matched_pairs"],
                "missing_labels": st["missing_labels"],
                "orphan_labels": st["orphan_labels"],
                "readable_images": st["readable_images"],
                "corrupt_images": st["corrupt_images"],
                "object_count_valid": st["objects"],
                "empty_labels": st["empty_labels"],
                "invalid_label_rows": st["invalid_label_rows"],
                "class_0_objects_valid": class_counts[group][0],
                "other_class_objects_valid": sum(v for k, v in class_counts[group].items() if k != 0),
                "raw_class_distribution_all_rows": ";".join(f"{k}:{v}" for k, v in sorted(raw_class_counts[group].items())),
                "label_token_count_distribution": ";".join(f"{k}:{v}" for k, v in sorted(token_count_counts[group].items())),
                "polygon_candidate_rows": sum(v for k, v in token_count_counts[group].items() if k >= 7 and k % 2 == 1),
                "objects_per_image_mean": fmt_num(statistics.fmean(boxes["per_image"]) if boxes["per_image"] else None),
                "objects_per_image_p50": fmt_num(percentile(boxes["per_image"], 50)),
                "objects_per_image_max": max(boxes["per_image"]) if boxes["per_image"] else "",
                "bbox_width_p05": fmt_num(percentile(boxes["w"], 5)),
                "bbox_width_p50": fmt_num(percentile(boxes["w"], 50)),
                "bbox_width_p95": fmt_num(percentile(boxes["w"], 95)),
                "bbox_height_p05": fmt_num(percentile(boxes["h"], 5)),
                "bbox_height_p50": fmt_num(percentile(boxes["h"], 50)),
                "bbox_height_p95": fmt_num(percentile(boxes["h"], 95)),
                "bbox_area_p05": fmt_num(percentile(boxes["area"], 5), 6),
                "bbox_area_p50": fmt_num(percentile(boxes["area"], 50), 6),
                "bbox_area_p95": fmt_num(percentile(boxes["area"], 95), 6),
                "image_width_min": min(widths) if widths else "",
                "image_width_median": fmt_num(percentile(widths, 50), 1),
                "image_width_max": max(widths) if widths else "",
                "image_height_min": min(heights) if heights else "",
                "image_height_median": fmt_num(percentile(heights, 50), 1),
                "image_height_max": max(heights) if heights else "",
                "image_formats": ";".join(f"{k}:{v}" for k, v in sorted(image_format_counts[group].items())),
                "top_image_dimensions": ";".join(f"{k}:{v}" for k, v in dimension_counts[group].most_common(10)),
                "too_small_images": st["too_small"],
                "abnormal_aspect_images": st["abnormal_aspect"],
                "nonstandard_exif_orientation": st["exif_orientation"],
                "blur_signal_images": st["blur_signal"],
                "exact_duplicate_images": st["exact_duplicate_images"],
                "cross_split_exact_duplicate_images": st["cross_split_exact_duplicate_images"],
                "cross_split_near_duplicate_images": st["cross_split_near_duplicate_images"],
                "augmentation_signal_images": st["augmentation_signal_images"],
            }
        )

    invalid_fields = ["dataset", "split", "image_path", "label_path", "line_number", "severity", "issue_type", "details", "raw_line"]
    duplicate_fields = ["duplicate_group_id", "sha256", "group_size", "dataset", "split", "image_path", "cross_split", "all_splits", "all_datasets"]
    near_fields = ["pair_id", "dataset_a", "split_a", "image_a", "dataset_b", "split_b", "image_b", "phash_hamming_distance", "similarity_percent", "comparison_variant", "relationship", "same_normalized_source_name", "sha256_equal"]
    aug_fields = ["dataset", "split", "image_path", "signals", "filename_keywords", "source_key", "width", "height", "exif_orientation", "blur_laplacian_variance", "likely_cross_split_leakage", "related_cross_split_paths"]
    split_fields = list(split_rows[0].keys())

    write_csv(OUT / "invalid_labels.csv", invalid_fields, invalid_rows)
    write_csv(OUT / "duplicate_images.csv", duplicate_fields, duplicate_rows)
    write_csv(OUT / "near_duplicates.csv", near_fields, near_rows)
    write_csv(OUT / "augmentation_signals.csv", aug_fields, augmentation_rows)
    write_csv(OUT / "split_statistics.csv", split_fields, split_rows)
    write_csv(OUT / "yaml_validation.csv", list(yaml_rows[0].keys()) if yaml_rows else ["dataset"], yaml_rows)

    issue_counts = Counter(row["issue_type"] for row in invalid_rows)
    error_count = sum(row["severity"] == "error" for row in invalid_rows)
    warning_count = sum(row["severity"] == "warning" for row in invalid_rows)
    exact_cross_groups = sum(1 for group in sha_groups.values() if len(group) > 1 and len({x["split"] for x in group}) > 1)
    exact_within_groups = Counter()
    for group in sha_groups.values():
        if len(group) > 1:
            splits = {x["split"] for x in group}
            if len(splits) == 1:
                exact_within_groups[next(iter(splits))] += 1

    combined = {(r["dataset"], r["split"]): r for r in split_rows}
    blockers = []
    if issue_counts["unreadable_image"]:
        blockers.append(f"{issue_counts['unreadable_image']} ảnh không đọc được")
    if issue_counts["missing_label"]:
        blockers.append(f"{issue_counts['missing_label']} ảnh thiếu label YOLO")
    if issue_counts["orphan_label"]:
        blockers.append(f"{issue_counts['orphan_label']} label mồ côi")
    malformed_types = {"wrong_field_count", "non_numeric_value", "non_finite_value", "non_integer_class_id", "coordinate_out_of_range", "non_positive_bbox_size", "bbox_exceeds_image_boundary"}
    malformed_total = sum(issue_counts[x] for x in malformed_types)
    if malformed_total:
        blockers.append(f"{malformed_total} lỗi cú pháp/toạ độ bbox")
    if issue_counts["invalid_class_id_for_one_class_task"]:
        blockers.append(f"{issue_counts['invalid_class_id_for_one_class_task']} bbox dùng class_id khác 0")
    if yaml_blockers:
        blockers.append(f"{len(yaml_blockers)} lỗi cấu hình YAML/thiếu YAML")
    if exact_cross_groups:
        blockers.append(f"{exact_cross_groups} nhóm ảnh trùng byte xuyên split")
    if near_rows:
        blockers.append(f"{len(near_rows)} cặp ảnh gần trùng xuyên split theo perceptual hash")
    decision = "NOT READY" if blockers else "READY"

    def table_for_split(dataset: str = "ALL") -> str:
        lines = ["| Split | Ảnh | Label | Ghép cặp | Object hợp lệ | Thiếu label | Label mồ côi | Ảnh hỏng | Dòng nhãn lỗi |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for split in ("train", "valid", "test"):
            r = combined[(dataset, split)]
            lines.append(f"| {split} | {r['image_count']} | {r['label_count']} | {r['matched_pairs']} | {r['object_count_valid']} | {r['missing_labels']} | {r['orphan_labels']} | {r['corrupt_images']} | {r['invalid_label_rows']} |")
        return "\n".join(lines)

    report_lines = [
        "# Báo cáo audit dataset YOLO biển số xe",
        "",
        f"- Thời điểm quét: {datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"- Phạm vi: `{ROOT}` (loại trừ `{OUT}`)",
        f"- Tổng số file ảnh đã mở/xác minh: **{len(image_paths)}**",
        f"- Tổng số label YOLO đã đọc: **{len(label_paths)}**",
        f"- Trạng thái cuối: **{decision}**",
        "",
        "## 1. Cấu trúc và số lượng",
        "",
        table_for_split("ALL"),
        "",
        "Chi tiết theo từng nguồn (`data1`…`data5`) có trong `split_statistics.csv`. Toàn bộ lỗi ghép ảnh–label có đường dẫn tuyệt đối trong `invalid_labels.csv`.",
        "",
        "### Kiểm tra data.yaml / dataset.yaml",
        "",
        f"Đã đọc {len(yaml_paths)} YAML. Có **{len(yaml_blockers)}** vấn đề cấu hình:",
    ]
    if yaml_blockers:
        report_lines.extend([f"- {x}" for x in yaml_blockers])
    else:
        report_lines.append("- Không phát hiện lỗi.")
    report_lines.extend([
        "",
        "Lưu ý: tiêu chí bài toán là đúng một lớp `license_plate` (chấp nhận biến thể tên `plate` trong metadata, nhưng mọi bbox phải có `class_id=0`). Kết quả resolve từng đường dẫn YAML được lưu thêm ở `yaml_validation.csv`.",
        "",
        "## 2. Chất lượng ảnh",
        "",
        f"- Ảnh đọc được: **{sum(x['readable'] for x in images)}/{len(images)}**; ảnh hỏng: **{issue_counts['unreadable_image']}**.",
        f"- Ảnh quá nhỏ theo ngưỡng audit `<{SMALL_W}px` chiều rộng hoặc `<{SMALL_H}px` chiều cao: **{sum(r['too_small_images'] for r in split_rows if r['dataset']=='ALL')}**.",
        f"- Tỷ lệ khung hình bất thường theo ngưỡng `>= {ABNORMAL_ASPECT}:1` hoặc `<= 1:{ABNORMAL_ASPECT}`: **{sum(r['abnormal_aspect_images'] for r in split_rows if r['dataset']=='ALL')}**.",
        f"- EXIF orientation khác 1/chưa được strip: **{sum(r['nonstandard_exif_orientation'] for r in split_rows if r['dataset']=='ALL')}**.",
        f"- Dấu hiệu blur theo Laplacian variance `< {BLUR_LAPLACIAN_THRESHOLD}`: **{sum(r['blur_signal_images'] for r in split_rows if r['dataset']=='ALL')}** (chỉ là tín hiệu cần review, không tự kết luận ảnh hỏng).",
        "- Phân bố format, kích thước min/median/max và 10 kích thước phổ biến nhất nằm trong `split_statistics.csv`.",
        "",
        "### Preprocessing được khai báo trong README",
        "",
    ])
    report_lines.extend([f"- {x}" for x in preprocessing_lines] or ["- Không có khai báo preprocessing trong README."])
    report_lines.extend([
        "",
        "`augmentation_signals.csv` chứa toàn bộ dấu hiệu từ tên file, hậu tố Roboflow, EXIF, kích thước/tỷ lệ bất thường và blur heuristic. Hậu tố `.rf.<hash>` chỉ chứng minh file là derivative từ lần export Roboflow, không tự nó chứng minh đã augmentation.",
        "",
        "## 3. Chất lượng nhãn YOLO",
        "",
        f"- Tổng lỗi mức error: **{error_count}**; cảnh báo: **{warning_count}**.",
        f"- Sai số trường/numeric/toạ độ/bbox: **{malformed_total}**.",
        f"- Bbox dùng class khác 0: **{issue_counts['invalid_class_id_for_one_class_task']}**.",
        f"- Label rỗng: **{issue_counts['empty_label']}** (cần xác nhận có chủ ý là ảnh negative hay không).",
        f"- Bbox trùng dòng trong cùng file: **{issue_counts['duplicate_bbox_line']}**.",
        "- Phân bố bbox (width/height/area chuẩn hoá p05/p50/p95), object/ảnh và class có trong `split_statistics.csv`.",
        "",
        "Các loại lỗi nhiều nhất:",
    ])
    for issue, count in issue_counts.most_common(12):
        report_lines.append(f"- `{issue}`: {count}")
    report_lines.extend([
        "",
        "## 4. Trùng lặp và rò rỉ dữ liệu",
        "",
        f"- Nhóm SHA-256 trùng chỉ trong train: **{exact_within_groups['train']}**.",
        f"- Nhóm SHA-256 trùng chỉ trong valid: **{exact_within_groups['valid']}**.",
        f"- Nhóm SHA-256 trùng chỉ trong test: **{exact_within_groups['test']}**.",
        f"- Nhóm SHA-256 trùng chéo split: **{exact_cross_groups}**.",
        f"- Cặp gần trùng chéo split (pHash Hamming `<= {PHASH_MAX_DISTANCE}/64`, crop heuristic `<= {CROP_PHASH_MAX_DISTANCE}/64`): **{len(near_rows)}**.",
        f"- Ảnh có tên nguồn chuẩn hoá xuất hiện ở nhiều split: **{len(source_cross)}**.",
        "",
        "`duplicate_images.csv` liệt kê theo nhóm SHA-256. `near_duplicates.csv` ghi từng cặp, điểm tương đồng, split, phép so khớp rotation/crop. Đây là bộ ứng viên leakage cần xem ảnh thủ công trước khi loại; script không xóa file nào.",
        "",
        "## 5. Đánh giá khả năng train",
        "",
    ])
    for split in ("train", "valid", "test"):
        r = combined[("ALL", split)]
        report_lines.append(f"- **{split}**: {r['image_count']} ảnh, {r['object_count_valid']} object hợp lệ, {r['missing_labels']} ảnh thiếu nhãn, {r['invalid_label_rows']} dòng nhãn lỗi, {r['cross_split_exact_duplicate_images']} ảnh thuộc nhóm exact leakage và {r['cross_split_near_duplicate_images']} ảnh thuộc ứng viên near-leakage.")
    train_images = combined[("ALL", "train")]["image_count"]
    report_lines.extend([
        "",
        f"Về số lượng thuần túy, **{train_images} ảnh train là đủ để fine-tune một mô hình YOLO một lớp**. Tuy nhiên, số lượng không bù được lỗi định dạng dataset: nguồn không có nhãn detection, class schema không thống nhất, YAML không chạy được và leakage làm sai lệch validation/test. Đa dạng nguồn và độ phân giải là điểm có lợi, nhưng cần review thủ công các cụm gần trùng và tín hiệu blur/ảnh quá nhỏ để xác nhận đa dạng thực sự.",
        "",
        "## 6. Kết luận",
        "",
        f"**{decision}**",
        "",
        "Blocker hiện tại:",
    ])
    report_lines.extend([f"- {x}" for x in blockers] or ["- Không có blocker."])
    report_lines.extend([
        "",
        "Không có ảnh hoặc label gốc nào bị sửa, đổi tên, di chuyển hay xóa. Chỉ các file báo cáo trong `audit_report` được tạo/ghi.",
        "",
        "## Phương pháp và ngưỡng",
        "",
        "- Mọi ảnh được Pillow verify + decode toàn bộ pixel; SHA-256 tính trên byte gốc.",
        "- pHash 64-bit dùng DCT, kiểm tra ảnh gốc, xoay 90/180/270 độ và center-crop 85%/70% giữa các split.",
        "- Near-duplicate là ứng viên định lượng, không phải kết luận ngữ nghĩa tuyệt đối; cần xem thủ công trước khi thay đổi split.",
        f"- Thời gian chạy: {time.time() - started:.1f} giây.",
    ])
    (OUT / "audit_summary.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    checklist = [
        "# NOT READY" if decision == "NOT READY" else f"# {decision}",
        "",
        "## Lý do quyết định",
        "",
    ]
    checklist.extend([f"- [ ] {x}" for x in blockers] or ["- [x] Không còn blocker kỹ thuật."])
    checklist.extend([
        "",
        "## Checklist bắt buộc trước khi train",
        "",
        "- [ ] Chọn rõ những nguồn nào thuộc dataset detection cuối cùng; không đưa `data4` dạng folder-classification vào pipeline detection nếu chưa gán bbox.",
        "- [ ] Chuẩn hoá toàn bộ class về đúng một class `license_plate`, `class_id=0`; xử lý hoặc loại các annotation class khác theo quyết định có kiểm chứng.",
        "- [ ] Tạo một `data.yaml` chuẩn có `nc: 1`, `names: [license_plate]` và đường dẫn train/val/test tồn tại.",
        "- [ ] Sửa toàn bộ missing/orphan/malformed/out-of-range label liệt kê trong `invalid_labels.csv`.",
        "- [ ] Gom nhóm theo ảnh gốc trước rồi mới chia split; xử lý mọi exact duplicate xuyên split trong `duplicate_images.csv`.",
        "- [ ] Review trực quan từng ứng viên trong `near_duplicates.csv`; giữ toàn bộ biến thể của cùng ảnh gốc trong một split duy nhất.",
        "- [ ] Review ảnh blur, quá nhỏ, tỷ lệ bất thường và tín hiệu augmentation trong `augmentation_signals.csv`.",
        "- [ ] Xác nhận validation và test là dữ liệu độc lập, không có augmentation/derivative của train; test chỉ dùng một lần khi chốt mô hình.",
        "- [ ] Chạy lại audit sau khi tạo bản dataset đã làm sạch; chỉ train khi không còn blocker và leakage chéo split.",
        "",
        "## Điều kiện để đổi trạng thái",
        "",
        "- `READY WITH FIXES`: chỉ còn cảnh báo chất lượng cần review, không còn lỗi cấu trúc/nhãn/class/YAML và không còn leakage chắc chắn.",
        "- `READY`: mọi kiểm tra máy đều đạt, các near-duplicate đã được review, split độc lập và sampling trực quan bbox đạt yêu cầu.",
    ])
    (OUT / "final_decision.md").write_text("\n".join(checklist) + "\n", encoding="utf-8")

    print(f"DONE images={len(image_paths)} labels={len(label_paths)} invalid_rows={len(invalid_rows)} exact_rows={len(duplicate_rows)} near_pairs={len(near_rows)} decision={decision}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
