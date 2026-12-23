"""Stage conservative image-only candidates from SampleLP for training review.

SampleLP v4 is already resized/contrast-adjusted and its training images contain
two augmented versions per source. This script therefore keeps at most one file
per source basename, excludes names marked as generated/synthetic or special
plate families, and never extracts the supplied annotations.
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from pathlib import Path, PurePosixPath
from zipfile import ZipFile, ZipInfo


WORKSPACE = Path(r"C:\Users\PC\OneDrive\Documents\ChatGPT\TLCN-KLTN")
SOURCE_ZIP = Path(r"C:\Users\PC\Downloads\SampleLP.v4i.yolov11.zip")
MAIN_MANIFEST = WORKSPACE / "data" / "VN-LicensePlate-Raw-v1" / "manifests" / "images.csv"
OUTPUT = WORKSPACE / "data" / "SampleLP-Supplement-Candidates-v1"
GENERATED_MARKERS = ("gen", "generated", "synthetic")
SPECIAL_MARKERS = ("boderngoaigiao", "boderquandoi", "diplomat", "military")
CHUNK_SIZE = 1024 * 1024


def safe_member(info: ZipInfo) -> PurePosixPath:
    member = PurePosixPath(info.filename.replace("\\", "/"))
    if member.is_absolute() or ".." in member.parts:
        raise ValueError(f"Unsafe ZIP member: {info.filename}")
    return member


def base_name(filename: str) -> str:
    marker = "_jpg.rf."
    lower = filename.lower()
    index = lower.find(marker)
    return filename[:index] if index >= 0 else Path(filename).stem


def digest_stream(source, target) -> str:
    digest = hashlib.sha256()
    while chunk := source.read(CHUNK_SIZE):
        digest.update(chunk)
        target.write(chunk)
    return digest.hexdigest()


def load_main_hashes() -> set[str]:
    hashes: set[str] = set()
    with MAIN_MANIFEST.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row.get("included") == "true" and row.get("sha256"):
                hashes.add(row["sha256"])
    return hashes


def main() -> None:
    if not SOURCE_ZIP.is_file():
        raise FileNotFoundError(SOURCE_ZIP)
    if not MAIN_MANIFEST.is_file():
        raise FileNotFoundError(MAIN_MANIFEST)
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite: {OUTPUT}")

    images_dir = OUTPUT / "images"
    manifests_dir = OUTPUT / "manifests"
    images_dir.mkdir(parents=True)
    manifests_dir.mkdir()
    main_hashes = load_main_hashes()
    rows: list[dict[str, object]] = []
    kept_bases: set[str] = set()
    staged_hashes: set[str] = set()
    counters = {
        "archive_images": 0,
        "excluded_generated_or_synthetic": 0,
        "excluded_special_plate_family": 0,
        "excluded_extra_augmented_version": 0,
        "excluded_exact_duplicate_main": 0,
        "excluded_exact_duplicate_staged": 0,
        "staged": 0,
    }

    try:
        with ZipFile(SOURCE_ZIP) as archive:
            entries = sorted(
                (
                    info
                    for info in archive.infolist()
                    if not info.is_dir()
                    and info.filename.replace("\\", "/").lower().endswith((".jpg", ".jpeg", ".png"))
                    and any(
                        info.filename.replace("\\", "/").startswith(f"{split}/images/")
                        for split in ("train", "valid", "test")
                    )
                ),
                key=lambda info: info.filename,
            )
            counters["archive_images"] = len(entries)

            for info in entries:
                member = safe_member(info)
                split = member.parts[0]
                base = base_name(member.name)
                base_lower = base.lower()
                reason = ""

                if any(marker in base_lower for marker in GENERATED_MARKERS):
                    reason = "generated_or_synthetic_name"
                    counters["excluded_generated_or_synthetic"] += 1
                elif any(marker in base_lower for marker in SPECIAL_MARKERS):
                    reason = "special_plate_family_name"
                    counters["excluded_special_plate_family"] += 1
                elif base_lower in kept_bases:
                    reason = "extra_augmented_version_of_same_source_basename"
                    counters["excluded_extra_augmented_version"] += 1

                if reason:
                    rows.append(
                        {
                            "source_member": member.as_posix(),
                            "source_split": split,
                            "source_base": base,
                            "decision": "excluded",
                            "reason": reason,
                            "sha256": "",
                            "output_file": "",
                        }
                    )
                    continue

                temp_path = images_dir / f".extracting-{len(rows):06d}.tmp"
                with archive.open(info) as source_stream, temp_path.open("wb") as target_stream:
                    content_hash = digest_stream(source_stream, target_stream)

                kept_bases.add(base_lower)
                if content_hash in main_hashes:
                    reason = "exact_duplicate_of_main_dataset"
                    counters["excluded_exact_duplicate_main"] += 1
                    temp_path.unlink()
                elif content_hash in staged_hashes:
                    reason = "exact_duplicate_within_staged_candidates"
                    counters["excluded_exact_duplicate_staged"] += 1
                    temp_path.unlink()
                else:
                    counters["staged"] += 1
                    output_file = f"samplelp_{counters['staged']:06d}{member.suffix.lower()}"
                    temp_path.replace(images_dir / output_file)
                    staged_hashes.add(content_hash)
                    rows.append(
                        {
                            "source_member": member.as_posix(),
                            "source_split": split,
                            "source_base": base,
                            "decision": "staged",
                            "reason": "one_preprocessed_version_for_manual_review",
                            "sha256": content_hash,
                            "output_file": output_file,
                        }
                    )
                    continue

                rows.append(
                    {
                        "source_member": member.as_posix(),
                        "source_split": split,
                        "source_base": base,
                        "decision": "excluded",
                        "reason": reason,
                        "sha256": content_hash,
                        "output_file": "",
                    }
                )

        with (manifests_dir / "decisions.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

        summary = {
            "source_zip": str(SOURCE_ZIP),
            "source_dataset": "SampleLP v4 (Roboflow workspace gray, project samplelp-codtp)",
            "source_license_displayed": "MIT",
            "source_preprocessing": ["auto-orientation", "stretch resize 640x640", "auto-contrast"],
            "source_train_augmentation": ["brightness", "Gaussian blur", "salt-and-pepper noise", "two versions per source"],
            "supplied_annotations_extracted": False,
            "allowed_role": "supplemental training candidates after visual and near-duplicate review",
            "prohibited_role": "validation or test evidence",
            **counters,
        }
        (manifests_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (OUTPUT / "README.md").write_text(
            "# SampleLP supplement candidates v1\n\n"
            "Tập này chưa thuộc bộ dữ liệu chính. Ảnh nguồn đã được Roboflow xử lý "
            "(stretch 640x640, auto-contrast); một phiên bản cho mỗi basename không mang dấu hiệu "
            "tạo sinh/biển đặc thù được giữ để kiểm tra thủ công. Nhãn nguồn không được trích xuất.\n\n"
            "Chỉ cân nhắc đưa ảnh đạt review vào train. Không dùng tập này cho validation/test hoặc "
            "gọi là ảnh thô nguyên bản. Xem `manifests/summary.json` và `manifests/decisions.csv`.\n",
            encoding="utf-8",
        )
    except Exception:
        shutil.rmtree(OUTPUT, ignore_errors=True)
        raise

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
