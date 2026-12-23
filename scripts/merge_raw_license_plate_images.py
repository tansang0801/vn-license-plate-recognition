"""Merge image-only inputs from the selected Kaggle archives.

The source archives are never modified. Existing annotations are intentionally
excluded so the project can build and document its own annotation pipeline.
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from zipfile import ZipFile, ZipInfo


WORKSPACE = Path(r"C:\Users\PC\OneDrive\Documents\ChatGPT\TLCN-KLTN")
OUTPUT = WORKSPACE / "data" / "VN-LicensePlate-Raw-v1"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CHUNK_SIZE = 1024 * 1024


@dataclass(frozen=True)
class Source:
    source_id: str
    archive: Path
    kaggle_url: str
    license_name: str
    note: str


SOURCES = (
    Source(
        source_id="ds1_tanhphp",
        archive=Path(r"C:\Users\PC\Downloads\dataset1.zip"),
        kaggle_url="https://www.kaggle.com/datasets/tanhphp/vietnamese-license-plates",
        license_name="Apache 2.0 (as displayed by Kaggle on 2026-09-07)",
        note="Images collected from Google Images and annotated by the publisher; original labels excluded.",
    ),
    Source(
        source_id="ds2_duydieunguyen",
        archive=Path(r"C:\Users\PC\Downloads\dataset2.zip"),
        kaggle_url="https://www.kaggle.com/datasets/duydieunguyen/licenseplates",
        license_name="Unknown (as displayed by Kaggle on 2026-09-07)",
        note="Internet and real-environment images; original polygon labels excluded.",
    ),
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def safe_member(info: ZipInfo) -> PurePosixPath:
    member = PurePosixPath(info.filename.replace("\\", "/"))
    if member.is_absolute() or ".." in member.parts:
        raise ValueError(f"Unsafe ZIP member: {info.filename}")
    return member


def is_selected_image(source_id: str, member: PurePosixPath) -> bool:
    if member.suffix.lower() not in IMAGE_EXTENSIONS:
        return False
    parts = tuple(part.lower() for part in member.parts)
    if source_id == "ds1_tanhphp":
        return len(parts) >= 4 and parts[0] == "splits" and parts[2] == "images"
    if source_id == "ds2_duydieunguyen":
        return len(parts) >= 3 and parts[0] == "images"
    return False


def source_partition(source_id: str, member: PurePosixPath) -> str:
    parts = member.parts
    if source_id == "ds1_tanhphp" and len(parts) >= 2:
        return parts[1]
    if source_id == "ds2_duydieunguyen" and len(parts) >= 2:
        return parts[1]
    return "unknown"


def main() -> None:
    missing = [str(source.archive) for source in SOURCES if not source.archive.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing source archives: {missing}")
    if OUTPUT.exists():
        raise FileExistsError(f"Output already exists; refusing to overwrite: {OUTPUT}")

    images_dir = OUTPUT / "images"
    manifests_dir = OUTPUT / "manifests"
    images_dir.mkdir(parents=True)
    manifests_dir.mkdir()

    seen_content: dict[str, str] = {}
    rows: list[dict[str, object]] = []
    source_rows: list[dict[str, object]] = []
    included_by_source: dict[str, int] = {}
    candidates_by_source: dict[str, int] = {}
    duplicates_by_source: dict[str, int] = {}

    try:
        for source in SOURCES:
            source_rows.append(
                {
                    "source_id": source.source_id,
                    "source_archive": str(source.archive),
                    "archive_size_bytes": source.archive.stat().st_size,
                    "archive_sha256": sha256_file(source.archive),
                    "kaggle_url": source.kaggle_url,
                    "license_status": source.license_name,
                    "note": source.note,
                }
            )
            included_by_source[source.source_id] = 0
            candidates_by_source[source.source_id] = 0
            duplicates_by_source[source.source_id] = 0

            with ZipFile(source.archive) as archive:
                for info in archive.infolist():
                    member = safe_member(info)
                    if info.is_dir() or not is_selected_image(source.source_id, member):
                        continue

                    candidates_by_source[source.source_id] += 1
                    temp_path = images_dir / f".extracting-{source.source_id}-{candidates_by_source[source.source_id]:06d}.tmp"
                    digest = hashlib.sha256()
                    with archive.open(info) as source_stream, temp_path.open("wb") as target_stream:
                        while chunk := source_stream.read(CHUNK_SIZE):
                            digest.update(chunk)
                            target_stream.write(chunk)

                    content_hash = digest.hexdigest()
                    duplicate_of = seen_content.get(content_hash, "")
                    included = not duplicate_of
                    output_name = ""
                    image_id = ""

                    if included:
                        included_by_source[source.source_id] += 1
                        image_id = f"{source.source_id}_{included_by_source[source.source_id]:06d}"
                        output_name = f"{image_id}{member.suffix.lower()}"
                        final_path = images_dir / output_name
                        temp_path.replace(final_path)
                        seen_content[content_hash] = image_id
                    else:
                        duplicates_by_source[source.source_id] += 1
                        temp_path.unlink()

                    rows.append(
                        {
                            "source_id": source.source_id,
                            "source_archive": str(source.archive),
                            "source_member": member.as_posix(),
                            "source_partition": source_partition(source.source_id, member),
                            "source_size_bytes": info.file_size,
                            "sha256": content_hash,
                            "included": str(included).lower(),
                            "image_id": image_id,
                            "output_file": output_name,
                            "duplicate_of": duplicate_of,
                        }
                    )

        with (manifests_dir / "images.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

        with (manifests_dir / "sources.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(source_rows[0]))
            writer.writeheader()
            writer.writerows(source_rows)

        summary = {
            "dataset_name": "VN-LicensePlate-Raw-v1",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "candidate_images": sum(candidates_by_source.values()),
            "included_images": sum(included_by_source.values()),
            "exact_duplicates_excluded": sum(duplicates_by_source.values()),
            "candidate_images_by_source": candidates_by_source,
            "included_images_by_source": included_by_source,
            "exact_duplicates_by_source": duplicates_by_source,
            "source_annotations_extracted": False,
            "source_partitions_preserved_for_provenance_only": True,
            "pixel_transformations_applied": False,
            "dataset_status": "raw-image merge; not yet curated, annotated, or split by this project",
        }
        (manifests_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (OUTPUT / "README.md").write_text(
            "# VN-LicensePlate-Raw-v1\n\n"
            "Bộ ảnh chính được hợp nhất từ hai nguồn Kaggle. Chỉ ảnh được sao chép; "
            "nhãn YOLO/polygon và cách chia train/val/test của nguồn không được trích xuất.\n\n"
            "Ảnh chưa được nhóm tự lọc gần trùng, kiểm tra chất lượng, gán nhãn hoặc chia tập. "
            "Tên và partition nguồn chỉ được lưu trong `manifests/images.csv` để truy vết.\n\n"
            "`dataset3.zip` không thuộc bộ chính vì chứa ảnh crop/tạo sinh phục vụ OCR.\n",
            encoding="utf-8",
        )
    except Exception:
        shutil.rmtree(OUTPUT, ignore_errors=True)
        raise

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
