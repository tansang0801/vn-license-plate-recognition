"""Build the image-only main dataset from dataset1.zip and dataset2.zip."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
from pathlib import Path, PurePosixPath
from zipfile import ZipFile, ZipInfo


ROOT = Path(r"C:\Users\PC\OneDrive\Documents\ChatGPT\TLCN-KLTN")
OUTPUT = ROOT / "data" / "VN-LicensePlate-Raw-v1"
SOURCES = (
    ("ds1_tanhphp", Path(r"C:\Users\PC\Downloads\dataset1.zip")),
    ("ds2_duydieunguyen", Path(r"C:\Users\PC\Downloads\dataset2.zip")),
)
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def safe_member(info: ZipInfo) -> PurePosixPath:
    member = PurePosixPath(info.filename.replace("\\", "/"))
    if member.is_absolute() or ".." in member.parts:
        raise ValueError(f"Unsafe ZIP member: {info.filename}")
    return member


def selected(source_id: str, member: PurePosixPath) -> bool:
    parts = tuple(value.lower() for value in member.parts)
    if member.suffix.lower() not in EXTENSIONS:
        return False
    if source_id == "ds1_tanhphp":
        return len(parts) >= 4 and parts[0] == "splits" and parts[2] == "images"
    return len(parts) >= 3 and parts[0] == "images"


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    for _, path in SOURCES:
        if not path.is_file():
            raise FileNotFoundError(path)

    images_dir = OUTPUT / "images"
    manifests_dir = OUTPUT / "manifests"
    images_dir.mkdir(parents=True)
    manifests_dir.mkdir()
    seen: dict[str, str] = {}
    rows: list[dict[str, str]] = []
    source_counts: dict[str, dict[str, int]] = {}

    try:
        for source_id, archive_path in SOURCES:
            source_counts[source_id] = {"candidates": 0, "included": 0, "duplicates": 0}
            with ZipFile(archive_path) as archive:
                for info in archive.infolist():
                    member = safe_member(info)
                    if info.is_dir() or not selected(source_id, member):
                        continue
                    stats = source_counts[source_id]
                    stats["candidates"] += 1
                    digest = hashlib.sha256()
                    temp = images_dir / f".extracting-{source_id}-{stats['candidates']:06d}.tmp"
                    with archive.open(info) as input_stream, temp.open("wb") as output_stream:
                        while chunk := input_stream.read(1024 * 1024):
                            digest.update(chunk)
                            output_stream.write(chunk)
                    sha256 = digest.hexdigest()
                    duplicate_of = seen.get(sha256, "")
                    if duplicate_of:
                        stats["duplicates"] += 1
                        temp.unlink()
                        image_id = output_file = ""
                        included = "false"
                    else:
                        stats["included"] += 1
                        image_id = f"{source_id}_{stats['included']:06d}"
                        output_file = f"{image_id}{member.suffix.lower()}"
                        temp.replace(images_dir / output_file)
                        seen[sha256] = image_id
                        included = "true"
                    rows.append(
                        {
                            "source_id": source_id,
                            "source_archive": str(archive_path),
                            "source_member": member.as_posix(),
                            "sha256": sha256,
                            "included": included,
                            "image_id": image_id,
                            "output_file": output_file,
                            "duplicate_of": duplicate_of,
                        }
                    )

        with (manifests_dir / "images.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        summary = {
            "candidate_images": len(rows),
            "included_images": len(seen),
            "exact_duplicates_excluded": len(rows) - len(seen),
            "by_source": source_counts,
            "source_annotations_extracted": False,
            "pixel_transformations_applied": False,
        }
        (manifests_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (OUTPUT / "README.md").write_text(
            "# VN-LicensePlate-Raw-v1\n\n"
            "Ảnh hợp nhất từ dataset1.zip và dataset2.zip; nhãn nguồn không được trích xuất. "
            "Bộ này chưa được nhóm gán nhãn hoặc chia train/validation/test.\n",
            encoding="utf-8",
        )
    except Exception:
        shutil.rmtree(OUTPUT, ignore_errors=True)
        raise
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
