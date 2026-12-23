"""Verify 0% leakage across 100% of all 6 historical project corpora (loose files + .zip archives).

  python -X utf8 scripts/verify_street_test_zero_leak.py --root "D:\\TLCN\\street-test-independent-202612-v001"

Mandatory corpora scanned completely (zero sampling limits, skipping only frozen historical test holdouts):
  1. street_train_d6: D:\\TLCN\\street-train-google-20261106-v001
  2. street_eval_dev: D:\\TLCN\\street-eval-20261106-v001
  3. hard_cases_all: all 11 subdirectories under D:\\TLCN\\hard-cases\\*
  4. vnlp_source: D:\\TLCN\\detection (without touching split-v1\\holdout)
  5. ai_hard_find: artifacts/ai-hard-find-20261116
  6. ocr_t4_supplement_and_eval: artifacts/ocr-finetune-pack-20261118 (including
     ocr_extra_train_clean_20261118.zip [939 images] & ocr_eval_pack_20261118.zip),
     artifacts/val-hard-*, artifacts/val-street-*, and
     D:\\Plate-Data-derived\\archive8-ocr\\20261005-v001-rd (train + validation, skipping locked images/test).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.street_test.leak_guard import verify_zero_leak  # noqa: E402


def build_default_source_specs() -> dict[str, list[Path]]:
    hard_cases_root = Path(r"D:\TLCN\hard-cases")
    hard_case_dirs = sorted(p for p in hard_cases_root.iterdir() if p.is_dir()) if hard_cases_root.is_dir() else [hard_cases_root]

    artifacts_dir = REPO_ROOT / "artifacts"
    ocr_pack_dir = artifacts_dir / "ocr-finetune-pack-20261118"
    ocr_paths: list[Path] = [
        ocr_pack_dir / "ocr_extra_train_clean_20261118.zip",
        ocr_pack_dir / "ocr_eval_pack_20261118.zip",
        ocr_pack_dir,
    ]
    ocr_paths.extend(sorted(p for p in artifacts_dir.glob("val-hard-*") if p.exists()))
    ocr_paths.extend(sorted(p for p in artifacts_dir.glob("val-street-*") if p.exists()))
    ocr_paths.append(Path(r"D:\Plate-Data-derived\archive8-ocr\20261005-v001-rd"))

    return {
        "street_train_d6": [Path(r"D:\TLCN\street-train-google-20261106-v001")],
        "street_eval_dev": [Path(r"D:\TLCN\street-eval-20261106-v001")],
        "hard_cases_all": hard_case_dirs,
        "vnlp_source": [Path(r"D:\TLCN\detection")],
        "ai_hard_find": [artifacts_dir / "ai-hard-find-20261116"],
        "ocr_t4_supplement_and_eval": ocr_paths,
    }


def build_default_metadata_roots() -> list[Path]:
    artifacts_dir = REPO_ROOT / "artifacts"
    roots: list[Path] = [
        Path(r"D:\TLCN\street-train-google-20261106-v001"),
        Path(r"D:\TLCN\street-eval-20261106-v001"),
        Path(r"D:\TLCN\hard-cases"),
        artifacts_dir / "ai-hard-find-20261116",
        artifacts_dir / "ocr-finetune-pack-20261118",
        REPO_ROOT / "docs",
    ]
    roots.extend(sorted(p for p in artifacts_dir.glob("val-hard-*") if p.exists()))
    roots.extend(sorted(p for p in artifacts_dir.glob("val-street-*") if p.exists()))
    return roots


DEFAULT_SOURCE_SPECS = build_default_source_specs()
DEFAULT_METADATA_ROOTS = build_default_metadata_roots()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True, help="Path to D:\\TLCN\\street-test-independent-202612-v001")
    ap.add_argument("--max-dup-bits", type=int, default=20)
    ap.add_argument("--borderline-bits", type=int, default=28)
    args = ap.parse_args(argv)

    source_specs = build_default_source_specs()
    metadata_roots = build_default_metadata_roots()
    report = verify_zero_leak(
        Path(args.root),
        source_specs=source_specs,
        metadata_roots=metadata_roots,
        max_dup_bits=args.max_dup_bits,
        borderline_bits=args.borderline_bits,
    )
    summary = {
        "passed": report["passed"],
        "new_images_count": report["new_images_count"],
        "new_video_ids_count": report["new_video_ids_count"],
        "historical_video_ids_count": report["historical_video_ids_count"],
        "reference_counts": report["reference_counts"],
        "zip_archive_counts": report["zip_archive_counts"],
        "total_reference_images_scanned": report["total_reference_images_scanned"],
        "video_id_overlaps_count": report["video_id_overlaps_count"],
        "url_overlaps_count": report["url_overlaps_count"],
        "sha256_overlaps_count": report["sha256_overlaps_count"],
        "dhash_le20_external_count": report["dhash_le20_external_count"],
        "dhash_le20_internal_count": report["dhash_le20_internal_count"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
