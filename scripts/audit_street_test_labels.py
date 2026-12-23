"""CLI label quality auditor for the 150-image independent street confirmatory test set.

  python -X utf8 scripts/audit_street_test_labels.py --root D:\\TLCN\\street-test-independent-202612-v001
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.street_test.schema import audit_label_directory  # noqa: E402

DEFAULT_ROOT = Path(r"D:\TLCN\street-test-independent-202612-v001")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--expected-complete", type=int, default=150)
    ap.add_argument("--min-videos", type=int, default=18)
    ap.add_argument("--min-lookalike-zero-plate", type=int, default=20)
    args = ap.parse_args(argv)

    report = audit_label_directory(
        Path(args.root),
        expected_complete_images=args.expected_complete,
        min_complete_videos=args.min_videos,
        min_lookalike_zero_plate_images=args.min_lookalike_zero_plate,
    )
    summary = {
        "passed": report["passed"],
        "complete_images": report["complete_images"],
        "complete_videos": report["complete_videos"],
        "lookalike_zero_plate_images": report["lookalike_zero_plate_images"],
        "traffic_with_plates_images": report["traffic_with_plates_images"],
        "total_objects": report["total_objects"],
        "human_confirmed_objects": report["human_confirmed_objects"],
        "ocr_eval_eligible_objects": report["ocr_eval_eligible_objects"],
        "out_of_alphabet_objects": report["out_of_alphabet_objects"],
        "unreadable_objects": report["unreadable_objects"],
        "status_counts": report["status_counts"],
        "failure_reasons": report["failure_reasons"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
