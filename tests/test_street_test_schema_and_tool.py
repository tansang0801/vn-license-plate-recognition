from __future__ import annotations

import hashlib
import json
import threading
import unicodedata
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image
import pytest

from scripts.audit_street_test_labels import main as audit_cli_main
from scripts.prepare_street_test_queue import build_street_test_queue
from scripts.street_test.schema import (
    OCR_ALPHABET,
    SCHEMA,
    audit_label_directory,
    normalize_plate_input,
    validate_street_test_object,
    validate_street_test_record,
)
from scripts.street_test_label_tool import StreetTestLabelStore, serve, write_gallery


def _make_mini_dataset(root, n_frames: int = 2):
    (root / "frames").mkdir(parents=True)
    frames = []
    for idx in range(1, n_frames + 1):
        p = root / "frames" / f"f{idx}.jpg"
        Image.new("RGB", (640, 360), (40 * idx, 40, 40)).save(p)
        frames.append(
            {
                "image_id": f"f{idx}",
                "file": f"frames/f{idx}.jpg",
                "frame_index": idx,
                "time_s": float(idx),
                "width": 640,
                "height": 360,
                "sharpness": 120.0,
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            }
        )
    (root / "frames-manifest.json").write_text(
        json.dumps(
            {
                "videos": [
                    {
                        "video": "yt_11111111111_seg1_0-10.mp4",
                        "video_sha256": "a" * 64,
                        "group_id": "street_yt_11111111111",
                        "frames": frames,
                    }
                ],
                "total_frames": n_frames,
            }
        ),
        encoding="utf-8",
    )
    (root / "youtube-video-list.json").write_text(
        json.dumps(
            {
                "videos": [
                    {
                        "video_id": "11111111111",
                        "time_of_day": "Ban đêm",
                        "location": "TP.HCM",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )


def test_nfc_d_stroke_out_of_alphabet_and_lookalike_zero_plate_audit():
    assert SCHEMA == "street-test-record/1"
    assert normalize_plate_input(unicodedata.normalize("NFD", "60mđ-102.15")) == "60MĐ10215"
    assert normalize_plate_input(" 29d_123.45 ") == "29D12345"
    assert normalize_plate_input(" 29đ_123.45 ") == "29Đ12345"
    assert normalize_plate_input("59A-123.4?") == "59A1234?"
    assert len(OCR_ALPHABET) == 34 and "Đ" in OCR_ALPHABET and "D" in OCR_ALPHABET
    assert not ({"I", "O", "W"} & set(OCR_ALPHABET))

    base = {
        "object_id": "r1",
        "class_id": 0,
        "class_name": "plate",
        "bbox_xyxy": [10.0, 10.0, 90.0, 40.0],
        "annotation_origin": "human_review",
        "human_confirmed": True,
        "reviewer": "sang",
    }
    # Standard 34-char readable plate -> ocr_eval_eligible=True
    validate_street_test_object(
        {
            **base,
            "readability": "readable",
            "out_of_alphabet": False,
            "ocr_eval_eligible": True,
            "plate_text": "60MĐ10215",
            "layout": "2_row",
        },
        200,
        100,
    )

    # Reject out_of_alphabet=True when all chars belong to 34-char OCR_ALPHABET
    with pytest.raises(ValueError, match="out_of_alphabet"):
        validate_street_test_object(
            {
                **base,
                "readability": "readable",
                "out_of_alphabet": True,
                "ocr_eval_eligible": False,
                "plate_text": "60MĐ10215",
                "layout": "2_row",
            },
            200,
            100,
        )

    # Accept out_of_alphabet=True on special/foreign plate containing 'O'/'W'
    validate_street_test_object(
        {
            **base,
            "readability": "readable",
            "out_of_alphabet": True,
            "ocr_eval_eligible": False,
            "plate_text": "80NN123OW",
            "layout": "1_row",
        },
        200,
        100,
    )

    # Reject out_of_alphabet=False when plate contains characters outside OCR_ALPHABET
    with pytest.raises(ValueError, match="OCR_ALPHABET"):
        validate_street_test_object(
            {
                **base,
                "readability": "readable",
                "out_of_alphabet": False,
                "ocr_eval_eligible": True,
                "plate_text": "80NN123OW",
                "layout": "1_row",
            },
            200,
            100,
        )

    # Reject '?' uncertainty marker or unknown layout on readable plate
    with pytest.raises(ValueError):
        validate_street_test_object(
            {
                **base,
                "readability": "readable",
                "out_of_alphabet": False,
                "ocr_eval_eligible": True,
                "plate_text": "59A1234?",
                "layout": "2_row",
            },
            200,
            100,
        )
    with pytest.raises(ValueError, match="layout"):
        validate_street_test_object(
            {
                **base,
                "readability": "readable",
                "out_of_alphabet": False,
                "ocr_eval_eligible": True,
                "plate_text": "59A12345",
                "layout": "unknown",
            },
            200,
            100,
        )

    # Unreadable plate must have empty plate_text and out_of_alphabet=False
    validate_street_test_object(
        {
            **base,
            "readability": "unreadable",
            "out_of_alphabet": False,
            "ocr_eval_eligible": False,
            "plate_text": "",
            "layout": "unknown",
        },
        200,
        100,
    )
    with pytest.raises(ValueError, match="plate_text"):
        validate_street_test_object(
            {
                **base,
                "readability": "unreadable",
                "out_of_alphabet": False,
                "ocr_eval_eligible": False,
                "plate_text": "59A",
                "layout": "unknown",
            },
            200,
            100,
        )


def test_record_rejects_overlapping_boxes_and_sha256_mismatch(tmp_path):
    root = tmp_path / "st_overlap"
    _make_mini_dataset(root, n_frames=1)
    build_street_test_queue(root)
    store = StreetTestLabelStore(root)

    # Duplicate overlapping boxes with IoU >= 0.80 must be rejected
    with pytest.raises(ValueError, match="IoU"):
        store.submit_review(
            "f1",
            0,
            {
                "reviewer": "ai_draft",
                "reviewer_kind": "ai",
                "status": "in_review",
                "time_of_day": "night",
                "plates_checked": True,
                "has_lookalike_distractors": False,
                "objects": [
                    {
                        "bbox_xyxy": [10, 10, 110, 50],
                        "readability": "readable",
                        "plate_text": "59A12345",
                        "layout": "2_row",
                    },
                    {
                        "bbox_xyxy": [12, 10, 110, 50],
                        "readability": "readable",
                        "plate_text": "59A12345",
                        "layout": "2_row",
                    },
                ],
            },
        )

    # Human completes f1 legitimately, then image bytes on disk get tampered
    store.submit_review(
        "f1",
        0,
        {
            "reviewer": "sang",
            "reviewer_kind": "human",
            "status": "complete",
            "time_of_day": "night",
            "plates_checked": True,
            "has_lookalike_distractors": True,
            "note": "Biển số điện thoại cửa hàng",
            "objects": [],
        },
    )
    rec = store.get("f1")
    validate_street_test_record(rec, check_files=True)

    # Tamper image file -> check_files=True & audit_label_directory fail closed
    Image.new("RGB", (640, 360), (250, 250, 250)).save(root / "frames" / "f1.jpg")
    with pytest.raises(ValueError, match="sha256"):
        validate_street_test_record(rec, check_files=True)
    audit = audit_label_directory(
        root,
        expected_complete_images=1,
        min_complete_videos=1,
        min_lookalike_zero_plate_images=1,
    )
    assert audit["passed"] is False
    assert "f1" in audit["sha256_mismatches"]


def test_ai_draft_cannot_self_confirm_and_batch_human_confirm_upgrades(tmp_path):
    root = tmp_path / "st"
    _make_mini_dataset(root, n_frames=2)
    build_street_test_queue(root)
    assert (root / "MO-TRANG-DUYET-15-TRANG.cmd").is_file()
    store = StreetTestLabelStore(root)

    # AI draft cannot mark complete
    with pytest.raises(ValueError, match="AI"):
        store.submit_review(
            "f1",
            0,
            {
                "reviewer": "ai_draft",
                "reviewer_kind": "ai",
                "status": "complete",
                "time_of_day": "night",
                "plates_checked": True,
                "has_lookalike_distractors": False,
                "objects": [],
            },
        )

    # AI draft cannot pass human_confirmed=True on objects
    with pytest.raises(ValueError, match="AI"):
        store.submit_review(
            "f1",
            0,
            {
                "reviewer": "ai_draft",
                "reviewer_kind": "ai",
                "status": "in_review",
                "time_of_day": "night",
                "plates_checked": True,
                "has_lookalike_distractors": False,
                "objects": [
                    {
                        "bbox_xyxy": [10, 10, 100, 50],
                        "readability": "readable",
                        "plate_text": "59A12345",
                        "layout": "2_row",
                        "human_confirmed": True,
                    }
                ],
            },
        )

    # AI draft saves f1 (1 plate) and f2 (0-plate lookalike) as in_review, human_confirmed=False
    r1 = store.submit_review(
        "f1",
        0,
        {
            "reviewer": "ai_draft",
            "reviewer_kind": "ai",
            "status": "in_review",
            "time_of_day": "night",
            "plates_checked": True,
            "has_lookalike_distractors": False,
            "objects": [
                {
                    "bbox_xyxy": [10, 10, 100, 50],
                    "readability": "readable",
                    "plate_text": "59a-123.45",
                    "layout": "2_row",
                }
            ],
        },
    )
    r2 = store.submit_review(
        "f2",
        0,
        {
            "reviewer": "ai_draft",
            "reviewer_kind": "ai",
            "status": "in_review",
            "time_of_day": "night",
            "plates_checked": True,
            "has_lookalike_distractors": True,
            "note": "Bảng hiệu LED số điện thoại chữ nhật",
            "objects": [],
        },
    )
    assert r1["objects"][0]["plate_text"] == "59A12345"
    assert r1["objects"][0]["ocr_eval_eligible"] is True
    assert r1["objects"][0]["human_confirmed"] is False
    assert r1["objects"][0]["annotation_origin"] == "AI_visual_review"
    assert (
        audit_label_directory(
            root,
            expected_complete_images=2,
            min_complete_videos=1,
            min_lookalike_zero_plate_images=1,
        )["passed"]
        is False
    )

    # HTTP server: /api/suggestions must 404; /api/page serves page records; /api/batch_decision upgrades page
    httpd = serve(root, port=0)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        with pytest.raises(HTTPError) as exc404:
            urlopen(f"http://127.0.0.1:{port}/api/suggestions?id=f1")
        assert exc404.value.code == 404

        html = urlopen(f"http://127.0.0.1:{port}/").read().decode("utf-8")
        assert "batch_decision" in html and "800%" in html

        page_payload = json.loads(
            urlopen(f"http://127.0.0.1:{port}/api/page?page=1&page_size=10").read().decode("utf-8")
        )
        assert page_payload["page"] == 1 and len(page_payload["records"]) == 2

        batch_body = json.dumps(
            {
                "reviewer": "sang",
                "items": [
                    {
                        "image_id": "f1",
                        "expected_revision": r1["revision"],
                        "decision": {
                            "status": "complete",
                            "time_of_day": "night",
                            "plates_checked": True,
                            "has_lookalike_distractors": False,
                            "objects": r1["objects"],
                            "note": "",
                        },
                    },
                    {
                        "image_id": "f2",
                        "expected_revision": r2["revision"],
                        "decision": {
                            "status": "complete",
                            "time_of_day": "night",
                            "plates_checked": True,
                            "has_lookalike_distractors": True,
                            "objects": [],
                            "note": r2["note"],
                        },
                    },
                ],
            }
        ).encode("utf-8")
        resp = json.loads(
            urlopen(
                Request(
                    f"http://127.0.0.1:{port}/api/batch_decision",
                    data=batch_body,
                    headers={"Content-Type": "application/json"},
                )
            )
            .read()
            .decode("utf-8")
        )
        assert resp["ok"] is True and len(resp["records"]) == 2
        assert resp["records"][0]["objects"][0]["human_confirmed"] is True
        assert resp["records"][0]["objects"][0]["annotation_origin"] == "human_review"
        assert resp["records"][0]["objects"][0]["source_origin"] == "AI_visual_review"
    finally:
        httpd.shutdown()
        httpd.server_close()

    audit = audit_label_directory(
        root,
        expected_complete_images=2,
        min_complete_videos=1,
        min_lookalike_zero_plate_images=1,
    )
    assert audit["passed"] is True and audit["lookalike_zero_plate_images"] == 1
    assert (root / "label-audit-report.json").is_file()


def test_batch_decision_atomic_rollback_on_stale_revision_and_cli_gallery(tmp_path):
    root = tmp_path / "st_batch"
    _make_mini_dataset(root, n_frames=2)
    build_street_test_queue(root)
    store = StreetTestLabelStore(root)

    r1 = store.submit_review(
        "f1",
        0,
        {
            "reviewer": "ai_draft",
            "reviewer_kind": "ai",
            "status": "in_review",
            "time_of_day": "night",
            "plates_checked": True,
            "has_lookalike_distractors": False,
            "objects": [
                {
                    "bbox_xyxy": [20, 20, 120, 60],
                    "readability": "readable",
                    "plate_text": "60MĐ10215",
                    "layout": "2_row",
                }
            ],
        },
    )
    r2 = store.submit_review(
        "f2",
        0,
        {
            "reviewer": "ai_draft",
            "reviewer_kind": "ai",
            "status": "in_review",
            "time_of_day": "night",
            "plates_checked": True,
            "has_lookalike_distractors": True,
            "note": "Biển quảng cáo số nhà 123A",
            "objects": [],
        },
    )

    # Stale revision on 2nd item must fail atomically without mutating 1st item
    httpd = serve(root, port=0)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        stale_batch = json.dumps(
            {
                "reviewer": "sang",
                "items": [
                    {
                        "image_id": "f1",
                        "expected_revision": r1["revision"],
                        "decision": {
                            "status": "complete",
                            "time_of_day": "night",
                            "plates_checked": True,
                            "has_lookalike_distractors": False,
                            "objects": r1["objects"],
                            "note": "",
                        },
                    },
                    {
                        "image_id": "f2",
                        "expected_revision": 999,
                        "decision": {
                            "status": "complete",
                            "time_of_day": "night",
                            "plates_checked": True,
                            "has_lookalike_distractors": True,
                            "objects": [],
                            "note": r2["note"],
                        },
                    },
                ],
            }
        ).encode("utf-8")
        with pytest.raises(HTTPError) as exc409:
            urlopen(
                Request(
                    f"http://127.0.0.1:{port}/api/batch_decision",
                    data=stale_batch,
                    headers={"Content-Type": "application/json"},
                )
            )
        assert exc409.value.code == 409
    finally:
        httpd.shutdown()
        httpd.server_close()

    # Verify f1 was NOT mutated on disk
    assert store.get("f1")["revision"] == r1["revision"]
    assert store.get("f1")["annotation_status"] == "in_review"

    # Audit CLI returns 1 before human completion
    assert (
        audit_cli_main(
            [
                "--root",
                str(root),
                "--expected-complete",
                "2",
                "--min-videos",
                "1",
                "--min-lookalike-zero-plate",
                "1",
            ]
        )
        == 1
    )

    # Complete via store.submit_batch_review and export gallery
    store.submit_batch_review(
        reviewer="sang",
        items=[
            {
                "image_id": "f1",
                "expected_revision": r1["revision"],
                "decision": {
                    "status": "complete",
                    "time_of_day": "night",
                    "plates_checked": True,
                    "has_lookalike_distractors": False,
                    "objects": [
                        {
                            "object_id": "r1",
                            "bbox_xyxy": [22, 20, 122, 60],
                            "readability": "readable",
                            "plate_text": "60mđ-102.15",
                            "layout": "2_row",
                        }
                    ],
                    "note": "",
                },
            },
            {
                "image_id": "f2",
                "expected_revision": r2["revision"],
                "decision": {
                    "status": "complete",
                    "time_of_day": "night",
                    "plates_checked": True,
                    "has_lookalike_distractors": True,
                    "objects": [],
                    "note": r2["note"],
                },
            },
        ],
    )
    f1_done = store.get("f1")
    assert f1_done["objects"][0]["edited_from"]["bbox_xyxy"] == [20.0, 20.0, 120.0, 60.0]
    assert f1_done["objects"][0]["human_confirmed"] is True

    gallery_path = write_gallery(root)
    assert gallery_path.is_file()
    gallery_html = gallery_path.read_text(encoding="utf-8")
    assert "60MĐ10215" in gallery_html and "Biển quảng cáo số nhà 123A" in gallery_html

    assert (
        audit_cli_main(
            [
                "--root",
                str(root),
                "--expected-complete",
                "2",
                "--min-videos",
                "1",
                "--min-lookalike-zero-plate",
                "1",
            ]
        )
        == 0
    )


def test_human_confirm_without_object_id_preserves_ai_source_origin(tmp_path):
    root = tmp_path / "st_noid"
    _make_mini_dataset(root, n_frames=1)
    build_street_test_queue(root)
    store = StreetTestLabelStore(root)

    r1 = store.submit_review(
        "f1",
        0,
        {
            "reviewer": "ai_draft",
            "reviewer_kind": "ai",
            "status": "in_review",
            "time_of_day": "night",
            "plates_checked": True,
            "has_lookalike_distractors": False,
            "objects": [
                {
                    "bbox_xyxy": [15, 25, 115, 65],
                    "readability": "readable",
                    "plate_text": "51F88901",
                    "layout": "1_row",
                }
            ],
        },
    )
    confirmed = store.submit_review(
        "f1",
        r1["revision"],
        {
            "reviewer": "sang",
            "reviewer_kind": "human",
            "status": "complete",
            "time_of_day": "night",
            "plates_checked": True,
            "has_lookalike_distractors": False,
            "objects": [
                {
                    "bbox_xyxy": [15, 25, 115, 65],
                    "readability": "readable",
                    "plate_text": "51F88901",
                    "layout": "1_row",
                }
            ],
        },
    )
    assert confirmed["objects"][0]["object_id"] == "r1"
    assert confirmed["objects"][0]["source_origin"] == "AI_visual_review"
    assert confirmed["objects"][0]["human_confirmed"] is True

