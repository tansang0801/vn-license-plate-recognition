"""Task 1 of the 6-class plan: inventory the label sources, read-only.

Reads the BDD100K label JSON as a stream, counts the six target classes per
split / time of day / scene, checks images exist, lists BDD images already
used by earlier experiments (history), inventories the Vietnamese full-frame
sources, and hashes the app checkpoint/config. Writes:

  <out>/source-audit.json
  <out>/class-map.json
  <out>/annotation-policy.md
  <out>/bdd-frame-index.jsonl.gz   (one line per BDD frame, for queue building)

Nothing in the sources is modified. BDD test images are not opened.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Iterator

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from notebooks.multiclass_detection.contract import (  # noqa: E402
    ALL_CLASS_IDS, CLASS_NAMES, class_map_document, map_bdd_category,
)

MAX_RECORD_BYTES = 64 * 1024 * 1024

DEFAULT_CONFIG = {
    "bdd_root": r"C:\Users\PC\Downloads\bdd100k\bdd100k",
    "bdd_labels": {
        "train": r"C:\Users\PC\Downloads\bdd100k\bdd100k\labels\bdd100k_labels_images_train.json",
        "val": r"C:\Users\PC\Downloads\bdd100k\bdd100k\labels\bdd100k_labels_images_val.json",
    },
    "background_provenance": r"D:\TLCN\derived\vnlp-bdd-background\20261023-v001\source-provenance.json",
    "background_contract": r"D:\TLCN\derived\vnlp-bdd-background\20261023-v001\dataset-contract.json",
    "fullframe_root": r"D:\TLCN\hard-cases\fullframe-20261025-v001",
    "hard_case_roots": [
        r"D:\TLCN\hard-cases\20261014-v001",
        r"D:\TLCN\hard-cases\web-candidates-20261014-v001",
        r"D:\TLCN\hard-cases\web-candidates-20261014-v002",
        r"D:\TLCN\hard-cases\web-candidates-20261016-v001",
        r"D:\TLCN\hard-cases\combined-supplement-20261016-v002-all135",
    ],
    "app_checkpoint": r"D:\app\models\detection\best.pt",
    "app_config": r"D:\app\app_config.json",
    "expected_app_checkpoint_sha256": "7e861ab33804f2c588a08e915dfc61a479be730f0c89b482f20bcc00aa67a00f",
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ---------------------------------------------------------------- streaming

def iter_bdd_frames(path: Path, chunk_size: int = 1 << 20,
                    max_record_bytes: int = MAX_RECORD_BYTES) -> Iterator[dict]:
    """Yield the objects of a top-level JSON array without loading the file.

    Errors name the file and the 0-based frame index. A record larger than
    max_record_bytes stops the read instead of growing memory without bound.
    """
    path = Path(path)
    decoder = json.JSONDecoder()
    index = 0

    def err(msg: str) -> ValueError:
        return ValueError(f"{path.name}: frame {index}: {msg}")

    with path.open(encoding="utf-8-sig") as stream:
        buf = ""
        eof = False

        def more() -> None:
            nonlocal buf, eof
            chunk = stream.read(chunk_size)
            if not chunk:
                eof = True
            buf += chunk

        def skip_ws() -> None:
            nonlocal buf
            while True:
                buf = buf.lstrip()
                if buf or eof:
                    return
                more()

        more()
        skip_ws()
        if not buf.startswith("["):
            raise err("expected a top-level JSON array")
        buf = buf[1:]
        skip_ws()
        if buf.startswith("]"):
            rest = (buf[1:] + stream.read()).strip()
            if rest:
                raise err("trailing content after the array")
            return
        while True:
            skip_ws()
            if not buf:
                raise err("file ended inside the array")
            while True:
                try:
                    row, end = decoder.raw_decode(buf)
                    break
                except json.JSONDecodeError as e:
                    if eof:
                        raise err(f"bad or truncated JSON ({e.msg})") from None
                    if len(buf) > max_record_bytes:
                        raise err(f"record is larger than {max_record_bytes} bytes") from None
                    more()
            if not isinstance(row, dict):
                raise err("array item is not an object")
            yield row
            index += 1
            buf = buf[end:]
            skip_ws()
            if buf.startswith(","):
                buf = buf[1:]
                skip_ws()
                if buf.startswith("]"):
                    raise err("trailing comma before ']'")
                continue
            if buf.startswith("]"):
                rest = (buf[1:] + stream.read()).strip()
                if rest:
                    raise err("trailing content after the array")
                return
            raise err("missing ',' between array items")


# ---------------------------------------------------------------- BDD

def frame_summary(frame: dict, split: str) -> dict:
    """Count target boxes of one BDD frame; ignore polygons and other classes."""
    counts = [0] * len(ALL_CLASS_IDS)
    ignored = Counter()
    bad_boxes = 0
    for lab in frame.get("labels") or []:
        cat = lab.get("category")
        cid = map_bdd_category(cat)
        box = lab.get("box2d")
        if cid is None:
            ignored[str(cat)] += 1
            continue
        if not box:
            bad_boxes += 1
            continue
        try:
            x1, y1, x2, y2 = (float(box[k]) for k in ("x1", "y1", "x2", "y2"))
        except (KeyError, TypeError, ValueError):
            bad_boxes += 1
            continue
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
            bad_boxes += 1
            continue
        counts[cid] += 1
    attrs = frame.get("attributes") or {}
    name = frame.get("name", "")
    return {
        "name": name,
        "bdd_split": split,
        "group_id": "bdd_" + Path(name).stem,  # each BDD image is one video keyframe
        "timeofday": attrs.get("timeofday", "undefined"),
        "scene": attrs.get("scene", "undefined"),
        "weather": attrs.get("weather", "undefined"),
        "counts": counts,
        "bad_boxes": bad_boxes,
        "ignored": dict(ignored),
    }


def audit_bdd(config: dict, index_out: Path | None) -> dict:
    root = Path(config["bdd_root"])
    result = {"splits": {}}
    writer = gzip.open(index_out, "wt", encoding="utf-8") if index_out else None
    try:
        for split, label_path in config["bdd_labels"].items():
            label_path = Path(label_path)
            image_dir = root / "images" / "100k" / split
            per_class = Counter()
            frames_with_class = Counter()
            by_time = defaultdict(Counter)
            by_scene = Counter()
            ignored = Counter()
            n = no_target = missing_image = bad = 0
            for frame in iter_bdd_frames(label_path):
                s = frame_summary(frame, split)
                n += 1
                bad += s["bad_boxes"]
                ignored.update(s["ignored"])
                if not any(s["counts"]):
                    no_target += 1
                for cid, c in enumerate(s["counts"]):
                    if c:
                        per_class[CLASS_NAMES[cid]] += c
                        frames_with_class[CLASS_NAMES[cid]] += 1
                        by_time[s["timeofday"]][CLASS_NAMES[cid]] += 1
                by_time[s["timeofday"]]["frames"] += 1
                by_scene[s["scene"]] += 1
                s["image_exists"] = (image_dir / s["name"]).is_file()
                if not s["image_exists"]:
                    missing_image += 1
                if writer:
                    writer.write(json.dumps(s, ensure_ascii=False) + "\n")
            result["splits"][split] = {
                "label_file": str(label_path),
                "label_bytes": label_path.stat().st_size,
                "label_sha256": sha256_file(label_path),
                "frames": n,
                "frames_with_no_target_class": no_target,
                "frames_missing_image": missing_image,
                "invalid_target_boxes_skipped": bad,
                "boxes_per_class": {CLASS_NAMES[c]: per_class[CLASS_NAMES[c]] for c in ALL_CLASS_IDS},
                "frames_per_class": {CLASS_NAMES[c]: frames_with_class[CLASS_NAMES[c]] for c in ALL_CLASS_IDS},
                "frames_by_timeofday": {k: dict(v) for k, v in sorted(by_time.items())},
                "frames_by_scene": dict(by_scene.most_common()),
                "ignored_categories": dict(ignored.most_common()),
            }
    finally:
        if writer:
            writer.close()
    test_dir = root / "images" / "100k" / "test"
    result["test_images"] = {
        "dir_exists": test_dir.is_dir(),
        "note": "BDD test images are not opened and have no public labels; not used.",
    }
    result["plate_labels_available"] = False
    result["plate_note"] = ("BDD100K has no license-plate class. Every BDD image still needs a "
                            "plate check before it can be marked complete.")
    return result


def bdd_history(config: dict) -> dict:
    """BDD images already used by the earlier background fine-tune."""
    prov = json.loads(Path(config["background_provenance"]).read_text(encoding="utf-8"))
    roles: dict[str, set[str]] = defaultdict(set)
    for item in prov.get("ai_backgrounds", []):
        part = item.get("experiment_partition") or "unknown"
        roles[item["source_name"]].add(f"background_{part}")
    for item in prov.get("withheld_backgrounds", []):
        roles[item["source_name"]].add("background_withheld")
    role_counts = Counter(r for rs in roles.values() for r in rs)
    holdout = sorted(n for n, rs in roles.items()
                     if any("holdout" in r or "withheld" in r for r in rs))
    return {
        "source": config["background_provenance"],
        "source_sha256": sha256_file(Path(config["background_provenance"])),
        "bdd_images_with_history": len(roles),
        "role_counts": dict(role_counts),
        "must_stay_out_of_new_train": holdout,
        "rule": ("Sources of the 109 background holdout crops and withheld crops must not "
                 "enter the new train split. Background-train sources may be reused in train only."),
        "per_image_roles": {k: sorted(v) for k, v in sorted(roles.items())},
    }


# ---------------------------------------------------------------- Vietnam

def count_images(folder: Path) -> int:
    if not folder.is_dir():
        return 0
    return sum(1 for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTS)


def audit_vietnam(config: dict) -> dict:
    ff = Path(config["fullframe_root"])
    out: dict = {"fullframe": {"root": str(ff), "exists": ff.is_dir()}}
    if ff.is_dir():
        manifest = json.loads((ff / "manifest.json").read_text(encoding="utf-8"))
        ann_path = ff / "ai-review-20261025-v001" / "annotations.json"
        ann = json.loads(ann_path.read_text(encoding="utf-8")) if ann_path.is_file() else {"items": []}
        status = Counter(i.get("status") for i in ann["items"])
        boxes = sum(len(i.get("boxes") or []) for i in ann["items"] if i.get("status") == "approved")
        out["fullframe"].update({
            "manifest_rows": len(manifest.get("rows", [])),
            "original_images": count_images(ff / "originals"),
            "ai_review_items": len(ann["items"]),
            "ai_review_status": dict(status),
            "ai_plate_boxes_in_approved": boxes,
            "ai_annotation_origin": ann.get("annotation_origin"),
            "ai_human_confirmed": ann.get("human_confirmed"),
            "note": ("Only plate boxes exist (AI_visual_review, human_confirmed=false). "
                     "car/motorcycle/truck/bus/traffic_sign are unlabelled. 'uncertain' items "
                     "must not enter train."),
        })
    out["hard_case_folders"] = []
    for root in config["hard_case_roots"]:
        p = Path(root)
        out["hard_case_folders"].append({
            "root": root, "exists": p.is_dir(), "image_files": count_images(p),
            "note": "plate-only labels at most; other five classes unlabelled",
        })
    contract = Path(config["background_contract"])
    if contract.is_file():
        c = json.loads(contract.read_text(encoding="utf-8"))
        out["one_class_dataset"] = {
            "contract": str(contract), "version": c.get("version"),
            "counts": c.get("counts"), "positive_train": c.get("positive_train"),
            "note": ("One-class plate dataset. Vehicles/signs are unlabelled, so it cannot be "
                     "mixed into the 6-class set as-is."),
        }
    return out


# ---------------------------------------------------------------- misc

def sha256_file(path: Path, block: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_app(config: dict) -> dict:
    ckpt, cfg = Path(config["app_checkpoint"]), Path(config["app_config"])
    actual = sha256_file(ckpt) if ckpt.is_file() else None
    return {
        "checkpoint": str(ckpt), "checkpoint_sha256": actual,
        "expected_m0_sha256": config["expected_app_checkpoint_sha256"],
        "m0_matches_plan": actual == config["expected_app_checkpoint_sha256"],
        "config": str(cfg), "config_sha256": sha256_file(cfg) if cfg.is_file() else None,
    }


POLICY_MD = """# Quy tắc gán nhãn 6 lớp

Áp dụng cho bộ `multiclass-detection-20261104-v001`. Tạo tự động bởi
`scripts/audit_multiclass_detection_sources.py` ngày {date}.

## Các lớp (cố định, không đổi giữa các run)

| ID | Lớp | Gán khi | Không gán |
|---:|---|---|---|
| 0 | plate | Mặt biển đăng ký vật lý, khung sát mép biển | Chữ sơn trên xe, logo, tên xe, bảng đại lý, bảng quảng cáo |
| 1 | car | Ô tô con, SUV, xe bán tải nhỏ, taxi | Xe trong ảnh quảng cáo/tranh vẽ |
| 2 | motorcycle | Xe máy, xe tay ga (BDD `motor`) | Xe đạp (BDD `bike`) |
| 3 | truck | Xe tải, xe container, xe ba gác chở hàng | |
| 4 | bus | Xe buýt, xe khách | |
| 5 | traffic_sign | Biển báo giao thông | Bảng cửa hàng, quảng cáo; đèn giao thông |

- Biển số nằm trong khung xe là bình thường: gán cả hai.
- Đối tượng bị che hoặc cắt ở mép ảnh: khung theo phần nhìn thấy, không đoán phần bị che.
- Không đoán biển quá xa hoặc quá mờ. Ảnh không kiểm được đủ cả 6 lớp thì để `uncertain`, không đưa vào train.

## Khi nào một ảnh được coi là xong

- `labels_complete_for_classes` phải có đủ `[0, 1, 2, 3, 4, 5]`.
- "Không có plate" không có nghĩa là "không có object": ảnh chỉ có ô tô vẫn có box `car`.
- Ảnh BDD chỉ có sẵn nhãn xe/biển báo. Lớp `plate` luôn phải được kiểm thêm.
- Ảnh Việt Nam chỉ có sẵn nhãn `plate`. Năm lớp còn lại luôn phải được gán thêm.

## Nguồn nhãn

Mỗi box ghi `annotation_origin`:
`BDD100K_source`, `legacy_plate_label`, `AI_visual_review`, `human_review` hoặc `model_suggestion`.

- Nhãn do AI duyệt luôn ghi `human_confirmed=false`.
- Chỉ `human_review` mới được `human_confirmed=true`.
- `model_suggestion` chỉ để tham khảo. Ảnh còn box loại này không được xuất.

## Chia tập

- Ảnh cùng video, cảnh, ảnh cha hoặc crop phải nằm chung một tập.
- Ảnh BDD official val không vào train.
- Nguồn của 109 crop nền holdout và các crop bị giữ riêng không vào train mới.
- Test cũ chỉ dùng metadata để chống trùng, không mở ảnh.
"""


def run(config: dict, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()
    audit = {
        "schema": "multiclass-source-audit/1",
        "started_at": started,
        "config": {k: v for k, v in config.items()},
        "class_map": class_map_document(),
        "app": audit_app(config),
        "bdd": audit_bdd(config, out_dir / "bdd-frame-index.jsonl.gz"),
        "bdd_history": bdd_history(config),
        "vietnam": audit_vietnam(config),
    }
    audit["finished_at"] = datetime.now(timezone.utc).isoformat()
    audit["train_ready_records"] = 0
    audit["conclusion"] = (
        "Inventory only. No image has all six classes checked yet, so no train-ready "
        "6-class record exists. BDD needs plate checks; Vietnamese images need the five "
        "vehicle/sign classes.")
    audit["bdd_frame_index_sha256"] = sha256_file(out_dir / "bdd-frame-index.jsonl.gz")
    (out_dir / "source-audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "class-map.json").write_text(
        json.dumps(class_map_document(), ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "annotation-policy.md").write_text(
        POLICY_MD.format(date=started[:10]), encoding="utf-8")
    return audit


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(ROOT / "artifacts" / "multiclass-detection-20261104-v001"))
    ap.add_argument("--config", help="JSON file overriding DEFAULT_CONFIG keys")
    args = ap.parse_args(argv)
    config = dict(DEFAULT_CONFIG)
    if args.config:
        config.update(json.loads(Path(args.config).read_text(encoding="utf-8")))
    audit = run(config, Path(args.out))
    for split, s in audit["bdd"]["splits"].items():
        print(f"BDD {split}: {s['frames']} frames, missing images {s['frames_missing_image']}, "
              f"boxes {s['boxes_per_class']}")
    print("M0 hash matches plan:", audit["app"]["m0_matches_plan"])
    print("Wrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
