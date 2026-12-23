"""S6: immutable one-class YOLO export from the frozen S4/S5 snapshot."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import shutil
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path, PurePosixPath


SNAPSHOT = "ba4aff09677284e7da8725a40fec95570bc63d72a600c598865c285a59ccda43"
BASE = Path(r"D:\TLCN\derived\vnlp-yolo")
SOURCE = Path(r"D:\TLCN\detection")
S1 = BASE / SNAPSHOT
S3 = BASE / f"{SNAPSHOT}-s3-applied-v3"
S4 = BASE / f"{SNAPSHOT}-s4-v4"
S5 = BASE / f"{SNAPSHOT}-s5-v3"
POLICY = "vnlp-convert-labels/1"
HEX = re.compile(r"[0-9a-f]{64}\Z")
ACCEPT = "accepted_for_next_stage"
QUARANTINE = "quarantined_s4_plate_review"
REJECT = "excluded_reviewer_rejected"
EXPORT_FIELDS = ("image_id", "group_id", "include_status", "width", "height", "approved_bbox_xyxy",
                 "image", "label", "source_sha256", "image_sha256", "image_bytes", "label_sha256",
                 "decision_id", "review_status", "plate_validation_status")
QUARANTINE_FIELDS = ("image_id", "group_id", "include_status", "reason_codes", "decision_id",
                     "review_status", "plate_validation_status")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


def write_csv(path: Path, rows: list[dict], fields: tuple[str, ...]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path, required: set[str]) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not required <= set(reader.fieldnames):
            raise ValueError(f"INPUT_SCHEMA_MISMATCH: {path.name}")
        rows = list(reader)
    if any(None in row or any(v is None for v in row.values()) for row in rows):
        raise ValueError(f"INPUT_CSV_MALFORMED: {path.name}")
    return rows


def verified_package(path: Path, step: str, gates: tuple[str, ...]) -> dict:
    checks = json.loads((path / "checks.json").read_text(encoding="utf-8"))
    if (checks.get("status") != "PASS" or checks.get("step") != step or
            checks.get("snapshot_id") != SNAPSHOT or
            any(checks.get("gates", {}).get(gate) != "PASS" for gate in gates)):
        raise ValueError(f"INPUT_GATE_MISMATCH: {path.name}")
    for name, digest in checks.get("output_sha256", {}).items():
        if sha(path / name) != digest:
            raise ValueError(f"INPUT_HASH_MISMATCH: {path.name}/{name}")
    return checks


def check_group(image_id: str, groups: dict[str, dict[str, str]]) -> dict[str, str]:
    group = groups.get(image_id)
    if not group or not HEX.fullmatch(group["group_id"]):
        raise ValueError(f"GROUP_MISSING_OR_INVALID: {image_id}")
    return group


def check_status(row: dict[str, str], group_status: str) -> None:
    s3, s4 = row["s3_include_status"], row["include_status"]
    allowed = ((s3 == ACCEPT and s4 in (ACCEPT, QUARANTINE)) or
               (s3 == REJECT and s4 == REJECT))
    if not allowed or s4 != group_status:
        raise ValueError(f"STATUS_CONFLICT: {row.get('image_id', '?')}: S3={s3}, S4={s4}, S5={group_status}")


def positive_int(value: object) -> int:
    if isinstance(value, bool) or not re.fullmatch(r"[0-9]+", str(value)):
        raise ValueError("BBOX_FRAME_INVALID")
    result = int(value)
    if result <= 0:
        raise ValueError("BBOX_FRAME_INVALID")
    return result


def valid_box(box: tuple, width: object, height: object) -> tuple[int, int, int, int, int, int]:
    w, h = positive_int(width), positive_int(height)
    if len(box) != 4 or any(type(v) is not int for v in box):
        raise ValueError("BBOX_INTEGER_REQUIRED")
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h and (x2 - x1) * (y2 - y1) > 0):
        raise ValueError("BBOX_OUT_OF_FRAME_OR_ZERO_AREA")
    return x1, y1, x2, y2, w, h


def parse_box(value: str) -> tuple[int, int, int, int]:
    parts = value.split(",")
    if len(parts) != 4 or any(not re.fullmatch(r"-?[0-9]+", part) for part in parts):
        raise ValueError("BBOX_FORMAT")
    return tuple(map(int, parts))


def make_label(box: tuple, width: object, height: object, precision: int) -> str:
    x1, y1, x2, y2, w, h = valid_box(box, width, height)
    values = ((x1 + x2) / (2 * w), (y1 + y2) / (2 * h), (x2 - x1) / w, (y2 - y1) / h)
    if (not all(math.isfinite(v) and 0 <= v <= 1 for v in values) or
            not all(0 <= values[i] + sign * values[i + 2] / 2 <= 1
                    for i in (0, 1) for sign in (-1, 1))):
        raise ValueError("BBOX_NORMALIZATION_INVALID")
    rendered = [Decimal(f"{v:.{precision}f}") for v in values]
    quantum = Decimal(1).scaleb(-precision)
    # Decimal rounding can put a mathematically exact frame edge just outside [0, 1].
    # Change only the serialized size by the minimum decimal unit; the source xyxy stays intact.
    for center, size in ((0, 2), (1, 3)):
        while rendered[center] - rendered[size] / 2 < 0 or rendered[center] + rendered[size] / 2 > 1:
            rendered[size] -= quantum
            if rendered[size] <= 0:
                raise ValueError("BBOX_SERIALIZATION_INVALID")
    return "0 " + " ".join(f"{v:.{precision}f}" for v in rendered) + "\n"


def inspect_label(text: str, box: tuple[int, int, int, int], width: int, height: int) -> Decimal:
    """Independent Decimal parser/inverse for files written by make_label."""
    tokens = text.split()
    if len(tokens) != 5 or tokens[0] != "0" or text.count("\n") != 1:
        raise ValueError("LABEL_FORMAT_OR_CLASS")
    try:
        xc, yc, bw, bh = (Decimal(token) for token in tokens[1:])
    except InvalidOperation as exc:
        raise ValueError("LABEL_NONFINITE_OR_FORMAT") from exc
    values = (xc, yc, bw, bh)
    if (not all(v.is_finite() and 0 <= v <= 1 for v in values) or
            not all(0 <= values[i] + sign * values[i + 2] / 2 <= 1
                    for i in (0, 1) for sign in (-1, 1))):
        raise ValueError("LABEL_RANGE")
    two = Decimal(2)
    reconstructed = ((xc - bw / two) * width, (yc - bh / two) * height,
                     (xc + bw / two) * width, (yc + bh / two) * height)
    error = max(abs(actual - expected) for actual, expected in zip(reconstructed, box))
    if error > Decimal("0.5"):
        raise ValueError(f"LABEL_ROUND_TRIP: {error}")
    return error


def check_pairs(images: set[str], labels: set[str]) -> None:
    stems = {Path(name).stem for name in images}
    if stems != {Path(name).stem for name in labels} or len(stems) != len(images) or len(stems) != len(labels):
        raise ValueError("PAIR_IMAGE_LABEL_MISMATCH")


def source_path(root: Path, relative: str) -> Path:
    posix = PurePosixPath(relative)
    if (posix.is_absolute() or not posix.parts or any(part in (".", "..") or ":" in part or "\\" in part
                                                    for part in posix.parts) or posix.suffix.lower() != ".jpg"):
        raise ValueError("SOURCE_PATH_INVALID")
    current = root
    for part in posix.parts:
        current = current / part
        if current.is_symlink() or (current.exists() and getattr(current.stat(), "st_file_attributes", 0) & 0x400):
            raise ValueError("SOURCE_REPARSE_LINK")
    if not current.resolve(strict=True).is_relative_to(root):
        raise ValueError("SOURCE_PATH_ESCAPE")
    return current


def copy_checked(source: Path, target: Path, expected: str) -> int:
    digest = hashlib.sha256()
    with source.open("rb") as src, target.open("xb") as dst:
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            digest.update(chunk)
            dst.write(chunk)
    if digest.hexdigest() != expected:
        target.unlink()
        raise ValueError(f"SOURCE_DRIFT: {target.stem}")
    if sha(target) != expected:
        target.unlink()
        raise ValueError(f"COPY_HASH_MISMATCH: {target.stem}")
    return target.stat().st_size


def inputs() -> tuple[list[dict], dict[str, dict], dict[str, dict], dict[str, dict], dict]:
    s1 = verified_package(S1, "S1", ("G01", "G02", "G03"))
    s3 = verified_package(S3, "S3-apply-review-and-plate-rules", ())
    s4 = verified_package(S4, "S4-normalize-metadata", ("G09", "G10"))
    s5 = verified_package(S5, "S5-build-leakage-graph", ("G11", "G12"))
    snap = json.loads((S1 / "source_snapshot.json").read_text(encoding="utf-8"))
    if (snap["snapshot_id"] != SNAPSHOT or snap["source_files_csv_sha256"] != sha(S1 / "source_files.csv") or
            snap["canonical_manifest_sha256"] != s1["canonical_manifest_sha256"]):
        raise ValueError("INPUT_S1_SNAPSHOT_MISMATCH")
    p4 = json.loads((S4 / "provenance.json").read_text(encoding="utf-8"))
    p5 = json.loads((S5 / "provenance.json").read_text(encoding="utf-8"))
    if (p4["inputs_sha256"]["s3_adjudicated"] != s3["output_sha256"]["adjudicated_metadata.csv"] or
            p5["input_checks_sha256"]["s4"] != sha(S4 / "checks.json") or
            p5["inputs_sha256"]["s4_metadata"] != s4["output_sha256"]["normalized_metadata.csv"]):
        raise ValueError("INPUT_PROVENANCE_CHAIN_MISMATCH")
    orientation = json.loads((S4 / "orientation_checks.json").read_text(encoding="utf-8"))
    if orientation["rotated_derivatives"] != 0 or orientation["status"] != "PASS":
        raise ValueError("ORIENTATION_DERIVATIVE_UNSUPPORTED")
    metadata = read_csv(S4 / "normalized_metadata.csv", {"image_id", "snapshot_id", "relative_path",
        "source_sha256", "width", "height", "raw_bbox_xyxy", "approved_bbox_xyxy", "orientation_transform",
        "s3_include_status", "include_status", "decision_id", "reason_codes", "review_status", "plate_validation_status"})
    s3_rows = read_csv(S3 / "adjudicated_metadata.csv", {"image_id", "snapshot_id", "source_sha256",
        "include_status", "derived_bbox_xyxy", "decision_id", "review_status"})
    groups_rows = read_csv(S5 / "image_group_map.csv", {"image_id", "group_id", "include_status", "graph_policy_version"})
    sources_rows = read_csv(S1 / "source_files.csv", {"relative_path", "size_bytes", "sha256", "role"})
    groups = {r["image_id"]: r for r in groups_rows}
    s3_by_id = {r["image_id"]: r for r in s3_rows}
    sources = {r["relative_path"]: r for r in sources_rows if r["role"] == "image"}
    policy_ids = {
        "s3_group_visual_attestation": "S3-ATTESTATION-SHA256-" + p4["inputs_sha256"]["s3_attestation"],
        "s3_unflagged_policy": "S3-APPLIED-CHECKS-SHA256-" + sha(S3 / "checks.json"),
    }
    ids = [r["image_id"] for r in metadata]
    if (len(ids) != 37297 or len(set(ids)) != len(ids) or len(groups) != len(groups_rows) or
            set(ids) != set(groups) or set(ids) != set(s3_by_id) or len(s3_by_id) != len(s3_rows) or
            len(sources) != 37297 or s4["image_rows"] != len(ids) or s5["nodes"] != len(ids)):
        raise ValueError("INPUT_ACCOUNTING_MISMATCH")
    for row in metadata:
        image_id = row["image_id"]
        g = check_group(image_id, groups)
        prior = s3_by_id[image_id]
        check_status(row, g["include_status"])
        expected_decision = prior["decision_id"] or policy_ids.get(row["decision_basis"])
        if (not HEX.fullmatch(image_id) or row["snapshot_id"] != SNAPSHOT or prior["snapshot_id"] != SNAPSHOT or
                g["graph_policy_version"] != p5["graph_policy_version"] or
                row["s3_include_status"] != prior["include_status"] or
                row["source_sha256"] != prior["source_sha256"] or
                row["source_sha256"] != sources[row["relative_path"]]["sha256"] or
                row["approved_bbox_xyxy"] != prior["derived_bbox_xyxy"] or
                row["decision_id"] != expected_decision or row["review_status"] != prior["review_status"] or
                row["orientation_transform"] != "identity_source_pixel_frame"):
            raise ValueError(f"INPUT_ROW_CONFLICT: {image_id}")
    return metadata, groups, s3_by_id, sources, {"s1": s1, "s3": s3, "s4": s4, "s5": s5}


def choose_precision() -> int:
    fixtures = [(0, 0, 1, 1), (5151, 3863, 5152, 3864),
                (0, 3863, 5152, 3864), (5151, 0, 5152, 3864), (1, 1, 3, 3)]
    for precision in (10, 12, 15):
        try:
            for box in fixtures:
                inspect_label(make_label(box, 5152, 3864, precision), box, 5152, 3864)
            return precision
        except ValueError:
            continue
    raise ValueError("PRECISION_FIXTURE_FAILED")


def overlay_package(stage: Path, records: list[dict], root: Path) -> dict:
    """Local visual evidence; signoff stays pending until a real reviewer acts."""
    from PIL import Image, ImageDraw

    strata: dict[str, list[dict]] = defaultdict(list)
    mandatory = []
    for record in records:
        row = record["row"]
        key = f"{PurePosixPath(row['relative_path']).parts[0]}|{row['include_status']}|{row['review_status']}"
        strata[key].append(record)
        if row["raw_bbox_xyxy"] != row["approved_bbox_xyxy"] or row["orientation_transform"] != "identity_source_pixel_frame":
            mandatory.append(record)
    rng = random.Random(20260923)
    selected = {r["row"]["image_id"]: r for r in mandatory}
    for key in sorted(strata):
        for record in rng.sample(strata[key], min(2, len(strata[key]))):
            selected[record["row"]["image_id"]] = record
    folder = stage / "overlay_review"
    folder.mkdir()
    evidence = []
    for image_id, record in sorted(selected.items()):
        row = record["row"]
        source = source_path(root, row["relative_path"])
        if sha(source) != row["source_sha256"]:
            raise ValueError(f"SOURCE_DRIFT_OVERLAY: {image_id}")
        with Image.open(source) as image:
            canvas = image.convert("RGB")
        draw = ImageDraw.Draw(canvas)
        box = parse_box(row["approved_bbox_xyxy"])
        draw.rectangle(box, outline=(255, 0, 0), width=3)
        filename = f"{image_id}.jpg"
        canvas.save(folder / filename, "JPEG", quality=90)
        evidence.append({"image_id": image_id, "stratum": f"{PurePosixPath(row['relative_path']).parts[0]}|{row['include_status']}|{row['review_status']}",
                         "bbox_corrected": row["raw_bbox_xyxy"] != row["approved_bbox_xyxy"],
                         "orientation_corrected": row["orientation_transform"] != "identity_source_pixel_frame",
                         "overlay": f"overlay_review/{filename}", "overlay_sha256": sha(folder / filename)})
    (stage / "overlay_evidence.json").write_bytes(canonical({"seed": 20260923, "strata": len(strata),
        "mandatory_corrected_cases": len(mandatory), "sampled_images": len(evidence), "items": evidence}))
    (stage / "overlay_signoff.json").write_bytes(canonical({"status": "pending_manual_review",
        "reviewer": None, "signed_at_utc": None, "evidence_sha256": sha(stage / "overlay_evidence.json")}))
    return {"strata": len(strata), "mandatory_corrected_cases": len(mandatory), "sampled_images": len(evidence)}


def run(output: Path, root: Path) -> dict:
    root = root.resolve(strict=True)
    output = output.absolute()
    parent = output.parent.resolve(strict=True)
    output = parent / output.name
    if output.exists() or output.is_symlink():
        raise ValueError("OUTPUT_ALREADY_EXISTS")
    if not parent.is_relative_to(BASE.resolve(strict=True)) or output.is_relative_to(root) or root.is_relative_to(output):
        raise ValueError("OUTPUT_PATH_INVALID")
    metadata, groups, _, sources, checks = inputs()
    precision = choose_precision()
    plans = []
    excluded = []
    for row in metadata:
        image_id = row["image_id"]
        group_id = groups[image_id]["group_id"]
        reason = row["reason_codes"]
        if row["include_status"] == ACCEPT:
            try:
                box = parse_box(row["approved_bbox_xyxy"])
                label = make_label(box, row["width"], row["height"], precision)
                inspect_label(label, box, int(row["width"]), int(row["height"]))
                plans.append({"row": row, "group_id": group_id, "box": box, "label": label})
                continue
            except ValueError as exc:
                reason = str(exc).split(":", 1)[0]
                status = "quarantined_s6_bbox"
        else:
            status = row["include_status"]
            if not reason:
                raise ValueError(f"QUARANTINE_REASON_MISSING: {image_id}")
        excluded.append(dict(zip(QUARANTINE_FIELDS, (image_id, group_id, status, reason,
            row["decision_id"], row["review_status"], row["plate_validation_status"]))))
    expected_bytes = sum(int(sources[p["row"]["relative_path"]]["size_bytes"]) for p in plans)
    free = shutil.disk_usage(parent).free
    if free < expected_bytes + max(1024 ** 3, expected_bytes // 20):
        raise ValueError(f"INSUFFICIENT_DISK: need>{expected_bytes}, free={free}")
    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=parent))
    try:
        (stage / "images").mkdir()
        (stage / "labels").mkdir()
        exported = []
        bytes_checked = 0
        max_error = Decimal(0)
        for index, plan in enumerate(plans, 1):
            row, box, label = plan["row"], plan["box"], plan["label"]
            image_id = row["image_id"]
            source = source_path(root, row["relative_path"])
            if source.stat().st_size != int(sources[row["relative_path"]]["size_bytes"]):
                raise ValueError(f"SOURCE_DRIFT_SIZE: {image_id}")
            image_name, label_name = f"{image_id}.jpg", f"{image_id}.txt"
            size = copy_checked(source, stage / "images" / image_name, row["source_sha256"])
            label_path = stage / "labels" / label_name
            label_path.write_text(label, encoding="ascii", newline="\n")
            max_error = max(max_error, inspect_label(label_path.read_text(encoding="ascii"), box,
                                                     int(row["width"]), int(row["height"])))
            bytes_checked += size
            exported.append(dict(zip(EXPORT_FIELDS, (image_id, plan["group_id"], ACCEPT, row["width"],
                row["height"], row["approved_bbox_xyxy"], f"images/{image_name}", f"labels/{label_name}",
                row["source_sha256"], row["source_sha256"], size, sha(label_path),
                row["decision_id"], row["review_status"], row["plate_validation_status"]))))
            if index % 5000 == 0:
                print(f"copied {index}/{len(plans)} images", flush=True)
        if bytes_checked != expected_bytes:
            raise ValueError("SOURCE_BYTES_MISMATCH")
        check_pairs({p.name for p in (stage / "images").iterdir()},
                    {p.name for p in (stage / "labels").iterdir()})
        if len(exported) + len(excluded) != len(metadata):
            raise ValueError("ACCOUNTING_MISMATCH")
        write_csv(stage / "export_manifest.csv", exported, EXPORT_FIELDS)
        write_csv(stage / "quarantine_manifest.csv", excluded, QUARANTINE_FIELDS)
        overlays = overlay_package(stage, [{"row": row} for row in metadata], root)
        status_counts = Counter(r["include_status"] for r in excluded)
        validation = {"snapshot_id": SNAPSHOT, "policy": POLICY, "precision_decimals": precision,
                      "exported_images": len(exported), "exported_labels": len(exported),
                      "quarantined_s4": status_counts[QUARANTINE], "quarantined_s6_bbox": status_counts["quarantined_s6_bbox"],
                      "rejected_s3": status_counts[REJECT], "source_images_accounted": len(metadata),
                      "source_bytes_hashed": bytes_checked, "copy_bytes_hashed": bytes_checked,
                      "max_round_trip_error_pixels": str(max_error), "silent_clips": 0,
                      "manual_overlay_signoff": "pending_manual_review", "overlay": overlays,
                      "gates": {gate: "PASS" for gate in ("G13", "G14", "G15", "G16")}}
        (stage / "validation.json").write_bytes(canonical(validation))
        provenance = {"schema_version": POLICY, "snapshot_id": SNAPSHOT,
            "created_at_utc": datetime.now(timezone.utc).isoformat(), "code_sha256": sha(Path(__file__)),
            "input_checks_sha256": {key: sha(path / "checks.json") for key, path in
                                   (("s1", S1), ("s3", S3), ("s4", S4), ("s5", S5))},
            "input_metadata_sha256": checks["s4"]["output_sha256"]["normalized_metadata.csv"],
            "input_group_map_sha256": checks["s5"]["output_sha256"]["image_group_map.csv"],
            "source_root": "D:/TLCN/detection", "source_copy_policy": "byte_copy; source_and_copy_sha256_verified",
            "review_seed": 20260923,
            "edge_serialization": "minimal decimal-size rounding inward only when an exact frame edge would exceed [0,1]; source bbox unchanged"}
        (stage / "provenance.json").write_bytes(canonical(provenance))
        hashes = {name: sha(stage / name) for name in ("export_manifest.csv", "quarantine_manifest.csv",
            "validation.json", "overlay_evidence.json", "overlay_signoff.json", "provenance.json")}
        final_checks = {"step": "S6-convert-labels", "status": "PASS", "snapshot_id": SNAPSHOT,
                        "gates": validation["gates"], "image_rows": len(metadata), "exported": len(exported),
                        "excluded": len(excluded), "output_sha256": hashes,
                        "manual_overlay_signoff": "pending_manual_review"}
        (stage / "checks.json").write_bytes(canonical(final_checks))
        (stage / "run.jsonl").write_bytes(canonical({"event": "gates_passed", "snapshot_id": SNAPSHOT,
            "gates": validation["gates"], "exported": len(exported), "excluded": len(excluded)}))
        if output.exists() or output.is_symlink():
            raise ValueError("OUTPUT_ALREADY_EXISTS")
        os.rename(stage, output)
        return validation | {"output": str(output), "manifest_sha256": hashes}
    except BaseException:
        # Preserve failed stage for diagnosis; never publish it as a valid version.
        print(f"unpublished_stage={stage}", flush=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, default=SOURCE)
    args = parser.parse_args()
    print(json.dumps(run(args.output, args.source_root), ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
