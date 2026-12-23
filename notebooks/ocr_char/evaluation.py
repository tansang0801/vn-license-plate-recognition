"""Whole-cohort OCR evaluation of one immutable, shared detection cache."""

from collections import Counter
from collections.abc import Mapping
import csv
import hashlib
import json
from pathlib import Path

from .ordering import order_detections


ARMS = ("C0", "C1", "C2")
LAYOUTS = ("one_row", "two_rows", "unknown")


def edit_counts(reference, prediction):
    """Levenshtein alignment counts, tie order match/substitute, delete, insert.

    Unicode code points are compared verbatim, keeping D and Đ distinct. No
    Unicode normalization or plate-format correction is performed.
    """
    if not isinstance(reference, str) or not isinstance(prediction, str):
        raise ValueError("reference and prediction must be strings")
    distances = [[0] * (len(prediction) + 1) for _ in range(len(reference) + 1)]
    for i in range(len(reference) + 1):
        distances[i][0] = i
    for j in range(len(prediction) + 1):
        distances[0][j] = j
    for i, target in enumerate(reference, 1):
        for j, actual in enumerate(prediction, 1):
            distances[i][j] = min(distances[i - 1][j - 1] + (target != actual),
                                  distances[i - 1][j] + 1, distances[i][j - 1] + 1)
    i, j = len(reference), len(prediction)
    counts = {"substitutions": 0, "insertions": 0, "deletions": 0}
    while i or j:
        if i and j and distances[i][j] == distances[i - 1][j - 1] + (reference[i - 1] != prediction[j - 1]):
            counts["substitutions"] += int(reference[i - 1] != prediction[j - 1])
            i, j = i - 1, j - 1
        elif i and distances[i][j] == distances[i - 1][j] + 1:
            counts["deletions"] += 1
            i -= 1
        else:
            counts["insertions"] += 1
            j -= 1
    return {"edit_distance": distances[-1][-1], **counts}


def _hash(value):
    serialized = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _records(records):
    result = list(records)
    seen = set()
    for record in result:
        if not isinstance(record, Mapping):
            raise ValueError("each evaluation record must be a mapping")
        identity = record.get("image_id")
        if not isinstance(identity, str) or not identity or identity in seen:
            raise ValueError("evaluation image_id must be a unique nonempty string")
        seen.add(identity)
        if not isinstance(record.get("text"), str):
            raise ValueError(f"{identity}: text must be a string")
        if record.get("layout", "unknown") not in LAYOUTS:
            raise ValueError(f"{identity}: unsupported layout")
    return result


def _layout(record):
    # Only a reviewed accepted annotation or an explicitly human-confirmed
    # layout sidecar supplies subgroup ground truth. Draft/needs-review labels
    # still participate in whole-cohort OCR metrics, under layout=unknown.
    if (record.get("annotation_status") != "accepted"
            and record.get("layout_verification") != "human_confirmed"):
        return "unknown"
    return record.get("layout", "unknown")


def reading_order_diagnostic(record, detections, ordered_ids, iou_threshold=.5):
    """Class-independent greedy IoU matching; never replaces whole-cohort OCR.

    Strict success needs complete one-to-one coverage and correct order. Pairwise
    order is conditional on matched boxes and is reported with its own support.
    Only accepted, complete character annotations supply ground truth.
    """
    gt = record.get("characters", [])
    if record.get("annotation_status") != "accepted" or not gt:
        return None
    if sorted(c["reading_index"] for c in gt) != list(range(len(gt))):
        raise ValueError("reading-order diagnostic requires complete reading indices")
    def iou(a, b):
        intersection = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
        union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
        return intersection / union if union else 0.
    edges = []
    for d in detections:
        for c in gt:
            overlap = iou(d["bbox_xyxy_native"], c["bbox_xyxy_native"])
            if overlap >= iou_threshold:
                edges.append((-overlap, d["detection_id"], str(c["char_id"]), c["reading_index"]))
    matched, used = {}, set()
    for _, detection_id, char_id, index in sorted(edges):
        if detection_id not in matched and char_id not in used:
            matched[detection_id] = index
            used.add(char_id)
    indices = [matched[key] for key in ordered_ids if key in matched]
    pairs = len(indices)*(len(indices)-1)//2
    correct_pairs = sum(a < b for i, a in enumerate(indices) for b in indices[i+1:])
    complete = len(matched) == len(gt) == len(detections)
    return {"strict_correct": complete and indices == list(range(len(gt))),
            "complete_coverage": complete, "gt_boxes": len(gt), "matched_boxes": len(matched),
            "missed_gt": len(gt)-len(matched), "extra_predictions": len(detections)-len(matched),
            "correct_pairs": correct_pairs, "pairs": pairs,
            "conditional_pairwise_accuracy": correct_pairs/pairs if pairs else None,
            "matching": "class-independent greedy IoU>=0.5; ties by detection_id,char_id"}


def _aggregate(rows):
    total = len(rows)
    correct = sum(row["exact"] for row in rows)
    characters = sum(len(row["ground_truth"]) for row in rows)
    edits = sum(row["edit_distance"] for row in rows)
    known = [row for row in rows if row["layout"] != "unknown"]
    row_correct = sum(row["predicted_row_count"] == (1 if row["layout"] == "one_row" else 2) for row in known)
    order_rows = [row["reading_order"] for row in rows if row.get("reading_order") is not None]
    pairs = sum(row["pairs"] for row in order_rows)
    return {
        "total": total, "correct": correct, "exact_accuracy": correct / total if total else None,
        "total_gt_characters": characters, "total_edit_distance": edits,
        "cer": edits / characters if characters else None,
        **{name: sum(row[name] for row in rows) for name in ("substitutions", "insertions", "deletions")},
        "status_counts": dict(sorted(Counter(row["status"] for row in rows).items())),
        "method_counts": dict(sorted(Counter(row["method_used"] for row in rows).items())),
        "fallback_count": sum(bool(row["fallback_reason"]) for row in rows),
        "fallback_counts": dict(sorted(Counter(row["fallback_reason"] for row in rows if row["fallback_reason"]).items())),
        "no_detection_count": sum(row["kept_count"] == 0 for row in rows),
        "empty_prediction_count": sum(row["prediction"] == "" for row in rows),
        "inference_error_count": sum(row["status"] == "inference_error" for row in rows),
        "noise_image_count": sum(row["noise_count"] > 0 for row in rows),
        "noise_detection_count": sum(row["noise_count"] for row in rows),
        "row_count": {"support": len(known), "correct": row_correct,
                      "accuracy": row_correct / len(known) if known else None},
        "reading_order": {"support": len(order_rows),
                          "strict_correct": sum(row["strict_correct"] for row in order_rows),
                          "strict_accuracy": sum(row["strict_correct"] for row in order_rows)/len(order_rows) if order_rows else None,
                          "complete_coverage_images": sum(row["complete_coverage"] for row in order_rows),
                          **{name: sum(row[name] for row in order_rows) for name in
                             ("gt_boxes", "matched_boxes", "missed_gt", "extra_predictions", "pairs", "correct_pairs")},
                          "conditional_pairwise_accuracy": sum(row["correct_pairs"] for row in order_rows)/pairs if pairs else None},
    }


def _paired(left, right):
    return {
        "total": len(left),
        "left_wrong_right_correct": [a["image_id"] for a, b in zip(left, right) if not a["exact"] and b["exact"]],
        "left_correct_right_wrong": [a["image_id"] for a, b in zip(left, right) if a["exact"] and not b["exact"]],
        "both_correct": sum(a["exact"] and b["exact"] for a, b in zip(left, right)),
        "both_wrong": sum(not a["exact"] and not b["exact"] for a, b in zip(left, right)),
    }


def _json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _csv(path, rows):
    fields = ["image_id", "image_sha256", "group_id", "layout", "ground_truth", "prediction", "exact",
              "edit_distance", "substitutions", "insertions", "deletions", "status", "method_used",
              "fallback_reason", "raw_count", "cached_count", "noise_count", "kept_count",
              "predicted_row_count", "ordered_detection_ids", "cluster_labels", "row_assignment",
              "reading_order", "config_hash", "cache_hash"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False, sort_keys=True) if isinstance(value, (dict, list)) else value
                             for key, value in row.items() if key in fields})


def _plots(output, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    for metric, title, filename in (("exact_accuracy", "Whole-cohort OCR exact accuracy", "ocr-accuracy.png"),
                                    ("cer", "Corpus character error rate", "cer.png")):
        values = [summary["arms"][arm][metric] for arm in ARMS]
        fig, ax = plt.subplots(figsize=(6, 4))
        bars = ax.bar(ARMS, [0 if value is None else value for value in values], color=["#6b7280", "#0e7490", "#166534"])
        for bar, value in zip(bars, values):
            ax.annotate("undefined" if value is None else f"{value:.2%}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        ha="center", va="bottom", xytext=(0, 3), textcoords="offset points")
        ax.set_ylabel("Ratio")
        ax.set_ylim(0, max(1.08, max((v for v in values if v is not None), default=0) * 1.15))
        ax.set_title(title)
        fig.tight_layout()
        fig.savefig(figures / filename, dpi=150)
        plt.close(fig)


def _case_overlays(records, cache, by_arm, output, root, max_cases):
    """Overlay only actual native crops; never fabricate an image or box."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from PIL import Image

    root = Path(root).resolve()
    paired = [_paired(by_arm[arm], by_arm["C2"]) for arm in ("C1", "C0")]
    buckets = [p[key] for p in paired for key in ("left_wrong_right_correct", "left_correct_right_wrong")]
    # Interleave improvement/regression buckets so a long improvement list does
    # not hide available regressions behind the case-study resource limit.
    candidates = [bucket[i] for i in range(max((len(bucket) for bucket in buckets), default=0))
                  for bucket in buckets if i < len(bucket)]
    candidates += [row["image_id"] for row in by_arm["C2"] if not row["exact"]]
    selected = list(dict.fromkeys(candidates))[:max_cases]
    lookup = {record["image_id"]: (i, record) for i, record in enumerate(records)}
    outcomes = []
    for index, identity in enumerate(selected):
        position, record = lookup[identity]
        source = (root / record["image"]).resolve()
        if not source.is_relative_to(root):
            raise ValueError(f"{identity}: case-study image escapes root")
        with Image.open(source) as image:
            native = image.convert("RGB")
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        for ax, arm in zip(axes, ARMS):
            result = by_arm[arm][position]
            rank = {key: n + 1 for n, key in enumerate(result["ordered_detection_ids"])}
            ax.imshow(native)
            for detection in cache[identity]:
                key = detection["detection_id"]
                row = result["row_assignment"][key]
                noise = result["cluster_labels"].get(key) == -1
                color = "#dc2626" if noise else ("#0891b2" if row == 0 else "#16a34a" if row == 1 else "#d97706")
                x1, y1, x2, y2 = detection["bbox_xyxy_native"]
                ax.add_patch(Rectangle((x1, y1), x2-x1, y2-y1, fill=False, edgecolor=color, linewidth=1.5))
                ax.text(x1, y1, f"{rank[key]}:{key}:{detection['character']}", color=color, fontsize=7)
            ax.set_title(f"{arm}: {result['prediction']}\n{result['status']}")
            ax.axis("off")
        fig.suptitle(f"{identity} | GT: {record['text']} | red = DBSCAN noise")
        fig.tight_layout()
        filename = f"case-{index:03d}.png"
        fig.savefig(output / "figures" / filename, dpi=150)
        plt.close(fig)
        outcomes.append({"image_id": identity, "figure": "figures/" + filename})
    return outcomes


def evaluate_cache(records, cache, output, eps=.06, min_samples=2,
                   tau_span=.25, tau_gap=.10, root=None, max_cases=12, partition="validation"):
    """Score every supplied cohort image with the exact same frozen D per arm.

    Cache keys must exactly equal the cohort IDs, including empty detections.
    ``record.inference_error`` can explicitly identify failed inference with an
    empty cache entry. Invalid cache geometry/mapping raises instead of silently
    deleting an image. Optional ``root`` enables actual native-crop overlays.
    """
    if partition not in {"validation", "test"}:
        raise ValueError("evaluation partition must be validation or test")
    records = _records(records)
    if not isinstance(cache, Mapping):
        raise ValueError("cache must map image_id to detection lists")
    expected = {r["image_id"] for r in records}
    if set(cache) != expected:
        raise ValueError(f"cache IDs must exactly match evaluation cohort; missing={sorted(expected-set(cache))}, extra={sorted(set(cache)-expected)}")
    if not isinstance(max_cases, int) or isinstance(max_cases, bool) or max_cases < 0:
        raise ValueError("max_cases must be a nonnegative integer")
    frozen = {key: cache[key] for key in sorted(cache)}
    if any(not isinstance(value, list) for value in frozen.values()):
        raise ValueError("each cache entry must be a list, including no-detection entries")
    config = {"eps": eps, "min_samples": min_samples, "tau_span": tau_span, "tau_gap": tau_gap,
              "feature": "cy/H_native", "cache_stage": "post_shared_confidence_and_class_agnostic_nms"}
    # Validate the public geometry parameters even for an empty cohort.
    order_detections([], 1, eps=eps, min_samples=min_samples, tau_span=tau_span, tau_gap=tau_gap)
    cache_hash, config_hash = _hash(frozen), _hash(config)
    by_arm = {arm: [] for arm in ARMS}
    for record in records:
        identity, gt = record["image_id"], record["text"]
        detections = cache[identity]
        if record.get("inference_error") and detections:
            raise ValueError(f"{identity}: inference_error requires an empty cache entry")
        for arm in ARMS:
            result = order_detections(detections, record["height"], arm=arm, eps=eps, min_samples=min_samples,
                                      tau_span=tau_span, tau_gap=tau_gap)
            if record.get("inference_error"):
                result["status"] = "inference_error"
            assignment = result["row_assignment"]
            row_count = (len(set(assignment.values())) if assignment and all(value is not None for value in assignment.values()) else None)
            by_arm[arm].append({"image_id": identity, "image_sha256": record.get("image_sha256", ""),
                                "group_id": record.get("group_id", ""), "layout": _layout(record),
                                "ground_truth": gt, "exact": result["prediction"] == gt,
                                **edit_counts(gt, result["prediction"]), **result,
                                "raw_count": record.get("raw_detection_count"), "cached_count": len(detections),
                                "kept_count": len(result["ordered_detection_ids"]),
                                "noise_count": sum(value == -1 for value in result["cluster_labels"].values()),
                                "reading_order": reading_order_diagnostic(record, detections, result["ordered_detection_ids"]),
                                "predicted_row_count": row_count, "config_hash": config_hash, "cache_hash": cache_hash})
    if _hash(frozen) != cache_hash:
        raise RuntimeError("the shared cache changed during evaluation")
    arms = {}
    for arm, rows in by_arm.items():
        arms[arm] = _aggregate(rows)
        arms[arm]["layouts"] = {layout: _aggregate([row for row in rows if row["layout"] == layout]) for layout in LAYOUTS}
        if arm == "C2":
            accepted = [row for row in rows if row["status"] == "dbscan_accepted"]
            arms[arm]["dbscan_accepted"] = _aggregate(accepted)
            arms[arm]["dbscan_acceptance_rate"] = len(accepted) / len(rows) if rows else None
    summary = {"schema_version": "ocr-char-evaluation/1", "partition": partition, "total": len(records), "cache_hash": cache_hash,
               "config_hash": config_hash, "config": config,
               "cohort_hash": _hash([{k: r.get(k) for k in ("image_id", "image_sha256", "text", "group_id", "layout", "annotation_status", "layout_verification")} for r in records]),
               "layout_support": dict((layout, sum(_layout(r) == layout for r in records)) for layout in LAYOUTS),
               "alignment_tie_policy": "diagonal_match_or_substitute, deletion, insertion",
               "arms": arms, "paired": {"C1_vs_C2": _paired(by_arm["C1"], by_arm["C2"]),
                                         "C0_vs_C2": _paired(by_arm["C0"], by_arm["C2"])},
               "case_studies": [], "raw_count_note": "Raw candidate counts are unavailable unless raw_detection_count is supplied; cache counts are post-NMS.",
               "scope": "Supplied whole-cohort OCR predictions only; no detector mAP or latency measured."}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for arm, rows in by_arm.items():
        _csv(output / f"predictions-{partition}-{arm}.csv", rows)
        _json(output / f"ordering-{partition}-{arm}.json", rows)
    _plots(output, summary)
    if root is not None and max_cases:
        summary["case_studies"] = _case_overlays(records, cache, by_arm, output, root, max_cases)
    _json(output / f"{partition}-summary.json", summary)
    _json(output / "postprocess-config.json", {**config, "config_hash": config_hash, "cache_hash": cache_hash})
    lines = ["# OCR evaluation", "", f"Cohort: {len(records)} images. Every image, including empty/failed inference, remains in the denominator.", "",
             "| Arm | Correct / total | Exact accuracy | CER | Fallbacks |", "|---|---:|---:|---:|---:|"]
    for arm in ARMS:
        values = arms[arm]
        exact = "undefined" if values["exact_accuracy"] is None else f"{values['exact_accuracy']:.4%}"
        cer = "undefined" if values["cer"] is None else f"{values['cer']:.4%}"
        lines.append(f"| {arm} | {values['correct']} / {values['total']} | {exact} | {cer} | {values['fallback_count']} |")
    lines += ["", "CER = total Levenshtein edits / total ground-truth characters; it can exceed 100%.",
              "D and Đ are distinct. Undefined denominators are reported as null in JSON.", "",
              "Layout support: " + ", ".join(f"{key}={value}" for key, value in summary["layout_support"].items()) + ".",
              f"C2 directly accepted DBSCAN on {arms['C2']['dbscan_accepted']['total']} / {len(records)} images. Its overall score includes fallback cases.",
              "Raw candidate counts require an inference-side ledger; they are not reconstructed from the post-NMS cache.",
              "Reading-order diagnostics use only accepted character boxes and class-independent greedy IoU matching (threshold 0.5).",
              "Strict order requires all GT boxes matched, no extra boxes, and correct reading sequence; pairwise accuracy is conditional on matched boxes.",
              "No detector mAP, training curve, independent test score, historical-model comparison, or latency was measured by this evaluator.", "",
              "![OCR exact accuracy](figures/ocr-accuracy.png)", "![CER](figures/cer.png)", ""]
    lines += ["| Arm | Reviewed order support | Strict order accuracy | Matched pairs | Conditional pairwise accuracy |",
              "|---|---:|---:|---:|---:|"]
    for arm in ARMS:
        order = arms[arm]["reading_order"]
        strict = "undefined" if order["strict_accuracy"] is None else f"{order['strict_accuracy']:.4%}"
        pairwise = "undefined" if order["conditional_pairwise_accuracy"] is None else f"{order['conditional_pairwise_accuracy']:.4%}"
        lines.append(f"| {arm} | {order['support']} | {strict} | {order['pairs']} | {pairwise} |")
    (output / "results.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


def compare_predictions(records, predictions_csv):
    """Score an explicitly provided matched prediction CSV on exactly this cohort."""
    records = _records(records)
    with Path(predictions_csv).open(newline="", encoding="utf-8-sig") as handle:
        predictions = list(csv.DictReader(handle))
    ids = [row.get("image_id") for row in predictions]
    if len(set(ids)) != len(ids) or set(ids) != {r["image_id"] for r in records}:
        raise ValueError("baseline CSV must contain exactly one prediction for every cohort image")
    lookup = {row["image_id"]: row for row in predictions}
    rows = []
    for record in records:
        row = lookup[record["image_id"]]
        if "prediction" not in row:
            raise ValueError("baseline CSV requires a prediction column")
        if row.get("ground_truth", row.get("text", record["text"])) != record["text"]:
            raise ValueError("baseline CSV ground truth does not match the evaluation cohort")
        if row.get("image_sha256") and record.get("image_sha256") and row["image_sha256"] != record["image_sha256"]:
            raise ValueError("baseline CSV image hash does not match the evaluation cohort")
        prediction = row["prediction"]
        rows.append({"image_id": record["image_id"], "ground_truth": record["text"], "prediction": prediction,
                     "exact": prediction == record["text"], **edit_counts(record["text"], prediction)})
    characters = sum(len(r["ground_truth"]) for r in rows)
    correct = sum(r["exact"] for r in rows)
    edits = sum(r["edit_distance"] for r in rows)
    return {"total": len(rows), "correct": correct, "exact_accuracy": correct / len(rows) if rows else None,
            "cer": edits / characters if characters else None, "total_gt_characters": characters,
            "total_edit_distance": edits, "predictions": rows}
