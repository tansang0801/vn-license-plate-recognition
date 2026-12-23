"""Deterministic OCR operating NMS and geometry-only reading order.

The ordering functions never receive a transcript or discard a detection. DBSCAN
labels are diagnostic; reading rows always have their own canonical numbering.
"""

from collections.abc import Mapping
import math
from numbers import Integral, Real
from statistics import median

from .common import ALPHABET


def _finite(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _validated(detections, height=None):
    """Validate without coercing, changing, or copying the source dictionaries."""
    if isinstance(detections, (str, bytes, Mapping)):
        raise ValueError("detections must be an iterable of detection mappings")
    result = list(detections)
    seen = set()
    for d in result:
        if not isinstance(d, Mapping):
            raise ValueError("each detection must be a mapping")
        identity = d.get("detection_id")
        if not isinstance(identity, str) or not identity or identity in seen:
            raise ValueError("detection_id must be a unique nonempty string")
        seen.add(identity)
        class_id = d.get("class_id")
        if isinstance(class_id, bool) or not isinstance(class_id, Integral):
            raise ValueError("class_id must be an integer")
        if not 0 <= class_id < len(ALPHABET) or d.get("character") != ALPHABET[class_id]:
            raise ValueError("character/class_id does not match the fixed alphabet")
        confidence = _finite(d.get("confidence"), "confidence")
        if not 0 <= confidence <= 1:
            raise ValueError("confidence must be between zero and one")
        bbox = d.get("bbox_xyxy_native")
        if isinstance(bbox, (str, bytes, Mapping)) or not hasattr(bbox, "__len__") or len(bbox) != 4:
            raise ValueError("bbox_xyxy_native must contain four coordinates")
        x1, y1, x2, y2 = [_finite(v, "bbox coordinate") for v in bbox]
        if not (0 <= x1 < x2 and 0 <= y1 < y2):
            raise ValueError("bbox must have nonnegative native coordinates and positive area")
        if height is not None and y2 > height:
            raise ValueError("bbox extends below native image height")
    return result


def _center(d):
    x1, y1, x2, y2 = d["bbox_xyxy_native"]
    # This form also avoids overflow for otherwise finite, large coordinates.
    return x1 + (x2 - x1) / 2, y1 + (y2 - y1) / 2


def _x_key(d):
    cx, cy = _center(d)
    return cx, cy, -d["confidence"], d["class_id"], d["detection_id"]


def _canonical_key(d):
    cx, cy = _center(d)
    return cy, cx, d["detection_id"]


def _nms_key(d):
    x1, y1, x2, y2 = d["bbox_xyxy_native"]
    return -d["confidence"], d["class_id"], y1, x1, y2, x2, d["detection_id"]


def _iou(a, b):
    ax1, ay1, ax2, ay2 = a["bbox_xyxy_native"]
    bx1, by1, bx2, by2 = b["bbox_xyxy_native"]
    # Scale before multiplying so finite large coordinates do not overflow area.
    scale = max(ax2, ay2, bx2, by2, 1)
    intersection = (max(0, min(ax2, bx2) - max(ax1, bx1)) / scale
                    * (max(0, min(ay2, by2) - max(ay1, by1)) / scale))
    area_a = ((ax2 - ax1) / scale) * ((ay2 - ay1) / scale)
    area_b = ((bx2 - bx1) / scale) * ((by2 - by1) / scale)
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0


def stable_nms(detections, iou=.5, conf=.25):
    """Class-agnostic greedy NMS, suppressing IoU strictly above ``iou``.

    Equal confidence is resolved by class, native geometry, then stable identity.
    Returned entries are the original dictionaries, in greedy selection order.
    """
    iou, conf = _finite(iou, "iou"), _finite(conf, "conf")
    if not 0 <= iou <= 1 or not 0 <= conf <= 1:
        raise ValueError("iou/conf must be between zero and one")
    candidates = sorted((d for d in _validated(detections) if d["confidence"] >= conf), key=_nms_key)
    kept = []
    for d in candidates:
        if all(_iou(d, previous) <= iou for previous in kept):
            kept.append(d)
    return kept


def _row_key(row):
    centers = [_center(d) for d in row]
    return median(p[1] for p in centers), median(p[0] for p in centers), min(d["detection_id"] for d in row)


def _span(row, height):
    centers = [_center(d)[1] for d in row]
    return (max(centers) - min(centers)) / height


def _result(detections, rows, status, method, reason=None, labels=None):
    if rows is None:
        ordered = sorted(detections, key=_x_key)
        assignment = {d["detection_id"]: None for d in ordered}
    else:
        rows = sorted(rows, key=_row_key)
        ordered = [d for row in rows for d in sorted(row, key=_x_key)]
        assignment = {d["detection_id"]: i for i, row in enumerate(rows) for d in sorted(row, key=_x_key)}
    ids = [d["detection_id"] for d in ordered]
    if len(ids) != len(detections) or len(set(ids)) != len(detections):
        raise RuntimeError("ordering must retain each detection exactly once")
    return {"prediction": "".join(d["character"] for d in ordered), "status": status,
            "method_used": method, "fallback_reason": reason,
            "cluster_labels": labels or {}, "row_assignment": assignment,
            "ordered_detection_ids": ids}


def _rule(detections, height, tau_span, tau_gap):
    ordered = sorted(detections, key=_canonical_key)
    gaps = [(_center(b)[1] - _center(a)[1]) / height for a, b in zip(ordered, ordered[1:])]
    # max returns the first maximum: equal gaps choose the lowest split index.
    split = max(range(len(gaps)), key=gaps.__getitem__) + 1
    rows = [ordered[:split], ordered[split:]]
    if gaps[split - 1] >= tau_gap and all(_span(row, height) <= tau_span for row in rows):
        return _result(detections, rows, "rule_accepted", "C1")
    if _span(ordered, height) <= tau_span:
        return _result(detections, [ordered], "rule_accepted", "C1")
    return _result(detections, None, "ambiguous_geometry", "C0", "rule_geometry_rejected")


def order_detections(detections, height, arm="C2", eps=.06, min_samples=2,
                     tau_span=.25, tau_gap=.10):
    """Order all frozen detections using C0, C1, or gated DBSCAN with fallback.

    ``height`` is the native crop height. No transcript/layout ground truth is
    accepted. ``cluster_labels`` retains DBSCAN noise labels even on fallback.
    """
    height = _finite(height, "height")
    eps = _finite(eps, "eps")
    tau_span, tau_gap = _finite(tau_span, "tau_span"), _finite(tau_gap, "tau_gap")
    if height <= 0 or eps <= 0 or tau_span < 0 or tau_gap < 0:
        raise ValueError("height/eps must be positive and row gates nonnegative")
    if isinstance(min_samples, bool) or not isinstance(min_samples, Integral) or min_samples < 1:
        raise ValueError("min_samples must be a positive integer")
    if arm not in {"C0", "C1", "C2"}:
        raise ValueError("arm must be C0, C1 or C2")
    detections = _validated(detections, height)
    if not detections:
        return _result(detections, [], "no_detection", arm)
    if len(detections) == 1:
        return _result(detections, None, "insufficient_geometry", arm)
    if arm == "C0":
        return _result(detections, None, "x_only", "C0")
    if arm == "C1":
        return _rule(detections, height, tau_span, tau_gap)

    from sklearn.cluster import DBSCAN

    canonical = sorted(detections, key=_canonical_key)
    values = [[_center(d)[1] / height] for d in canonical]
    raw_labels = DBSCAN(eps=eps, min_samples=int(min_samples), metric="euclidean").fit_predict(values)
    labels = {d["detection_id"]: int(label) for d, label in zip(canonical, raw_labels)}
    cluster_ids = sorted(set(labels.values()) - {-1})
    rows = [[d for d in canonical if labels[d["detection_id"]] == c] for c in cluster_ids]
    reason = None
    if -1 in labels.values():
        reason = "dbscan_noise"
    elif len(rows) not in (1, 2):
        reason = f"dbscan_cluster_count_{len(rows)}"
    elif any(_span(row, height) > tau_span for row in rows):
        reason = "dbscan_row_span_exceeded"
    elif len(rows) == 2:
        rows = sorted(rows, key=_row_key)
        gap = (min(_center(d)[1] for d in rows[1]) - max(_center(d)[1] for d in rows[0])) / height
        if gap < tau_gap:
            reason = "dbscan_row_gap_too_small"
    if reason is None:
        return _result(detections, rows, "dbscan_accepted", "C2", labels=labels)
    fallback = _rule(detections, height, tau_span, tau_gap)
    fallback["cluster_labels"] = labels
    fallback["fallback_reason"] = reason + (";rule_geometry_rejected" if fallback["method_used"] == "C0" else "")
    return fallback
