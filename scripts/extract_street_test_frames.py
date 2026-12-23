"""Extract globally de-duplicated sharpest frames for the 150-image independent street confirmatory test set.

  python -X utf8 scripts/extract_street_test_frames.py --root "D:\\TLCN\\street-test-independent-202612-v001" --step 4.0 --target-total 150

Key guarantees:
  * Groups all segments of one YouTube video under `group_id = "street_yt_<video_id>"`.
  * Evaluates `per_window` candidates per `step` window and picks the highest Laplacian sharpness frame.
  * Enforces GLOBAL all-pairs 256-bit `dHash > dup_bits` deduplication across all segments and all videos,
    computed directly on the final resized JPEG-95 image so disk files match `verify_zero_leak` bit-for-bit.
  * Caps longest side to `max_side` (`cv2.INTER_AREA`), writes JPEG quality 95, and produces `frames-manifest.json`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.street_test.leak_guard import compute_dhash_256, hamming_distance_matrix  # noqa: E402

VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".3gp", ".webm"}
YT_CLIP_RE = re.compile(r"^yt_([A-Za-z0-9_-]{11})_seg\d+")


def sha256_file(path: Path, block_size: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(block_size), b""):
            h.update(chunk)
    return h.hexdigest()


def slug(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "-", name).strip("-").lower()
    return s[:48] or "video"


def group_of(path: Path) -> str:
    m = YT_CLIP_RE.match(path.stem)
    return f"street_yt_{m.group(1)}" if m else f"street_{slug(path.stem)}"


def sharpness_laplacian(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def small_gray(frame: np.ndarray, width: int = 480) -> np.ndarray:
    h, w = frame.shape[:2]
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (width, max(1, round(h * width / max(1, w)))), interpolation=cv2.INTER_AREA)


def probe_video(path: Path) -> tuple[float, int]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        return 0.0, 0
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    return fps, n


def _allocate_int_quotas(weights: list[float], total_target: int, caps: list[int] | None = None) -> list[int]:
    """Deterministically allocate integer quotas summing to min(total_target, sum(caps)) proportional to weights."""
    k = len(weights)
    if k == 0 or total_target <= 0:
        return [0] * k
    eff_caps = list(caps) if caps is not None else [total_target] * k
    max_possible = sum(eff_caps)
    target = min(total_target, max_possible)
    w_sum = sum(max(0.0, w) for w in weights)
    if w_sum <= 0:
        raw = [target / k] * k
    else:
        raw = [target * max(0.0, w) / w_sum for w in weights]

    alloc = [min(eff_caps[i], int(raw[i])) for i in range(k)]
    rem = target - sum(alloc)
    order = sorted(range(k), key=lambda i: (-(raw[i] - int(raw[i])), i))
    while rem > 0:
        progressed = False
        for i in order:
            if rem <= 0:
                break
            if alloc[i] < eff_caps[i]:
                alloc[i] += 1
                rem -= 1
                progressed = True
        if not progressed:
            break
    return alloc


def _scan_video_windows(
    path: Path,
    step: float,
    per_window: int,
    max_side: int,
) -> tuple[dict, list[dict]]:
    """Scan a video clip into candidate windows of length `step` seconds, returning metadata and window candidates."""
    cap = cv2.VideoCapture(str(path))
    info: dict = {
        "video": path.name,
        "video_sha256": sha256_file(path),
        "group_id": group_of(path),
        "frames": [],
        "skipped_duplicates": 0,
    }
    if not cap.isOpened():
        info["error"] = "cannot open video"
        return info, []

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if fps <= 0 or n <= 0:
        cap.release()
        info["error"] = f"bad fps/frame count ({fps}, {n})"
        return info, []

    duration_s = n / fps
    info.update(fps=round(fps, 3), frame_count=n, duration_s=round(duration_s, 2), step_s=round(step, 2))
    win = max(1, round(step * fps))
    stride = max(1, win // max(1, per_window))

    starts = list(range(0, n, win))
    idx_to_windows: dict[int, list[int]] = {}
    max_needed_idx = -1
    for w_idx, start in enumerate(starts):
        for k in range(per_window):
            idx = start + k * stride
            if idx >= n:
                break
            idx_to_windows.setdefault(idx, []).append(w_idx)
            if idx > max_needed_idx:
                max_needed_idx = idx

    best_by_win: dict[int, tuple[float, int, np.ndarray]] = {}
    for idx in range(max_needed_idx + 1):
        if not cap.grab():
            break
        wins = idx_to_windows.get(idx)
        if not wins:
            continue
        ok, frame = cap.retrieve()
        if not ok or frame is None:
            continue
        s = sharpness_laplacian(small_gray(frame))
        for w_idx in wins:
            prev = best_by_win.get(w_idx)
            if prev is None or s > prev[0]:
                best_by_win[w_idx] = (s, idx, frame)

    cap.release()

    candidates: list[dict] = []
    for w_idx in range(len(starts)):
        best = best_by_win.get(w_idx)
        if best is None:
            continue
        s, idx, frame = best
        h, w = frame.shape[:2]
        if max(h, w) > max_side:
            scale = max_side / max(h, w)
            frame = cv2.resize(frame, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
            h, w = frame.shape[:2]
        ok_enc, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok_enc:
            continue
        jpg_bytes = buf.tobytes()
        with Image.open(io.BytesIO(jpg_bytes)) as pil_im:
            dh = compute_dhash_256(pil_im)
        candidates.append({
            "win_idx": w_idx,
            "frame_index": idx,
            "time_s": round(idx / fps, 2),
            "t_ms": round(idx / fps * 1000),
            "width": w,
            "height": h,
            "sharpness": round(s, 1),
            "jpg_bytes": jpg_bytes,
            "sha256": hashlib.sha256(jpg_bytes).hexdigest(),
            "dhash": dh,
        })

    return info, candidates


def _evenly_spaced_order(n_items: int, target_k: int) -> list[int]:
    """Return all indices 0..n_items-1 ordered with `target_k` evenly spread anchors first, then remaining."""
    if n_items <= 0:
        return []
    if target_k <= 0 or target_k >= n_items:
        return list(range(n_items))
    anchors: list[int] = []
    seen: set[int] = set()
    for i in range(target_k):
        idx = min(n_items - 1, int((i + 0.5) * n_items / target_k))
        if idx not in seen:
            anchors.append(idx)
            seen.add(idx)
    rest = [i for i in range(n_items) if i not in seen]
    return anchors + rest


def extract_street_test_dataset(
    root: Path,
    step: float = 4.0,
    per_window: int = 5,
    max_frames_per_video: int = 8,
    target_total_frames: int | None = 150,
    dup_bits: int = 20,
    max_side: int = 1920,
    overwrite: bool = False,
) -> dict:
    """Extract sharpest frames per window with global all-pairs dHash > dup_bits deduplication."""
    root = Path(root)
    videos_dir = root / "videos"
    vids = sorted(p for p in videos_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS) if videos_dir.is_dir() else []
    if not vids:
        raise FileNotFoundError(f"No video files found in {videos_dir}")

    out_dir = root / "frames"
    if out_dir.exists() and any(out_dir.iterdir()):
        if not overwrite:
            raise FileExistsError(f"{out_dir} already contains frames; pass overwrite=True to rebuild")
        for old in out_dir.iterdir():
            if old.is_file():
                old.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Optional explicit per-video frame_quota hints from youtube-video-list.json
    configured_group_quotas: dict[str, int] = {}
    vlist_file = root / "youtube-video-list.json"
    if vlist_file.is_file():
        try:
            vlist_data = json.loads(vlist_file.read_text(encoding="utf-8"))
            for entry in vlist_data.get("videos", []):
                if "video_id" in entry and "frame_quota" in entry:
                    configured_group_quotas[f"street_yt_{entry['video_id']}"] = int(entry["frame_quota"])
        except (OSError, ValueError, KeyError):
            configured_group_quotas = {}

    # Scan candidate windows across all video files in parallel
    infos: list[dict] = []
    cands_by_vid: list[list[dict]] = []
    groups_order: list[str] = []
    vids_by_group: dict[str, list[int]] = {}
    max_workers = min(len(vids), min(6, max(1, os.cpu_count() or 4)))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        scanned = list(pool.map(lambda p: _scan_video_windows(p, step=step, per_window=per_window, max_side=max_side), vids))
    for v_idx, (info, cands) in enumerate(scanned):
        infos.append(info)
        cands_by_vid.append(cands)
        g = info["group_id"]
        if g not in vids_by_group:
            groups_order.append(g)
            vids_by_group[g] = []
        vids_by_group[g].append(v_idx)

    # Compute per-group and per-segment quotas
    n_groups = len(groups_order)
    group_avail_caps = [
        sum(len(cands_by_vid[vi]) for vi in vids_by_group[g]) for g in groups_order
    ]
    if target_total_frames is None:
        group_quotas = {g: max_frames_per_video for g in groups_order}
    else:
        if configured_group_quotas and sum(configured_group_quotas.get(g, 0) for g in groups_order) == target_total_frames:
            group_quotas = {g: configured_group_quotas.get(g, 0) for g in groups_order}
        else:
            per_group_cap = [
                min(max(max_frames_per_video, (target_total_frames + n_groups - 1) // max(1, n_groups)), cap)
                if n_groups * max_frames_per_video < target_total_frames
                else min(max_frames_per_video, cap)
                for cap in group_avail_caps
            ]
            alloc = _allocate_int_quotas([1.0] * n_groups, target_total_frames, caps=per_group_cap)
            group_quotas = {g: alloc[i] for i, g in enumerate(groups_order)}

    seg_quotas = [0] * len(vids)
    for g in groups_order:
        g_vids = vids_by_group[g]
        weights = [float(infos[vi].get("duration_s", 0.0)) or float(len(cands_by_vid[vi])) or 1.0 for vi in g_vids]
        caps = [len(cands_by_vid[vi]) for vi in g_vids]
        s_alloc = _allocate_int_quotas(weights, group_quotas[g], caps=caps)
        for vi, q in zip(g_vids, s_alloc):
            seg_quotas[vi] = q
            infos[vi]["frame_quota"] = q

    global_hashes: list[np.ndarray] = []
    kept_by_vid: list[list[dict]] = [[] for _ in vids]
    used_win_by_vid: list[set[int]] = [set() for _ in vids]
    min_sep_s = max(0.5 * step, step - 1e-6)

    def _is_global_dup(dh: np.ndarray) -> bool:
        if not global_hashes:
            return False
        dmat = hamming_distance_matrix(dh[None, :], np.stack(global_hashes))
        return int(dmat.min()) <= dup_bits

    def _try_pick_for_segment(vi: int, limit_count: int) -> None:
        cands = cands_by_vid[vi]
        if not cands:
            return
        order = _evenly_spaced_order(len(cands), max(1, limit_count))
        for ci in order:
            if len(kept_by_vid[vi]) >= limit_count:
                break
            if target_total_frames is not None and len(global_hashes) >= target_total_frames:
                break
            if ci in used_win_by_vid[vi]:
                continue
            cand = cands[ci]
            if any(abs(cand["time_s"] - prev["time_s"]) < min_sep_s for prev in kept_by_vid[vi]):
                continue
            used_win_by_vid[vi].add(ci)
            if _is_global_dup(cand["dhash"]):
                infos[vi]["skipped_duplicates"] += 1
                continue
            global_hashes.append(cand["dhash"])
            kept_by_vid[vi].append(cand)

    # Pass 1: fill each segment up to its allocated quota
    for vi in range(len(vids)):
        _try_pick_for_segment(vi, seg_quotas[vi])

    # Pass 2: if target_total_frames is set and duplicates left a shortfall, top up round-robin across groups
    if target_total_frames is not None and len(global_hashes) < target_total_frames:
        progressed = True
        while len(global_hashes) < target_total_frames and progressed:
            progressed = False
            for g in groups_order:
                if len(global_hashes) >= target_total_frames:
                    break
                g_count = sum(len(kept_by_vid[vi]) for vi in vids_by_group[g])
                if g_count >= max_frames_per_video and n_groups * max_frames_per_video >= target_total_frames:
                    continue
                for vi in vids_by_group[g]:
                    before = len(global_hashes)
                    _try_pick_for_segment(vi, len(kept_by_vid[vi]) + 1)
                    if len(global_hashes) > before:
                        progressed = True
                        break

    # Sort kept frames chronologically within each video and write JPEGs to disk
    for vi, vpath in enumerate(vids):
        kept = sorted(kept_by_vid[vi], key=lambda c: c["frame_index"])
        stem_slug = slug(vpath.stem)
        for cand in kept:
            iid = f"st_{stem_slug}_{cand['t_ms']:07d}"
            out_file = out_dir / f"{iid}.jpg"
            out_file.write_bytes(cand["jpg_bytes"])
            infos[vi]["frames"].append({
                "image_id": iid,
                "file": f"frames/{out_file.name}",
                "frame_index": cand["frame_index"],
                "time_s": cand["time_s"],
                "width": cand["width"],
                "height": cand["height"],
                "sharpness": cand["sharpness"],
                "sha256": cand["sha256"],
            })

    manifest = {
        "schema": "street-test-frames/1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "settings": {
            "step_s": step,
            "candidates_per_window": per_window,
            "max_frames_per_video": max_frames_per_video,
            "target_total_frames": target_total_frames,
            "dhash_duplicate_bits": dup_bits,
            "max_side": max_side,
            "jpeg_quality": 95,
        },
        "video_groups_count": len({v["group_id"] for v in infos if v["frames"]}),
        "videos": infos,
        "total_frames": sum(len(v["frames"]) for v in infos),
    }
    manifest_path = root / "frames-manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True)
    ap.add_argument("--step", type=float, default=4.0)
    ap.add_argument("--per-window", type=int, default=5)
    ap.add_argument("--max-per-video", type=int, default=10)
    ap.add_argument("--target-total", type=int, default=150)
    ap.add_argument("--dup-bits", type=int, default=20)
    ap.add_argument("--max-side", type=int, default=1920)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    target = None if args.target_total <= 0 else args.target_total
    m = extract_street_test_dataset(
        Path(args.root),
        step=args.step,
        per_window=args.per_window,
        max_frames_per_video=args.max_per_video,
        target_total_frames=target,
        dup_bits=args.dup_bits,
        max_side=args.max_side,
        overwrite=args.overwrite,
    )
    print(f"Extracted {m['total_frames']} frames across {m['video_groups_count']} video groups -> {args.root}")
    if target is not None and m["total_frames"] != target:
        print(f"[ERROR] Expected {target} frames, got {m['total_frames']}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
