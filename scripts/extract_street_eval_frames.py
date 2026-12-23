"""Extract sparse, de-duplicated frames from street videos for a plate-only evaluation set.

  python -X utf8 scripts/extract_street_eval_frames.py --root D:\\TLCN\\street-eval-20261106-v001

Reads every video in <root>/videos (left untouched). For each window of --step seconds it
looks at a few frames and keeps the sharpest one (to avoid motion blur), then drops it if it
looks almost the same as the previous kept frame of that video (stopped at a red light).
All frames of one video share one group_id, so a later split keeps a whole video together.

Writes <root>/frames/<image_id>.jpg and <root>/frames-manifest.json. Refuses to overwrite.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys

import cv2
import numpy as np

VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".3gp", ".webm"}


def sha256_file(p: Path, block=8 << 20) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def slug(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "-", name).strip("-").lower()
    return s[:40] or "video"


def sharpness(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def dhash(gray: np.ndarray, size: int = 16) -> np.ndarray:
    small = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    return (small[:, 1:] > small[:, :-1]).flatten()


YT_CLIP = re.compile(r"^yt_([A-Za-z0-9_-]{11})_seg\d+")


def group_of(path: Path) -> str:
    """All segments of one YouTube video (yt_<id>_segN_...) share a group; other files: one group each."""
    m = YT_CLIP.match(path.stem)
    return f"street_yt_{m.group(1)}" if m else "street_" + slug(path.stem)


def probe(path: Path) -> tuple[float, int]:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0 if cap.isOpened() else 0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if cap.isOpened() else 0
    cap.release()
    return fps, n


def small_gray(frame: np.ndarray, width: int = 480) -> np.ndarray:
    h, w = frame.shape[:2]
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (width, max(1, round(h * width / w))), interpolation=cv2.INTER_AREA)


def extract_video(path: Path, out_dir: Path, step: float, per_window: int, max_frames: int,
                  dup_bits: int, max_side: int, group_id: str | None = None) -> dict:
    cap = cv2.VideoCapture(str(path))
    info = {"video": path.name, "video_sha256": sha256_file(path), "group_id": group_id or group_of(path),
            "frames": [], "skipped_duplicates": 0}
    if not cap.isOpened():
        info["error"] = "cannot open video (codec not supported?); try exporting as H.264 MP4"
        return info
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if fps <= 0 or n <= 0:
        info["error"] = f"bad fps/frame count ({fps}, {n})"
        return info
    info.update(fps=round(fps, 3), frame_count=n, duration_s=round(n / fps, 2))
    if max_frames <= 0:
        info["frame_quota"] = 0
        return info
    # spread the quota over the whole clip instead of filling it from the first seconds
    eff_step = max(step, (n / fps) / max_frames)
    info.update(frame_quota=max_frames, step_s=round(eff_step, 2))
    win = max(1, round(eff_step * fps))
    last_hash = None
    last_idx = -win
    for start in range(0, n, win):
        if len(info["frames"]) >= max_frames:
            break
        best = None
        for k in range(per_window):
            idx = start + k * max(1, win // per_window)
            if idx >= n:
                break
            if idx < last_idx + win // 2:  # keep kept frames at least half a step apart
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                continue
            g = small_gray(frame)
            s = sharpness(g)
            if best is None or s > best[0]:
                best = (s, idx, frame, g)
        if best is None:
            continue
        s, idx, frame, g = best
        hsh = dhash(g)
        if last_hash is not None and int(np.count_nonzero(hsh != last_hash)) <= dup_bits:
            info["skipped_duplicates"] += 1
            continue
        last_hash = hsh
        last_idx = idx
        h, w = frame.shape[:2]
        if max(h, w) > max_side:
            z = max_side / max(h, w)
            frame = cv2.resize(frame, (round(w * z), round(h * z)), interpolation=cv2.INTER_AREA)
            h, w = frame.shape[:2]
        t_ms = round(idx / fps * 1000)
        iid = f"st_{slug(path.stem)}_{t_ms:07d}"
        out = out_dir / f"{iid}.jpg"
        if not cv2.imwrite(str(out), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise OSError(f"could not write {out}")
        info["frames"].append({"image_id": iid, "file": f"frames/{out.name}", "frame_index": idx,
                               "time_s": round(idx / fps, 2), "width": w, "height": h,
                               "sharpness": round(s, 1), "sha256": sha256_file(out)})
    cap.release()
    return info


def run(root: Path, step=3.0, per_window=5, max_frames=20, dup_bits=20, max_side=1920) -> dict:
    vids = sorted(p for p in (root / "videos").iterdir() if p.suffix.lower() in VIDEO_EXTS)
    if not vids:
        raise FileNotFoundError(f"no videos in {root / 'videos'}")
    out_dir = root / "frames"
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"{out_dir} already has frames; refusing to overwrite")
    out_dir.mkdir(parents=True, exist_ok=True)
    # max_frames is per group (one YouTube video = one group); split it over segments by duration
    dur = {v: (lambda f, n: n / f if f > 0 else 0)(*probe(v)) for v in vids}
    by_group: dict[str, list[Path]] = {}
    for v in vids:
        by_group.setdefault(group_of(v), []).append(v)
    quota = {}
    for g, files in by_group.items():
        total = sum(dur[f] for f in files) or 1
        for f in files:
            quota[f] = max(1, round(max_frames * dur[f] / total)) if dur[f] > 0 else 1
    videos = []
    for v in vids:
        info = extract_video(v, out_dir, step, per_window, quota[v], dup_bits, max_side, group_of(v))
        videos.append(info)
        print(f"{v.name}: {len(info['frames'])} frames" + (f"  ERROR {info['error']}" if "error" in info else ""), flush=True)
    manifest = {
        "schema": "street-eval-frames/1", "created_at": datetime.now(timezone.utc).isoformat(),
        "settings": {"step_s": step, "candidates_per_window": per_window, "max_frames_per_video": max_frames,
                     "dhash_duplicate_bits": dup_bits, "max_side": max_side, "jpeg_quality": 95},
        "videos": videos,
        "total_frames": sum(len(v["frames"]) for v in videos),
        "note": "Frames are evaluation data; whole videos stay in one split. Contains people and plates: keep private.",
    }
    (root / "frames-manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True)
    ap.add_argument("--step", type=float, default=3.0, help="seconds between kept frames")
    ap.add_argument("--max-per-video", type=int, default=20)
    ap.add_argument("--max-side", type=int, default=1920)
    a = ap.parse_args(argv)
    m = run(Path(a.root), step=a.step, max_frames=a.max_per_video, max_side=a.max_side)
    print("total frames:", m["total_frames"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
