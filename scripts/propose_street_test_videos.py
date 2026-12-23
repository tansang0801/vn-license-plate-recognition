"""Screen, validate, and download new 1080p YouTube street segments for the independent 150-image test set.

Ensures 0 overlap with all historical YouTube video_ids/URLs, verifies stream height >= 1080p via
`yt-dlp --dump-json --no-download`, downloads H.264/MP4 clips (>= 720p, preferring 1080p avc1),
and writes `nguon-video.csv`.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import argparse
import csv
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.street_test.leak_guard import collect_historical_youtube_ids_and_urls  # noqa: E402

DEFAULT_ROOT = Path(r"D:\TLCN\street-test-independent-202612-v001")
DEFAULT_METADATA_ROOTS = [
    Path(r"D:\TLCN\street-train-google-20261106-v001"),
    Path(r"D:\TLCN\street-eval-20261106-v001"),
    Path(r"D:\TLCN\hard-cases"),
    REPO_ROOT / "artifacts" / "ai-hard-find-20261116",
    REPO_ROOT / "artifacts" / "ocr-finetune-pack-20261118",
    REPO_ROOT / "docs",
]
FORMAT = "bv*[vcodec^=avc1][height<=1080][height>=720]/bv*[height<=1080][height>=720]"
MIN_DOWNLOADED_HEIGHT = 720
YT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")


def clip_name(video_id: str, seg_idx: int, start: str, end: str) -> str:
    """Format segment filename yt_<video_id>_seg<k>_<start>-<end>.mp4."""
    if not YT_ID_RE.match(video_id):
        raise ValueError(f"Invalid YouTube video_id: {video_id!r}")
    return f"yt_{video_id}_seg{seg_idx}_{start.replace(':', '')}-{end.replace(':', '')}.mp4"


def validate_candidate_metadata(
    meta: dict,
    blocked_ids: set[str],
    min_height: int = 1080,
    min_duration_s: int = 20,
) -> tuple[bool, str]:
    """Validate yt-dlp --dump-json metadata against blocked IDs, live status, duration, and stream height."""
    vid = str(meta.get("id", "")).strip()
    if not YT_ID_RE.match(vid):
        return False, f"invalid video_id: {vid!r}"
    if vid in blocked_ids:
        return False, f"blocked historical video_id: {vid}"
    if meta.get("is_live") or meta.get("live_status") in {"is_live", "is_upcoming"}:
        return False, "live stream rejected"
    availability = str(meta.get("availability") or "public").lower()
    if availability in {"private", "premium_only", "subscriber_only", "needs_auth"}:
        return False, f"restricted availability: {availability}"

    duration = float(meta.get("duration") or 0)
    if duration < min_duration_s:
        return False, f"duration {duration:.0f}s < {min_duration_s}s"

    heights: list[int] = []
    if isinstance(meta.get("height"), (int, float)) and meta["height"]:
        heights.append(int(meta["height"]))
    for fmt in meta.get("formats") or []:
        if isinstance(fmt, dict) and isinstance(fmt.get("height"), (int, float)) and fmt["height"]:
            vcodec = str(fmt.get("vcodec") or "")
            if vcodec != "none":
                heights.append(int(fmt["height"]))
    max_h = max(heights, default=0)
    if max_h < min_height:
        return False, f"max height {max_h}p < {min_height}p"
    return True, f"ok ({max_h}p, {int(duration)}s)"


def yt_dlp_cmd() -> list[str]:
    exe = shutil.which("yt-dlp")
    if exe:
        return [exe]
    return [sys.executable, "-m", "yt_dlp"]


def find_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg  # type: ignore[import-not-found]
    return imageio_ffmpeg.get_ffmpeg_exe()


def fetch_video_metadata(target: str) -> list[dict]:
    """Run yt-dlp --dump-json --no-download on a URL, video_id, or ytsearchN:<query>."""
    url_or_query = (
        f"https://www.youtube.com/watch?v={target}"
        if YT_ID_RE.match(target)
        else target
    )
    cmd = yt_dlp_cmd() + ["--dump-json", "--no-download", "--no-playlist", url_or_query]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    out: list[dict] = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def probe_video_height(path: Path) -> int:
    import cv2

    cap = cv2.VideoCapture(str(path))
    ok, frame = cap.read() if cap.isOpened() else (False, None)
    cap.release()
    return int(frame.shape[0]) if ok and frame is not None else 0


def download_segment(url: str, start: str, end: str, out_path: Path, ffmpeg_path: str) -> tuple[bool, str]:
    if out_path.exists() and out_path.stat().st_size > 0:
        return True, "already_downloaded"
    cmd = yt_dlp_cmd() + [
        "--no-playlist",
        "--ffmpeg-location",
        ffmpeg_path,
        "-f",
        FORMAT,
        "--download-sections",
        f"*{start}-{end}",
        "--remux-video",
        "mp4",
        "-o",
        str(out_path),
        url,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    if proc.returncode != 0 or not out_path.exists() or out_path.stat().st_size == 0:
        return False, f"yt-dlp failed (exit {proc.returncode})"
    return True, "downloaded"


def download_video_list(root: Path, only_ids: set[int] | None = None, workers: int = 4) -> int:
    root = Path(root)
    vlist_path = root / "youtube-video-list.json"
    payload = json.loads(vlist_path.read_text(encoding="utf-8"))
    videos = payload.get("videos", [])
    if only_ids:
        videos = [v for v in videos if int(v["id"]) in only_ids]

    meta_roots = list(DEFAULT_METADATA_ROOTS) + sorted((REPO_ROOT / "artifacts").glob("val-hard-*")) + sorted(
        (REPO_ROOT / "artifacts").glob("val-street-*")
    )
    blocked = collect_historical_youtube_ids_and_urls(meta_roots, exclude_roots=[root])["video_ids"]

    for v in videos:
        if v["video_id"] in blocked:
            raise ValueError(f"Refusing to download blocked historical video_id: {v['video_id']}")

    ffmpeg_path = find_ffmpeg()
    vids_dir = root / "videos"
    vids_dir.mkdir(parents=True, exist_ok=True)

    tasks: list[tuple[dict, int, str, str]] = []
    for v in videos:
        for seg_idx, (start, end) in enumerate(v["segments"], 1):
            tasks.append((v, seg_idx, start, end))

    def _run_one(item: tuple[dict, int, str, str]) -> tuple[bool, dict]:
        v, seg_idx, start, end = item
        vid = v["video_id"]
        out = vids_dir / clip_name(vid, seg_idx, start, end)
        ok, msg = download_segment(v["url"], start, end, out, ffmpeg_path)
        h = probe_video_height(out) if ok else 0
        if ok and h < MIN_DOWNLOADED_HEIGHT:
            bad_path = out.with_suffix(".low-res.mp4")
            if bad_path.exists():
                bad_path.unlink()
            out.rename(bad_path)
            ok = False
            msg = f"height {h}p < {MIN_DOWNLOADED_HEIGHT}p"
        print(
            f"[{v['id']:02d}] {vid} seg{seg_idx} ({start}-{end}): {'OK' if ok else 'FAIL'} [{msg}, {h}p]",
            flush=True,
        )
        row = {
            "id": v["id"],
            "video_id": vid,
            "file": out.name if ok else "",
            "status": "ok" if ok else msg,
            "height": h,
            "segment": f"{start}-{end}",
            "title": v.get("title", ""),
            "url": v["url"],
            "channel": v.get("channel", ""),
            "license": v.get("license", "Standard YouTube License"),
            "location": v.get("location", ""),
            "time_of_day": v.get("time_of_day", ""),
            "weather": v.get("weather", ""),
            "scene_role": v.get("scene_role", "traffic"),
            "plate_blurred": v.get("plate_blurred", ""),
            "watermark": v.get("watermark", ""),
        }
        return ok, row

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        results = list(pool.map(_run_one, tasks))

    rows = [r for _, r in results]
    failed = sum(0 if ok else 1 for ok, _ in results)

    csv_path = root / "nguon-video.csv"
    existing: list[dict] = []
    if csv_path.is_file():
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            seen_keys = {(str(r["video_id"]), str(r["segment"])) for r in rows}
            existing = [r for r in csv.DictReader(f) if (r.get("video_id", ""), r.get("segment", "")) not in seen_keys]
    all_rows = existing + rows
    if all_rows:
        fieldnames = list(rows[0].keys()) if rows else list(all_rows[0].keys())
        with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in all_rows:
                writer.writerow({k: r.get(k, "") for k in fieldnames})
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--inspect", nargs="+", help="YouTube video_ids, URLs, or ytsearchN:<query> strings to screen")
    ap.add_argument("--min-height", type=int, default=1080)
    ap.add_argument("--download", action="store_true", help="Download segments from <root>/youtube-video-list.json")
    ap.add_argument("--video-ids", type=int, nargs="+", help="Optional subset of numeric 'id' entries to download")
    ap.add_argument("--workers", type=int, default=4, help="Parallel segment download workers")
    args = ap.parse_args(argv)

    root = Path(args.root)
    meta_roots = list(DEFAULT_METADATA_ROOTS) + sorted((REPO_ROOT / "artifacts").glob("val-hard-*")) + sorted(
        (REPO_ROOT / "artifacts").glob("val-street-*")
    )
    blocked = collect_historical_youtube_ids_and_urls(meta_roots, exclude_roots=[root])["video_ids"]

    if args.inspect:
        results = []
        for target in args.inspect:
            for meta in fetch_video_metadata(target):
                ok, reason = validate_candidate_metadata(meta, blocked, min_height=args.min_height)
                rec = {
                    "video_id": meta.get("id"),
                    "ok": ok,
                    "reason": reason,
                    "duration": meta.get("duration"),
                    "title": meta.get("title"),
                    "channel": meta.get("channel") or meta.get("uploader"),
                    "upload_date": meta.get("upload_date"),
                    "url": f"https://www.youtube.com/watch?v={meta.get('id')}",
                }
                results.append(rec)
                print(json.dumps(rec, ensure_ascii=False), flush=True)
        return 0

    if args.download:
        only = set(args.video_ids) if args.video_ids else None
        return download_video_list(root, only_ids=only, workers=args.workers)

    print(f"Historical blocked YouTube IDs discovered: {len(blocked)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
