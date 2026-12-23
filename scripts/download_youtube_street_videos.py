"""Download the chosen YouTube street segments for the plate evaluation set (run by the user).

Fixed version of C:\\Users\\PC\\Downloads\\download_and_extract_frames.py:
  * downloads video only, H.264 (avc1), 720p-1080p -> OpenCV can read it, plates stay sharp;
    never silently falls back to a 360p file (checks the real height after download)
  * stops with a clear message if yt-dlp or ffmpeg is missing (cutting segments needs ffmpeg)
  * does NOT extract frames: run 1-XU-LY-VIDEO.cmd afterwards (sharpest frame, de-duplication,
    one group per YouTube video)
  * writes nguon-video.csv for citing sources in the thesis

  python -X utf8 scripts/download_youtube_street_videos.py --only-verified
  python -X utf8 scripts/download_youtube_street_videos.py --video-ids 1 3 5

The videos use the standard YouTube licence: download only for private thesis evaluation,
do not republish the frames, cite each source.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(r"D:\TLCN\street-eval-20261106-v001")
# H.264 video-only, 720..1080 p; second choice any codec in that range (OpenCV usually reads VP9 too)
FORMAT = "bv*[vcodec^=avc1][height<=1080][height>=720]/bv*[height<=1080][height>=720]"
MIN_HEIGHT = 720
YT_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")


def clip_name(video_id: str, seg_idx: int, start: str, end: str) -> str:
    """yt_<id>_seg<k>_<hhmmss>-<hhmmss>.mp4 ; the extractor groups all segments of one id."""
    if not YT_ID.match(video_id):
        raise ValueError(f"not a YouTube id: {video_id!r}")
    return f"yt_{video_id}_seg{seg_idx}_{start.replace(':', '')}-{end.replace(':', '')}.mp4"


def yt_dlp_cmd() -> list[str] | None:
    if shutil.which("yt-dlp"):
        return ["yt-dlp"]
    try:
        import yt_dlp  # noqa: F401
        return [sys.executable, "-m", "yt_dlp"]
    except ImportError:
        return None


def find_ffmpeg(root: Path) -> str | None:
    """System ffmpeg, else the binary bundled with the imageio-ffmpeg pip package (copied as ffmpeg.exe)."""
    if shutil.which("ffmpeg"):
        return shutil.which("ffmpeg")
    try:
        import imageio_ffmpeg
    except ImportError:
        return None
    src = Path(imageio_ffmpeg.get_ffmpeg_exe())
    dst = root / ".tools" / ("ffmpeg.exe" if src.suffix.lower() == ".exe" else "ffmpeg")
    if not dst.exists() or dst.stat().st_size != src.stat().st_size:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    return str(dst)


def video_height(path: Path) -> int:
    import cv2
    cap = cv2.VideoCapture(str(path))
    ok, frame = cap.read() if cap.isOpened() else (False, None)
    cap.release()
    return int(frame.shape[0]) if ok else 0


def download(ytdlp: list[str], url: str, start: str, end: str, out: Path, ffmpeg: str) -> tuple[bool, str]:
    if out.exists() and out.stat().st_size > 0:
        return True, "already downloaded"
    cmd = ytdlp + ["--no-playlist", "--ffmpeg-location", ffmpeg, "-f", FORMAT, "--download-sections", f"*{start}-{end}",
                   "--force-keyframes-at-cuts", "--remux-video", "mp4", "-o", str(out), url]
    print("   ", " ".join(cmd[len(ytdlp):]), flush=True)
    r = subprocess.run(cmd)
    if r.returncode != 0 or not out.exists():
        return False, f"yt-dlp failed (exit {r.returncode})"
    return True, "downloaded"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--only-verified", action="store_true", help="only #1-#10 (frames checked by Gemini)")
    ap.add_argument("--video-ids", type=int, nargs="+")
    a = ap.parse_args(argv)
    root = Path(a.root)
    videos = json.loads((root / "youtube-video-list.json").read_text(encoding="utf-8"))["videos"]
    if a.only_verified:
        videos = [v for v in videos if v.get("verified_frames")]
    if a.video_ids:
        videos = [v for v in videos if v["id"] in set(a.video_ids)]

    ytdlp = yt_dlp_cmd()
    if ytdlp is None:
        print("[LỖI] Chưa có yt-dlp. Cài bằng:  python -m pip install yt-dlp")
        return 1
    ffmpeg = find_ffmpeg(root)
    if ffmpeg is None:
        print("[LỖI] Chưa có ffmpeg (cần để cắt đoạn video). Cài bằng:  python -m pip install imageio-ffmpeg")
        print("      Cài xong, đóng cửa sổ này và mở lại để PATH có ffmpeg.")
        return 1

    out_dir = root / "videos"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, failed = [], 0
    for v in videos:
        print(f"\n[{v['id']:02d}] {v['title']}  ({v['location']}, {v['time_of_day']})", flush=True)
        for k, (start, end) in enumerate(v["segments"], 1):
            out = out_dir / clip_name(v["video_id"], k, start, end)
            ok, msg = download(ytdlp, v["url"], start, end, out, ffmpeg)
            h = video_height(out) if ok else 0
            if ok and h < MIN_HEIGHT:
                ok, msg = False, f"only {h}p (< {MIN_HEIGHT}p); file kept but should not be used"
                out.rename(out.with_suffix(".low-res.mp4"))
            failed += not ok
            print(f"    -> {'OK' if ok else 'LỖI'}: {msg}" + (f", {h}p" if ok else ""), flush=True)
            rows.append({"id": v["id"], "video_id": v["video_id"], "file": out.name if ok else "",
                         "status": "ok" if ok else msg, "height": h, "segment": f"{start}-{end}",
                         "title": v["title"], "url": v["url"], "channel": v["channel"], "license": v["license"],
                         "location": v["location"], "time_of_day": v["time_of_day"], "weather": v["weather"],
                         "gemini_plate_blurred": v["plate_blurred"], "gemini_watermark": v["watermark"]})
    csv_path = root / "nguon-video.csv"
    old = []
    if csv_path.exists():
        with csv_path.open(encoding="utf-8-sig") as f:
            old = [r for r in csv.DictReader(f)
                   if (r["video_id"], r["segment"]) not in {(x["video_id"], x["segment"]) for x in rows}]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["id"])
        w.writeheader()
        for r in old + rows:
            w.writerow(r)
    print(f"\nXong: {len(rows) - failed} đoạn OK, {failed} lỗi. Nguồn ghi tại {csv_path}")
    print("Bước tiếp: nhấp đúp 1-XU-LY-VIDEO.cmd")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
