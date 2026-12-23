"""Download images listed in resolved.json (from resolve_gemini_street_manifest.py).

Only rows with a real image URL (Wikimedia Commons API url or direct image link) are fetched;
article pages are skipped because the intended picture is unknown. Bytes are saved unchanged.
Resumable: files already on disk are kept. Writes downloads.csv with the outcome of every row.

  python -X utf8 scripts/download_resolved_street_images.py
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request

from PIL import Image

ROOT = Path(r"D:\TLCN\street-train-google-20261106-v001")
UA = {"User-Agent": "TLCN-KLTN-thesis-dataset/1.0 (academic, non-commercial)"}
EXT = {"JPEG": ".jpg", "MPO": ".jpg", "PNG": ".png", "WEBP": ".webp"}


def fetch(url: str, tries: int = 6) -> bytes:
    """GET with polite pacing; back off on HTTP 429/5xx (Wikimedia rate limit)."""
    delay = 3.0
    for k in range(tries):
        try:
            data = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=90).read()
            time.sleep(1.5)
            return data
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or k == tries - 1:
                raise
            ra = e.headers.get("Retry-After")
            time.sleep(float(ra) if ra and ra.isdigit() else delay)
            delay = min(delay * 2, 120)
    raise RuntimeError("unreachable")


def main() -> int:
    rows = json.loads((ROOT / "resolved.json").read_text(encoding="utf-8"))
    out = ROOT / "images"
    out.mkdir(exist_ok=True)
    seen, log = {}, []
    for r in rows:
        stem = Path(r["file"]).stem
        rec = {"gemini_file": r["file"], "resolve": r["resolve"], "page_url": r["page_url"],
               "download_url": r.get("download_url", ""), "license": r.get("real_license") or r.get("license", ""),
               "author": r.get("real_artist") or r.get("author", ""), "city": r.get("city_or_province", ""),
               "day_night": r.get("day_night", ""), "weather": r.get("weather", ""),
               "status": "", "file": "", "width": "", "height": "", "sha256": ""}
        if not rec["download_url"]:
            rec["status"] = "skipped_article_page"
            log.append(rec)
            continue
        existing = list(out.glob(stem + ".*"))
        try:
            if existing:
                data = existing[0].read_bytes()
            else:
                data = fetch(rec["download_url"])
            with Image.open(io.BytesIO(data)) as im:
                fmt, (w, h) = im.format, im.size
                im.verify()
            h256 = hashlib.sha256(data).hexdigest()
            if h256 in seen:
                rec["status"] = f"duplicate_of_{seen[h256]}"
            elif max(w, h) < 1000:
                rec["status"] = f"too_small_{w}x{h}"
            else:
                name = stem + EXT.get(fmt, ".jpg")
                if not existing:
                    (out / name).write_bytes(data)
                seen[h256] = name
                rec.update(status="ok", file=name, width=w, height=h, sha256=h256)
        except Exception as e:  # noqa: BLE001
            rec["status"] = "error: " + repr(e)[:150]
        log.append(rec)
        print(rec["gemini_file"], rec["status"], flush=True)
    with (ROOT / "downloads.csv").open("w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=list(log[0].keys()))
        wr.writeheader()
        wr.writerows(log)
    from collections import Counter
    print(Counter(x["status"].split(":")[0].split("_of_")[0] for x in log))
    return 0


if __name__ == "__main__":
    sys.exit(main())
