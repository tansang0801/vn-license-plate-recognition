"""Dựng manifest sạch cho bộ ảnh đường phố do Gemini tìm (street-train-google-20261106-v001).

Đọc (không sửa): gemini-manifest-original.csv, resolved.json, thư mục images/.
Ghi: manifest.csv (một dòng/ảnh) và manifest-summary.json cạnh các file trên.

- URL đã gỡ google.com/search, '\\_' và '%25' (dùng lại clean() của resolve_gemini_street_manifest.py).
- Giấy phép/tác giả: lấy từ Commons API khi có; ảnh direct_image trên upload.wikimedia.org được tra
  lại theo tên file. Nguồn khác giữ khai báo của Gemini và đánh dấu license_verified=gemini_claim.
- Trạng thái file theo đĩa thật: kích thước, định dạng, SHA256. Không tải ảnh nào.
- usable_license: yes (CC0/PD/CC BY/CC BY-SA đã kiểm qua Commons), check (Pexels/Unsplash/Flickr chưa kiểm),
  no (báo chí "Editorial / Academic Research").
Chạy: python -X utf8 scripts/build_street_train_manifest.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
import urllib.parse
from collections import Counter
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from resolve_gemini_street_manifest import ROOT, clean, query_commons  # noqa: E402

FREE = re.compile(r"^(CC0|CC BY(-SA)? [0-9.]+|Public domain)", re.I)
FIELDS = ["file", "disk_file", "status", "width", "height", "format", "sha256",
          "source_site", "page_url", "download_url", "license", "license_verified", "usable_license",
          "author", "author_gemini", "city_or_province", "day_night", "weather", "scene",
          "plate_count_estimate_gemini", "plate_colors_gemini", "watermark_gemini", "notes"]


def upload_title(url: str) -> str | None:
    m = re.search(r"upload\.wikimedia\.org/wikipedia/commons/(?:thumb/)?[0-9a-f]/[0-9a-f]{2}/([^/?#]+)", url or "")
    return "File:" + urllib.parse.unquote(m.group(1)).replace("_", " ") if m else None


def main() -> int:
    gem = {r["file"]: r for r in csv.DictReader(open(ROOT / "gemini-manifest-original.csv", encoding="utf-8-sig"))}
    res = {r["file"]: r for r in json.load(open(ROOT / "resolved.json", encoding="utf-8"))}
    disk = {p.stem: p for p in (ROOT / "images").iterdir() if p.is_file()}
    exdir = ROOT / "excluded-editorial"  # ảnh báo chí đã chuyển ra theo yêu cầu người dùng 2026-11-07
    excluded = {p.stem: p for p in exdir.iterdir() if p.is_file()} if exdir.is_dir() else {}

    extra_titles = {f: upload_title(r.get("download_url") or r["image_url"]) for f, r in res.items()
                    if r["resolve"] == "direct_image"}
    found = query_commons(sorted({t for t in extra_titles.values() if t}))

    rows = []
    for f, g in gem.items():
        r = res[f]
        page, dl = clean(g["page_url"]), r.get("download_url") or clean(g["image_url"])
        lic, author, ver = g["license"], g["author"], "gemini_claim"
        if r["resolve"] == "commons_ok" and r.get("real_license"):
            lic, author, ver = r["real_license"], r.get("real_artist") or g["author"], "commons_api"
        elif extra_titles.get(f) and extra_titles[f] in found:
            info = found[extra_titles[f]]
            lic, author, ver = info["license"], info["artist"] or g["author"], "commons_api_by_filename"
        if ver.startswith("commons") and FREE.match(lic):
            usable = "yes"
        elif "Editorial" in lic or r["resolve"] == "article_page":
            usable = "no"
        else:
            usable = "check"

        p = disk.get(Path(f).stem)
        notes = []
        row = dict(file=f, disk_file="", status="", width="", height="", format="", sha256="")
        if p is None and Path(f).stem in excluded:
            q = excluded[Path(f).stem]
            row.update(status="excluded_editorial", disk_file=f"excluded-editorial/{q.name}",
                       sha256=hashlib.sha256(q.read_bytes()).hexdigest())
        elif p is None:
            row["status"] = "skipped_article_page" if r["resolve"] == "article_page" else "missing"
        else:
            try:
                with Image.open(p) as im:
                    im.verify()
                with Image.open(p) as im:
                    row.update(width=im.width, height=im.height, format=im.format)
                row["status"] = "ok"
            except Exception as e:  # noqa: BLE001
                row["status"] = f"corrupt: {type(e).__name__}"
            row["disk_file"] = p.name
            row["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
            if p.name != f:
                notes.append(f"tên trên đĩa {p.name} khác manifest")
            if row["format"] and p.suffix.lower().lstrip(".") not in (row["format"].lower(), "jpg" if row["format"] == "JPEG" else ""):
                notes.append(f"đuôi {p.suffix} nhưng định dạng {row['format']}")
        if g["license"] != lic and ver != "gemini_claim":
            notes.append(f"Gemini ghi giấy phép {g['license']}")
        if g["uncertain_notes"]:
            notes.append("Gemini: " + g["uncertain_notes"])
        row.update(source_site=g["source_site"], page_url=page, download_url=dl, license=lic,
                   license_verified=ver, usable_license=usable, author=author, author_gemini=g["author"],
                   city_or_province=g["city_or_province"], day_night=g["day_night"], weather=g["weather"],
                   scene=g["scene"], plate_count_estimate_gemini=g["plate_count_estimate"],
                   plate_colors_gemini=g["plate_colors"], watermark_gemini=g["watermark"], notes=" | ".join(notes))
        rows.append(row)

    with open(ROOT / "manifest.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    ok = [r for r in rows if r["status"] == "ok"]
    summary = {
        "rows": len(rows),
        "status": Counter(r["status"] for r in rows),
        "license_verified": Counter(r["license_verified"] for r in rows),
        "usable_license_all": Counter(r["usable_license"] for r in rows),
        "usable_license_on_disk": Counter(r["usable_license"] for r in ok),
        "license_changed_vs_gemini": sum(1 for r in rows if "Gemini ghi giấy phép" in r["notes"]),
        "author_changed_vs_gemini": sum(1 for r in rows if r["author"] != r["author_gemini"]),
        "on_disk_long_side_lt_1000": sum(1 for r in ok if max(r["width"], r["height"]) < 1000),
        "disk_files_not_in_manifest": sorted(set(disk) - {Path(f).stem for f in gem}),
        "duplicate_sha256": [h for h, n in Counter(r["sha256"] for r in ok).items() if n > 1],
        "note": "Giấy phép 'yes' chỉ khi tra được qua Commons API. Số biển/màu biển/watermark là ước lượng của Gemini, chưa kiểm.",
    }
    (ROOT / "manifest-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
