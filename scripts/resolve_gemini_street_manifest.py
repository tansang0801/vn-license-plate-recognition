"""Clean and verify the street-image manifest produced by Gemini (2026-11-06).

Gemini's CSV wraps many links in 'https://www.google.com/search?q=...', escapes '_' as '\\_'
and double-encodes '%'. This script repairs the URLs, asks the Wikimedia Commons API whether
each 'File:' page really exists (and for its real download URL, size and licence), and writes
resolved.json next to the manifest. Nothing is downloaded here.

  python -X utf8 scripts/resolve_gemini_street_manifest.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import re
import sys
import urllib.parse
import urllib.request

ROOT = Path(r"D:\TLCN\street-train-google-20261106-v001")
UA = {"User-Agent": "TLCN-KLTN-thesis-dataset-check/1.0 (academic, non-commercial)"}
BS = chr(92)  # backslash


def clean(u: str) -> str:
    u = u.strip().replace(BS + "_", "_").replace(BS, "")
    m = re.match(r"https?://www\.google\.com/search\?q=(.+)$", u)
    if m:
        u = m.group(1)
    return u.replace("%25", "%")


def commons_title(url: str) -> str | None:
    m = re.search(r"commons\.wikimedia\.org/wiki/(File:[^?#]+)", url)
    if not m:
        return None
    return urllib.parse.unquote(m.group(1)).replace("_", " ")


def query_commons(titles: list[str]) -> dict:
    found = {}
    for i in range(0, len(titles), 40):
        q = urllib.parse.urlencode({"action": "query", "format": "json", "prop": "imageinfo",
                                    "iiprop": "url|size|extmetadata", "iiurlwidth": 2048, "titles": "|".join(titles[i:i + 40])})
        req = urllib.request.Request("https://commons.wikimedia.org/w/api.php?" + q, headers=UA)
        d = json.load(urllib.request.urlopen(req, timeout=60))
        norm = {n["to"]: n["from"] for n in d["query"].get("normalized", [])}
        for p in d["query"]["pages"].values():
            t = norm.get(p["title"], p["title"])
            if "imageinfo" in p:
                ii = p["imageinfo"][0]
                em = ii.get("extmetadata", {})
                found[t] = {"url": ii.get("thumburl") if ii["width"] > 2048 else ii["url"], "original_url": ii["url"], "width": ii["width"], "height": ii["height"],
                            "license": (em.get("LicenseShortName") or {}).get("value", ""),
                            "artist": re.sub("<[^>]+>", "", (em.get("Artist") or {}).get("value", ""))[:120]}
    return found


def main() -> int:
    src = sys.argv[1] if len(sys.argv) > 1 else "gemini-manifest-original.csv"
    rows = list(csv.DictReader(open(ROOT / src, encoding="utf-8-sig")))
    for r in rows:
        r["page_url"], r["image_url"] = clean(r["page_url"]), clean(r["image_url"])
        r["commons_title"] = commons_title(r["page_url"])
    titles = sorted({r["commons_title"] for r in rows if r["commons_title"]})
    found = query_commons(titles)
    for r in rows:
        t = r["commons_title"]
        if t:
            info = found.get(t)
            r["resolve"] = "commons_ok" if info else "commons_missing"
            if info:
                r.update(download_url=info["url"], real_width=info["width"], real_height=info["height"],
                         real_license=info["license"], real_artist=info["artist"])
        elif re.search(r"\.(jpe?g|png|webp)(\?|$)", r["image_url"], re.I) or "images.pexels.com" in r["image_url"] \
                or "unsplash.com/photos" in r["image_url"] or "staticflickr" in r["image_url"]:
            r["resolve"] = "direct_image"
            r["download_url"] = r["image_url"]
        else:
            r["resolve"] = "article_page"
    (ROOT / "resolved.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    from collections import Counter
    print(Counter(r["resolve"] for r in rows))
    ok = [r for r in rows if r["resolve"] == "commons_ok"]
    print("commons ok with long side >=1000:", sum(1 for r in ok if max(r["real_width"], r["real_height"]) >= 1000))
    print("missing examples:", [r["commons_title"] for r in rows if r["resolve"] == "commons_missing"][:6])
    return 0


if __name__ == "__main__":
    sys.exit(main())
