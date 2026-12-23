"""Full-corpus 0%-leakage guard for the 150-image independent street confirmatory test set.

Provides:
  * 256-bit (16x16) difference hashing packed into 32 uint8 bytes + vectorized Hamming distance
  * Historical YouTube video_id and URL harvesting across metadata directories
  * Streaming reference image iteration across both loose files and .zip archives while
    strictly skipping frozen historical holdout directories
  * Full-corpus zero-leak verification producing leak-check-report.json
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
from typing import Iterator
from urllib.parse import parse_qs, urlparse
import zipfile

import numpy as np
from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
TEXT_META_EXTS = {".json", ".csv", ".tsv", ".md", ".txt", ".jsonl", ".yaml", ".yml", ".py"}

_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint16)

_YT_ID_PATTERNS = [
    re.compile(r"(?:youtube\.com/(?:watch\?(?:[^\"\'\s<>]*&)?v=|shorts/|embed/|v/)|youtu\.be/)([A-Za-z0-9_-]{11})(?![A-Za-z0-9_-])"),
    re.compile(r"(?:ytimg\.com/vi/|img\.youtube\.com/vi/)([A-Za-z0-9_-]{11})(?![A-Za-z0-9_-])"),
    re.compile(r"\"video_id\"\s*:\s*\"([A-Za-z0-9_-]{11})\""),
    re.compile(r"(?:^|[^A-Za-z0-9_-])street_yt_([A-Za-z0-9_-]{11})(?![A-Za-z0-9_-])"),
    re.compile(r"(?:^|[^A-Za-z0-9_-])yt_([A-Za-z0-9_-]{11})_seg\d+"),
]
_URL_RE = re.compile(r"https?://[^\s\"\'<>)\],;]+")
_VALID_YT_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")


def compute_dhash_256(image: Image.Image) -> np.ndarray:
    """Compute a 16x16 horizontal difference hash packed into a (32,) uint8 array."""
    resampling = getattr(Image, "Resampling", Image).BILINEAR
    gray = image.convert("L").resize((17, 16), resampling)
    arr = np.asarray(gray, dtype=np.int16)
    bits = (arr[:, 1:] > arr[:, :-1]).reshape(-1)
    return np.packbits(bits)


def hamming_distance_matrix(a_packed: np.ndarray, b_packed: np.ndarray, chunk_size: int = 4096) -> np.ndarray:
    """Compute pairwise Hamming distances (0..256) between (N, 32) and (M, 32) packed uint8 arrays."""
    a = np.asarray(a_packed, dtype=np.uint8)
    b = np.asarray(b_packed, dtype=np.uint8)
    if a.ndim == 1:
        a = a[None, :]
    if b.ndim == 1:
        b = b[None, :]
    if a.shape[1] != 32 or b.shape[1] != 32:
        raise ValueError(f"Expected packed hash width 32, got {a.shape} and {b.shape}")
    n, m = a.shape[0], b.shape[0]
    out = np.zeros((n, m), dtype=np.int32)
    if n == 0 or m == 0:
        return out
    for start in range(0, m, chunk_size):
        end = min(m, start + chunk_size)
        xor = np.bitwise_xor(a[:, None, :], b[None, start:end, :])
        out[:, start:end] = _POPCOUNT_LUT[xor].sum(axis=2, dtype=np.int32)
    return out


def extract_youtube_id_from_url(url: str) -> str | None:
    """Extract an 11-character YouTube video_id from a URL if present."""
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return None
    host = (parsed.netloc or "").lower()
    path = parsed.path or ""
    cand: str | None = None
    if "youtu.be" in host:
        parts = [p for p in path.split("/") if p]
        cand = parts[0] if parts else None
    elif "youtube.com" in host or "youtube-nocookie.com" in host:
        if path.startswith("/watch"):
            vals = parse_qs(parsed.query).get("v")
            cand = vals[0] if vals else None
        else:
            parts = [p for p in path.split("/") if p]
            if len(parts) >= 2 and parts[0] in {"shorts", "embed", "v", "live"}:
                cand = parts[1]
    elif "ytimg.com" in host:
        parts = [p for p in path.split("/") if p]
        if len(parts) >= 2 and parts[0] == "vi":
            cand = parts[1]
    if cand and _VALID_YT_ID.match(cand):
        return cand
    return None


def canonicalize_url(raw_url: str) -> str:
    """Normalize URL string so equivalent HTTP/HTTPS or youtu.be/watch URLs match deterministically."""
    cleaned = raw_url.strip().rstrip(".,;'\")]>")
    yt_id = extract_youtube_id_from_url(cleaned)
    if yt_id:
        return f"https://www.youtube.com/watch?v={yt_id}"
    try:
        parsed = urlparse(cleaned)
        scheme = "https" if parsed.scheme.lower() in {"http", "https"} else parsed.scheme.lower()
        netloc = parsed.netloc.lower()
        path = parsed.path.rstrip("/") or "/"
        query = f"?{parsed.query}" if parsed.query else ""
        return f"{scheme}://{netloc}{path}{query}"
    except ValueError:
        return cleaned


def is_locked_holdout_path(path: Path | str) -> bool:
    """Return True if path belongs to either of the two frozen historical test holdouts."""
    norm = str(path).replace("/", "\\").lower()
    if "ba4aff09677284e7da8725a40fec95570bc63d72a600c598865c285a59ccda43-split-v1\\holdout" in norm:
        return True
    if norm.endswith("\\holdout_access.jsonl") or norm.endswith("\\ocr_holdout_access.jsonl"):
        return True
    if "\\test-holdout-results" in norm:
        return True
    if "archive8-ocr\\" in norm and ("\\images\\test" in norm or norm.endswith("\\images\\test")):
        return True
    if "archive8-ocr\\" in norm and ("\\labels\\test" in norm or norm.endswith("\\labels\\test")):
        return True
    return False


def _is_under_any(path: Path, roots: list[Path]) -> bool:
    try:
        rp = path.resolve()
    except OSError:
        rp = path
    for root in roots:
        try:
            rr = root.resolve()
        except OSError:
            rr = root
        if rp == rr or rr in rp.parents:
            return True
    return False


def _harvest_ids_and_urls_from_text(text: str, video_ids: set[str], urls: set[str]) -> None:
    for pat in _YT_ID_PATTERNS:
        for match in pat.findall(text):
            if _VALID_YT_ID.match(match):
                video_ids.add(match)
    for raw_u in _URL_RE.findall(text):
        cleaned = raw_u.strip().rstrip(".,;'\")]>")
        if not cleaned:
            continue
        urls.add(cleaned)
        urls.add(canonicalize_url(cleaned))
        yt_id = extract_youtube_id_from_url(cleaned)
        if yt_id:
            video_ids.add(yt_id)


def collect_historical_youtube_ids_and_urls(
    search_roots: list[Path],
    exclude_roots: list[Path] | None = None,
) -> dict[str, set[str]]:
    """Scan historical metadata files and filenames for all YouTube video_ids and URLs."""
    excluded = list(exclude_roots or [])
    video_ids: set[str] = set()
    urls: set[str] = set()

    for root in search_roots:
        p_root = Path(root)
        if not p_root.exists() or is_locked_holdout_path(p_root) or _is_under_any(p_root, excluded):
            continue
        if p_root.is_file():
            if p_root.suffix.lower() in TEXT_META_EXTS and p_root.stat().st_size <= 15_000_000:
                _harvest_ids_and_urls_from_text(p_root.read_text(encoding="utf-8", errors="ignore"), video_ids, urls)
            continue

        for dirpath, dirnames, filenames in os.walk(p_root):
            dpath = Path(dirpath)
            dirnames[:] = sorted(
                d for d in dirnames
                if d not in {".git", ".pytest_cache", "__pycache__", ".tmp", "node_modules", ".venv"}
                and not is_locked_holdout_path(dpath / d)
                and not _is_under_any(dpath / d, excluded)
                and not (dpath.name.lower() == "docs" and d.lower() == "superpowers")
            )
            for fname in sorted(filenames):
                fpath = dpath / fname
                if is_locked_holdout_path(fpath) or _is_under_any(fpath, excluded):
                    continue
                # Check filename itself (e.g. yt_<video_id>_seg1_... or st_yt-<video_id>...)
                _harvest_ids_and_urls_from_text(fname, video_ids, urls)
                if fpath.suffix.lower() not in TEXT_META_EXTS:
                    continue
                try:
                    if fpath.stat().st_size > 15_000_000:
                        continue
                    txt = fpath.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                _harvest_ids_and_urls_from_text(txt, video_ids, urls)

    for vid in list(video_ids):
        urls.add(f"https://www.youtube.com/watch?v={vid}")
    return {"video_ids": video_ids, "urls": urls}


def _iter_zip_images(source_name: str, zip_path: Path) -> Iterator[tuple[str, str, bytes]]:
    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = sorted(zf.infolist(), key=lambda i: i.filename)
        for info in infos:
            if info.is_dir():
                continue
            member = info.filename
            norm_member = member.replace("\\", "/")
            base = norm_member.rsplit("/", 1)[-1]
            if "/__MACOSX/" in f"/{norm_member}" or base.startswith("._"):
                continue
            ext = Path(base).suffix.lower()
            if ext not in IMAGE_EXTS:
                continue
            yield (source_name, f"{zip_path}::{norm_member}", zf.read(info))


def iter_reference_images(source_specs: dict[str, list[Path]]) -> Iterator[tuple[str, str, bytes]]:
    """Yield (source_name, virtual_path, raw_bytes) across loose files and .zip archives (100%, no limit)."""
    for source_name, paths in source_specs.items():
        seen_files: set[str] = set()
        for raw_p in paths:
            p = Path(raw_p)
            if not p.exists() or is_locked_holdout_path(p):
                continue
            if p.is_file():
                key = str(p.resolve())
                if key in seen_files:
                    continue
                seen_files.add(key)
                suf = p.suffix.lower()
                if suf == ".zip":
                    yield from _iter_zip_images(source_name, p)
                elif suf in IMAGE_EXTS:
                    yield (source_name, str(p), p.read_bytes())
                continue

            for dirpath, dirnames, filenames in os.walk(p):
                dpath = Path(dirpath)
                dirnames[:] = sorted(
                    d for d in dirnames
                    if not is_locked_holdout_path(dpath / d)
                )
                for fname in sorted(filenames):
                    fpath = dpath / fname
                    if is_locked_holdout_path(fpath):
                        continue
                    suf = fpath.suffix.lower()
                    if suf not in IMAGE_EXTS and suf != ".zip":
                        continue
                    key = str(fpath.resolve())
                    if key in seen_files:
                        continue
                    seen_files.add(key)
                    if suf == ".zip":
                        yield from _iter_zip_images(source_name, fpath)
                    else:
                        yield (source_name, str(fpath), fpath.read_bytes())


def _decode_sha_and_dhash(item: tuple[str, str, bytes]) -> tuple[str, str, str, np.ndarray | None]:
    source_name, vpath, raw = item
    sha = hashlib.sha256(raw).hexdigest()
    try:
        with Image.open(io.BytesIO(raw)) as im:
            dh = compute_dhash_256(im)
        return (source_name, vpath, sha, dh)
    except Exception:  # noqa: BLE001
        return (source_name, vpath, sha, None)


def _collect_new_video_ids_and_urls(new_root: Path) -> tuple[set[str], set[str]]:
    vids: set[str] = set()
    urls: set[str] = set()
    vlist_path = new_root / "youtube-video-list.json"
    if vlist_path.is_file():
        data = json.loads(vlist_path.read_text(encoding="utf-8"))
        for entry in data.get("videos", []):
            vid = str(entry.get("video_id", "")).strip()
            if _VALID_YT_ID.match(vid):
                vids.add(vid)
                urls.add(f"https://www.youtube.com/watch?v={vid}")
            raw_u = str(entry.get("url", "")).strip()
            if raw_u:
                urls.add(raw_u)
                urls.add(canonicalize_url(raw_u))
                uid = extract_youtube_id_from_url(raw_u)
                if uid:
                    vids.add(uid)
    csv_path = new_root / "nguon-video.csv"
    if csv_path.is_file():
        _harvest_ids_and_urls_from_text(csv_path.read_text(encoding="utf-8", errors="ignore"), vids, urls)
    for sub in ("videos", "frames"):
        sdir = new_root / sub
        if sdir.is_dir():
            for f in sorted(sdir.iterdir()):
                _harvest_ids_and_urls_from_text(f.name, vids, urls)
    return vids, urls


def verify_zero_leak(
    new_root: Path,
    source_specs: dict[str, list[Path]],
    metadata_roots: list[Path],
    max_dup_bits: int = 20,
    borderline_bits: int = 28,
) -> dict:
    """Verify 0% overlap (video_id, URL, SHA-256, external & internal dHash <= max_dup_bits) across 100% of corpora."""
    new_root = Path(new_root)
    frames_dir = new_root / "frames"
    if not frames_dir.is_dir():
        frames_dir = new_root / "images"
    new_files = sorted(
        p for p in frames_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ) if frames_dir.is_dir() else []

    new_names: list[str] = []
    new_shas: dict[str, list[str]] = {}
    new_hashes_list: list[np.ndarray] = []
    for p in new_files:
        raw = p.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        with Image.open(io.BytesIO(raw)) as im:
            dh = compute_dhash_256(im)
        new_names.append(p.name)
        new_shas.setdefault(sha, []).append(p.name)
        new_hashes_list.append(dh)

    new_matrix = np.stack(new_hashes_list) if new_hashes_list else np.zeros((0, 32), dtype=np.uint8)

    # 1. Internal all-pairs dHash check
    internal_pairs: list[dict] = []
    if len(new_names) >= 2:
        imat = hamming_distance_matrix(new_matrix, new_matrix)
        for i in range(len(new_names)):
            for j in range(i + 1, len(new_names)):
                bits = int(imat[i, j])
                if bits <= max_dup_bits:
                    internal_pairs.append({"frame_a": new_names[i], "frame_b": new_names[j], "bits": bits})

    # 2. Metadata video_id & URL overlap check
    new_vids, new_urls = _collect_new_video_ids_and_urls(new_root)
    hist_meta = collect_historical_youtube_ids_and_urls(metadata_roots, exclude_roots=[new_root])
    hist_vids = hist_meta["video_ids"]
    hist_urls_canon = {canonicalize_url(u) for u in hist_meta["urls"]} | hist_meta["urls"]

    video_id_overlaps = sorted(new_vids & hist_vids)
    url_overlaps = sorted({canonicalize_url(u) for u in new_urls} & hist_urls_canon)

    # 3. Full-corpus reference image SHA-256 + dHash check (streaming chunks across worker threads)
    reference_counts: dict[str, int] = {src: 0 for src in source_specs}
    zip_archive_counts: dict[str, int] = {}
    unreadable_reference_counts: dict[str, int] = {src: 0 for src in source_specs}
    sha256_overlaps: list[dict] = []
    dhash_external_overlaps: list[dict] = []
    dhash_borderline: list[dict] = []

    batch_size = 512
    ref_iter = iter_reference_images(source_specs)

    def _process_decoded_chunk(decoded_items: list[tuple[str, str, str, np.ndarray | None]]) -> None:
        valid_meta: list[tuple[str, str]] = []
        valid_hashes: list[np.ndarray] = []
        for src_name, vpath, sha, dh in decoded_items:
            if dh is None:
                unreadable_reference_counts[src_name] = unreadable_reference_counts.get(src_name, 0) + 1
                continue
            reference_counts[src_name] = reference_counts.get(src_name, 0) + 1
            if "::" in vpath:
                zname = Path(vpath.split("::", 1)[0]).name
                zip_archive_counts[zname] = zip_archive_counts.get(zname, 0) + 1
            if sha in new_shas:
                for nframe in new_shas[sha]:
                    sha256_overlaps.append({
                        "new_frame": nframe,
                        "reference_source": src_name,
                        "reference_path": vpath,
                        "sha256": sha,
                    })
            valid_meta.append((src_name, vpath))
            valid_hashes.append(dh)

        if valid_hashes and len(new_names) > 0:
            ref_mat = np.stack(valid_hashes)
            dmat = hamming_distance_matrix(new_matrix, ref_mat)
            ni_arr, rj_arr = np.nonzero(dmat <= borderline_bits)
            for ni, rj in zip(ni_arr.tolist(), rj_arr.tolist()):
                bits = int(dmat[ni, rj])
                src_name, vpath = valid_meta[rj]
                rec = {
                    "new_frame": new_names[ni],
                    "reference_source": src_name,
                    "reference_path": vpath,
                    "bits": bits,
                }
                if bits <= max_dup_bits:
                    dhash_external_overlaps.append(rec)
                else:
                    dhash_borderline.append(rec)

    with ThreadPoolExecutor(max_workers=min(8, max(2, os.cpu_count() or 4))) as pool:
        chunk: list[tuple[str, str, bytes]] = []
        for item in ref_iter:
            chunk.append(item)
            if len(chunk) >= batch_size:
                _process_decoded_chunk(list(pool.map(_decode_sha_and_dhash, chunk)))
                chunk.clear()
        if chunk:
            _process_decoded_chunk(list(pool.map(_decode_sha_and_dhash, chunk)))
            chunk.clear()

    empty_sources = sorted(src for src, cnt in reference_counts.items() if cnt <= 0)
    dhash_borderline.sort(key=lambda r: (r["bits"], r["new_frame"], r["reference_path"]))
    dhash_external_overlaps.sort(key=lambda r: (r["bits"], r["new_frame"], r["reference_path"]))

    passed = (
        len(new_names) > 0
        and len(empty_sources) == 0
        and len(video_id_overlaps) == 0
        and len(url_overlaps) == 0
        and len(sha256_overlaps) == 0
        and len(dhash_external_overlaps) == 0
        and len(internal_pairs) == 0
    )

    report = {
        "schema": "street-test-leak-report/1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "passed": passed,
        "thresholds": {
            "max_dup_bits": max_dup_bits,
            "borderline_bits": borderline_bits,
        },
        "new_images_count": len(new_names),
        "new_video_ids_count": len(new_vids),
        "historical_video_ids_count": len(hist_vids),
        "historical_urls_count": len(hist_meta["urls"]),
        "reference_counts": reference_counts,
        "zip_archive_counts": zip_archive_counts,
        "total_reference_images_scanned": int(sum(reference_counts.values())),
        "unreadable_reference_counts": unreadable_reference_counts,
        "empty_reference_sources": empty_sources,
        "video_id_overlaps": video_id_overlaps,
        "video_id_overlaps_count": len(video_id_overlaps),
        "url_overlaps": url_overlaps,
        "url_overlaps_count": len(url_overlaps),
        "sha256_overlaps": sha256_overlaps,
        "sha256_overlaps_count": len(sha256_overlaps),
        "dhash_le20_external_overlaps": dhash_external_overlaps,
        "dhash_le20_external_count": len(dhash_external_overlaps),
        "dhash_borderline_external_count": len(dhash_borderline),
        "dhash_borderline_external_top": dhash_borderline[:200],
        "dhash_le20_internal_pairs": internal_pairs,
        "dhash_le20_internal_count": len(internal_pairs),
    }

    new_root.mkdir(parents=True, exist_ok=True)
    out_path = new_root / "leak-check-report.json"
    tmp_path = new_root / "leak-check-report.json.tmp"
    tmp_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_path, out_path)
    return report
