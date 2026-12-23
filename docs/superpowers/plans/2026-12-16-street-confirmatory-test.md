# Independent 150-Image Street Confirmatory Evaluation (D6 & D6 + T4) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. When `/swarm` is active, strictly separate **Implementer** workers from **Independent Quality & Scholar Reviewer** workers, and **NEVER cross a `[HUMAN GATE]` without explicit user approval**.

**Goal:** Build a 0%-leakage, 150-image independent Vietnamese street test set from `20` new 1080p videos (including `~25–30` model-blind `0`-plate hard-negative frames containing look-alike Vietnamese signage), complete honest two-step labeling (**Cách 1**: AI visual pre-draft `human_confirmed = false` -> user 15-page scroll confirmation `100% human_confirmed = true`), seal and pre-register the statistical design, and execute a strictly one-shot CPU confirmatory evaluation of the final app models `D6` (Ultralytics `640/1280` + 4 app profiles incl. `tiled640`) and `D6 + T4` (End-to-End across 4 app profiles + GT-crop `T4` diagnostic).

**Architecture:** Isolate pure-Python/NumPy/SciPy/PIL core logic in `scripts/street_test/` (`leak_guard.py`, `schema.py`, `stats_core.py`) verified by fast `pytest` suites, expose thin CLI/HTTP tools in `scripts/` for video screening/extraction, 100%-corpus zero-leak verification (loose files + `.zip` archives), 15-page fast-scroll local web review (`127.0.0.1:8775`), cryptographic sealing (`seal.json` + `preregistration.json`), and a single-pass CPU runner invoking only `D6` (`cdc80f9f…`) and `T4` (`873e62db…`) via Ultralytics and `D:\app`'s `DetectionWorker` + `OCRWorker` (`WorkerClient`).

**Tech Stack:** Python 3.11 (system `python` with `pytest 9.1.1`, `numpy`, `scipy`, `PIL`, `cv2`, `yt-dlp`, `ffmpeg 9.0.2`), `D:\app\.venv-detection\Scripts\python.exe` (PyTorch CPU + Ultralytics 8.3.241), `D:\app\.venv-ocr\Scripts\python.exe` (PyTorch CPU + PARSeq + scikit-learn).

**Spec:** [docs/superpowers/specs/2026-12-16-street-confirmatory-test-design.md](../specs/2026-12-16-street-confirmatory-test-design.md)

## Global Constraints

- **Zero mutation of existing data or `D:\app`:** Read-only access to `data/`, `D:\TLCN\detection`, `D:\TLCN\derived\*`, `D:\TLCN\street-train-google-20261106-v001`, `D:\TLCN\street-eval-20261106-v001`, `D:\TLCN\hard-cases\*`, `D:\Plate-Data-derived\*`, and `D:\app`. All new test data lives in `D:\TLCN\street-test-independent-202612-v001`.
- **Two historical locked tests stay frozen:** Never read images, run inference, or add tests on `VNLP test` (3,722 images, `D:\TLCN\derived\vnlp-yolo\ba4aff09677284e7da8725a40fec95570bc63d72a600c598865c285a59ccda43-split-v1\holdout`) or `archive8 OCR test` (654 crops, opened 2026-11-10).
- **Only final app checkpoints (`D6` & `T4`), zero package installs, zero training:** Run only `D6` (`D:\app\models\detection\best.pt`, `cdc80f9f0bfe47990b3b17d6bfb75478ee444142e3dfa9ec957b9bc8ab124e1e`) and `T4` (`D:\app\models\ocr\best.pt`, `873e62dbbca1945e9af1de1d2341a0c887578778318ed4b9af17a5cfde3d40ed`). Do NOT run `D5`, `F`, `M0`, or `M2` on the new test set.
- **150 frames incl. model-blind look-alike hard negatives (`>= 20` frames with `0` plates):** Select `20` new 1080p YouTube videos (user-delegated selection with visual check for unblurred plates) yielding exactly `150` frames (`~120–125` traffic frames with plates + `~25–30` `0`-plate Vietnamese street frames rich in look-alike signs/phone numbers/house numbers/LED boxes, chosen **strictly blind to `D6`** before any model runs).
- **Cách 1 honest two-step labeling (`100% human_confirmed = true` before sealing):** Zero model outputs (`D6/T4`) may ever be used as suggestions. Step 3A AI visual draft writes `annotation_origin = "AI_visual_review"`, `human_confirmed = false`, `annotation_status = "in_review"`. Only the user's explicit browser confirmation in Step 3B (`15` pages × `10` images fast-scroll review on `127.0.0.1:8775`) upgrades records to `annotation_origin = "human_review"`, `human_confirmed = true`, `annotation_status = "complete"`. `OCR_ALPHABET = "0123456789ABCDEFGHJKLMNPQRSTUVXYZĐ"` (34 NFC chars, `Đ != D`).
- **100% full-corpus leak check (no sampling):** Block all 45+ historical YouTube `video_id`s, all historical URLs, all exact `SHA-256` matches, and all `16×16` (256-bit) `dHash` pairs with Hamming distance `<= 20` bits across 100% of loose files and `.zip` archive members (`ocr_extra_train_clean_20261118.zip` 939 crops & `ocr_eval_pack_20261118.zip`), plus `0` internal pairs `<= 20` bits across the 150 frames.
- **Pre-registered one-shot CPU protocol & verification:** Fixed `seed = 20261110`, `2,000` video-cluster bootstrap resamples (`2.5%–97.5%`), two-sided paired Wilcoxon across video clusters with `np.round(nz, 12)` before rank/tie check and chunked exact signed-rank permutation up to `k <= 22`, Holm ($m = 3$) across the 3 pre-registered app-profile pairs (`standard1280 vs standard640`, `tiled640 vs standard640`, `tiled640 vs standard1280`). Always pass `--basetemp=".tmp/pytest-street-test"` to `python -m pytest` on Windows; apply `verification-before-completion` at every task/stage end and stop at every `[HUMAN GATE]`.

## Review Focus

1. **Decomposed Unicode / lowercase `đ` vs `Đ`, `out_of_alphabet` misuse & look-alike `0`-plate tagging:** Vietnamese IME input can emit NFD decomposed characters or lowercase `đ`, ticking `out_of_alphabet=True` on a normal 34-char plate would shrink the E2E denominator, and `0`-plate look-alike frames require `has_lookalike_distractors=True` + non-empty `note` when counted toward the `>= 20` hard-negative quota. `normalize_plate_input()` normalizes to NFC uppercase (`đ -> Đ`), `validate_street_test_object()` rejects `out_of_alphabet=True` when `set(plate_text) <= set(OCR_ALPHABET)`, and `audit_label_directory()` enforces exact cohort invariants (`150` complete frames, `>= 20` look-alike `0`-plate frames, `100%` `human_confirmed`). → Pinned in Task 3 (`test_nfc_d_stroke_out_of_alphabet_and_lookalike_zero_plate_audit`).
2. **Unextracted `.zip` corpora & non-adjacent duplicate frames across segments/videos:** `Path.rglob("*")` misses images inside `ocr_extra_train_clean_20261118.zip` (939 T4 supplement images) and `ocr_eval_pack_20261118.zip`, and adjacent-only dedup misses duplicate intersection views separated by an intermediate frame. `leak_guard.py` streams `.zip` entries in memory (asserting `reference_counts > 0` per source) and `extract_street_test_frames.py` enforces global all-pairs `dHash > 20` across all kept frames. → Pinned in Task 1 (`test_zip_member_leak_detection_and_non_adjacent_internal_dedup`).
3. **`unreadable` / `out_of_alphabet` GT boxes distorting E2E matching & `0`-plate hard-negative FP tracking:** Filtering GT to `ocr_eval_eligible` *before* IoU matching turns true detections on `unreadable` plates into false `FP`s or lets them jump onto adjacent missed `readable` plates. `score_e2e_on_eligible_gt()` matches predictions 1-to-1 against **all** physical GT boxes first, evaluates E2E on `ocr_eval_eligible` GT boxes, and tracks `fp` / `images_with_fp` / `spurious_fp_to_ocr` separately for traffic frames vs `0`-plate look-alike frames. → Pinned in Task 5 (`test_e2e_matching_all_gt_and_hard_negative_lookalike_fp_breakdown`).
4. **IEEE-754 rational-tie drift, `k = 19..20` exact permutation & videos containing only `0`-plate look-alike frames:** Rational differences like `2/9 - 0/9` vs `4/18 - 2/18` drift by `~1e-16` in float64, `G = 20` video clusters exceeded the old `k <= 18` cap in `compute_thesis_stats.py`, and dedicated storefront/signage hard-negative videos have `all_gt == 0` and `eligible_gt == 0`. `paired_wilcoxon_and_sign_v2()` rounds non-zero diffs to `12` decimals before ranking, supports chunked exact permutation up to `k = 22`, and excludes zero-GT / zero-eligible videos from Recall/F1/E2E Wilcoxon denominators while keeping all `G = 20` videos in `FP/ảnh` (`0 NaN/Inf`). → Pinned in Task 5 (`test_wilcoxon_rational_tie_rounding_k20_and_zero_gt_lookalike_videos`).
5. **Double-unlock prevention & AI-draft vs Human-confirm privilege separation:** An AI draft call (`reviewer_kind="ai"`) must never be able to mark a record `"complete"` or `human_confirmed=True`, and once `street_holdout_access.jsonl` records `"unlock_started"` or `"completed"` for `seal_sha256`, any second invocation of `run_street_confirmatory_test.py` without `--recompute-only` must hard-abort before touching images or models. → Pinned in Task 3 (`test_ai_draft_cannot_self_confirm_and_batch_human_confirm_upgrades`) and Task 6 (`test_one_shot_lock_refuses_second_run_and_recompute_only_needs_no_models`).

## Swarm Role Separation (When Executed Under `/swarm`)

- **Implementer Workers (`workspace: "inherit"` with disjoint file ownership agreed by Coordinator):** Author TDD unit tests and implementation files (`Worker A`: Phase 2 `leak_guard.py`, `propose/extract/verify` scripts & 20-video / 150-frame curation; `Worker B`: Phase 3 `schema.py`, 15-page fast-scroll web review tool & AI visual pre-drafting; `Worker C`: Phase 4 `stats_core.py`, `seal_street_test.py`, `run_street_confirmatory_test.py` & dev `tiled640` benchmark).
- **Independent Quality & Scholar Reviewer Worker (`workspace: "inherit"`, read-only + test runner):** Never authors production code; executes `code-review-and-quality` + `scientific-thinking-scholar-evaluation` + fresh `pytest` suite at the end of Phase 4 (Task 7), and audits prose via `avoid-ai-writing` + `quy-tac-viet-bao-cao.md` if Phase 6 (Task 9) is requested.
- **Coordinator:** Enforces all `[HUMAN GATE]` stops (`Gate 3` after Step 3A pre-draft so user confirms 15 pages in browser; `Gate 4` before one-shot test unlock; `Gate 5` after reporting results before optional Phase 6).

---

## Phase 2 — 20-Video Selection, 150-Frame Extraction (incl. Hard Negatives) & 0% Leak Verification

### Task 1: Full-Corpus Zero-Leak Guard & Global-Dedup Frame Extractor (TDD)

**Files:**
- Create: `scripts/street_test/__init__.py`
- Create: `scripts/street_test/leak_guard.py`
- Create: `scripts/extract_street_test_frames.py`
- Create: `scripts/verify_street_test_zero_leak.py`
- Create: `scripts/propose_street_test_videos.py`
- Test: `tests/test_street_test_leak_guard.py`

**Interfaces:**
- Produces (from `scripts.street_test.leak_guard`):
  - `compute_dhash_256(image: Image.Image) -> np.ndarray` — packed `uint8` array of shape `(32,)` from `17×16` `BILINEAR` grayscale (`a[:, 1:] > a[:, :-1]`).
  - `hamming_distance_matrix(a_packed: np.ndarray, b_packed: np.ndarray) -> np.ndarray` — vectorized popcount LUT returning integer distances `0..256` of shape `(len(a), len(b))`.
  - `collect_historical_youtube_ids_and_urls(search_roots: list[Path]) -> dict[str, set[str]]` — returns `{"video_ids": set[str], "urls": set[str]}`.
  - `iter_reference_images(source_specs: dict[str, list[Path]]) -> Iterator[tuple[str, str, bytes]]` — yields `(source_name, virtual_path, raw_bytes)` for loose image files and `.zip` archive members (read-only via `zipfile.ZipFile`).
  - `verify_zero_leak(new_root: Path, source_specs: dict[str, list[Path]], metadata_roots: list[Path], max_dup_bits: int = 20, borderline_bits: int = 28) -> dict` — writes `new_root / "leak-check-report.json"` and returns report with `"passed": bool`.
- Produces (from `scripts.propose_street_test_videos`):
  - `validate_candidate_metadata(meta: dict, blocked_ids: set[str], min_height: int = 1080) -> tuple[bool, str]`
- Produces (from `scripts.extract_street_test_frames`):
  - `extract_street_test_dataset(root: Path, step: float = 4.0, per_window: int = 5, max_frames_per_video: int = 8, target_total_frames: int | None = 150, dup_bits: int = 20, max_side: int = 1920) -> dict` — extracts sharpest frame per window with global all-pairs `dHash > dup_bits` deduplication across all segments/videos.

- [ ] **Step 1: Write failing unit tests in `tests/test_street_test_leak_guard.py`**

```python
import json
import zipfile
import cv2
import numpy as np
from PIL import Image

from scripts.street_test.leak_guard import (
    collect_historical_youtube_ids_and_urls,
    compute_dhash_256,
    hamming_distance_matrix,
    verify_zero_leak,
)
from scripts.propose_street_test_videos import validate_candidate_metadata
from scripts.extract_street_test_frames import extract_street_test_dataset


def _gradient_img(seed: int, size=(320, 180)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.linspace(0, 220, size[0], dtype=np.float32)[None, :]
    noise = rng.integers(0, 35, (size[1], size[0], 3), dtype=np.uint8)
    return np.clip(base[:, :, None] + noise, 0, 255).astype(np.uint8)


def test_dhash_packing_vectorized_hamming_and_candidate_filter():
    im1 = Image.fromarray(_gradient_img(1))
    im2 = Image.fromarray(_gradient_img(1))
    im3 = Image.fromarray(np.flip(_gradient_img(2), axis=1))
    h1, h2, h3 = compute_dhash_256(im1), compute_dhash_256(im2), compute_dhash_256(im3)
    assert h1.shape == (32,) and h1.dtype == np.uint8
    dist = hamming_distance_matrix(np.stack([h1, h3]), np.stack([h2, h3]))
    assert dist[0, 0] == 0 and dist[1, 1] == 0 and dist[0, 1] > 40

    ok, _ = validate_candidate_metadata(
        {"id": "NewVid12345", "duration": 180, "is_live": False, "formats": [{"height": 1080, "vcodec": "avc1"}]},
        blocked_ids={"fm0cX7P6PSw"},
    )
    assert ok is True
    bad_dup, _ = validate_candidate_metadata(
        {"id": "fm0cX7P6PSw", "duration": 180, "is_live": False, "formats": [{"height": 1080}]},
        blocked_ids={"fm0cX7P6PSw"},
    )
    bad_res, _ = validate_candidate_metadata(
        {"id": "LowRes12345", "duration": 180, "is_live": False, "formats": [{"height": 720}]},
        blocked_ids=set(),
    )
    assert bad_dup is False and bad_res is False


def test_zip_member_leak_detection_and_non_adjacent_internal_dedup(tmp_path):
    new_root = tmp_path / "new_test"
    (new_root / "videos").mkdir(parents=True)
    vid_path = new_root / "videos" / "yt_AbCdEfGhIjK_seg1_000000-000006.mp4"
    vw = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 5, (320, 180))
    scene_a, scene_b = _gradient_img(10), np.rot90(_gradient_img(99), 2)
    for scene in (scene_a, scene_b, scene_a):
        for _ in range(10):
            vw.write(scene)
    vw.release()

    manifest = extract_street_test_dataset(
        new_root, step=2.0, per_window=2, max_frames_per_video=10, target_total_frames=None, dup_bits=20
    )
    assert manifest["total_frames"] == 2  # Non-adjacent duplicate Scene A dropped

    ref_dir = tmp_path / "ref_pack"
    ref_dir.mkdir()
    kept_file = new_root / manifest["videos"][0]["frames"][0]["file"]
    zpath = ref_dir / "ocr_extra_train_clean_20261118.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("images/crop001.jpg", kept_file.read_bytes())

    meta_dir = tmp_path / "old_meta"
    meta_dir.mkdir()
    (meta_dir / "sources.csv").write_text("url\nhttps://www.youtube.com/watch?v=AbCdEfGhIjK\n", encoding="utf-8")
    (new_root / "youtube-video-list.json").write_text(
        json.dumps({"videos": [{"video_id": "AbCdEfGhIjK", "url": "https://youtu.be/AbCdEfGhIjK"}]}),
        encoding="utf-8",
    )

    ids_urls = collect_historical_youtube_ids_and_urls([meta_dir])
    assert "AbCdEfGhIjK" in ids_urls["video_ids"]

    report = verify_zero_leak(new_root, {"ocr_t4_zip": [zpath]}, [meta_dir], max_dup_bits=20)
    assert report["passed"] is False
    assert report["reference_counts"]["ocr_t4_zip"] == 1
    assert "AbCdEfGhIjK" in report["video_id_overlaps"]
    assert report["sha256_overlaps_count"] == 1
    assert report["dhash_le20_external_count"] == 1
```

- [ ] **Step 2: Run pytest to verify failure**

Run: `python -m pytest --basetemp=".tmp/pytest-street-test" tests/test_street_test_leak_guard.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'scripts.street_test'`)

- [ ] **Step 3: Implement `leak_guard.py`, `propose_street_test_videos.py`, `extract_street_test_frames.py`, and `verify_street_test_zero_leak.py`**

Wire `DEFAULT_SOURCE_SPECS` in `verify_street_test_zero_leak.py` to all 6 mandatory corpora from Spec Section 3.3 (`street_train_d6`, `street_eval_dev`, `hard_cases_all`, `vnlp_source` = `D:\TLCN\detection`, `ai_hard_find`, `ocr_t4_supplement_and_eval` including both `.zip` packages and `archive8-ocr`, without touching `split-v1\holdout`), with **no `limit` cap**, failing closed if any source has `0` scanned images.

- [ ] **Step 4: Run pytest to verify green**

Run: `python -m pytest --basetemp=".tmp/pytest-street-test" tests/test_street_test_leak_guard.py tests/test_street_eval.py -v`
Expected: PASS (`0` failures)

---

### Task 2: Select & Visually Verify 20 New 1080p Videos, Extract 150 Frames (incl. Look-Alike Hard Negatives) & Run 0% Leak Gate

**Files:**
- Runtime data output: `D:\TLCN\street-test-independent-202612-v001\` (`youtube-video-list.json`, `nguon-video.csv`, `videos/`, `frames/` [150 `.jpg` files], `frames-manifest.json`, `leak-check-report.json`)

- [ ] **Step 1: Select and verify `20` new 1080p Vietnamese street YouTube videos (`12` day / `8` night, multi-province, traffic + commercial signage corridors)**

Check metadata via `yt-dlp --dump-json --no-download` (`height >= 1080`, `0` overlap with all 45+ historical YouTube `video_id`s), write `D:\TLCN\street-test-independent-202612-v001\youtube-video-list.json`, download segments (`>= 720p`, targeting `1080p` `avc1`), and visually inspect sample frames to confirm **plates are unblurred** (replacing any video that blurs plates before finalizing the 150 frames).

- [ ] **Step 2: Extract `150` globally de-duplicated frames (`~120–125` traffic frames + `~25–30` model-blind `0`-plate look-alike signage frames) and run 100% leak verification**

Run:
1. `python -X utf8 scripts/extract_street_test_frames.py --root "D:\TLCN\street-test-independent-202612-v001" --step 4.0 --target-total 150`
2. `python -X utf8 scripts/verify_street_test_zero_leak.py --root "D:\TLCN\street-test-independent-202612-v001"`

Expected (`verification-before-completion`): `frames-manifest.json` has `total_frames == 150` across `20` video groups; `leak-check-report.json` has `"passed": true`, `0` `video_id` overlaps, `0` `URL` overlaps, `0` `SHA-256` overlaps, `0` external `dHash <= 20` overlaps, `0` internal `dHash <= 20` pairs, and positive `reference_counts` for every historical corpus.

---

## Phase 3 — Cách 1 Two-Step Labeling (AI Visual Draft -> 15-Page Human Scroll Confirmation)

### Task 3: `street-test-record/1` Schema, 15-Page Fast-Scroll Review Tool & Label Quality Auditor (TDD)

**Files:**
- Create: `scripts/street_test/schema.py`
- Create: `scripts/prepare_street_test_queue.py`
- Create: `scripts/street_test_label_tool.py`
- Create: `scripts/street_test_label_tool.html`
- Create: `scripts/audit_street_test_labels.py`
- Test: `tests/test_street_test_schema_and_tool.py`

**Interfaces:**
- Produces (from `scripts.street_test.schema`):
  - `OCR_ALPHABET = "0123456789ABCDEFGHJKLMNPQRSTUVXYZĐ"`
  - `normalize_plate_input(raw: str) -> str` — NFC normalization, uppercase, `"đ" -> "Đ"`, strips spaces/`.`/`-`/`_`.
  - `validate_street_test_object(obj: dict, width: int, height: int, record_id: str = "?", require_human_confirmed: bool = False) -> None` — enforces Spec Section 4.2 table (`ocr_eval_eligible == (readability == "readable" and not out_of_alphabet)`).
  - `validate_street_test_record(record: dict, check_files: bool = False) -> None` — enforces `time_of_day in {"day", "night"}`, `has_lookalike_distractors: bool`, blocks `reviewer_kind == "ai"` from having `annotation_status == "complete"` or `human_confirmed == True`, and rejects intra-image overlapping boxes (`IoU >= 0.80`).
  - `audit_label_directory(root: Path, expected_complete_images: int = 150, min_complete_videos: int = 18, min_lookalike_zero_plate_images: int = 20) -> dict` — verifies exact cohort completion, `100%` `human_confirmed is True`, `>= min_lookalike_zero_plate_images` `0`-plate frames with `has_lookalike_distractors is True` and non-empty `note`, SHA-256 file parity, writes `label-audit-report.json`, and returns `"passed": bool`.
- Produces (from `scripts.street_test_label_tool`):
  - `StreetTestLabelStore(root: Path)` supporting `submit_review(image_id, expected_revision, decision)` and `submit_batch_review(items: list[dict])` (atomic batch confirmation for a 10-image page with per-record revision checking!).
  - `serve(root: Path, port: int = 8775)` (`GET /`, `/api/state`, `/api/record`, `/api/image`, `POST /api/decision`, `POST /api/batch_decision`; **HTTP 404 on `/api/suggestions`**) + `write_gallery(root: Path) -> Path`.

- [ ] **Step 1: Write failing unit tests in `tests/test_street_test_schema_and_tool.py`**

```python
import hashlib
import json
import threading
import unicodedata
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from PIL import Image
import pytest

from scripts.street_test.schema import (
    OCR_ALPHABET,
    audit_label_directory,
    normalize_plate_input,
    validate_street_test_object,
)
from scripts.prepare_street_test_queue import build_street_test_queue
from scripts.street_test_label_tool import StreetTestLabelStore, serve


def test_nfc_d_stroke_out_of_alphabet_and_lookalike_zero_plate_audit():
    assert normalize_plate_input(unicodedata.normalize("NFD", "60mđ-102.15")) == "60MĐ10215"
    assert len(OCR_ALPHABET) == 34 and "Đ" in OCR_ALPHABET

    base = {"object_id": "r1", "class_id": 0, "class_name": "plate", "bbox_xyxy": [10.0, 10.0, 90.0, 40.0],
            "annotation_origin": "human_review", "human_confirmed": True, "reviewer": "sang"}
    # Reject out_of_alphabet=True when all chars belong to 34-char OCR_ALPHABET
    with pytest.raises(ValueError, match="out_of_alphabet"):
        validate_street_test_object({**base, "readability": "readable", "out_of_alphabet": True,
                                     "ocr_eval_eligible": False, "plate_text": "60MĐ10215", "layout": "2_row"}, 200, 100)
    # Accept out_of_alphabet=True on special/foreign plate containing 'O'/'W'
    validate_street_test_object({**base, "readability": "readable", "out_of_alphabet": True,
                                 "ocr_eval_eligible": False, "plate_text": "80NN123OW", "layout": "1_row"}, 200, 100)


def test_ai_draft_cannot_self_confirm_and_batch_human_confirm_upgrades(tmp_path):
    root = tmp_path / "st"
    (root / "frames").mkdir(parents=True)
    frames = []
    for idx in (1, 2):
        p = root / "frames" / f"f{idx}.jpg"
        Image.new("RGB", (640, 360), (40 * idx, 40, 40)).save(p)
        frames.append({"image_id": f"f{idx}", "file": f"frames/f{idx}.jpg", "frame_index": idx,
                       "time_s": float(idx), "width": 640, "height": 360, "sharpness": 120.0,
                       "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    (root / "frames-manifest.json").write_text(json.dumps({
        "videos": [{"video": "yt_11111111111_seg1_0-10.mp4", "video_sha256": "a" * 64,
                    "group_id": "street_yt_11111111111", "frames": frames}],
        "total_frames": 2,
    }), encoding="utf-8")
    (root / "youtube-video-list.json").write_text(
        json.dumps({"videos": [{"video_id": "11111111111", "time_of_day": "Ban đêm", "location": "TP.HCM"}]}),
        encoding="utf-8",
    )
    build_street_test_queue(root)
    store = StreetTestLabelStore(root)

    # AI draft cannot mark complete
    with pytest.raises(ValueError, match="AI"):
        store.submit_review("f1", 0, {
            "reviewer": "ai_draft", "reviewer_kind": "ai", "status": "complete",
            "time_of_day": "night", "plates_checked": True, "has_lookalike_distractors": False, "objects": [],
        })

    # AI draft saves f1 (1 plate) and f2 (0-plate lookalike) as in_review, human_confirmed=False
    r1 = store.submit_review("f1", 0, {
        "reviewer": "ai_draft", "reviewer_kind": "ai", "status": "in_review",
        "time_of_day": "night", "plates_checked": True, "has_lookalike_distractors": False,
        "objects": [{"bbox_xyxy": [10, 10, 100, 50], "readability": "readable", "plate_text": "59a-123.45", "layout": "2_row"}],
    })
    r2 = store.submit_review("f2", 0, {
        "reviewer": "ai_draft", "reviewer_kind": "ai", "status": "in_review",
        "time_of_day": "night", "plates_checked": True, "has_lookalike_distractors": True,
        "note": "Bảng hiệu LED số điện thoại chữ nhật", "objects": [],
    })
    assert r1["objects"][0]["human_confirmed"] is False and r1["objects"][0]["annotation_origin"] == "AI_visual_review"
    assert audit_label_directory(root, expected_complete_images=2, min_complete_videos=1, min_lookalike_zero_plate_images=1)["passed"] is False

    # HTTP server: /api/suggestions must 404; /api/batch_decision upgrades page to human_confirmed=True
    httpd = serve(root, port=0)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        with pytest.raises(HTTPError) as exc404:
            urlopen(f"http://127.0.0.1:{port}/api/suggestions?id=f1")
        assert exc404.value.code == 404

        batch_body = json.dumps({
            "reviewer": "sang",
            "items": [
                {"image_id": "f1", "expected_revision": r1["revision"], "decision": {
                    "status": "complete", "time_of_day": "night", "plates_checked": True,
                    "has_lookalike_distractors": False, "objects": r1["objects"], "note": ""}},
                {"image_id": "f2", "expected_revision": r2["revision"], "decision": {
                    "status": "complete", "time_of_day": "night", "plates_checked": True,
                    "has_lookalike_distractors": True, "objects": [], "note": r2["note"]}},
            ],
        }).encode("utf-8")
        resp = json.loads(urlopen(Request(f"http://127.0.0.1:{port}/api/batch_decision", data=batch_body,
                                          headers={"Content-Type": "application/json"})).read().decode("utf-8"))
        assert resp["ok"] is True and len(resp["records"]) == 2
        assert resp["records"][0]["objects"][0]["human_confirmed"] is True
        assert resp["records"][0]["objects"][0]["source_origin"] == "AI_visual_review"
    finally:
        httpd.shutdown()
        httpd.server_close()

    audit = audit_label_directory(root, expected_complete_images=2, min_complete_videos=1, min_lookalike_zero_plate_images=1)
    assert audit["passed"] is True and audit["lookalike_zero_plate_images"] == 1
```

- [ ] **Step 2: Run pytest to verify failure**

Run: `python -m pytest --basetemp=".tmp/pytest-street-test" tests/test_street_test_schema_and_tool.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'scripts.street_test.schema'`)

- [ ] **Step 3: Implement `schema.py`, `prepare_street_test_queue.py`, `street_test_label_tool.py`, `street_test_label_tool.html`, and `audit_street_test_labels.py`**

Implement the 15-page (`10` images/page) fast-scroll review UI + inline `4×` crop cards + `100%–800%` pixel-crisp Canvas modal editor for adding/adjusting boxes + batch page confirm button + `--gallery` HTML exporter + convenience launcher `MO-TRANG-DUYET-15-TRANG.cmd`.

- [ ] **Step 4: Run pytest to verify green**

Run: `python -m pytest --basetemp=".tmp/pytest-street-test" tests/test_street_test_schema_and_tool.py -v`
Expected: PASS (`0` failures)

---

### Task 4: Step 3A AI Visual Pre-Drafting (150 Frames, Blind to Models) & `[HUMAN GATE 3]` 15-Page User Scroll Confirmation

**Files:**
- Runtime records: `D:\TLCN\street-test-independent-202612-v001\records\*.json` (`150` files)

- [ ] **Step 1: Initialize queue and visually pre-draft all `150` frames (`reviewer_kind = "ai"`, `human_confirmed = false`, zero calls to `D6`/`T4`)**

Inspect every raw frame directly (`read_file` / zoomed visual grid strips without running any detector or OCR checkpoint), draft every visible physical license plate bbox + `readability` + `plate_text` + `layout` + `time_of_day`, and annotate look-alike `0`-plate frames with `has_lookalike_distractors = True` and descriptive `note`. Verify all `150` records are `"in_review"` with `0` schema errors.

- [ ] **Step 2: Launch `http://127.0.0.1:8775` (`15` pages × `10` images) and `[HUMAN GATE 3]` STOP for user visual confirmation**

Start the local web server as a background daemon (`http://127.0.0.1:8775`), inform the user how to scroll through the 15 pages (~5–7 minutes, editing any box/string if needed and clicking the page confirm button), and **STOP until the user confirms completion**.

- [ ] **Step 3: After user confirms all 15 pages, export `gallery.html` and run `audit_street_test_labels.py`**

Run:
1. `python -X utf8 scripts/street_test_label_tool.py --root "D:\TLCN\street-test-independent-202612-v001" --gallery`
2. `python -X utf8 scripts/audit_street_test_labels.py --root "D:\TLCN\street-test-independent-202612-v001"`

Expected (`verification-before-completion`): `"passed": true`, `complete_images == 150`, `pending == 0`, `in_review == 0`, `100%` `human_confirmed == true`, `lookalike_zero_plate_images >= 20`, `0` overlapping duplicate boxes (`IoU >= 0.80`).

---

## Phase 4 — Dev `tiled640` Benchmark, Sealing, Pre-registration & Pre-Unlock Audits

### Task 5: Separate Dev-Tier `tiled640` Benchmark on Old 162 Street-Eval Set & Confirmatory Stats Core (TDD)

**Files:**
- Create: `scripts/street_test/stats_core.py`
- Test: `tests/test_street_test_stats_core.py`
- Dev-tier output (old 162 set only): `artifacts/street-eval-results/m1-app-with-tiled-<UTC>.json`

**Interfaces:**
- Produces (from `scripts.street_test.stats_core`):
  - `SEED = 20261110`, `N_BOOT = 2000`
  - `match_detections_all_gt(preds: list[tuple[list[float], float]], gt_objects: list[dict], iou_thr: float = 0.50) -> dict`
  - `score_profile_det_and_e2e(records: list[dict], det_by_image: dict[str, dict], ocr_by_crop: dict[str, dict] | None = None) -> dict` — matches predictions 1-to-1 against **all** physical GT boxes first; computes overall `150`-image Detection metrics, separate `traffic_with_plates` vs `lookalike_zero_plate` (`fp`, `fp_per_image`, `images_with_fp`, `spurious_fp_to_ocr`), and (when `ocr_by_crop` is provided) `e2e_exact`, `corpus_cer`, `macro_cer`, and latency (`det_ms`, `ocr_ms`, `total_ms`) on `ocr_eval_eligible` GT plates, aggregated both globally and per video cluster.
  - `exact_perm_wilcoxon_p(nonzero_diffs: np.ndarray, max_k: int = 22, chunk_bits: int = 16) -> float | None`
  - `paired_wilcoxon_and_sign_v2(b_vals: list[float], a_vals: list[float], tol: float = 1e-12) -> dict` — rounds `nz = np.round(nz, 12)` before rank/tie check.
  - `cluster_bootstrap_single_and_diff(...) -> dict` — 2,000-resample video-cluster bootstrap (`seed = 20261110`) for single-profile 95% CIs (including hard-negative `FP/ảnh` CI) and paired profile differences (`standard1280 vs standard640`, `tiled640 vs standard640`, `tiled640 vs standard1280`).
  - `holm_adjust(p_values: list[float]) -> list[float]`

- [ ] **Step 1: Write failing unit tests in `tests/test_street_test_stats_core.py`**

```python
import math
import numpy as np
import pytest

from scripts.street_test.stats_core import (
    cluster_bootstrap_single_and_diff,
    exact_perm_wilcoxon_p,
    holm_adjust,
    paired_wilcoxon_and_sign_v2,
    score_profile_det_and_e2e,
)


def test_e2e_matching_all_gt_and_hard_negative_lookalike_fp_breakdown():
    recs = [
        # img1: traffic frame with 1 unreadable plate [0,0,100,40] and 1 adjacent readable plate [30,0,130,40]
        {
            "image_id": "img1", "group_id": "v1", "time_of_day": "day", "has_lookalike_distractors": False,
            "objects": [
                {"object_id": "r1", "class_id": 0, "bbox_xyxy": [0, 0, 100, 40],
                 "readability": "unreadable", "out_of_alphabet": False, "ocr_eval_eligible": False, "plate_text": "", "layout": "unknown"},
                {"object_id": "r2", "class_id": 0, "bbox_xyxy": [30, 0, 130, 40],
                 "readability": "readable", "out_of_alphabet": False, "ocr_eval_eligible": True, "plate_text": "59A12345", "layout": "2_row"},
            ],
        },
        # img2: 0-plate hard-negative look-alike frame where detector fires 2 false boxes on shop signs
        {
            "image_id": "img2", "group_id": "v2", "time_of_day": "night", "has_lookalike_distractors": True,
            "objects": [],
        },
    ]
    det = {
        "img1": {"latency_ms": 100.0, "detections": [{"box_clipped_xyxy": [2, 0, 102, 40], "confidence": 0.9, "crop_path": "c0"}]},
        "img2": {"latency_ms": 110.0, "detections": [
            {"box_clipped_xyxy": [10, 10, 80, 40], "confidence": 0.6, "crop_path": "c1"},
            {"box_clipped_xyxy": [200, 50, 270, 80], "confidence": 0.4, "crop_path": "c2"},
        ]},
    }
    ocr = {
        "c0": {"transcript": "59A12345", "score": 0.99, "per_crop_ms": 50.0, "repack_status": "fallback_original"},
        "c1": {"transcript": "09091234", "score": 0.81, "per_crop_ms": 50.0, "repack_status": "fallback_original"},
        "c2": {"transcript": "123A4567", "score": 0.75, "per_crop_ms": 50.0, "repack_status": "fallback_original"},
    }
    res = score_profile_det_and_e2e(recs, det, ocr)
    assert res["totals"]["tp_all"] == 1 and res["totals"]["fp"] == 2
    assert res["totals"]["e2e_exact"] == 0  # c0 matched unreadable r1, NOT readable r2
    assert res["lookalike_zero_plate"]["images"] == 1
    assert res["lookalike_zero_plate"]["fp"] == 2 and res["lookalike_zero_plate"]["images_with_fp"] == 1


def test_wilcoxon_rational_tie_rounding_k20_and_zero_gt_lookalike_videos():
    a = [0.0, 4.0 / 18.0] + [0.5] * 18
    b = [2.0 / 9.0, 2.0 / 18.0] + [0.5] * 18
    assert paired_wilcoxon_and_sign_v2(b, a)["primary_p"] == pytest.approx(1.0)

    diffs_20 = np.array([-0.1 * (i + 1) for i in range(19)] + [0.05], dtype=float)
    p20 = exact_perm_wilcoxon_p(diffs_20, max_k=22)
    assert p20 is not None and 0.0 < p20 < 0.001 and math.isfinite(p20)
    assert holm_adjust([0.01, 0.04, 0.20]) == pytest.approx([0.03, 0.08, 0.20])

    # 20 videos where 2 videos are dedicated 0-plate lookalike storefront videos (all_gt == 0, eligible_gt == 0)
    vids = [f"v{i:02d}" for i in range(20)]
    p640 = {v: {"images": 7, "tp_all": (0 if i < 2 else 4), "fp": 2, "fn_all": (0 if i < 2 else 6),
                "eligible_gt": (0 if i < 2 else 5), "e2e_exact": (0 if i < 2 else 2),
                "edit_sum": (0 if i < 2 else 16), "gt_char_sum": (0 if i < 2 else 40),
                "macro_cer_sum": (0.0 if i < 2 else 2.0), "lookalike_images": (7 if i < 2 else 0),
                "lookalike_fp": (2 if i < 2 else 0)} for i, v in enumerate(vids)}
    p1280 = {v: {**p640[v], "tp_all": (0 if i < 2 else 8), "fp": 1, "fn_all": (0 if i < 2 else 2),
                 "e2e_exact": (0 if i < 2 else 4), "edit_sum": (0 if i < 2 else 6),
                 "macro_cer_sum": (0.0 if i < 2 else 0.75), "lookalike_fp": (1 if i < 2 else 0)}
             for i, v in enumerate(vids)}
    out = cluster_bootstrap_single_and_diff(vids, p640, p1280)
    assert out["n_clusters_all"] == 20 and out["n_clusters_gt_pos"] == 18
    assert all(math.isfinite(x) for x in out["diff_b_minus_a"]["delta_e2e_exact_ci95"])
```

- [ ] **Step 2: Run pytest to verify failure, implement `scripts/street_test/stats_core.py`, and verify green**

Run: `python -m pytest --basetemp=".tmp/pytest-street-test" tests/test_street_test_stats_core.py -v`
Expected: FAIL before implementation -> PASS (`0` failures) after implementation.

- [ ] **Step 3: Run separate dev-tier `tiled640` benchmark on old 162 street-eval images**

Run: `D:\app\.venv-detection\Scripts\python.exe -X utf8 scripts\benchmark_app_profiles_street.py --profiles standard640 standard960 standard1280 tiled640 --tag m1-app-with-tiled`
Expected (`verification-before-completion`): Exit `0`; `standard640/960/1280` match Table 4.12 (`chuong-4.md:L270-275`), and `tiled640` dev metrics + CPU latency are saved to `artifacts/street-eval-results/`.

---

### Task 6: Cryptographic Sealing (`seal.json`), `preregistration.json` & One-Shot `D6` / `D6 + T4` Runner (TDD)

**Files:**
- Create: `scripts/seal_street_test.py`
- Create: `scripts/run_street_confirmatory_test.py`
- Test: `tests/test_street_confirmatory_runner.py`

**Interfaces:**
- Produces (from `scripts.seal_street_test`):
  - `create_street_test_seal(root: Path, expected_complete_images: int = 150, min_complete_videos: int = 18, min_lookalike_zero_plate_images: int = 20) -> dict`
  - `verify_street_test_seal(root: Path) -> dict`
- Produces (from `scripts.run_street_confirmatory_test`):
  - `build_preregistration_payload(seal: dict, checkpoints: dict[str, dict]) -> dict` — pins only `D6` (`cdc80f9f…`) and `T4` (`873e62db…`), Tầng 1 primary interval estimation (`D6` Ultralytics `640/1280` + 4 app profiles & `D6 + T4` across 4 app profiles + look-alike hard-negative `FP` metrics), Tầng 2 Holm ($m = 3$) paired profile Wilcoxon comparisons (`standard1280 vs standard640`, `tiled640 vs standard640`, `tiled640 vs standard1280`), and Tầng 3 breakdowns + GT-crop `T4` diagnostic.
  - `run_confirmatory_suite(root: Path, out_root: Path, access_log: Path, confirm_final: bool, recompute_dir: Path | None = None, backend=None, checkpoints: dict[str, dict] | None = None) -> Path`

- [ ] **Step 1: Write failing unit tests in `tests/test_street_confirmatory_runner.py` (testing missing flag refusal, SHA-256 verification on dummy `D6`/`T4` checkpoints, `TEST_ALREADY_UNLOCKED` refusal on second run, and `--recompute-only` bit-identical parity with `backend=None`)**

- [ ] **Step 2: Run pytest to verify failure, implement `seal_street_test.py` and `run_street_confirmatory_test.py`, and verify all test suites pass**

Run: `python -m pytest --basetemp=".tmp/pytest-street-test" tests/test_street_test_leak_guard.py tests/test_street_test_schema_and_tool.py tests/test_street_test_stats_core.py tests/test_street_confirmatory_runner.py tests/test_street_eval.py -v`
Expected: PASS (`0` failures)

---

### Task 7: Seal 150-Image Test Set, Run Independent `code-review-and-quality` + `scientific-thinking-scholar-evaluation`, and Pause at Gate 4

- [ ] **Step 1: Create `seal.json` and `preregistration-preview.json` (zero test inference)**

Run:
1. `python -X utf8 scripts/seal_street_test.py --root "D:\TLCN\street-test-independent-202612-v001"`
2. `python -X utf8 scripts/run_street_confirmatory_test.py --root "D:\TLCN\street-test-independent-202612-v001" --write-preregistration-preview`

- [ ] **Step 2: Independent reviewer runs `code-review-and-quality` on all scripts & tests and `scientific-thinking-scholar-evaluation` on `preregistration-preview.json`**

Fix any defect via TDD before unlocking.

- [ ] **Step 3: Run full `verification-before-completion` checks and `[HUMAN GATE 4]` STOP for user's explicit one-shot unlock command**

---

## Phase 5 — One-Shot CPU Execution (`D6` & `D6 + T4`) & Experiment Logging

### Task 8: Run Confirmatory Evaluation ONCE on CPU, Verify Determinism & Log to Colab Experiment Journal

- [ ] **Step 1: Execute one-shot CPU evaluation**

Run: `D:\app\.venv-detection\Scripts\python.exe -X utf8 scripts\run_street_confirmatory_test.py --root "D:\TLCN\street-test-independent-202612-v001" --i-understand-street-test-is-final`

- [ ] **Step 2: Run `verification-before-completion` (`--recompute-only` `0.00e+00` diff, `0 NaN/Inf`, `seal.json` intact, historical `holdout_access.jsonl` [3 lines] and `ocr_holdout_access.jsonl` [2 lines] untouched)**

- [ ] **Step 3: Log experiment to `docs/nhat-ky-thuc-nghiem-colab.md` and `[HUMAN GATE 5]` STOP**

---

## Phase 6 — Thesis Update (Execute ONLY If Explicitly Requested by User After Phase 5)

### Task 9: Academic Thesis Integration (`chuong-4-v14.docx` & `cuon-hoan-chinh-v7.docx`)

- [ ] **Step 1: Apply `scientific-thinking-scholar-evaluation` + `avoid-ai-writing` + `docs/tieu-luan/quy-tac-viet-bao-cao.md` (with separate Author vs Independent Verifier under `/swarm`), run `python -m pytest --basetemp=".tmp/pytest-street-test" tests/test_thesis_math.py -v`, build `chuong-4-v14.docx` and `cuon-hoan-chinh-v7.docx` (no overwrite, no PDF unless asked), verify `.docx` XML, and log in `docs/tieu-luan/nhat-ky-viet-bao-cao.md`.**
