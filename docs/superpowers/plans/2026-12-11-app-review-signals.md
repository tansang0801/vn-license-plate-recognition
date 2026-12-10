# App Review Signals, Color Overlay & Per-Character OCR Scores Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace single-color boxes and ambiguous raw model scores in `D:\app` with multi-signal review levels (`standard`, `warning`, `high_risk`), per-character OCR probabilities, explicit overconfident alerts, and honest UI labels without altering model inference.

**Architecture:** Extract per-character softmax probabilities in `OCRWorker`, evaluate all review signals in a standalone pure-Python module `core/review_signals.py`, integrate assessment + color-coded overlay + extended CSV/JSON export in `pipeline/service.py` and `core/artifacts.py`, and render legend, overconfident banners, honest table headers, and per-character chips in `app.py`.

**Tech Stack:** Python 3.11 (`D:\app\.venv-ui`, `.venv-ocr`, `.venv-detection`), Streamlit 1.55, Pillow (`PIL.ImageDraw`), NumPy, PyTorch (OCR worker only), pytest.

**Spec:** [docs/superpowers/specs/2026-12-11-app-review-signals-design.md](../specs/2026-12-11-app-review-signals-design.md)

## Global Constraints

- **No model/data mutation:** Never modify `D:\app\vendor\`, checkpoints (`models/*/best.pt`), `D:\app\app_config.json`, preprocessing (`letterbox`, `NMS`, `DBSCAN repack`, `PARSeq decode`), or raw datasets; never touch locked test sets.
- **Preserve raw predictions:** `box_xyxy`, `detection_conf`, `ocr_transcript`, and `ocr_score` remain unmodified; never auto-correct `ocr_transcript` even on format warnings.
- **Backwards compatibility:** Keep column name `"Biển số"` in `app.py` dataframe (`test_ui.py`), keep `"score"` in `ocr_worker.py`, keep all existing CSV columns in `core/artifacts.py`, and keep existing `pytest` suites green (`test_source_pin.py`, `test_ocr_m2_checkpoint.py`, `test_pipeline_service.py`, `test_ui.py`).
- **Backups before UI/service edits:** Copy `D:\app\pipeline\service.py` → `service.py.bak-20261211` and `D:\app\app.py` → `app.py.bak-20261211` before editing (note: `D:\app` is not a git repo; only `d:\ChatGPT\TLCN-KLTN` is a git repo).
- **Windows pytest temp dir:** Run pytest with `-o cache_dir=...` / `--basetemp=D:\app\outputs\pytest-review-signals` if default Windows temp hits permissions, using `D:\app\.venv-ui\Scripts\python.exe` (UI/core/service) and `D:\app\.venv-ocr\Scripts\python.exe` (torch OCR worker tests).

## Review Focus

1. **Label pill clipping on image borders:** When a detected box touches the top (`y1 < label_h`) or right edge (`x1` near `W`), `overlay_image()` must clamp the pill inside `[0, W] × [0, H]` rather than drawing off-canvas. → Pinned in Task 3 (`test_overlay_clamps_label_inside_frame_and_uses_review_colors`).
2. **Mismatched or missing `ocr_char_scores` + Unicode `Đ` / HTML escaping:** If `ocr_char_scores` is `None`, empty, or length-mismatched with `ocr_transcript` (including `"30Đ12345"` or unexpected `<`/`>` chars), neither `assess_plate_review()` nor `render_char_scores_html()` may raise `IndexError` or emit unescaped HTML. → Pinned in Task 1 (`test_mismatched_char_scores_and_unicode_safe`).
3. **Legacy `last_batch` in Streamlit session state & OCR error records:** Rendering a pre-upgrade `batch` dict missing `review_level`/`ocr_char_scores`/`overconfident_alert`, or a partial/error batch (`ocr_status="error"`/`"missing"`), must render without `KeyError` and flag OCR failure as `high_risk`. → Pinned in Task 1 (`test_ocr_error_or_missing_is_high_risk_not_overconfident`) and Task 4 (`test_ui_handles_legacy_batch_and_overconfident_banner`).
4. **Tight crop preservation in `ocr` mode:** With `mode="ocr"` (`box_xyxy=None`, `box_clipped_xyxy=None`, `crop_xyxy=[0, 0, W, H]`), `overlay_image()` must not draw boxes or text over the crop pixels, while `assess_plate_review()` still evaluates `crop_wh=[W, H]` and all OCR rules. → Pinned in Task 1 (`test_mode_scoping_detection_vs_ocr`) and Task 3 (`test_ocr_mode_overlay_preserves_crop_pixels`).
5. **Exact threshold boundaries & zero-falsy traps:** `det_conf=0.0` or `ocr_min_char_score=0.0` must trigger `high_risk` (never treated as missing via truthiness); exact boundaries `w=30` → `warning`, `w=60` → `standard`, `min_char=0.60` → `warning`, `min_char=0.85` → `standard`, `det_conf=0.40` → `warning`, `det_conf=0.65` → `standard`; standalone `ocr_worker_stale` must NOT trigger `overconfident_alert`. → Pinned in Task 1 (`test_exact_boundaries_zero_values_and_stale_worker`).

---

### Task 1: Review Signals Pure-Python Engine

**Files:**
- Create: `D:\app\core\review_signals.py`
- Test: `D:\app\tests\test_review_signals.py`

**Interfaces:**
- Consumes: Plate record dict keys (`crop_xyxy`, `detection_conf`, `ocr_status`, `ocr_transcript`, `ocr_score`, `ocr_char_scores`, `ocr_min_char_score`, `eos_found`, `ocr_repack_status`, `ocr_repack_reason`) and `mode: str` (`"detection" | "ocr" | "pipeline"`).
- Produces (exported from `core.review_signals`):
  - `REVIEW_STYLES: dict[str, dict[str, str]]` — maps `"standard"`, `"warning"`, `"high_risk"` to `{"label": ..., "color": ..., "prefix": ..., "badge": ...}` (`#0284C7`, `#D97706` `[?]`, `#DC2626` `[!]`).
  - `SYSTEM_ONLY_FLAGS: frozenset[str]` — `frozenset({"ocr_worker_stale", "ocr_not_success"})`.
  - `classify_vn_plate_format(transcript: str | None) -> str` — returns `"not_applicable" | "empty" | "invalid_length" | "common_vn" | "uncommon_format"`.
  - `char_confidence_bucket(prob: float | None) -> str` — returns `"low" | "medium" | "high" | "unknown"` (`<0.60`, `0.60–<0.85`, `>=0.85`, `None`).
  - `render_char_scores_html(transcript: str | None, char_scores: list[float] | None) -> str` — pure-Python HTML builder (using `html.escape`) producing `.char-strip` / `.char-chip` spans colored by `char_confidence_bucket`, showing `"—"` when a character's score is missing (avoids importing Streamlit `app.py` in unit tests).
  - `assess_plate_review(record: dict, mode: str) -> dict` — pure function (does not mutate `record`) returning:
    `crop_wh: list[int]`, `format_status: str`, `ocr_weakest_char: str | None`, `ocr_weakest_index: int | None`, `review_level: str`, `review_label: str`, `review_flags: list[str]`, `review_reasons: list[str]`, `overconfident_alert: bool`, `overconfident_message: str | None`.

- [ ] **Step 1: Write failing unit tests in `D:\app\tests\test_review_signals.py`**

```python
import pytest
from core.review_signals import (
    REVIEW_STYLES,
    assess_plate_review,
    char_confidence_bucket,
    classify_vn_plate_format,
    render_char_scores_html,
)


@pytest.mark.parametrize("text,expected", [
    (None, "not_applicable"),
    ("", "empty"),
    ("37D02799", "common_vn"),
    ("59C149684", "common_vn"),
    ("60MĐ102150", "common_vn"),
    ("30Đ12345", "common_vn"),
    ("KT6389", "common_vn"),
    ("15636NN401", "common_vn"),
    ("29B1407352", "uncommon_format"),
    ("72070KB", "uncommon_format"),
    ("36A05", "invalid_length"),
    ("36A12345678", "invalid_length"),
])
def test_classify_vn_plate_format(text, expected):
    assert classify_vn_plate_format(text) == expected


def test_standard_pipeline_plate_has_no_flags_and_no_overconfident_alert():
    rec = {
        "crop_xyxy": [10, 10, 110, 40],  # 100x30
        "detection_conf": 0.88,
        "ocr_status": "success",
        "ocr_transcript": "36A43746",
        "ocr_score": 0.99,
        "ocr_char_scores": [0.99] * 8,
        "ocr_min_char_score": 0.99,
        "eos_found": True,
        "ocr_repack_status": "fallback_original",
        "ocr_repack_reason": "single_row_layout",
    }
    out = assess_plate_review(rec, "pipeline")
    assert out["crop_wh"] == [100, 30]
    assert out["format_status"] == "common_vn"
    assert out["review_level"] == "standard"
    assert out["review_label"] == REVIEW_STYLES["standard"]["label"]
    assert out["review_flags"] == []
    assert out["review_reasons"] == []
    assert out["overconfident_alert"] is False
    assert out["overconfident_message"] is None
    assert out["ocr_weakest_char"] == "3"
    assert out["ocr_weakest_index"] == 0


def test_overconfident_high_risk_on_tiny_crop_and_weak_char():
    rec = {
        "crop_xyxy": [0, 0, 26, 20],  # w=26 < 30, h/w=0.77
        "detection_conf": 0.86,
        "ocr_status": "success",
        "ocr_transcript": "79N185951",
        "ocr_score": 0.95,
        "ocr_char_scores": [0.99, 0.99, 0.54, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99],
        "ocr_min_char_score": 0.54,
        "eos_found": True,
        "ocr_repack_status": "fallback_original",
        "ocr_repack_reason": "invalid_strip_geometry",
    }
    out = assess_plate_review(rec, "pipeline")
    assert out["review_level"] == "high_risk"
    assert {"crop_very_small", "ocr_char_very_weak", "repack_fallback_two_row"} <= set(out["review_flags"])
    assert out["ocr_weakest_char"] == "N"
    assert out["ocr_weakest_index"] == 2
    assert out["overconfident_alert"] is True
    assert "0.95" in out["overconfident_message"] or "0,95" in out["overconfident_message"]


def test_mode_scoping_detection_vs_ocr():
    det_rec = {
        "crop_xyxy": [0, 0, 80, 30],
        "detection_conf": 0.90,
        "ocr_status": "not_requested",
        "ocr_transcript": None,
        "ocr_score": None,
    }
    det_out = assess_plate_review(det_rec, "detection")
    assert det_out["review_level"] == "standard"
    assert det_out["format_status"] == "not_applicable"

    ocr_rec = {
        "crop_xyxy": [0, 0, 40, 25],  # 40x25 -> warning (30<=w<60) + h/w=0.625
        "detection_conf": None,
        "ocr_status": "success",
        "ocr_transcript": "KT6389",
        "ocr_score": 0.96,
        "ocr_char_scores": [0.96] * 6,
        "ocr_min_char_score": 0.96,
        "eos_found": True,
        "ocr_repack_status": "repacked_two_row",
        "ocr_repack_reason": "ok_two_row",
    }
    ocr_out = assess_plate_review(ocr_rec, "ocr")
    assert ocr_out["review_level"] == "warning"
    assert ocr_out["review_flags"] == ["crop_medium_small"]
    assert ocr_out["overconfident_alert"] is True


def test_ocr_error_or_missing_is_high_risk_not_overconfident():
    rec = {
        "crop_xyxy": [0, 0, 100, 40],
        "detection_conf": 0.91,
        "ocr_status": "error",
        "ocr_transcript": None,
        "ocr_score": None,
    }
    out = assess_plate_review(rec, "pipeline")
    assert out["review_level"] == "high_risk"
    assert out["review_flags"] == ["ocr_not_success"]
    assert out["overconfident_alert"] is False


def test_exact_boundaries_zero_values_and_stale_worker():
    # Exact boundary w=30 -> warning; min_char=0.60 -> warning; det_conf=0.40 -> warning
    b1 = assess_plate_review({
        "crop_xyxy": [0, 0, 30, 10], "detection_conf": 0.40, "ocr_status": "success",
        "ocr_transcript": "36A43746", "ocr_score": 0.80,
        "ocr_char_scores": [0.60] + [0.90] * 7, "ocr_min_char_score": 0.60, "eos_found": True,
    }, "pipeline")
    assert b1["review_level"] == "warning"
    assert set(b1["review_flags"]) == {"crop_medium_small", "det_conf_moderate", "ocr_char_moderate"}

    # Exact boundary w=60, det_conf=0.65, min_char=0.85 -> standard
    b2 = assess_plate_review({
        "crop_xyxy": [0, 0, 60, 20], "detection_conf": 0.65, "ocr_status": "success",
        "ocr_transcript": "36A43746", "ocr_score": 0.88,
        "ocr_char_scores": [0.85] + [0.90] * 7, "ocr_min_char_score": 0.85, "eos_found": True,
    }, "pipeline")
    assert b2["review_level"] == "standard"

    # Zero confidence (falsy 0.0) must trigger high_risk, not be skipped
    z = assess_plate_review({
        "crop_xyxy": [0, 0, 80, 30], "detection_conf": 0.0, "ocr_status": "success",
        "ocr_transcript": "36A43746", "ocr_score": 0.0,
        "ocr_char_scores": [0.0] * 8, "ocr_min_char_score": 0.0, "eos_found": True,
    }, "pipeline")
    assert z["review_level"] == "high_risk"
    assert {"det_conf_very_low", "ocr_char_very_weak"} <= set(z["review_flags"])

    # Standalone ocr_worker_stale must NOT trigger overconfident_alert
    stale = assess_plate_review({
        "crop_xyxy": [0, 0, 100, 40], "detection_conf": 0.92, "ocr_status": "success",
        "ocr_transcript": "36A43746", "ocr_score": 0.98,
        "ocr_char_scores": None, "ocr_min_char_score": None, "eos_found": True,
    }, "pipeline")
    assert stale["review_level"] == "warning"
    assert stale["review_flags"] == ["ocr_worker_stale"]
    assert stale["overconfident_alert"] is False


def test_mismatched_char_scores_and_unicode_safe():
    rec = {
        "crop_xyxy": [0, 0, 90, 30], "detection_conf": 0.85, "ocr_status": "success",
        "ocr_transcript": "30Đ12345", "ocr_score": 0.92,
        "ocr_char_scores": [0.99, 0.55],  # shorter than transcript
        "ocr_min_char_score": None, "eos_found": True,
    }
    out = assess_plate_review(rec, "pipeline")
    assert out["review_level"] == "high_risk"
    assert out["ocr_weakest_char"] == "0"
    assert out["ocr_weakest_index"] == 1
    assert char_confidence_bucket(0.55) == "low"
    assert char_confidence_bucket(0.60) == "medium"
    assert char_confidence_bucket(0.85) == "high"
    assert char_confidence_bucket(None) == "unknown"

    html_str = render_char_scores_html("30Đ<1>", [0.99, 0.72, 0.51])
    assert "&lt;" in html_str and "<1>" not in html_str
    assert "Đ" in html_str and "0.51" in html_str and "—" in html_str
    assert render_char_scores_html("", []) == ""
    assert "3" in render_char_scores_html("36A43746", None)


def test_empty_transcript_and_missing_eos_trigger_high_risk():
    empty = assess_plate_review({
        "crop_xyxy": [0, 0, 90, 30], "detection_conf": 0.90, "ocr_status": "success",
        "ocr_transcript": "", "ocr_score": None, "ocr_char_scores": [],
        "ocr_min_char_score": None, "eos_found": True,
    }, "pipeline")
    assert empty["review_level"] == "high_risk"
    assert "ocr_empty" in empty["review_flags"]
    assert empty["format_status"] == "empty"

    no_eos = assess_plate_review({
        "crop_xyxy": [0, 0, 90, 30], "detection_conf": 0.90, "ocr_status": "success",
        "ocr_transcript": "36A43746", "ocr_score": 0.95, "ocr_char_scores": [0.95] * 8,
        "ocr_min_char_score": 0.95, "eos_found": False,
    }, "pipeline")
    assert no_eos["review_level"] == "high_risk"
    assert "ocr_no_eos" in no_eos["review_flags"]
    assert no_eos["overconfident_alert"] is True


def test_repack_fallback_single_row_vs_two_row_aspect_ratio():
    # single_row_layout at h/w=0.48 (<0.55) -> NOT flagged
    r1 = assess_plate_review({
        "crop_xyxy": [0, 0, 100, 48], "detection_conf": 0.85, "ocr_status": "success",
        "ocr_transcript": "36A43746", "ocr_score": 0.96,
        "ocr_char_scores": [0.96] * 8, "ocr_min_char_score": 0.96, "eos_found": True,
        "ocr_repack_status": "fallback_original", "ocr_repack_reason": "single_row_layout",
    }, "pipeline")
    assert "repack_fallback_two_row" not in r1["review_flags"]

    # single_row_layout at h/w=0.58 (>=0.55) -> flagged warning
    r2 = assess_plate_review({
        "crop_xyxy": [0, 0, 100, 58], "detection_conf": 0.85, "ocr_status": "success",
        "ocr_transcript": "36A43746", "ocr_score": 0.96,
        "ocr_char_scores": [0.96] * 8, "ocr_min_char_score": 0.96, "eos_found": True,
        "ocr_repack_status": "fallback_original", "ocr_repack_reason": "single_row_layout",
    }, "pipeline")
    assert "repack_fallback_two_row" in r2["review_flags"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `D:\app\.venv-ui\Scripts\python.exe -m pytest D:\app\tests\test_review_signals.py -v --basetemp=D:\app\outputs\pytest-review-signals`
Expected: FAIL with `ModuleNotFoundError: No module named 'core.review_signals'`.

- [ ] **Step 3: Implement `D:\app\core\review_signals.py`**

Implement `REVIEW_STYLES`, `SYSTEM_ONLY_FLAGS`, `classify_vn_plate_format(transcript)`, `char_confidence_bucket(prob)`, `render_char_scores_html(transcript, char_scores)`, and `assess_plate_review(record, mode)` matching every exact color, regex, threshold, mode scope, weakest-char selection (leftmost tie-break, safe when `char_scores` length differs from `transcript`), `crop_w > 0` guard for `h/w`, `is not None` checks (never truthy checks for `0.0`), Vietnamese reason messages with validation statistics for `< 30 px` (`36,3%`) and `30–59 px`, and `overconfident_alert` / `overconfident_message` (strictly requiring `substantive_flags` non-empty).

- [ ] **Step 4: Run tests to verify they pass**

Run: `D:\app\.venv-ui\Scripts\python.exe -m pytest D:\app\tests\test_review_signals.py -v --basetemp=D:\app\outputs\pytest-review-signals`
Expected: All tests in `test_review_signals.py` PASS.

---

### Task 2: Per-Character OCR Probabilities in `OCRWorker`

**Files:**
- Modify: `D:\app\workers\ocr_worker.py:42-51,89-95`
- Test: `D:\app\tests\test_ocr_worker_scores.py`

**Interfaces:**
- Consumes: Existing `OCRWorker` (`workers/ocr_worker.py`) and `PlateTokenizer` (`core/tokenizer.py`).
- Produces: Each item in `OCRWorker.handle_predict(...)["items"]` retains all existing keys (`transcript`, `score`, `eos_found`, `batch_forward_ms`, `status`, `repack_*`) and adds:
  - `"char_scores": list[float]` — length equals `len(transcript)`, each rounded to 4 decimals (`[]` when `transcript == ""`).
  - `"min_char_score": float | None` — `min(char_scores)` when non-empty else `None`.

- [ ] **Step 1: Write failing unit tests in `D:\app\tests\test_ocr_worker_scores.py`**

```python
import numpy as np
import torch
from core.tokenizer import PlateTokenizer
from workers.ocr_worker import OCRWorker


class StubModel:
    def __init__(self, logits_tensor):
        self._logits = logits_tensor

    def __call__(self, tokenizer, inp):
        return self._logits[: inp.shape[0]]


def _make_logits(tokenizer, text, per_char_peaks, include_eos=True):
    # Shape: [1, max_len+1, num_classes]
    t_steps = tokenizer.max_label_length + 1
    logits = torch.full((1, t_steps, tokenizer.num_classes), -10.0)
    for idx, (ch, peak_logit) in enumerate(zip(text, per_char_peaks)):
        logits[0, idx, tokenizer._stoi[ch]] = peak_logit
        # Put a competing logit at 0.0 to control softmax cleanly
        other = 1 if tokenizer._stoi[ch] != 1 else 2
        logits[0, idx, other] = 0.0
    if include_eos:
        logits[0, len(text), tokenizer.eos_id] = 10.0
    return logits


def test_ocr_worker_returns_per_char_and_min_scores(tmp_path):
    tok = PlateTokenizer()
    worker = OCRWorker(tmp_path / "dummy.pt", "cpu")
    worker.torch = torch
    worker.device = torch.device("cpu")
    worker.tokenizer = tok
    worker.repack_config = None
    # Make 'Đ' weaker than surrounding characters
    worker.model = StubModel(_make_logits(tok, "30Đ12345", [6.0, 6.0, 0.2, 6.0, 6.0, 6.0, 6.0, 6.0]))

    crop = np.full((32, 96, 3), 200, dtype=np.uint8)
    path = tmp_path / "crop.npy"
    np.save(path, crop, allow_pickle=False)

    resp = worker.handle_predict({"rgb_paths": [str(path)]})
    item = resp["items"][0]
    assert item["transcript"] == "30Đ12345"
    assert item["eos_found"] is True
    assert len(item["char_scores"]) == 8
    assert item["min_char_score"] == min(item["char_scores"])
    assert item["char_scores"][2] == item["min_char_score"]
    assert 0.50 < item["min_char_score"] < 0.60
    assert item["score"] > 0.90  # proves mean score hides the weak char


def test_ocr_worker_empty_transcript_returns_empty_char_scores(tmp_path):
    tok = PlateTokenizer()
    worker = OCRWorker(tmp_path / "dummy.pt", "cpu")
    worker.torch = torch
    worker.device = torch.device("cpu")
    worker.tokenizer = tok
    worker.repack_config = None
    worker.model = StubModel(_make_logits(tok, "", [], include_eos=True))

    crop = np.full((32, 96, 3), 200, dtype=np.uint8)
    path = tmp_path / "crop.npy"
    np.save(path, crop, allow_pickle=False)

    item = worker.handle_predict({"rgb_paths": [str(path)]})["items"][0]
    assert item["transcript"] == ""
    assert item["score"] is None
    assert item["char_scores"] == []
    assert item["min_char_score"] is None
```

- [ ] **Step 2: Run test in `.venv-ocr` to verify it fails**

Run: `D:\app\.venv-ocr\Scripts\python.exe -m pytest D:\app\tests\test_ocr_worker_scores.py -v --basetemp=D:\app\outputs\pytest-review-signals-ocr`
Expected: FAIL with `KeyError: 'char_scores'`.

- [ ] **Step 3: Update `D:\app\workers\ocr_worker.py`**

In `OCRWorker.handle_predict` (around lines 89–95), compute `char_scores = [round(float(p), 4) for p in best[:len(transcript)].tolist()]` when `transcript` else `[]`, `min_char_score = min(char_scores) if char_scores else None`, and include `"char_scores"` and `"min_char_score"` in each item dict. Leave `score`, preprocessing, forward pass, and `decode` untouched.

- [ ] **Step 4: Run OCR worker and checkpoint contract tests in `.venv-ocr`**

Run: `D:\app\.venv-ocr\Scripts\python.exe -m pytest D:\app\tests\test_ocr_worker_scores.py D:\app\tests\test_source_pin.py D:\app\tests\test_ocr_m2_checkpoint.py -v --basetemp=D:\app\outputs\pytest-review-signals-ocr`
Expected: All tests PASS.

---

### Task 3: Pipeline Integration, Color Overlay & CSV/JSON Export

**Files:**
- Backup: `D:\app\pipeline\service.py` → `D:\app\pipeline\service.py.bak-20261211`
- Modify: `D:\app\pipeline\service.py:16-50,185-220`
- Modify: `D:\app\core\artifacts.py:48-63`
- Test: `D:\app\tests\test_pipeline_service.py`

**Interfaces:**
- Consumes: `assess_plate_review`, `REVIEW_STYLES` from `core.review_signals` (Task 1); optional `char_scores`, `min_char_score` from OCR worker response (Task 2).
- Produces:
  - Every `plate` dict in `ModelService.run_images(...)["results"][i]["plates"]` contains all Task 1 review fields plus `ocr_char_scores` and `ocr_min_char_score`.
  - `overlay_image(rgb, plates) -> bytes`: draws review-colored rectangles (`#0284C7` / `#D97706` / `#DC2626`), clamped solid-background white-text label pills with `[!]`/`[?]` and `[OC!]` suffixes, and does NOT draw boxes/text when both `box_clipped_xyxy` and `box_xyxy` are `None` (`ocr` mode).
  - `csv_bytes(results) -> bytes`: preserves existing columns and appends `crop_wh`, `ocr_min_char_score`, `ocr_char_scores`, `format_status`, `review_level`, `review_label`, `overconfident_alert`, `review_reasons`.

- [ ] **Step 1: Create backup of `D:\app\pipeline\service.py`**

Run: `Copy-Item -LiteralPath "D:\app\pipeline\service.py" -Destination "D:\app\pipeline\service.py.bak-20261211" -Force`
Expected: `D:\app\pipeline\service.py.bak-20261211` exists and matches pre-edit file.

- [ ] **Step 2: Add failing tests to `D:\app\tests\test_pipeline_service.py`**

Add tests pinning review field persistence, CSV export, 3-color overlay + border clamping, and `ocr`-mode pixel preservation:

```python
def test_pipeline_attaches_review_fields_and_exports_csv(monkeypatch, tmp_path):
    isolated_outputs(monkeypatch, tmp_path)
    service = FixtureService()
    batch = service.run_images([("synthetic.png", fixture_image())], "pipeline")
    plate = batch["results"][0]["plates"][0]
    assert plate["crop_wh"] == [30, 20]
    assert plate["review_level"] == "warning"
    assert "crop_medium_small" in plate["review_flags"]
    assert plate["overconfident_alert"] is True
    csv_text = (tmp_path / batch["run_id"] / "results.csv").read_text(encoding="utf-8-sig")
    header = csv_text.splitlines()[0]
    for col in ("crop_wh", "ocr_min_char_score", "ocr_char_scores", "format_status",
                "review_level", "review_label", "overconfident_alert", "review_reasons"):
        assert col in header


def test_overlay_clamps_label_inside_frame_and_uses_review_colors():
    from PIL import Image
    import io
    rgb = np.full((100, 160, 3), 240, dtype=np.uint8)
    plates = [
        {"plate_id": 1, "box_clipped_xyxy": [2, 2, 50, 35], "detection_conf": 0.92,
         "ocr_transcript": "36A43746", "review_level": "high_risk", "overconfident_alert": True},
        {"plate_id": 2, "box_clipped_xyxy": [110, 50, 158, 90], "detection_conf": 0.55,
         "ocr_transcript": "KT6389", "review_level": "warning", "overconfident_alert": False},
    ]
    raw = service_module.overlay_image(rgb, plates)
    out = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))
    assert out.shape == (100, 160, 3)
    # High-risk red pixel (#DC2626 = 220, 38, 38) present on top box border
    assert np.any((out[:, :, 0] == 220) & (out[:, :, 1] == 38) & (out[:, :, 2] == 38))
    # Warning amber pixel (#D97706 = 217, 119, 6) present on second box border
    assert np.any((out[:, :, 0] == 217) & (out[:, :, 1] == 119) & (out[:, :, 2] == 6))


def test_ocr_mode_overlay_preserves_crop_pixels(monkeypatch, tmp_path):
    from PIL import Image
    isolated_outputs(monkeypatch, tmp_path)
    service = FixtureService()
    batch = service.run_images([("crop.png", fixture_image())], "ocr")
    run_dir = tmp_path / batch["run_id"]
    orig = np.asarray(Image.open(run_dir / batch["results"][0]["original_file"]))
    over = np.asarray(Image.open(run_dir / batch["results"][0]["overlay_file"]))
    np.testing.assert_array_equal(orig, over)
    assert batch["results"][0]["plates"][0]["crop_wh"] == [60, 20]
```

- [ ] **Step 3: Run tests to verify new assertions fail**

Run: `D:\app\.venv-ui\Scripts\python.exe -m pytest D:\app\tests\test_pipeline_service.py -v --basetemp=D:\app\outputs\pytest-review-signals`
Expected: New tests FAIL (`KeyError: 'crop_wh'`, color mismatch on `overlay_image`).

- [ ] **Step 4: Implement changes in `D:\app\pipeline\service.py` and `D:\app\core\artifacts.py`**

- In `D:\app\pipeline\service.py`:
  - Import `REVIEW_STYLES, assess_plate_review` from `core.review_signals`.
  - When updating each plate from OCR response (`lines 194–200`), set `ocr_char_scores=reading.get("char_scores")` and `ocr_min_char_score` (from `reading.get("min_char_score")`, or `min(char_scores)` if `char_scores` is non-empty and `min_char_score` omitted).
  - For every `record` in `records`, call `record.update(assess_plate_review(record, mode))` before calling `overlay_image(rgb, records)`.
  - In `overlay_image(rgb, plates)`: keep `if not box: continue` so `ocr` mode leaves crop pixels untouched; pick color/width/prefix from `REVIEW_STYLES[item.get("review_level", "standard")]`; build label parts skipping `None`/empty (`prefix`, `#plate_id`, `det_conf:.2f`, `ocr_transcript`, `[OC!]` when `overconfident_alert`); compute text bounding box with `draw.textbbox`, clamp pill `(px1, py1, px2, py2)` within `[0, image.width] × [0, image.height]` (placing pill below `y1` if `y1 < pill_h`), draw solid pill in `color` and white `#FFFFFF` text inside.
- In `D:\app\core\artifacts.py`:
  - Extend `fields` in `csv_bytes()` with `"crop_wh", "ocr_min_char_score", "ocr_char_scores", "format_status", "review_level", "review_label", "overconfident_alert", "review_reasons"`, JSON-encoding list fields (`box_xyxy`, `crop_xyxy`, `crop_wh`, `ocr_char_scores`, `review_reasons`).

- [ ] **Step 5: Run tests to verify all pipeline & review tests pass**

Run: `D:\app\.venv-ui\Scripts\python.exe -m pytest D:\app\tests\test_review_signals.py D:\app\tests\test_pipeline_service.py -v --basetemp=D:\app\outputs\pytest-review-signals`
Expected: All tests PASS.

---

### Task 4: Streamlit Result UI, Full Suite & Local Validation Smoke Check

**Files:**
- Backup: `D:\app\app.py` → `D:\app\app.py.bak-20261211`
- Modify: `D:\app\app.py:12-25,118-161`
- Test: `D:\app\tests\test_ui.py`

**Interfaces:**
- Consumes: Plate review fields from `ModelService.run_images()` (Task 3); `REVIEW_STYLES` and `render_char_scores_html` from `core.review_signals` (Task 1).
- Produces:
  - Updated result section in `D:\app\app.py` with:
    1. 3-color Legend strip (`Chưa thấy cờ rủi ro`, `Cần kiểm kỹ [?]`, `Rủi ro cao [!]`) + honest disclaimer.
    2. Per-image `st.warning` banner whenever any plate in the image has `overconfident_alert=True`.
    3. Honest dataframe columns (`ID`, `Mức cần kiểm`, `Biển số`, `Độ tự tin Det (nội bộ)`, `Độ tự tin OCR TB (nội bộ)`, `Ký tự yếu nhất`, `Kích thước crop`, `Gom hàng`, `Lý do cảnh báo`), using `.get(...)` defaults for legacy `last_batch` dicts.
    4. Per-crop cards displaying crop image + `render_char_scores_html` + concise risk reason caption.

- [ ] **Step 1: Create backup of `D:\app\app.py`**

Run: `Copy-Item -LiteralPath "D:\app\app.py" -Destination "D:\app\app.py.bak-20261211" -Force`
Expected: `D:\app\app.py.bak-20261211` exists.

- [ ] **Step 2: Add failing UI tests to `D:\app\tests\test_ui.py`**

```python
def test_ui_handles_legacy_batch_and_overconfident_banner(tmp_path):
    from unittest.mock import patch
    from tests.test_pipeline_service import FixtureService, fixture_image
    import pipeline.service as service_module

    # 1. Upgraded batch with overconfident alert renders warning banner and honest columns
    with patch.object(service_module, "OUTPUTS_DIR", tmp_path), patch.object(service_module, "journal", lambda *a: None):
        batch = FixtureService().run_images([("synthetic-fixture.png", fixture_image())], "pipeline")
    app = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=20)
    app.session_state["last_batch"] = batch
    app.run()
    assert len(app.exception) == 0
    df = app.dataframe[0].value
    assert "Biển số" in df.columns
    assert "Mức cần kiểm" in df.columns
    assert "Độ tự tin OCR TB (nội bộ)" in df.columns
    assert any("Điểm nội bộ cao" in w.value for w in app.warning)

    # 2. Legacy batch missing new review fields still renders cleanly without KeyError
    legacy = {
        "run_id": batch["run_id"],
        "run_dir": batch["run_dir"],
        "parameters": batch["parameters"],
        "results": [{
            **batch["results"][0],
            "plates": [{
                "plate_id": 1, "box_xyxy": [0, 0, 30, 20], "crop_xyxy": [0, 0, 30, 20],
                "detection_conf": 0.9, "ocr_transcript": "30Đ12345", "ocr_score": 0.8,
                "crop_file": batch["results"][0]["plates"][0]["crop_file"], "ocr_status": "success",
            }],
        }],
    }
    app2 = AppTest.from_file(str(Path(__file__).parents[1] / "app.py"), default_timeout=20)
    app2.session_state["last_batch"] = legacy
    app2.run()
    assert len(app2.exception) == 0
    assert app2.dataframe[0].value["Biển số"].tolist() == ["30Đ12345"]
```

- [ ] **Step 3: Run `test_ui.py` to verify new test fails**

Run: `D:\app\.venv-ui\Scripts\python.exe -m pytest D:\app\tests\test_ui.py -v --basetemp=D:\app\outputs\pytest-review-signals`
Expected: FAIL (`AssertionError` on missing `"Mức cần kiểm"` column and missing overconfident warning).

- [ ] **Step 4: Implement UI updates in `D:\app\app.py`**

Add compact CSS for `.legend-bar`, `.char-strip`, `.char-chip` (`low`/`medium`/`high`/`unknown`); import `REVIEW_STYLES, render_char_scores_html` from `core.review_signals`; update the result rendering block (`lines 118–161`) to display the 3-color Legend, per-image `st.warning` banner for `overconfident_alert`, honest table columns (retaining `"Biển số"`), per-crop character strips + review captions, and `.get(...)` fallbacks for legacy session batches.

- [ ] **Step 5: Run full test suites across all `D:\app` environments**

Run:
1. `D:\app\.venv-ui\Scripts\python.exe -m pytest D:\app\tests\test_review_signals.py D:\app\tests\test_pipeline_service.py D:\app\tests\test_ui.py D:\app\tests\test_image_contract.py D:\app\tests\test_tokenizer.py D:\app\tests\test_worker_protocol.py D:\app\tests\test_worker_missing.py D:\app\tests\test_detection_views.py -v --basetemp=D:\app\outputs\pytest-review-signals`
2. `D:\app\.venv-ocr\Scripts\python.exe -m pytest D:\app\tests\test_ocr_worker_scores.py D:\app\tests\test_source_pin.py D:\app\tests\test_ocr_m2_checkpoint.py -v --basetemp=D:\app\outputs\pytest-review-signals-ocr`
3. `D:\app\.venv-detection\Scripts\python.exe -m pytest D:\app\tests\test_native_detection_checkpoint.py D:\app\tests\test_checkpoint_contract.py -v --basetemp=D:\app\outputs\pytest-review-signals-det`
Expected: All tests PASS with 0 failures.

- [ ] **Step 6: Run real local validation smoke check (no locked test images) & verify AST**

Run a short Python smoke script via `D:\app\.venv-ui\Scripts\python.exe` calling `ModelService().run_images(...)` on two validation sample images already in `d:\ChatGPT\TLCN-KLTN\artifacts\app-screenshots-20261201-v001\input\` (`val-car.jpg` in `pipeline` mode and a small crop in `ocr` mode), verify `char_scores`, `min_char_score`, `review_level`, `overlay.png` creation, and `service.close()`. Confirm `D:\app\docs\nhat-ky-chay-app.md` recorded the run. Confirm AST parse succeeds on all `D:\app\*.py`.
