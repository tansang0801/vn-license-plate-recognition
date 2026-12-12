# App UI Redesign (Traffic Inspection Workbench) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Redesign `D:\app\app.py` from a generic Streamlit script layout into a sharp, projector-friendly **Vietnamese Traffic Inspection Workbench** — eliminating orphan character wrapping, clipped table reasons, bloated headers, and AI-slop styling while keeping 100% of existing inference, review signals, and test contracts intact.

**Architecture:** Extract pure, `html.escape`-safe HTML component builders into `D:\app\core\ui_components.py` (compact model status strip, single-line inspection telemetry bar, stamped Vietnamese Plate Specimen cards, and legend bar), then wire them into `D:\app\app.py` with a disciplined CSS token system (`#F3F5F7` drafting surface, `#0F172A` ink, varied structural radii `2px/4px/8px`, zero gradients/shadows, zero ALL-CAPS eyebrows) and a 2-column Plate Specimen grid.

**Tech Stack:** Python 3.11 (`D:\app\.venv-ui`), Streamlit 1.55, pure HTML/CSS (offline system fonts — zero external CDN calls), pytest (`streamlit.testing.v1.AppTest`).

**Design Reference:** Grounded in `frontend-design` skill principles (Two-Pass Design + Anti-Slop audit against current `D:\app\app.py`).

## Design Token System & Anti-Slop Decisions

- **Palette (5 core hex tokens + 3 pinned semantic review colors from `core/review_signals.py`):**
  - `--bg-canvas: #F3F5F7` (cool technical drafting paper — avoids warm-cream AI-slop `#F4F1EA`)
  - `--bg-surface: #FFFFFF` (crisp inspection sheet)
  - `--ink-primary: #0F172A` (high-contrast projector-safe ink)
  - `--ink-muted: #475569` (readable secondary metadata)
  - `--border-line: #D8E0E8` (clean 1px structural rules; zero drop shadows, zero gradients)
  - Semantic review accents (from `REVIEW_STYLES`): `#DC2626` (`high_risk`), `#D97706` (`warning`), `#0284C7` (`standard`), `#64748B` (`unassessed`).
- **Typography (offline local fonts, sentence case only):**
  - UI & headings: `"Segoe UI", system-ui, -apple-system, sans-serif` — remove tracked ALL-CAPS `.eyebrow`, reduce bloated `2.6rem` H1 to crisp `1.65rem` sentence-case title.
  - Plates & numeric telemetry: `"Cascadia Mono", "Consolas", ui-monospace, monospace` with `font-variant-numeric: tabular-nums` exclusively for plate strings, pixel sizes, and scores.
- **Signature Element (spend boldness in one place):**
  - **Stamped Plate Specimen** inside each 2-column Plate Card: white reflective surface (`#FFFFFF`), tight `1.5px solid #0F172A` border (`4px` radius like a real Vietnamese metal plate), bold monospace raw `ocr_transcript`, paired with a `4px` left vertical risk rail, single-row per-character probability strip (never wrapping 1 orphan char onto line 2), and full unclipped Vietnamese risk reasons.
- **Hierarchy & Restraint:**
  - Replace 2 tall model status cards at top of page with **1 compact horizontal status bar** (`40–48px` height) so results appear immediately above the fold.
  - Replace bulky KPI boxes with **1 slim telemetry strip** (`4 vùng · 2 rủi ro cao · 0 cần kiểm · 2 chưa thấy cờ · 2.169 ms`).
  - Place the full `st.dataframe` inside `st.expander("Bảng số liệu tổng hợp", expanded=False)` so the primary view stays clean while keeping 1-click access and preserving `len(app.dataframe) == 1`.
  - Remove decorative `01 · / 02 ·` numbering on non-sequential model status pills; keep exact tab labels `"01 · Đầu vào Detection (YOLO11)"` and `"02 · Đầu vào OCR (PARSeq-Ti 64×192)"` (a real 2-stage pipeline sequence, and pinned by `test_ui.py`).

## Global Constraints

- **Pure UI refactor:** Never modify `D:\app\vendor\`, checkpoints, `D:\app\app_config.json`, `D:\app\workers\`, `D:\app\pipeline\service.py`, `D:\app\core\review_signals.py`, or raw/test datasets.
- **Preserve raw predictions:** Display `ocr_transcript` verbatim on the Plate Specimen (never insert hyphens/dots or auto-correct characters).
- **Preserve every existing `test_ui.py` contract:**
  - `app.radio(key="mode")`, `app.button(key="run")`, button label `"Kiểm tra / nạp lại model"`.
  - `len(app.dataframe) == 1` per single-image batch with columns `"Biển số"`, `"Mức cần kiểm"`, `"Độ tự tin OCR TB (nội bộ)"`.
  - `len(app.get("download_button")) == 3` per single-image batch (JSON, CSV, overlay PNG).
  - `app.warning` contains `"Điểm nội bộ cao"` on overconfident plates and `"chưa đánh giá"` on legacy unassessed plates.
  - `app.tabs` contains `"01 · Đầu vào Detection (YOLO11)"` and `"02 · Đầu vào OCR (PARSeq-Ti 64×192)"`, and `app.markdown` contains `"Ảnh mà model thực sự đọc"`.
- **Offline local app:** Zero external font/CSS/icon CDN `<link>` imports.
- **Backup before editing:** Copy `D:\app\app.py` → `D:\app\app.py.bak-20261212-pre-ui` before modifying `app.py`.

## Review Focus

1. **XSS / special characters inside Plate Specimen & reasons HTML:** `render_plate_card_header_html`, `render_telemetry_strip_html`, and `render_model_status_bar_html` must `html.escape()` every dynamic string (`ocr_transcript`, `review_reasons`, `device`, `message`, `repack_status`). → Pinned in Task 1 (`test_ui_components_escape_html_and_handle_missing_fields`).
2. **Long 10-character plates (`60MĐ102150`, `15636NN401`) on 2-column Plate Cards:** Character strip container must fit 10 chips on 1 horizontal row without orphan-character wrapping on standard `1280px` desktop/projector width (`min-width: 28px`, `gap: 4px`, `flex-wrap: nowrap; overflow-x: auto`). → Pinned in Task 1 (`test_plate_card_renders_stamped_specimen_and_unclipped_reasons`).
3. **Legacy / unassessed `last_batch` dicts & OCR-error plates (`ocr_transcript=None`, `review_level` missing):** Plate card must render `"—"` on the specimen, `#64748B` neutral risk rail, `"Chưa đánh giá"` pill, and zero `KeyError`/`TypeError`. → Pinned in Task 1 (`test_ui_components_escape_html_and_handle_missing_fields`) and Task 2 (`test_ui_handles_legacy_batch_and_overconfident_banner`).
4. **0-plate images (detection found nothing):** Telemetry strip must cleanly show `0 vùng` with zero division/crash and skip the Plate Specimen grid cleanly. → Pinned in Task 1 (`test_telemetry_strip_counts_zero_and_mixed_levels`).
5. **Streamlit `AppTest` compatibility when `st.dataframe` sits inside `st.expander(..., expanded=False)`:** Verify `app.dataframe[0].value` is still populated and all 5 existing `test_ui.py` tests pass with 0 exceptions. → Pinned in Task 2 (`test_ui.py` full suite).

---

### Task 1: Pure-Python UI Component Builders (`D:\app\core\ui_components.py`)

**Files:**
- Create: `D:\app\core\ui_components.py`
- Test: `D:\app\tests\test_ui_components.py`

**Interfaces:**
- Consumes: `REVIEW_STYLES`, `render_char_scores_html` from `core.review_signals`.
- Produces (exported from `core.ui_components`):
  - `render_model_status_bar_html(states: dict, messages: dict) -> str` — renders compact 1-row `.status-strip` with Detection & OCR status pills (dot + model name + status + device/epoch), escaped via `html.escape`.
  - `render_telemetry_strip_html(plates: list[dict], total_ms: float | None, profile_label: str | None) -> str` — renders single-line `.telemetry-strip` summarizing total plates, counts per level (`high_risk`, `warning`, `standard`, `unassessed`), overconfident count, profile label, and wall time in ms.
  - `render_legend_bar_html() -> str` — renders `.legend-bar` using `REVIEW_STYLES` colors (`standard`, `warning`, `high_risk`) without emoji bloat.
  - `render_plate_card_body_html(record: dict, crop_size_text: str) -> str` — renders the right-hand / lower body of a Plate Specimen Card: stamped plate specimen box (`.plate-specimen`, raw `ocr_transcript` or `"—"`), semantic status pill (`.level-pill`), compact tabular metadata (`Det`, `OCR TB`, `crop_size_text`, `repack_status`), full `render_char_scores_html(...)` strip, and full unclipped bullet list of `review_reasons` (or `"Không có cờ rủi ro"` / `"Batch cũ / chưa đánh giá"`).
  - `plate_rail_color(record: dict) -> str` — returns hex color (`#DC2626`, `#D97706`, `#0284C7`, or `#64748B` when `review_level` is missing/`None`).

- [ ] **Step 1: Write failing unit tests in `D:\app\tests\test_ui_components.py`**

```python
from core.ui_components import (
    plate_rail_color,
    render_legend_bar_html,
    render_model_status_bar_html,
    render_plate_card_body_html,
    render_telemetry_strip_html,
)


def test_telemetry_strip_counts_zero_and_mixed_levels():
    empty_html = render_telemetry_strip_html([], 125.4, "Nhanh640")
    assert "0 vùng" in empty_html
    assert "125.4 ms" in empty_html

    plates = [
        {"review_level": "high_risk", "overconfident_alert": True},
        {"review_level": "warning", "overconfident_alert": False},
        {"review_level": "standard", "overconfident_alert": False},
        {"ocr_transcript": "30Đ12345"},  # unassessed legacy
    ]
    html_str = render_telemetry_strip_html(plates, 2169.8, "Toàn ảnh960")
    assert "4 vùng" in html_str
    assert "1 rủi ro cao" in html_str
    assert "1 cần kiểm" in html_str
    assert "1 chưa thấy cờ" in html_str
    assert "1 overconfident" in html_str
    assert "2169.8 ms" in html_str


def test_plate_card_renders_stamped_specimen_and_unclipped_reasons():
    rec = {
        "plate_id": 3,
        "ocr_transcript": "60MĐ102150",
        "detection_conf": 0.393,
        "ocr_score": 0.9972,
        "ocr_char_scores": [0.99] * 10,
        "ocr_repack_status": "repacked_two_row",
        "review_level": "high_risk",
        "review_reasons": ["Độ tự tin Detection thấp (0.39 < 0,40)"],
        "overconfident_alert": True,
    }
    assert plate_rail_color(rec) == "#DC2626"
    body = render_plate_card_body_html(rec, "78×26 px")
    assert "plate-specimen" in body
    assert "60MĐ102150" in body
    assert "0.3930" in body and "0.9972" in body
    assert "Độ tự tin Detection thấp (0.39 &lt; 0,40)" in body
    assert "char-strip" in body
    assert "Overconfident" in body


def test_ui_components_escape_html_and_handle_missing_fields():
    legacy = {"plate_id": 1, "ocr_transcript": "<script>30Đ</script>"}
    assert plate_rail_color(legacy) == "#64748B"
    body = render_plate_card_body_html(legacy, "—")
    assert "<script>" not in body and "&lt;script&gt;30Đ&lt;/script&gt;" in body
    assert "Chưa đánh giá" in body

    states = {
        "detection": {"status": "ready", "checkpoint_loaded": True, "architecture": "YOLO11n",
                      "environment": {"device": "cpu"}, "checkpoint_epoch": None, "message": "ok"},
        "ocr": {"status": "missing", "checkpoint_loaded": False, "message": "Thiếu <best.pt>"},
    }
    bar = render_model_status_bar_html(states, {"ready": "Sẵn sàng", "missing": "Chưa có checkpoint"})
    assert "YOLO11n" in bar and "&lt;best.pt&gt;" in bar and "<best.pt>" not in bar

    legend = render_legend_bar_html()
    assert "#0284C7" in legend and "#D97706" in legend and "#DC2626" in legend
```

- [ ] **Step 2: Run test to verify RED failure**

Run: `D:\app\.venv-ui\Scripts\python.exe -m pytest D:\app\tests\test_ui_components.py -v --basetemp=D:\app\outputs\pytest-ui-redesign`
Expected: FAIL with `ModuleNotFoundError: No module named 'core.ui_components'`.

- [ ] **Step 3: Implement `D:\app\core\ui_components.py`**

Implement all 5 exported functions using only stdlib `html` and `core.review_signals` (`REVIEW_STYLES`, `render_char_scores_html`). Escape every dynamic value with `html.escape`. Keep markup flat, semantic, and zero inline bloat.

- [ ] **Step 4: Run tests to verify GREEN**

Run: `D:\app\.venv-ui\Scripts\python.exe -m pytest D:\app\tests\test_ui_components.py D:\app\tests\test_review_signals.py -v --basetemp=D:\app\outputs\pytest-ui-redesign`
Expected: All tests PASS.

---

### Task 2: Integrate Redesigned Layout & CSS in `D:\app\app.py` + Full Verification

**Files:**
- Backup: `D:\app\app.py` → `D:\app\app.py.bak-20261212-pre-ui`
- Modify: `D:\app\app.py`
- Test: `D:\app\tests\test_ui.py`

**Interfaces:**
- Consumes: `plate_rail_color`, `render_legend_bar_html`, `render_model_status_bar_html`, `render_plate_card_body_html`, `render_telemetry_strip_html` from `core.ui_components` (Task 1); all existing `ModelService` and `review_signals` contracts.
- Produces: Redesigned `D:\app\app.py` featuring:
  - Disciplined CSS tokens (`#F3F5F7` canvas, `#FFFFFF` sheets, `#D8E0E8` 1px borders, varied radii `2px/4px/8px`, zero gradients/shadows, `flex-wrap: nowrap; overflow-x: auto` on `.char-strip` so 8–10 chars stay on 1 row, `.plate-specimen` double-edge metal plate styling).
  - Compact top header (no ALL-CAPS `.eyebrow`, crisp `1.65rem` sentence-case title) + 1-row `render_model_status_bar_html`.
  - Compact upload & run container.
  - Per-image result layout: `render_telemetry_strip_html` → `render_legend_bar_html` (once at top of batch) → Original vs Result side-by-side → `st.warning` banners (unassessed / overconfident) → **2-column Plate Specimen Grid** (each card has left `4px` colored rail, crop image + `render_plate_card_body_html`) → 1-box 2-tab `"Ảnh mà model thực sự đọc"` → `st.expander("Bảng số liệu tổng hợp", expanded=False)` containing `st.dataframe`.
  - Add `core/ui_components.py` to `_runtime_revision()` and `get_service()` reloads.

- [ ] **Step 1: Backup `D:\app\app.py`**

Run: `Copy-Item -LiteralPath "D:\app\app.py" -Destination "D:\app\app.py.bak-20261212-pre-ui" -Force`
Expected: `D:\app\app.py.bak-20261212-pre-ui` exists.

- [ ] **Step 2: Add failing UI test in `D:\app\tests\test_ui.py`**

Append `test_ui_redesign_renders_status_bar_telemetry_and_plate_specimens`:
- Runs `AppTest` on a pipeline batch from `FixtureService`, asserts `len(app.exception) == 0`, asserts `.status-strip`, `.telemetry-strip`, and `.plate-specimen` appear in rendered `app.markdown`, asserts `eyebrow` ALL-CAPS chrome is removed, and confirms `len(app.dataframe) == 1` and `len(app.get("download_button")) == 3`.

- [ ] **Step 3: Run `test_ui.py` to confirm RED failure**

Run: `D:\app\.venv-ui\Scripts\python.exe -m pytest D:\app\tests\test_ui.py::test_ui_redesign_renders_status_bar_telemetry_and_plate_specimens -v --basetemp=D:\app\outputs\pytest-ui-redesign`
Expected: FAIL (`AssertionError` on missing `.plate-specimen` / `.telemetry-strip`).

- [ ] **Step 4: Implement UI redesign in `D:\app\app.py`**

Apply the CSS token system, compact header + `render_model_status_bar_html`, `render_telemetry_strip_html`, 2-column Plate Specimen Card grid (2 cards per row using `st.columns(2)` with internal `[1, 2]` split for crop image + `render_plate_card_body_html` and left border rail via `plate_rail_color`), 1-box 2-tab `"Ảnh mà model thực sự đọc"`, and collapsible `st.expander("Bảng số liệu tổng hợp", expanded=False)` wrapping `st.dataframe`.

- [ ] **Step 5: Run full `D:\app` test suite, AST check, and restart Streamlit server**

1. Run `.venv-ui` full suite (`test_ui_components.py`, `test_ui.py`, `test_review_signals.py`, `test_pipeline_service.py`, `test_image_contract.py`, `test_tokenizer.py`, `test_worker_protocol.py`, `test_worker_missing.py`, `test_detection_views.py`).
2. Verify Python AST parse on all `.py` files in `D:\app`.
3. Restart Streamlit cleanly via `D:\app\scripts\stop.ps1` → `D:\app\scripts\start.ps1`.
Expected: 100% tests PASS, AST clean, server running fresh at `http://127.0.0.1:8501`.
