# OCR Character Notebook Implementation Plan

> For agentic workers: use subagent-driven-development for independent data/ordering components; integrate and review in this session. User explicitly requested an executable .ipynb after the baseline design.

**Goal:** A self-contained Colab notebook for YOLO11n character recognition + DBSCAN with gated annotation readiness, training, resume and real evaluation artifacts.

**Architecture:** Native annotation JSON is validated before deriving YOLO train/val inputs. Separate ordering/evaluation operates on immutable predictions shared by C0/C1/C2. A runtime module owns GPU phases; the notebook embeds all helpers and uses explicit execution flags.

**Tech Stack:** Python, Ultralytics8.3.241, torch2.9.1/cu126, sklearn1.6.1, nbformat.

**Spec:** [Baseline design](../../thiet-ke-baseline-ocr-yolo-dbscan-2026-11-01.md).

## Global constraints

- Author/test on CPU only; never install packages, download weights/datasets or train locally.
- Existing datasets, detector notebooks and PARSeq artifacts stay unchanged.
- New package schema `ocr-char-dataset/1`: manifest.json with `dataset_version`, `parent_manifest_sha256`, `alphabet`, `records`.
- Each record: image_id, image (relative), image_sha256, width, height, group_id, split, source_kind=cropped, text, layout, annotation_status, characters.
- Accepted character annotations: char_id, class_id, character, bbox_xyxy_native, row_index, reading_index. Complete concatenation must equal text.
- Alphabet34 from design, D13/J18/Đ33. No special tokens, guessed boxes or placeholder execution paths.
- RUN_SETUP/TRAIN/TEST and GPU phases default False. Test payload blocked before access unless explicit.
- Full notebook creation authorized; long training/download on local not authorized.
- No git repository is present; do not create one or modify other projects for workflow bookkeeping.

## Task1 — Data contract and CPU gates

Files: notebooks/ocr_char/common.py, data.py, tests/test_ocr_char_data.py.
Interfaces: validate_dataset(root,allow_test=False)→ctx; export_yolo(ctx,work)→yaml Path; stage_archive(archive,destination,expected_sha256,allow_test=False)→root.
Tests: malformed/missing/partial annotations, wrong mapping/Đ/transcript, group leakage, hashes, zip traversal, test gate before payload access.

## Task2 — Ordering and metrics

Files: notebooks/ocr_char/ordering.py, evaluation.py, tests/test_ocr_char_ordering.py.
Interfaces: stable_nms(detections,iou=.5,conf=.25); order_detections(detections,height,arm='C2',eps=.06,min_samples=2,tau_span=.25,tau_gap=.10)→dict; evaluate_cache(records,cache,output,...)→summary.
Detection dict: detection_id,bbox_xyxy_native,class_id,character,confidence. Cache mapping image_id→list[dict].
Tests: two/one rows, empty/singleton, noise/bridges/fallback, permutation/ties, retained IDs, CER and denominator, immutable cache.

## Task3 — Runtime and notebook integration

Files: notebooks/ocr_char/runtime.py, __init__.py, scripts/build_ocr_char_notebook.py, notebooks/colab_ocr_yolo11n_dbscan.ipynb, notebooks/README-ocr-yolo-dbscan.md.
Interfaces: environment/previews/smoke/pilot/train/checkpoint/cache/evaluation/benchmark via runtime functions called by executable notebook cells.
Tests: static nbformat/AST, embedded helper hashes, default gates, checkpoint serialization/validation fixtures (no optimizer step), isolated CPU fixture notebook execution.

## Task4 — Review and verification

Run targeted pytest and verify notebook bundle integrity. Read new files for scope/protocol consistency. Report CPU checks actually run and A100 checks not run. Missing annotation dataset is a readiness gate, not a reason to produce fake success.

## Progress

- [x] Task1 data.
- [x] Task2 ordering/evaluation, including bbox-matched reading-order diagnostics with coverage/support.
- [x] Task3 runtime/notebook/docs: self-contained40-cell notebook and Colab guide.
- [x] Task4 review/verification:112 CPU tests passed,1 symlink test skipped; nbformat/AST/bundle hashes and isolated embedded-helper CPU fixture passed.

Evidence: `artifacts/ocr-character-notebook-20261101-v001/VERIFICATION.md` and
`notebook-verification.json`. GPU setup/smoke/resume/train/latency remain opt-in Colab
execution and are not claimed as tested during notebook authoring.

Decision: no existing character annotation package is fabricated; notebook requires an accepted package and explains the schema. If absent, data readiness raises an actionable error before GPU work.
