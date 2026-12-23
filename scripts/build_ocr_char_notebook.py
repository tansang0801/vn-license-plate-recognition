"""Build the self-contained Colab notebook. Never execute its GPU/setup cells."""
from pathlib import Path
import ast
import base64
import hashlib
import io
import json
import zipfile

import nbformat

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "notebooks/colab_ocr_yolo11n_dbscan.ipynb"


def build():
    files = sorted((ROOT / "notebooks/ocr_char").glob("*.py"))
    files.append(ROOT / "notebooks/ocr_char/parent-cohort.json")
    hashes = {}
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in files:
            relative = "ocr_char/" + path.name
            payload = path.read_bytes()
            hashes[relative] = hashlib.sha256(payload).hexdigest()
            info = zipfile.ZipInfo(relative, (2026, 11, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, payload)
    bundle = stream.getvalue()
    digest = hashlib.sha256(bundle).hexdigest()
    encoded = base64.b64encode(bundle).decode("ascii")
    cells = []

    def md(text): cells.append(nbformat.v4.new_markdown_cell(text.strip()))
    def code(text):
        ast.parse(text.strip())
        cells.append(nbformat.v4.new_code_cell(text.strip()))

    md("""# OCR biển số Việt Nam — YOLO11n ký tự + DBSCAN

**Notebook thực thi · 01/11/2026 · Colab một A100.** Helper và metadata đối chiếu
được nhúng sẵn; không cần upload helper riêng. Không có weights hoặc dataset ảnh nhúng.

YOLO nhận dạng 34 lớp ký tự; DBSCAN gom hàng; đọc trái→phải, trên→dưới.
Đ khác D. PARSeq-Ti là đối chứng riêng, không tự chạy để cứu kết quả.

**Cần annotation bbox/class từng ký tự đã review. ZIP transcript archive8 cũ
không đủ để train model này.** Notebook chặn trước GPU nếu dữ liệu chưa sẵn sàng.
Mọi phase setup/download/GPU/train/test mặc định tắt. Chưa có kết quả A100 của
notebook mới; các số PARSeq79,57%/CER6,53% chỉ là kết quả lịch sử08/10.

Luồng: cấu hình → setup/restart → inventory → stage/kiểm → overlay → weights →
smoke/resume probe → pilot → train → checkpoint → frozen boxes → C0/C1/C2 → export.
Test dùng gói và cell riêng sau khi cấu hình đã khóa.""")
    md("""## 1. Cấu hình và cờ thực thi

Chạy cấu hình ở mỗi phiên mới. Lần đầu chỉ bật RUN_SETUP, rồi restart runtime,
tắt setup và chạy lại cấu hình/helper. Mount Drive bằng tài khoản có dữ liệu.
Điền SHA256 của ZIP annotation do bạn chuẩn bị; không bỏ kiểm hash.

DIAGNOSTIC_SUBSET chỉ dành pilot, không gọi kết quả tập con là toàn646 validation.
ALLOW_PARTIAL_ALPHABET chỉ cho pilot chủ động chấp nhận lớp thiếu; mặc định chặn train
khi thiếu lớp. Seed, epoch, batch và dataset phải giữ khi resume.""")
    code('''from pathlib import Path
import json, time

RUN_SETUP = False
RUN_MOUNT = False
RUN_ENVIRONMENT = False
RUN_STAGE = False
RUN_VALIDATE = False
RUN_PREVIEW = False
RUN_DOWNLOAD_WEIGHTS = False
RUN_SMOKE = False
RUN_RESUME_PROBE = False
RUN_PILOT = False
RUN_TRAIN = False
RUN_DETECTOR_VALIDATION = False
RUN_INFERENCE = False
RUN_ABLATION = False
RUN_BENCHMARK = False
RUN_PARSEQ_COMPARISON = False
RUN_EXPORT = False
RUN_TEST = False
FROZEN_FOR_TEST = False
DIAGNOSTIC_SUBSET = False
ALLOW_PARTIAL_ALPHABET = False

RUN_ID = "ocr-char-yolo11n-dbscan-v1"
EVALUATION_ID = "validation-v1"  # Đổi khi tạo cache model/cohort/config khác.
DRIVE_ARCHIVE = "/content/drive/MyDrive/TLCN/datasets/ocr_char_train_validation.zip"
ARCHIVE_SHA256 = ""  # SHA256 thật của ZIP annotation; bắt buộc khi stage.
LOCAL_ARCHIVE = "/content/ocr_char_train_validation.zip"
LOCAL_DATA = "/content/ocr_char_data_v1"
LOCAL_YOLO = "/content/ocr_char_yolo_v1"
DRIVE_OUTPUT = "/content/drive/MyDrive/plate_runs"
WEIGHTS = "/content/ocr_char_models/yolo11n.pt"
PRETRAINED_SHA256 = ""  # Có thể điền hash nguồn đã biết; luôn lưu hash thực đã tải.
GPU_BUDGET_HOURS = None  # Bắt buộc số dương trước train dài.
RESUME = False
EVALUATION_CHECKPOINT = ""  # Trống: dùng selection-best.pt của RUN_ID.
PARSEQ_PREDICTIONS_CSV = ""  # CSV có image_id,ground_truth,prediction của cùng cohort.
DRIVE_TEST_ARCHIVE = "/content/drive/MyDrive/TLCN/datasets/ocr_char_test.zip"
TEST_ARCHIVE_SHA256 = ""
LOCAL_TEST_DATA = "/content/ocr_char_test_v1"

PREFLIGHT = Path("/content/ocr_char_preflight") / RUN_ID
LOCAL_RUN = Path("/content/ocr_char_runs") / RUN_ID
DRIVE_RUN = Path(DRIVE_OUTPUT) / RUN_ID
EVALUATION = Path("/content/ocr_char_evaluations") / RUN_ID / EVALUATION_ID
cfg = dict(imgsz=320, batch=32, epochs=100, patience=15, seed=20261101,
           amp=True, workers=2, lr0=.001, lrf=.01, weight_decay=.0005, hsv_v=.1,
           allow_partial_alphabet=ALLOW_PARTIAL_ALPHABET,
           gpu_budget_hours=GPU_BUDGET_HOURS,
           local_run=str(LOCAL_RUN), drive_run=str(DRIVE_RUN),
           confidence=.25, nms_iou=.5, eps=.06, min_samples=2)
print("Train/test mặc định tắt. Cần package bbox ký tự; không dùng ZIP OCR transcript cũ.")''')
    md("## 2. Bung helper đã kiểm hash — chỉ ghi trong /content của Colab")
    code(f'''import base64, hashlib, io, os, sys, zipfile
if not Path("/content").is_dir():
    raise RuntimeError("Mở notebook trong Google Colab; không Run all trên máy local.")
embedded = base64.b64decode({encoded!r})
assert hashlib.sha256(embedded).hexdigest() == {digest!r}
BUNDLE = Path("/content/ocr_char_notebook_bundle") / {digest[:16]!r}
HELPER_HASHES = {hashes!r}
with zipfile.ZipFile(io.BytesIO(embedded)) as archive:
    assert set(archive.namelist()) == set(HELPER_HASHES)
    for name in archive.namelist():
        payload = archive.read(name)
        assert hashlib.sha256(payload).hexdigest() == HELPER_HASHES[name]
        target = BUNDLE / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
sys.path.insert(0, str(BUNDLE))
from ocr_char.common import require, sha256, read_json, write_json, ALPHABET
from ocr_char import runtime
PREFLIGHT.mkdir(parents=True, exist_ok=True)
REFERENCE = read_json(BUNDLE / "ocr_char/parent-cohort.json")
write_json(PREFLIGHT / "helper-receipt.json", {{"bundle_sha256": {digest!r}, "files": HELPER_HASHES}})
print("Helper hash PASS. Metadata test chỉ gồm ID/hash/group/kích thước, không có transcript/ảnh test.")''')
    md("""## 3. Setup môi trường mới — chạy một lần rồi restart

Python3.12/Linux x86-64, torch2.9.1/vision0.24.1/cu126, Ultralytics8.3.241 base,
sklearn1.6.1. Không cài extra export với NumPy2.2.6. Runtime này tách khỏi PARSeq.
Sau restart đặt RUN_SETUP=False; không cài lại trong quá trình train/resume.""")
    code('''if RUN_SETUP:
    runtime.setup_environment()
else:
    print("SKIP setup")''')
    md("## 4. Kiểm phiên A100 thật, CUDA NMS, DBSCAN, package và lưu lock")
    code('''if RUN_ENVIRONMENT:
    inventory = runtime.check_environment(PREFLIGHT)
    print(json.dumps(inventory, ensure_ascii=False, indent=2))
else:
    print("SKIP environment")''')
    md("## 5. Mount Drive và stage package train/validation vào local disk")
    code('''if RUN_MOUNT:
    from google.colab import drive
    drive.mount("/content/drive")
if RUN_STAGE:
    import shutil
    from ocr_char.data import stage_archive
    require(len(ARCHIVE_SHA256) == 64, "Điền ARCHIVE_SHA256 thật trước stage")
    if not Path(LOCAL_ARCHIVE).is_file() or sha256(LOCAL_ARCHIVE) != ARCHIVE_SHA256.lower():
        require(Path(DRIVE_ARCHIVE).is_file(), f"Chưa có ZIP annotation: {DRIVE_ARCHIVE}")
        temporary = Path(LOCAL_ARCHIVE + ".copying")
        shutil.copy2(DRIVE_ARCHIVE, temporary)
        require(sha256(temporary) == ARCHIVE_SHA256.lower(), "ZIP hash không khớp sau copy")
        os.replace(temporary, LOCAL_ARCHIVE)
    if Path(LOCAL_DATA).exists():
        receipt = read_json(PREFLIGHT / "stage-receipt.json")
        require(receipt["archive_sha256"] == ARCHIVE_SHA256.lower(), "Stage cũ khác ZIP; chọn LOCAL_DATA mới")
        DATA_ROOT = Path(receipt["root"])
    else:
        DATA_ROOT = stage_archive(LOCAL_ARCHIVE, LOCAL_DATA, ARCHIVE_SHA256,
                                 reference=REFERENCE, diagnostic=DIAGNOSTIC_SUBSET)
        write_json(PREFLIGHT / "stage-receipt.json", {"root": str(DATA_ROOT), "archive_sha256": ARCHIVE_SHA256.lower()})
    print("Stage:", DATA_ROOT)
else:
    print("SKIP stage")''')
    md("""## 6. Readiness dữ liệu và export YOLO derivative

Annotation accepted phải đủ bbox/class cho toàn chuỗi và row/order được review.
Những ảnh draft/needs_review còn nằm trong cohort OCR nhưng không trở thành
YOLO negative. Đối chiếu độc lập với metadata parent đã khóa: hash, group,
split, transcript và đủ646 validation ở chế độ chính thức.

Nếu thiếu manifest/bbox, cell dừng với lý do; không tự sinh box từ transcript.
Nếu nhãn gốc được sửa, cần version/amendment và rebuild reference có kiểm chứng.""")
    code('''if RUN_VALIDATE:
    from ocr_char.data import validate_dataset, export_yolo
    if "DATA_ROOT" not in globals():
        DATA_ROOT = Path(read_json(PREFLIGHT / "stage-receipt.json")["root"])
    ctx = validate_dataset(DATA_ROOT, reference=REFERENCE, diagnostic=DIAGNOSTIC_SUBSET)
    YOLO_YAML = export_yolo(ctx, LOCAL_YOLO)
    write_json(PREFLIGHT / "data-readiness.json", {"counts": ctx["counts"],
               "manifest_sha256": ctx["manifest_sha256"], "diagnostic_subset": DIAGNOSTIC_SUBSET})
    print(json.dumps(ctx["counts"], ensure_ascii=False, indent=2))
    print("YOLO dataset:", YOLO_YAML)
else:
    print("SKIP validation; train yêu cầu ctx và YOLO_YAML từ cell này")''')
    md("## 7. Overlay nhãn bbox, class, thứ tự đọc — xem trước khi bật GPU")
    code('''if RUN_PREVIEW:
    require("ctx" in globals(), "Chạy cell readiness trước")
    from IPython.display import display, Image as DisplayImage
    preview = runtime.preview_annotations(ctx, PREFLIGHT)
    display(DisplayImage(filename=str(preview)))
else:
    print("SKIP preview")''')
    md("## 8. Weights pretrained — chỉ tải khi bạn bật cờ trên Colab")
    code('''if RUN_DOWNLOAD_WEIGHTS:
    print("Pretrained SHA256:", runtime.prepare_weights(WEIGHTS, PRETRAINED_SHA256))
else:
    print("SKIP weights download; có thể cung cấp file pretrained local đã kiểm hash")''')
    md("""## 9. Smoke FP32 rồi AMP — model dùng thử, không là kết quả baseline

Model head34, input320, loss/backward/optimizer step và output shape phải pass.
Smoke không tái sử dụng weights đã update làm initializer train chính.""")
    code('''if RUN_SMOKE:
    require("ctx" in globals(), "Chạy readiness trước")
    fp32 = runtime.smoke_or_pilot(ctx, dict(cfg, amp=False), WEIGHTS, PREFLIGHT / "fp32")
    amp = runtime.smoke_or_pilot(ctx, cfg, WEIGHTS, PREFLIGHT / "amp") if cfg["amp"] else fp32
    write_json(PREFLIGHT / "smoke-pass.json", {"manifest_sha256": ctx["manifest_sha256"], "fp32": fp32, "amp": amp})
    print(fp32, amp)
else:
    print("SKIP smoke")''')
    md("""## 10. Mini-run → ngắt → resume bằng hai process riêng

Dùng4 ảnh train và2 ảnh val có annotation, workers0, tối đa3 epoch dùng thử.
Không phải điểm chất lượng. Lưu log từng process và kiểm epoch/optimizer steps.
Không tuyên bố trajectory bit-identical với workers2/prefetch của run chính.""")
    code('''if RUN_RESUME_PROBE:
    require("ctx" in globals(), "Chạy readiness trước")
    print(runtime.resume_probe(ctx, cfg, WEIGHTS, PREFLIGHT))
else:
    print("SKIP resume probe")''')
    md("## 11. Pilot thời gian/VRAM — 20 warmup +100 timed disposable batches")
    code('''if RUN_PILOT:
    require("ctx" in globals(), "Chạy readiness trước")
    print(runtime.smoke_or_pilot(ctx, cfg, WEIGHTS, PREFLIGHT, pilot=True))
else:
    print("SKIP pilot")''')
    md("""## 12. Train/resume baseline ký tự — chủ động bật sau các gate

Điền ngân sách GPU_HOURS và đặt RUN_TRAIN=True trong cấu hình. Fresh run cấm ghi
đè run ID. Resume giữ config, dataset và RUN_ID, đặt RESUME=True. Sau khi chạy lại
setup/stage/readiness, notebook lấy generation đã kiểm hash trên Drive.
Partial epoch sau mất phiên được chạy lại; snapshot epoch giữ model live, EMA,
optimizer/scheduler/scaler và RNG. Bản selection-best giữ epoch sớm nhất khi hòa.""")
    code('''if RUN_TRAIN:
    require("ctx" in globals() and "YOLO_YAML" in globals(), "Chạy readiness trước")
    smoke_receipt = read_json(PREFLIGHT / "smoke-pass.json")
    probe_receipt = read_json(PREFLIGHT / "resume-probe.json")
    require(smoke_receipt["manifest_sha256"] == ctx["manifest_sha256"], "Smoke thuộc dataset khác")
    require(probe_receipt["status"] == "PASS" and probe_receipt["parent_manifest_sha256"] == ctx["manifest_sha256"],
            "Chạy resume probe đúng dataset trước")
    resume_path = runtime.resolve_resume(DRIVE_RUN) if RESUME else ""
    trained = runtime.train(ctx, cfg, WEIGHTS, YOLO_YAML, resume_path=resume_path)
    print(trained)
else:
    print("SKIP train; không có GPU training tự động khi Run all")''')
    md("## 13. Chọn checkpoint và mAP ký tự trên phần validation đã gán đủ bbox")
    code('''SELECTED_CHECKPOINT = Path(EVALUATION_CHECKPOINT) if EVALUATION_CHECKPOINT else LOCAL_RUN / "weights/selection-best.pt"
if not SELECTED_CHECKPOINT.is_file() and not EVALUATION_CHECKPOINT:
    pointer = DRIVE_RUN / "latest-resume.json"
    if pointer.is_file():
        full_resume = runtime.resolve_resume(DRIVE_RUN)
        SELECTED_CHECKPOINT = full_resume.parent / "selection-best.pt"
if RUN_DETECTOR_VALIDATION:
    require("ctx" in globals() and SELECTED_CHECKPOINT.is_file(), "Cần readiness và checkpoint đã train")
    print(runtime.detector_validation(ctx, cfg, SELECTED_CHECKPOINT, YOLO_YAML, EVALUATION / "detector"))
else:
    print("SKIP detector evaluation. Selected path:", SELECTED_CHECKPOINT)''')
    md("""## 14. Đóng băng predicted boxes trên toàn OCR validation

Không dùng GT length/layout khi inference. Confidence/NMS chung cho cả C0/C1/C2;
lưu cả candidate/suppression/error ledger và hash cohort/checkpoint/cache.
Không đổi EVALUATION_ID để ghi đè một cache đã có; dùng ID mới cho thí nghiệm mới.""")
    code('''if RUN_INFERENCE:
    require("ctx" in globals() and SELECTED_CHECKPOINT.is_file(), "Cần readiness/checkpoint")
    cache = runtime.cache_predictions(ctx, cfg, SELECTED_CHECKPOINT, EVALUATION / "cache")
    print("Frozen images:", len(cache))
else:
    print("SKIP inference")''')
    md("""## 15. C0/C1/C2, biểu đồ và case study trên cùng cache

C0 sort-x; C1 rule gap/span; C2 DBSCAN và fallback có ghi lý do.
Noise không bị xóa khỏi chuỗi. Exact/CER gồm cả ảnh lỗi/không detection.
Layout chưa xác minh vẫn unknown. Chỉ số đúng thứ tự ký tự chỉ tính ở ảnh có bbox
đã duyệt: strict gồm thiếu/thừa box; pairwise có ghi support riêng. Đây là bước CPU,
không train lại model.""")
    code('''if RUN_ABLATION:
    require("ctx" in globals(), "Chạy readiness trước")
    summary = runtime.evaluate_frozen(ctx, cfg, EVALUATION / "cache", EVALUATION / "ablation")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    from IPython.display import display, Markdown
    display(Markdown((EVALUATION / "ablation/results.md").read_text(encoding="utf-8")))
else:
    print("SKIP ablation")''')
    md("""## 16. So PARSeq bằng prediction đã export đúng cohort

CSV phải đủ cùng image_id/ground_truth/prediction; không dùng lại số lịch sử nếu
dataset/nhãn đã đổi. Import prediction không tạo ra benchmark tốc độ PARSeq.""")
    code('''if RUN_PARSEQ_COMPARISON:
    require("ctx" in globals() and PARSEQ_PREDICTIONS_CSV, "Cần prediction CSV PARSeq đúng646 IDs/cohort")
    print(runtime.compare_parseq_csv(ctx, PARSEQ_PREDICTIONS_CSV, EVALUATION / "parseq"))
else:
    print("SKIP PARSeq comparison")''')
    md("""## 17. Latency batch1 của nhánh mới — đo riêng khỏi accuracy

20 warmup rồi3 lượt toàn validation, FP32, synchronization, gồm decode/resize/H2D,
model,D2H,NMS,DBSCAN/sort. Hash ảnh kiểm trước đo. Không so với throughput batch32
cũ của PARSeq. So tốc độ trực tiếp cần worker PARSeq đã đo trên cùng GPU/crops.""")
    code('''if RUN_BENCHMARK:
    require("ctx" in globals() and SELECTED_CHECKPOINT.is_file(), "Cần readiness/checkpoint")
    print(runtime.benchmark(ctx, cfg, SELECTED_CHECKPOINT, EVALUATION / "benchmark"))
else:
    print("SKIP benchmark")''')
    md("""## 18. Test cuối — gói riêng, mặc định khóa trước khi đọc payload

Chỉ bật khi model/threshold/DBSCAN đã khóa. Không dùng test để sửa tham số.
Reference chỉ có metadata ID/hash/group/kích thước test, không có transcript test.
Nhánh test không bao giờ được export sang dữ liệu train.""")
    code('''if RUN_TEST:
    require(FROZEN_FOR_TEST, "Khóa cấu hình trước đánh giá test")
    require(len(TEST_ARCHIVE_SHA256) == 64, "Cần SHA256 ZIP test")
    from ocr_char.data import stage_archive, validate_dataset
    import shutil
    test_zip = Path("/content/ocr_char_test.zip")
    shutil.copy2(DRIVE_TEST_ARCHIVE, test_zip)
    test_root = stage_archive(test_zip, LOCAL_TEST_DATA, TEST_ARCHIVE_SHA256,
                              allow_test=True, reference=REFERENCE)
    test_ctx = validate_dataset(test_root, allow_test=True, reference=REFERENCE)
    test_output = EVALUATION / "test-final"
    runtime.cache_predictions(test_ctx, cfg, SELECTED_CHECKPOINT, test_output / "cache", partition="test", allow_test=True)
    test_summary = runtime.evaluate_frozen(test_ctx, cfg, test_output / "cache", test_output / "ablation", partition="test", allow_test=True)
    write_json(test_output / "test-summary.json", test_summary)
else:
    print("TEST LOCKED: không mở ZIP/ảnh/nhãn test")''')
    md("## 19. Đồng bộ kết quả thật và biểu đồ lên Drive, kiểm đọc/hash")
    code('''if RUN_EXPORT:
    if EVALUATION.is_dir():
        runtime.sync_artifacts(EVALUATION, DRIVE_RUN / "evaluations" / EVALUATION_ID)
    runtime.sync_artifacts(PREFLIGHT, DRIVE_RUN / "preflight")
    print("Đã sync và kiểm hash. Giữ notebook .ipynb có output để lưu bằng chứng phiên chạy.")
else:
    print("SKIP export")''')
    md("""## Đọc kết quả đúng phạm vi

- mAP thuộc subset có character boxes; exact/CER thuộc toàn cohort OCR được khai báo.
- C2−C1 đo chiến lược gom hàng; C2−PARSeq là so cả hai kiến trúc.
- CPU kiểm cú pháp/fixture không chứng minh A100 forward/train pass.
- Chưa có nhãn bbox thì hoàn thành annotation pilot trước, không bật train để thử ZIP transcript.
- Trường hợp ảnh–nhãn nghi vấn phải có amendment riêng; không tự sửa để tăng metric.

Nguồn: thiết kế `docs/thiet-ke-baseline-ocr-yolo-dbscan-2026-11-01.md`;
[Ultralytics8.3.241](https://github.com/ultralytics/ultralytics/tree/v8.3.241),
[DBSCAN1.6](https://scikit-learn.org/1.6/modules/generated/sklearn.cluster.DBSCAN.html).
Các helper/API đã chuẩn bị thực thi, nhưng GPU và dữ liệu bbox mới chưa được chạy trong lúc tạo notebook.""")
    notebook = nbformat.v4.new_notebook(cells=cells)
    notebook.metadata = {"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
                         "language_info":{"name":"python","version":"3.12"},
                         "colab":{"name":OUTPUT.name},"accelerator":"GPU",
                         "ocr_char":{"bundle_sha256":digest,"helper_sha256":hashes,"authoring_training_runs":0}}
    for index, cell in enumerate(notebook.cells): cell.id=f"ocr-char-{index:03d}"
    nbformat.validate(notebook)
    nbformat.write(notebook, OUTPUT)
    print(json.dumps({"notebook":str(OUTPUT),"cells":len(cells),"bytes":OUTPUT.stat().st_size,
                      "bundle_sha256":digest},ensure_ascii=False))
    return OUTPUT


if __name__ == "__main__": build()
