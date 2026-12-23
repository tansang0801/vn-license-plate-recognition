# Multiclass Plate Detection Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. Default for this workspace: execute inline; do not create agents or new chats solely for this plan.

**Goal:** Thử nghiệm detector 6 lớp để giảm nhận nhầm plate, với dữ liệu đủ nhãn và run một lớp đối chứng trên cùng ảnh.

**Architecture:** Tạo dataset đa lớp và công cụ duyệt riêng; giữ nguyên các bộ một lớp. Một notebook Colab tạo M1/M6 từ cùng checkpoint, cùng split và augmentation; evaluator đọc score plate theo đúng đường app. App chỉ được hỗ trợ và chuyển model sau khi ứng viên qua tiêu chí đánh giá.

**Tech Stack:** Python, YOLO11n/Ultralytics 8.3.241, môi trường Torch/TorchVision hiện có được kiểm thực CPU/CUDA; PIL/NumPy, pytest, nbformat, JSON/YOLO labels.

**Spec:** [Thiết kế và tiêu chí](D:/ChatGPT/TLCN-KLTN/docs/superpowers/specs/2026-11-04-multiclass-plate-detection-design.md).

## Global Constraints

- Class IDs cố định: `0 plate`, `1 car`, `2 motorcycle`, `3 truck`, `4 bus`, `5 traffic_sign`.
- Không tự train local, cài package, tải dataset/model hoặc thay checkpoint/config app. Tạo notebook có RUN_SETUP/RUN_TRAIN/RUN_TEST mặc định False.
- Ảnh/nhãn nguồn và tiến độ duyệt cũ bất biến. Bộ mới: `D:/TLCN/hard-cases/multiclass-detection-20261104-v001`; bằng chứng: `D:/ChatGPT/TLCN-KLTN/artifacts/multiclass-detection-20261104-v001`.
- Chỉ ảnh hoàn thiện toàn bộ sáu lớp mục tiêu được vào dataset. Không coi “không có plate” là “không có object”.
- Nhãn AI có `annotation_origin=AI_visual_review`, `human_confirmed=false`; gợi ý model không tự thành nhãn.
- Chia nhóm trước augment; ảnh cùng cảnh/video/ảnh cha/crop cùng split. Split/hạn chế lịch sử giữ riêng ưu tiên hơn tỷ lệ 70/15/15.
- Dữ liệu test cũ chỉ dùng metadata chống trùng, không mở payload. Test mới có gate đọc; chỉ đánh giá sau khi khóa lựa chọn trên validation.
- M0 là checkpoint app SHA256 `7e861ab33804f2c588a08e915dfc61a479be730f0c89b482f20bcc00aa67a00f`. Chụp lại hash đầu lượt thực hiện, nếu người dùng đã đổi model thì ghi nhận thay đổi và lập binding mới, không ghi đè.
- Input640/confidence0.25/NMS0.7/max_det300 là phép so sánh chính; chỉ gửi `plate` sang OCR.
- Workspace hiện không có Git repository; lưu snapshot/checksum/nhật ký, không tạo repo chỉ để thực hiện bước commit của workflow.

## File map

Tất cả đường dẫn sau tương đối với `D:/ChatGPT/TLCN-KLTN`, trừ đường dẫn app bắt đầu `D:/app`.

| File mới | Trách nhiệm |
|---|---|
| `notebooks/multiclass_detection/contract.py` | Ánh xạ lớp, record schema, kiểm tính đầy đủ/hash/split |
| `scripts/audit_multiclass_detection_sources.py` | Inventory/stream nhãn BDD, nguồn/cảnh/trùng/lịch sử |
| `scripts/prepare_multiclass_detection_review.py` | Tạo queue, import nhãn nguồn/gợi ý với trạng thái chưa duyệt |
| `scripts/multiclass_detection_review.py` và `scripts/multiclass_detection_review.html` | API/UI duyệt object có class ID, revision, provenance; chạy riêng cổng 8768 |
| `scripts/build_multiclass_detection_dataset.py` | Đóng băng dataset, xuất cùng ảnh cho M1/M6, checksum |
| `notebooks/multiclass_detection/runtime.py` | Khởi tạo head, loader/augmentation chung, train/resume/sync |
| `notebooks/multiclass_detection/evaluation.py` | Score plate, TP/FP/FN, nhóm lỗi, bootstrap, báo cáo |
| `scripts/build_colab_multiclass_detection_notebook.py` | Đóng gói helper, cell có gate, notebook tự chứa |
| `notebooks/train_yolo11n_multiclass_finetune.ipynb` | Notebook bàn giao Colab |
| `tests/test_multiclass_detection_{data,review,runtime,evaluation}.py` | Contract/integration/CPU fixture thực |
| `D:/app/tests/test_multiclass_detection_checkpoint.py` | Contract model nhiều lớp và hồi quy một lớp khi tới bước app |

Không sửa helper/notebook một lớp đã đóng băng để phục vụ run mới. Chỉ đọc `scripts/fullframe_campaign.py`, `scripts/hard_case_review.py`, và `notebooks/background_finetune/*` để tái sử dụng quy tắc đã có.

## Task 1 — Inventory và khóa schema sáu lớp

**Files:** Tạo `contract.py`, `audit_multiclass_detection_sources.py`, `tests/test_multiclass_detection_data.py`; xuất `source-audit.json`, `class-map.json`, `annotation-policy.md` vào artifact mới.

**Interfaces:** `iter_bdd_frames(path: Path) -> Iterator[dict]`; `map_bdd_category(name: str) -> int | None`; `validate_record(record: dict) -> None` (raise ValueError khi sai); `audit_sources(config: dict) -> dict`.

- [ ] Chụp hash checkpoint/config, manifest nguồn và các annotation nguồn; chỉ đọc payload được phép. Kiểm cả BDD train/val JSON và đường ảnh tương ứng.
- [ ] Đọc BDD dạng stream JSON-array; không `json.load()` toàn file train 1,45 GB. Giới hạn record buffer 64 MiB; lỗi record/EOF phải có tên file và frame, không im lặng bỏ frame.
- [ ] Map `car→1`, `motor|motorcycle→2`, `truck→3`, `bus→4`, `traffic sign|traffic_sign→5`. Các lớp còn lại, lane/drivable polygon không chuyển thành object sáu lớp. Lớp BDD không được ánh xạ thành plate.
- [ ] Record mới gồm image_id, source_path/hash, width/height, source_dataset/split, video_id/group_id, split, annotation_status, objects và history. Object gồm object_id, class_id, bbox_xyxy, annotation_origin, reviewer, human_confirmed. Cờ `labels_complete_for_classes` phải đủ `[0,1,2,3,4,5]` trước export.
- [ ] Viết fixture cụ thể rồi chạy test fail trước implementation. Dùng ví dụ:

```python
def test_bdd_motor_alias_and_non_detection_labels():
    assert map_bdd_category('motor') == 2
    assert map_bdd_category('traffic sign') == 5
    assert map_bdd_category('lane') is None
    assert map_bdd_category('person') is None
```

- [ ] Thêm fixture lớp ngoài 0..5, bbox NaN/đảo/tràn biên, record thiếu ảnh, hai object khác lớp lồng nhau hợp lệ, split conflict cùng video và plate audit còn pending phải bị chặn export.
- [ ] Chạy test data trên CPU; xuất số ảnh khả dụng theo domain/lớp/cảnh và số thiếu nhãn plate. Chưa công bố dataset train-ready từ việc chỉ có nhãn BDD.

**Gate:** Ánh xạ có test; inventory có số đếm thực và hash. Thiếu nguồn nhãn/ảnh hoặc còn loại class chưa định nghĩa thì dừng phần tương ứng, không gán nhãn rỗng thay thế.

## Task 2 — Duyệt nhãn đa lớp và chuẩn bị cohort pilot

**Files:** Tạo queue builder, review API/UI riêng, `tests/test_multiclass_detection_review.py`.

**Interfaces:** `build_review_queue(config: dict) -> Path`; `submit_review(image_id: str, expected_revision: int, decision: dict) -> dict`; `export_reviewed_records(root: Path) -> list[dict]`.

- [ ] Tạo mục tiêu ứng viên khoảng 1.200 ảnh, dự kiến 800 BDD + 400 Việt Nam, không cố đủ số bằng cách giữ ảnh mờ. Chọn đủ xe máy, ô tô/xe tải/xe buýt, biển nhỏ/xa, thiếu sáng, chữ xe/logo/bảng quảng cáo. Quét nguồn video/cảnh và lịch sử giữ riêng trước khi chọn.
- [ ] Nhập nhãn BDD làm annotation nguồn, chưa xác nhận đầy đủ plate. Nhập 27 bbox AI cũ đúng provenance vào bản sao record, chưa tự đánh dấu đủ lớp xe/biển báo. Các ca debug cũ không thành test cuối.
- [ ] UI có chọn lớp khi vẽ, màu/tên từng lớp và tùy chọn lọc; hỗ trợ hai bbox lồng nhau. “Không có plate” vẫn cho phép car/truck/sign có nhãn; “không có object” chỉ dùng khi cả sáu lớp đều vắng mặt.
- [ ] API kiểm expected_revision trước ghi. Không cho client giả human_confirmed=true khi reviewer là AI; giữ nhãn nguồn và lịch sử chỉnh sửa từng object. Ảnh quá mờ/không kiểm đủ mọi lớp vào uncertain, không vào train.
- [ ] Duyệt độc lập trên ảnh gốc rồi overlay/crop QA; prediction chỉ tham khảo. Làm trước 300 ảnh hoàn thiện train/validation để kiểm quy trình; chưa đánh giá test mới.
- [ ] Test HTTP: revision cũ trả conflict và giữ nguyên dữ liệu; thiếu một lớp được xác nhận không export; tên/class không khớp bị chặn; ảnh car-only có object car và không bị gọi là empty background; nhãn AI roundtrip giữ human_confirmed=false.
- [ ] Xuất gallery có ảnh gốc, overlay, trạng thái từng lớp và nguồn nhãn; QA trực tiếp các ca LUXURY, logo xe và biển quảng cáo, không dùng OCR thành bằng chứng vùng đó là plate.

**Gate:** 300 ảnh pilot đủ nhãn sáu lớp theo policy; mỗi lớp phụ có ít nhất 100 instance train và plate ít nhất 500 instance train trước pilot GPU. Đây là ngưỡng kiểm tính khả thi, không bảo đảm tổng quát hóa. Nếu thiếu lớp/cảnh thì bổ sung queue, không đổi lớp giữa run.

## Task 3 — Dataset bất biến và phép so sánh công bằng

**Files:** Tạo dataset builder; thêm test data cho hash, split, YOLO roundtrip và hai arm.

**Interfaces:** `build_dataset(review_root: Path, output: Path) -> dict`; `project_plate_labels(objects: list[dict]) -> list[dict]`; `validate_dataset(root: Path, allow_test: bool = False) -> dict`.

- [ ] Khóa nhóm nguồn/cha/crop/video trước split và trước augmentation. Giữ BDD official val ngoài train; khóa nguồn 109 background holdout cũ; kiểm exact pixel/hash và pHash như cờ cần review, không tuyên bố pHash chứng minh độc lập cảnh.
- [ ] Tạo hai label view trên cùng danh sách ảnh: M6 đủ sáu lớp, M1 chỉ plate. Chỉ M1 được có label rỗng cho ảnh có xe nhưng không có plate. Cùng image IDs và group/split trong cả hai view.
- [ ] Ghi manifest schema `multiclass-plate-dataset/1`, class-map, annotation provenance, per-class counts, SHA, label completeness, source/history overlap report. Gói train/validation tách test để gate diễn ra trước mở payload.
- [ ] Tỷ lệ mục tiêu 70/15/15; audit báo tỷ lệ thực sau ràng buộc nhóm, không bẻ scene để đạt đúng phần trăm. Cần ít nhất 100 ảnh không có plate và 300 plate có nhãn trong validation/test mới cộng lại; thống kê riêng domain Việt Nam.
- [ ] Test cụ thể:

```python
def test_plate_projection_preserves_geometry_and_ignores_car():
    objs = [dict(class_id=1, bbox_xyxy=[0,0,100,100]),
            dict(class_id=0, bbox_xyxy=[20,60,40,70])]
    assert project_plate_labels(objs) == [objs[1]]
```

- [ ] Đọc lại toàn bộ nhãn YOLO xuất ra, denormalize và so bbox/class với manifest; label 0-byte chỉ khi đúng arm không có target. Kiểm ZIP CRC/SHA, đường ZIP không traversal, không trùng image ID khác nội dung, không val/test vào train.

**Gate:** Snapshot có version/hash và mọi group đúng split; 26 ảnh uncertain cũ và nhãn thiếu lớp không lọt vào gói. Nếu chưa đủ test Việt Nam độc lập, chỉ cho pilot/development, chặn model promotion.

## Task 4 — Runtime sáu lớp, augmentation và notebook Colab

**Files:** Tạo `runtime.py`, generator, notebook, `tests/test_multiclass_detection_runtime.py`; đọc helper background/geometry cũ, không sửa chúng.

**Interfaces:** `initialize_model(checkpoint: Path, class_names: dict[int,str], seed: int) -> tuple[model,dict]`; `prepare_pair_sample(record: dict, seed: int, epoch: int) -> dict`; `run_arm(config: dict) -> dict`; `sync_verified(run_dir: Path, drive_dir: Path) -> dict`.

- [ ] CPU fixture model nhỏ nc=1 → nc=6: chuyển tensor tương thích, row plate và bias giữ nguyên ở các nhánh classification; khởi tạo phụ bằng seed. Tạo `initialization-transfer.json` liệt kê tensor copied/initialized/rejected. Không dựa vào tính năng mới chỉ có trên Ultralytics main.
- [ ] Test đầu ra box + score plate trước train khớp model gốc trong FP32, tolerance 1e-5; tensor phụ có gradient khi backward. Trọng số nguồn không thay đổi. Không khớp thì block run và báo tensor gây khác biệt.
- [ ] Dùng augmentation B chung: p=.5, scale=.7..1.3, degrees=±5, translate=±.05, min_visibility=.9, min_side_px=2, max_attempts=8. Giữ class_id/object_id đi cùng bbox. Chốt hình biến đổi dựa trên toàn bộ sáu lớp trước khi lọc M1. Photometric đọc đúng cấu hình helper cũ và ghi giá trị/hash trong run config; cùng image/epoch/seed cho hai arm.
- [ ] Test identity/scale/rotate bbox ở hai lớp lồng nhau, ảnh rỗng, car-only, biển chạm biên, fallback không đổi class; sample M1/M6 phải có cùng tensor ảnh và cùng bbox plate sau augmentation.
- [ ] Tạo notebook: config → mount/paths → setup riêng có gate → inventory/NMS CPU+CUDA → stage/hash → audit/preview → smoke → pilot → train → validation → export/sync; cell resume tách rõ run bị ngắt với fine-tune mới.
- [ ] Smoke dùng model tạm trên mixed batch, car-only và batch không có cả sáu lớp: loss/gradient hữu hạn, target rỗng shape đúng; không optimizer update, không làm checkpoint khởi tạo.
- [ ] Pilot M1/M6: 10 epoch/arm, seed20261104; run chính chỉ sau pilot/data gate: 30 epoch/arm, seeds20261104 và20261105. Batch8, nbs8, input640, SGD lr0=.001/lrf=.01/weight_decay=.0005/warmup2, AMP=False, optimizer step/sampler/augmentation được ghi. Không đổi size/tiling cùng lúc.
- [ ] Giữ `best.pt`, `last.pt`, full-state `weights/resume-last.pt`, results.csv, config/fingerprint, environment.json, augmentation-epochs.json và generation receipts. Copy Drive rồi read-back SHA trước báo synced; không hứa thời gian GPU nếu chưa đo.
- [ ] Chạy CPU fixtures, AST/nbformat và ZIP roundtrip; bàn giao vào `D:/TLCN/notebook/multiclass-detection-20261104-v001`. Không cài môi trường/chạy GPU từ máy local trong bước bàn giao.

**Gate:** Notebook thực thi được các bước CPU với fixture, loss thực hữu hạn và chuyển head đúng. GPU train chỉ chạy khi người dùng chủ động bật cell Colab; không tự bật RUN_TRAIN.

## Task 5 — Đánh giá plate ở đúng ngưỡng app

**Files:** Tạo `evaluation.py`, `tests/test_multiclass_detection_evaluation.py`, report JSON/CSV/HTML trong run artifacts.

**Interfaces:** `plate_predictions(raw, nc: int, plate_id: int = 0)` trả tensor `[B,5,N]`; `evaluate_cache(records: list[dict], predictions: dict, output: Path) -> dict`; `compare_arms(reports: dict, group_seed: int = 20261104) -> dict`.

- [ ] Với tensor YOLO `[B,4+nc,N]`, ghép bốn tọa độ và đúng channel `4+plate_id` trước NMS một lớp. Không lấy class0 của model COCO làm plate, không argmax lớp phụ rồi bỏ score plate. Cùng hàm/profile cho M0/M1/M6.
- [ ] Cache raw/predictions bound SHA của ảnh/checkpoint/preprocessing. Đếm TP/FP/FN tại conf.25/NMS.7/maxdet300, matchingIoU.5 một-một; duplicateprediction là FP. Chạy mAP50-95 plate riêng và auxiliary-class metrics riêng.
- [ ] Fixture tối thiểu:

```python
def test_plate_channel_not_auxiliary_max():
    raw = torch.zeros(1, 10, 1)  # 4 + 6 classes
    raw[:, 4, :] = .30          # plate
    raw[:, 5, :] = .95          # car
    assert plate_predictions(raw, nc=6)[0,4,0].item() == pytest.approx(.30)
```

- [ ] Kiểm matching đối tượng lồng nhau, nhiều prediction một GT, zero-prediction/zero-GT và NaN; recall không có GT phải null, không thành 100%. Chưa đủ nhãn phải báo partial coverage và không dùng làm gate triển khai.
- [ ] Báo riêng VN/BDD, biển nhỏ (diện tích bbox plate dưới 32² pixel sau letterbox640), ngày/đêm và nhóm lỗi chữ xe/logo/bảng quảng cáo/cửa sổ. Nhóm chưa biết thuộc tính ghi unknown, không tự suy diễn.
- [ ] M0 vs M1 đo tác dụng thêm dữ liệu; M1 vs M6 mới đo lợi ích thực tế của thử nghiệm đa lớp. Không dùng mAP tổng sáu lớp thay cho khả năng bắt plate.
- [ ] Kiểm tiêu chí đề xuất: FP/ảnh VN giảm ≥30% so M1, recall giảm ≤1 điểm phần trăm; kiểm hai seed và bootstrap ghép cặp theo group, 2.000 resamples, CI95%. Nếu mẫu/CI không đủ chứng cứ, giữ kết luận chưa rõ và chưa đổi app. Độ trễ p95 tăng ≤20% trên cùng máy/profile, benchmark 10 warmup + 100 ảnh lặp cùng thứ tự.
- [ ] Chọn checkpoint theo validation plate metrics/tiêu chí đã khóa. Test mới chỉ được mở một lần khi candidate/config đã khóa; log test-access receipt. Test cũ vẫn giữ nguyên.

**Gate:** Có kết quả đúng operating point, đối chứng công bằng, bao phủ nhãn và các giới hạn mẫu. Kết quả pilot không được quảng bá thành chất lượng production.

## Task 6 — Hỗ trợ app và bàn giao có khả năng quay lại model cũ

**Files:** Khi candidate đạt gate mới sửa `D:/app/core/checkpoint_loader.py`, `D:/app/workers/detection_worker.py`; thêm `D:/app/tests/test_multiclass_detection_checkpoint.py`; chạy lại test detection/checkpoint/pipeline hiện có. Không sửa OCR.

- [ ] Tách contract native 1-class hiện có với contract 6-class đúng map/hash; không bỏ các guard version/task/shape/finite-weights. Giữ hỗ trợ custom checkpoint một lớp cũ.
- [ ] Giữ `model.names` thật của checkpoint; không ghi đè sáu lớp thành `{0:'plate'}`. Thêm `plate_predictions` trước `single_class_nms` hiện có; output gửi pipeline vẫn chỉ plate, class0/nameplate, tọa độ ảnh gốc.
- [ ] Test loader chặn thiếu/đổi map, sai nc/output shape, weight nonfinite và checkpoint COCO không phải ứng viên. Test regression cùng tensor một lớp cho output cũ; mock OCR chứng minh car/sign không thành crop OCR.
- [ ] Chạy candidate từ đường riêng, không chép đè `models/detection/best.pt`. So app với evaluator trên cùng ảnh/ngưỡng, bao gồm hai ca LUXURY/bảng quảng cáo; so bbox/conf với tolerance1e-5 và p95.
- [ ] Chuẩn bị báo cáo model-card, bundle SHA, đường checkpoint cũ/mới, config trước/sau và thao tác quay lại. Chỉ thay config/model app khi người dùng yêu cầu triển khai candidate có kết quả reviewable.
- [ ] Ghi mỗi lượt vào `D:/ChatGPT/TLCN-KLTN/docs/nhat-ky-thuc-nghiem-colab.md` và `D:/app/docs/nhat-ky-chay-app.md`: dữ liệu/hash, loại nhãn, run/seed, metrics thật, sync, lỗi và giới hạn. Không nói đã train/triển khai khi mới tạo notebook.

**Gate:** Hồi quy một lớp đạt, ứng viên lọc đúng plate, không tự thay OCR hay mặc định app, rollback đã kiểm.

## Thứ tự thực hiện và đầu ra người dùng nhận

1. Audit + quy tắc sáu lớp + queue chọn lọc, không lấy toàn bộ 100.000 ảnh vào train.
2. Pilot 300 ảnh đầy đủ nhãn và gallery QA, mở rộng về mục tiêu 1.200 khi có đủ nguồn phù hợp.
3. Dataset versioned + notebook Colab hai arm + đầy đủ smoke/resume/sync.
4. Báo cáo M0/M1/M6 riêng plate, rồi mới tích hợp ứng viên đạt tiêu chí vào app.

## Kiểm tra kế hoạch trước bàn giao

- [x] Đã kiểm nhãn BDD thật trên máy, ghi rõ mới đọc mẫu và file có cả polygon.
- [x] Đã kiểm rào cản nc=1 trong app và helper dataset một lớp; có task tương ứng.
- [x] Đã phân biệt crop không có plate với background rỗng của sáu lớp.
- [x] Có đối chứng cùng ảnh/augmentation, chuyển head có kiểm chứng, cùng operating point app.
- [x] Có provenance AI, split/history/test gates, benchmark VN và tiêu chí không triển khai khi bằng chứng thiếu.
- [x] Có file/interface/test fixture cụ thể; bước thực hiện tiếp theo là Task1, chưa có task triển khai nào được đánh dấu hoàn tất.
