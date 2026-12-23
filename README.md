# Nhận dạng biển số xe Việt Nam: YOLO11 + PARSeq

Tiểu luận chuyên ngành (TLCN) và khóa luận (KLTN), Trường ĐH Công nghệ Kỹ thuật TP.HCM.

| | |
|---|---|
| Sinh viên | Trương Tấn Sang, MSSV 23110300 |
| Ngành | Trí tuệ nhân tạo, khóa 2023–2027, Khoa Công nghệ Thông tin |
| Giảng viên hướng dẫn | ThS. Đoàn Minh Trí |
| Đề tài TLCN | Nhận dạng biển số xe Việt Nam một hàng và hai hàng trên ảnh tĩnh bằng YOLO11, PARSeq và gom cụm DBSCAN |

Hệ thống nhận ảnh chụp xe và trả về chuỗi biển số. Có hai bước: **phát hiện** vị trí biển rồi **đọc ký tự** trên biển. Biển hai hàng được xử lý riêng bằng cách gom cụm vị trí ký tự (CC-DBSCAN).

> Repo này chứa **code, test, notebook huấn luyện và nhật ký thực nghiệm**. Dữ liệu ảnh, trọng số model và báo cáo Word **không** nằm trong repo (xem [mục 6](#6-những-gì-không-có-trong-repo)).

## 1. Quy trình xử lý

```mermaid
flowchart LR
    A[Ảnh đầu vào] --> B[Detector<br/>YOLO11n]
    B -->|bounding box| C[Cắt biển]
    C --> D[OCR<br/>PARSeq-Ti]
    D --> E{Biển hai hàng?}
    E -->|có| F[Gom cụm ký tự<br/>CC-DBSCAN repack]
    E -->|không| G[Chuỗi biển số]
    F --> G
```

| Thành phần | Mô hình | Ghi chú |
|---|---|---|
| Detector | YOLO11n (D1 dùng YOLO11s làm baseline) | Một lớp `plate`. Bản dùng cuối là **D6**: tinh chỉnh với ảnh nền BDD100K để giảm nhận nhầm, rồi tinh chỉnh với ảnh đường phố |
| OCR | PARSeq-Ti | Bản dùng cuối là **T4**: dữ liệu thật + dữ liệu sinh, tăng cường phối cảnh 3D, thu nhỏ ảnh và 939 ảnh bổ sung |
| Bộ ký tự | 34 ký tự | `0123456789ABCDEFGHJKLMNPQRSTUVXYZĐ`. Không có I, O, W, và **Đ khác D** |

Hai chuỗi tên mô hình **không trùng nhau**: detector gọi là D1 đến D6, OCR gọi là M0, M2, F, T1 đến T4. Trong nhật ký cũ, D5 và D6 còn được gọi là "M0" và "M1" ở mục test detector.

## 2. Kết quả đã đo

Số liệu nằm ở nhật ký [`docs/nhat-ky-thuc-nghiem-colab.md`](docs/nhat-ky-thuc-nghiem-colab.md). Mỗi dòng ghi rõ tập đo. Ba tập test đã mở một lần và không dùng để chọn model.

### OCR (đọc đúng cả chuỗi)

| Mô hình | Tập | Đúng cả chuỗi | CER |
|---|---|---|---|
| M0 (baseline, chỉ ảnh thật) | validation, 646 crop | 514 (79,57%) | 6,53% |
| M2 (CC-DBSCAN repack) | validation, 646 crop | 526 (81,42%) | 6,57% |
| F | validation, 646 crop | 523 (80,96%) | 6,34% |
| **T4** | validation, 646 crop | **530 (82,04%)** | **5,90%** |
| M0 | **test** archive8, 654 crop | 494 (75,54%) | 7,67% |
| F | **test** archive8, 654 crop | 509 (77,83%) | 7,49% |

Trên validation, T4 so với F có p = 0,21 (McNemar), nên **chưa kết luận được T4 tốt hơn F một cách có ý nghĩa thống kê**. T4 chưa có số trên test archive8. Nhãn của tập test OCR là nhãn nguồn, chưa được người duyệt.

### Detector

| Mô hình | Tập | Kết quả |
|---|---|---|
| D1 (YOLO11s) | validation VNLP | mAP50 99,50%, mAP50-95 84,74% |
| D6 | **test** VNLP, 3.722 ảnh | mAP50-95 0,8396 |
| D5 | **test** VNLP, 3.722 ảnh | mAP50-95 0,8414 |

Ảnh VNLP phần lớn chụp ở trung tâm đăng kiểm (một xe, biển lớn), nên mAP gần 100% ở đây **không phản ánh** chất lượng trên ảnh đường phố.

### Toàn quy trình (D6 + T4)

| Tập | Điều kiện | Kết quả |
|---|---|---|
| 600 ảnh validation VNLP (nhãn nguồn) | ảnh 640 | đúng cả chuỗi 582/600 (97,0%), CER trung bình 0,56% |
| **Test** đường phố độc lập, 35 biển đọc rõ | ảnh 640 | 24/35 (68,57%), CER 25,60% |
| **Test** đường phố độc lập, 35 biển đọc rõ | ảnh 1280 | 31/35 (88,57%), CER 6,14% |

Cỡ ảnh đầu vào ảnh hưởng mạnh. Trên ảnh đường phố, độ phân giải 640 yếu hơn hẳn 1280 vì biển nhỏ. Trên test đường phố, phát hiện của D6 ở 1280 đạt P 0,637, R 0,368, F1 0,467.

D6 so với D5 trên test đường phố (đối chứng đặt ra sau khi đã xem kết quả, ở 1280): số khung nhận nhầm giảm từ 348 xuống 70 (giảm 79,89%), recall không khác biệt có ý nghĩa.

Không suy độ chính xác toàn quy trình bằng cách nhân độ chính xác hai mô hình. Các số toàn quy trình ở trên đều đo trực tiếp.

## 3. Cấu trúc repo

| Đường dẫn | Nội dung |
|---|---|
| [`scripts/`](scripts/) | Khoảng 200 script Python và PowerShell: chuẩn bị và kiểm tra dữ liệu (`vnlp_*`, `data6_*`, `archive8_*`, `prepare_*`), dựng notebook Colab (`build_colab_*`, `build_ocr_*`), app duyệt nhãn (`hard_case_review*`, `multiclass_detection_review*`, `vnlp_s3_review_app`), đánh giá (`evaluate_*`, `val_*`, `*_probe.py`) |
| [`notebooks/`](notebooks/) | Notebook Colab (`.ipynb`) và runtime Python: `colab_plate_runtime.py`, `ocr_char/`, `ocr_tilt3d/`, `street_finetune/`, `multiclass_detection/`. Mỗi nhánh có `README-*.md` riêng |
| [`tests/`](tests/) | Test `pytest` cho script xử lý dữ liệu, app duyệt nhãn, augmentation, OCR |
| [`char_yolo_to_text/`](char_yolo_to_text/) | Chuyển nhãn ký tự YOLO của một dataset Roboflow thành chuỗi biển số (xem README trong thư mục) |
| [`docs/`](docs/) | Báo cáo kết quả, bàn giao, QA dữ liệu theo ngày. Quan trọng nhất: [`nhat-ky-thuc-nghiem-colab.md`](docs/nhat-ky-thuc-nghiem-colab.md), [`tong-hop-cac-luot-train-2026-11-08.md`](docs/tong-hop-cac-luot-train-2026-11-08.md), [`ket-qua-ket-hop-doi-mot-2026-12-14.md`](docs/ket-qua-ket-hop-doi-mot-2026-12-14.md). Thư mục [`docs/hoc-du-an/`](docs/hoc-du-an/) có 7 bài ôn dự án |
| `audit_plate_dataset.py`, `finalize_audit_report.py` | Kiểm tra tập dữ liệu biển số và dựng báo cáo kiểm tra |

## 4. Dữ liệu

| Tập | Dùng cho | Quy mô |
|---|---|---|
| VNLP | Detector | 29.784 train, 3.723 validation, 3.722 test. Bản gộp archive9: 29.942 train |
| archive8 | OCR | 5.211 ảnh thật + 4.252 ảnh sinh (train), 646 validation, 654 test |
| BDD100K (ảnh nền) | Giảm nhận nhầm | 435 train, 109 holdout |
| Ảnh đường phố | Phát triển | 162 ảnh (361 biển), nhãn đã kiểm thủ công |
| Test đường phố độc lập | Đánh giá cuối | 150 ảnh, 334 biển (35 biển đọc rõ, 293 ký tự), 35 ảnh nền khó |

Nguyên tắc dữ liệu của dự án:

- Không sửa dữ liệu gốc và không sửa chia train/validation/test. Mọi thao tác làm trên bản sao.
- Cả ba tập test đã mở một lần. Chọn model, checkpoint và ngưỡng chỉ dựa trên validation.
- Nhãn do công cụ tạo ra được đánh dấu riêng (`AI_visual_review`, `human_confirmed = false`) cho đến khi người duyệt.
- Test đường phố độc lập kiểm 0% trùng lặp với 109.451 ảnh tham chiếu.

## 5. Chạy lại

Repo **không có** `requirements.txt` hay `pyproject.toml`. Môi trường tách làm hai nhóm:

- **Detection** (Ultralytics, Torch, OpenCV, matplotlib): môi trường dùng khi chạy YOLO. Bản đã dùng: Ultralytics 8.3.241, Torch 2.9.1.
- **OCR** (Torch, timm, scikit-learn): môi trường dùng khi chạy PARSeq. Bản đã dùng: Torch 2.2.1, timm 0.9.16.

Huấn luyện chạy trên Google Colab (A100 hoặc L4) bằng các notebook trong [`notebooks/`](notebooks/). Máy local chỉ dùng cho xử lý dữ liệu, suy luận, đánh giá và dựng báo cáo, chạy bằng CPU.

Chạy test cho từng file:

```bash
python -m pytest tests/test_vnlp_split_dataset.py
```

Chưa có lệnh nào chạy toàn bộ bộ test thành công trên một môi trường duy nhất. Một số test cần `torch` hoặc `ultralytics`, nên chạy trong môi trường tương ứng.

## 6. Những gì không có trong repo

- **Ảnh và nhãn** của VNLP, archive8, BDD100K, ảnh đường phố: dung lượng lớn, và một số nguồn có giấy phép cần kiểm tra riêng.
- **Trọng số model** (`.pt`): lưu ở Google Drive và máy local của tác giả.
- **App demo** (Streamlit, chạy detector D6 + OCR T4): nằm ngoài repo này.
- **Báo cáo Word** và slide.

## 7. Hạn chế

- Mỗi tập test chỉ mở một lần. Phần lớn cấu hình chỉ huấn luyện một seed.
- Test VNLP cùng miền (trung tâm đăng kiểm) với validation.
- Test đường phố chỉ có 35 biển đọc rõ, và đối chứng D6 so với D5 làm sau khi đã có kết quả.
- Chưa có nhãn bố cục một hàng hay hai hàng cho archive8, nên chưa tách riêng được tác động của bước repack.
- Chưa đánh giá chéo trên bộ dữ liệu công khai khác.

## 8. Giấy phép

Code trong repo phát hành theo giấy phép [MIT](LICENSE). Giấy phép này **không áp dụng** cho dữ liệu và model bên thứ ba (VNLP, archive8, BDD100K, Ultralytics YOLO11, PARSeq). Mỗi nguồn có giấy phép riêng, cần xem trước khi dùng. Ultralytics YOLO11 theo AGPL-3.0 hoặc giấy phép doanh nghiệp.

## 9. Hướng phát triển

Chưa chạy, để dành cho khóa luận: detector nhiều lớp (`plate`, `car`, `motorcycle`, `truck`, `bus`, `traffic_sign`) để giảm số khung nhận nhầm. Kế hoạch ở [`docs/superpowers/plans/2026-11-04-multiclass-plate-detection.md`](docs/superpowers/plans/2026-11-04-multiclass-plate-detection.md).
