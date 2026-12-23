# Nhật ký thực nghiệm Colab — nhận diện biển số Việt Nam

Người dùng yêu cầu ngày 06/10/2026: sau mỗi lần chạy, ghi lại kết quả để phục vụ báo cáo. Khi nhận notebook, output hoặc ảnh kết quả mới, cập nhật nhật ký này và lưu bằng chứng trong `artifacts/colab-experiments/`. Mỗi lần dùng một mã riêng; giữ lịch sử lỗi, sửa lỗi và các lần chạy thất bại. Chỉ ghi những gì bằng chứng xác nhận, phân biệt setup, smoke, pilot, train và đánh giá. Không ghi một lần chạy chưa thực hiện thành kết quả.

Notebook trên Colab được người dùng chạy chủ động. Nhật ký được cập nhật khi nhận kết quả; hiện không có kết nối tự động để quan sát tất cả các phiên Colab. Ngày ghi nhận dùng Asia/Saigon; nếu bằng chứng không có giờ chạy thì ghi chưa xác định. Không dùng ngày trong RUN_ID để suy ra thời điểm chạy.

## Danh sách lần chạy

| Mã ghi nhận | Ngày ghi nhận | Thành phần / mục đích | Kết quả | Bằng chứng |
|---|---|---|---|---|
| DET-PREFLIGHT-20261006-001 | 06/10/2026 | Detection: môi trường, dữ liệu, FP32/AMP smoke, mini-run và resume | PASS; pilot/train/test chưa chạy | [Notebook lưu output](../artifacts/colab-experiments/DET-PREFLIGHT-20261006-001/colab_detection_yolo11s_new.ipynb) |
| DET-PILOT-20261006-001 | 06/10/2026 | Detection: chạy lại preflight và pilot, probe toàn validation | Hoàn tất; 268,7477 giây/epoch; VRAM allocated 6,98 GiB /reserved 7,50 GiB, 148,79 ảnh/giây; train/test chưa chạy | [Notebook lưu output](../artifacts/colab-experiments/DET-PILOT-20261006-001/colab_detection_yolo11s_new2.ipynb), [JSON người dùng gửi bổ sung](../artifacts/colab-experiments/DET-PILOT-20261006-001/pilot-reported.json) |
| DET-TRAIN-20261007-001 | 07/10/2026 | Detection baseline A640, tối đa 100 epochs, patience 15, budget 10 giờ | Early stopping sau 27 epoch; best validation epoch 12, mAP50–95=0,847446; checkpoint readback/export validation sau train còn cần chạy | [Notebook có output train](../artifacts/colab-experiments/DET-TRAIN-20261007-001/colab_detection_yolo11s_new3.ipynb), [CSV 27 epoch](../artifacts/colab-experiments/DET-TRAIN-20261007-001/metrics-from-notebook.csv) |

## DET-PREFLIGHT-20261006-001

### Nguồn và phạm vi bằng chứng

- Nguồn: người dùng gửi `C:\Users\PC\Downloads\colab_detection_yolo11s_new.ipynb`; đã lưu bản sao vào dự án, kiểm SHA256 bản sao khớp nguồn.
- SHA256 notebook: `f6b5359bb063d561459bc0d54f710e4c42c6c2d0b585eefccb35a56586471b64`.
- Bundle SHA256: `9795558f921a28952ef82023226e91f05211344d1ba8367497248201614076c3`.
- Helper: `2026.10.06.2`; toàn bộ helper/assets/license nhúng khớp bản bàn giao tại thời điểm kiểm.
- `nbformat` và cú pháp: PASS; 31 cell, 15 code cell, không có output lỗi được lưu. Đây là kiểm local của notebook, tách biệt với output GPU do người dùng chạy.
- Ngày ghi nhận: 06/10/2026; giờ chạy thực tế không có trong bằng chứng.
- RUN_ID cấu hình: `detection-baseline-20261006-v1`; chưa tạo run train baseline.

### Môi trường và cấu hình

| Thuộc tính | Giá trị trong output/cấu hình |
|---|---|
| Model | YOLO11s pretrained COCO, chuyển từ 80 lớp sang một lớp plate |
| GPU | NVIDIA A100-SXM4-40GB; nvidia-smi ghi 40.960 MiB |
| Driver | 580.82.07 |
| Python | 3.13.15 |
| CPU / RAM / disk | 12 CPU; RAM 83 GiB; disk tổng 236 G, free 187 G lúc kiểm |
| Torch / TorchVision | 2.9.1+cu126 / 0.24.1+cu126 |
| torch.version.cuda | 12.6, tách biệt với driver |
| Ultralytics | 8.3.241 |
| NumPy / OpenCV / Pillow | 2.2.6 / 4.10.0.84 / 11.0.0 |
| pip check | No broken requirements found |
| CUDA NMS | PASS qua cell check_environment; kiểm nạp extension trong process mới cũng PASS |
| Input / seed | RGB letterbox 640×640, /255 một lần; seed 20261006 |
| Batch / workers / accumulation cấu hình | 32 / 2 / 1; smoke sử dụng batch 4, mini-run batch 16 theo helper |
| Baseline cấu hình, chưa chạy | 100 epochs tối đa, patience 15, AMP=True, peak_lr=0.001 |
| Budget | GPU_BUDGET_HOURS=None; chưa xác định ngân sách train |
| Các cờ | RUN_SETUP=False, RUN_SMOKE=True, RUN_PILOT=False, RUN_TRAIN=False, RUN_TEST=False |

### Dữ liệu

- Archive cấu hình: `/content/drive/MyDrive/TLCN/datasets/detection_train_validation.zip`.
- Local stage: `/content/plate_inputs/detection_train_validation`.
- Số mẫu thực tế: 29.784 train; 3.723 validation.
- Cell verify_stage và read_manifest đã chạy qua; checksum/snapshot/split được kiểm theo helper nhúng. Output này không in SHA256 archive, nên chưa ghi giá trị SHA256 archive vào nhật ký.
- Fixture hình học/kênh/shape PASS; miền giá trị batch được in là 0.0–0.9411764740943909. Notebook có ảnh preview train/validation.
- RUN_TEST=False; không chạy cell đọc package/manifest/payload test.

### Kết quả smoke và resume

| Phép kiểm | Kết quả đã lưu |
|---|---|
| FP32 | loss 32.06025695800781; 255 tensor gradient, hữu hạn; PASS ngay |
| AMP | loss 32.05834197998047; 255 tensor gradient, hữu hạn; PASS sau scale backoff |
| AMP smoke scaling | 65.536 → 32.768 → 16.384 → 8.192 → 4.096 → 2.048 → 1.024; 6 attempt overflow, attempt thứ 7 thành công |
| Mini-run | 8 optimizer update thành công trên cùng batch train; chỉ kiểm wiring |
| Mini-run scaling | Ban đầu giảm 65.536 xuống 512; 7 attempt bị bỏ trước update đầu; các update sau hữu hạn ở scale 512 |
| Resume | Process mới khôi phục checkpoint, optimizer/scaler/RNG rồi tiếp tục global_step=9; loss 33.579261779785156 |
| Scheduler trong probe | scheduler_restored=False; detection dùng schedule_batch theo step/epoch, không có scheduler object độc lập trong probe |

Loss của 8 update mini-run:

```text
131.59494018554688
131.59494018554688
97.21266174316406
75.00128173828125
60.48998260498047
47.67437744140625
39.237239837646484
37.146759033203125
```

Loss mini-run là loss trên một batch dùng thử, không phải kết quả validation, độ chính xác hoặc bằng chứng khả năng tổng quát. Overflow AMP đã phục hồi bằng GradScaler và gradient sau đó hữu hạn; không gọi các attempt bị bỏ là optimizer update thành công.

### Những phần chưa có kết quả

- Pilot 20 warmup +100 timed batches và đo thời gian toàn validation: chưa chạy, output Pilot disabled.
- Train baseline: chưa chạy, output RUN_TRAIN=False.
- Checkpoint best/last của baseline: chưa có. Checkpoint smoke có mục đích kiểm resume riêng.
- mAP50, mAP50–95, precision/recall baseline và biểu đồ train baseline: chưa có.
- Test cuối: chưa chạy, đang khóa.
- OCR: chưa có notebook/output thực nghiệm để ghi một lần chạy thành công.

### Đoạn có thể dùng trong báo cáo

Đã hoàn thành kiểm tra trước huấn luyện cho baseline Detection YOLO11s trên Google Colab với GPU NVIDIA A100-SXM4-40GB. Môi trường Torch 2.9.1, TorchVision 0.24.1 và CUDA wheel 12.6 đạt kiểm dependency và CUDA NMS. Tập dữ liệu nạp đúng 29.784 ảnh train và 3.723 ảnh validation, vượt qua kiểm checksum và hợp đồng đầu vào. Smoke FP32 và AMP có loss, gradient hữu hạn; AMP cần giảm loss scale ban đầu để phục hồi overflow. Mini-run hoàn tất 8 optimizer update và kiểm resume trong process mới tiếp tục thành công đến bước 9. Kết quả này xác nhận bước tích hợp ban đầu; chưa có kết quả đánh giá baseline vì pilot và huấn luyện đầy đủ chưa chạy.

## Lịch sử xử lý lỗi trước lần PASS đầu tiên

Các sự kiện dưới đây được đối chiếu từ output/ảnh người dùng gửi trong hội thoại. Không có thời điểm chính xác hoặc notebook đầy đủ cho từng lần, nên ghi là lịch sử chẩn đoán, không gán số lần chạy GPU hoặc thời lượng giả.

| Sự kiện | Bằng chứng / xử lý | Trạng thái hiện tại |
|---|---|---|
| VERSION_MISMATCH torch | Runtime chưa đạt version gate; hướng dẫn setup pin và restart session, bổ sung expected/installed vào lỗi | Kiểm môi trường trong notebook mới đã PASS |
| pip check thiếu dependency | IPython thiếu jedi; albumentations/albucore thiếu opencv-python-headless sau setup | Setup sửa optional dependencies, pin jedi/parso và phục hồi cv2; pip check đã PASS |
| ARCHIVE_NOT_FOUND | Đường dẫn thiếu .zip hoặc không tồn tại; liệt kê Drive tìm đúng file | Đã dùng archive train/validation có ledger |
| USE_THE_PROVIDED_PACKAGER | detection-dataset.zip thiếu package.json đúng schema | Archive hiện dùng detection_train_validation.zip đã stage và verify PASS |
| SMOKE_GRADIENT | Helper cũ dừng trước GradScaler backoff; thông báo cũ không in phase | Helper 2026.10.06.2 retry có giới hạn; output mới xác nhận FP32/AMP đều PASS |
| torchvision::nms does not exist | Process mới nạp _C.so và import đúng wheel cu126 thành công; khả năng module cũ trong phiên | Sau restart, cell check_environment gồm CUDA NMS đã PASS |

## Cách ghi các lần tiếp theo

Mỗi lần chạy ghi: mã thực nghiệm, ngày/giờ nếu có, notebook/helper và nguồn bằng chứng, GPU/môi trường, phiên bản/hash dữ liệu, split/count, seed/config/budget, mục đích, trạng thái thành công/thất bại, tài nguyên/thời gian nếu đã đo, metric cùng tập đánh giá, đường dẫn checkpoint/log/ảnh, lỗi và thay đổi so với lần trước. Lưu notebook có output hoặc log/JSON/CSV gốc; giữ ảnh minh họa của kết quả khi có. Thêm bản ghi mới, không thay lịch sử thất bại bằng kết quả lần chạy lại.

Sau bản ghi đầu, bước dự kiến là Detection pilot. Bản ghi bên dưới đã có bằng chứng pilot hoàn tất. Chưa mở RUN_TRAIN; cần chốt ngân sách rõ từ người dùng.

## DET-PILOT-20261006-001

### Nguồn và thay đổi so với lần trước

- Nguồn: `C:\Users\PC\Downloads\colab_detection_yolo11s_new2.ipynb`. Đã lưu bản sao trong thư mục thực nghiệm và kiểm hash khớp nguồn.
- SHA256 notebook: `369f0779811c974d14c53d54844d81c3ff4fcf5d3d969daf4b7ec8ed108e3987`.
- Bundle SHA256 giữ `9795558f921a28952ef82023226e91f05211344d1ba8367497248201614076c3`; helper `2026.10.06.2`; helper/assets/license nhúng vẫn khớp bản hiện hành.
- Kiểm local: nbformat và cú pháp PASS; 31 cell, 15 code cell; không có output lỗi được lưu. Không chạy lại GPU/train local.
- Ngày ghi nhận 06/10/2026; giờ chạy thực tế chưa có trong bằng chứng.
- Execution count từ 16 đến 30; cấu hình mới bật RUN_PILOT=True, còn RUN_SMOKE=True, RUN_SETUP=False, RUN_TRAIN=False, RUN_TEST=False. GPU_BUDGET_HOURS vẫn None; RUN_ID chưa đổi.
- Tái sử dụng dữ liệu local đã stage, kiểm lại checksum và số mẫu; không giải nén đè. Train 29.784, validation 3.723.
- Không đổi model, preprocessing, optimizer cấu hình, seed, batch 32, workers 2, accumulation 1 hoặc split.

### Môi trường

NVIDIA A100-SXM4-40GB, driver 580.82.07, Python 3.13.15, Torch 2.9.1+cu126, TorchVision 0.24.1+cu126, Ultralytics 8.3.241. pip check và CUDA NMS tiếp tục PASS. CPU 12, RAM tổng 83 GiB; disk tổng 236 G, free 180 G lúc inventory. Những giá trị này là inventory, không phải peak RAM/VRAM của pilot.

### Kiểm trước pilot

FP32 smoke, AMP smoke, 8 update mini-run và resume sang bước 9 tiếp tục PASS. Loss FP32 32.06025695800781, AMP 32.05834197998047; AMP smoke ổn định sau backoff ở scale 1.024. Mini-run ổn định ở scale 512, dãy loss và resume loss khớp lần trước. Cell smoke riêng chạy trước; cell pilot còn gọi lại smoke/mini-run/resume theo helper hiện hành. Không gộp các lần gọi này thành một run train baseline.

### Kết quả pilot và giới hạn bằng chứng

| Thuộc tính | Kết quả / căn cứ |
|---|---|
| Pilot | Hoàn tất; cell đã đến cuối và in ước tính epoch, không có exception được lưu |
| Kế hoạch helper đã chạy | 20 warmup +100 timed batches, batch 32, train local; 3.200 ảnh ở đoạn timed theo số batch, không suy thành số ảnh duy nhất |
| AMP trong pilot | Output có 11 dòng skipped update với scale backoff 65.536 → 32; không còn lỗi gây dừng |
| Probe validation | Cell đánh giá trên val_dataset toàn bộ 3.723 mẫu bằng model tạm khởi tạo lại, rồi in ước tính epoch; không phải metric baseline |
| Số batch train/epoch | ceil(29.784 /32)=931 |
| Ước tính giây/epoch đã in | 268.74771462216717 |
| Quy đổi phút/epoch | 4.4791285770361196, khoảng 4,48 phút |
| Ngoại suy đủ 100 epoch | 7.465214295060199 giờ, khoảng 7,47 giờ, chưa gồm overhead checkpoint/setup |
| Cách tính của notebook | 931 × (max compute giây/batch quan sát +mean loader wait) +thời gian validation probe |

Đây là ngoại suy từ pilot, không phải thời gian train thực tế hoặc cam kết thời lượng. Model sau train có thể tạo số prediction khác làm thời gian NMS/validation thay đổi; Drive I/O, checkpoint và biến động runtime chưa được đo trong công thức. Early stopping có thể làm số epoch thực tế ít hơn 100. Không suy ngân sách train baseline từ trần 4 giờ của campaign S8.

Notebook ban đầu không in dictionary `smoke_report['pilot']` hoặc nội dung `time_estimate.json`. Sau đó người dùng đã chạy cell in hai JSON và gửi đầy đủ output. Đã lưu nguyên giá trị dưới wrapper provenance trong [pilot-reported.json](../artifacts/colab-experiments/DET-PILOT-20261006-001/pilot-reported.json). Đây là bổ sung bằng chứng cho cùng lần pilot, không tính là lần chạy pilot mới. Các file Colab đầy đủ vẫn nằm trong preflight; chưa tự tải chúng về hoặc xác minh hash file JSON gốc trên Colab.

### Báo cáo tài nguyên bổ sung

| Chỉ số | Giá trị người dùng gửi | Diễn giải |
|---|---:|---|
| Mean compute /batch | 0.16506624883001222 giây | khoảng 165,07 ms |
| p95 compute /batch | 0.1807638026498125 giây | khoảng 180,76 ms |
| Max compute /batch | 0.20677872700025546 giây | khoảng 206,78 ms |
| Mean loader wait /batch | 0.0499977703200102 giây | khoảng 50,00 ms |
| Peak VRAM allocated | 7.493.879.296 bytes | 6,9792 GiB; peak do PyTorch đo, không phải tổng bộ nhớ GPU của mọi process |
| Peak VRAM reserved | 8.057.257.984 bytes | 7,5039 GiB; vùng bộ nhớ allocator PyTorch giữ |
| Timed completed_images | 3.200 | 100 batch ×32; không suy thành số ảnh duy nhất |
| Throughput | 148.79290420810804 ảnh/giây | công thức của helper bao gồm compute và loader wait |
| Self peak RSS | 6.081.100 KiB | 5,7994 GiB; ru_maxrss đỉnh suốt đời process, không riêng pilot và không gồm active loader workers |
| AMP skipped updates | 11 | trong toàn pilot 120 batch; scale cuối 32; không đủ dữ liệu per-batch để gán mọi overflow vào warmup |
| Validation probe | 29.68879561699987 giây | toàn 3.723 validation; model tạm, không phải kết quả chất lượng baseline |

Nếu ngoại suy bằng mean compute +mean loader wait, cùng 931 batch và thời gian validation probe, một epoch khoảng 229,9134 giây (3,83 phút), đủ 100 epoch khoảng 6,39 giờ. Công thức notebook dùng max compute quan sát cho con số 268,7477 giây/epoch (4,48 phút), tương đương 7,47 giờ/100 epoch. Cả hai là ngoại suy chưa tính đầy đủ checkpoint/Drive I/O; không ghi thành thời lượng train đã thực hiện.

Khuyến nghị ngân sách cho run baseline đầy đủ: trần 10 giờ, để có dư so với ngoại suy 7,47 giờ và overhead/preflight, giữ 100 epochs tối đa/patience 15/batch 32/workers 2/AMP. Đây là đề xuất cấu hình để người dùng chủ động chạy, chưa phải ngân sách đã áp dụng hoặc lần train đã bắt đầu. Notebook không bảo đảm Colab giữ phiên đủ 10 giờ; thời lượng phiên còn phụ thuộc compute units và giới hạn dịch vụ ([Colab FAQ](https://research.google.com/colaboratory/faq.html)).

### Trạng thái sau pilot

- RUN_TRAIN=False; chưa train baseline, chưa có best.pt/last.pt baseline, mAP/precision/recall baseline hoặc biểu đồ train baseline.
- RUN_TEST=False; test không được dùng cho pilot, debug hoặc chọn cấu hình.
- Batch 32 chạy qua pilot trên A100 40 GB, peak allocated 6,98 GiB/reserved 7,50 GiB. Giữ batch baseline để bảo toàn protocol; không tăng batch chỉ vì còn VRAM.
- Đã nhận/lưu pilot và time_estimate JSON người dùng in. Đề xuất trần 10 giờ để người dùng điền trước khi bật train; chưa chạy train. Giữ cùng initialization và protocol baseline.

### Đoạn có thể dùng trong báo cáo

Sau khi vượt qua kiểm tra tích hợp, đã chạy pilot Detection YOLO11s trên A100 40 GB với batch 32, 20 batch warmup và 100 batch đo thời gian. Tốc độ đạt 148,79 ảnh/giây; peak VRAM allocated 6,98 GiB và reserved 7,50 GiB. Validation probe trên 3.723 ảnh mất 29,69 giây. Ước tính theo công thức hiện hành là 268,75 giây, tương đương 4,48 phút cho mỗi epoch. Ngoại suy đủ 100 epoch là khoảng 7,47 giờ, chưa bao gồm overhead checkpoint và setup. Pilot hoàn tất với 11 AMP skipped updates và loss scale cuối 32. Các kết quả này phục vụ ước lượng tài nguyên và thời gian; huấn luyện baseline đầy đủ và đánh giá chất lượng sau train chưa được thực hiện.

## DET-TRAIN-20261007-001

### Nguồn và phạm vi bằng chứng

- Ngày ghi nhận 07/10/2026, Asia/Saigon. Giờ bắt đầu/kết thúc train chưa có trong bằng chứng; không suy thời gian thực chạy từ ngày trong RUN_ID.
- Nguồn: người dùng gửi `C:\Users\PC\Downloads\colab_detection_yolo11s_new3.ipynb`. Lưu bản sao có output trong thư mục thực nghiệm và xác minh SHA256 khớp nguồn.
- SHA256 notebook: `e3b166749afd969992360b1031ec6fb35dc8613502fc0d7424198107abea0c77`.
- Bundle SHA256 `9795558f921a28952ef82023226e91f05211344d1ba8367497248201614076c3`, helper `2026.10.06.2`, helper/assets/license vẫn khớp bản hiện hành.
- Kiểm local: nbformat/cú pháp PASS, 32 cell, 16 code cell, không có output exception được lưu. Không chạy model hoặc train local.
- Đã trích xuất 27 dictionary epoch bằng AST/literal_eval an toàn; biểu diễn `np.float64(...)` của LR được đổi sang literal float khi đọc, không thực thi notebook. CSV có đủ epoch 1–27, không bỏ mẫu/epoch.
- [Tóm tắt từ output](../artifacts/colab-experiments/DET-TRAIN-20261007-001/train-summary-from-output.json), [CSV lịch sử](../artifacts/colab-experiments/DET-TRAIN-20261007-001/metrics-from-notebook.csv). Đây là derivative từ stdout notebook, chưa phải các file CSV/JSON gốc trong run trên Drive.

### Cấu hình thực tế đã mở train

Cell cấu hình ban đầu còn RUN_TRAIN=False, budget None vì giữ lịch sử notebook. Cell mới execution count 32 đặt GPU_BUDGET_HOURS=10 và cfg['gpu_budget_hours']=10, RUN_SMOKE=False, RUN_PILOT=False, RUN_TRAIN=True, RUN_TEST=False. Cell train execution count 33 đã chạy và trả kết quả. Dùng execution order để xác định cấu hình đang có hiệu lực, không chỉ đọc cell cấu hình đầu.

| Thuộc tính | Giá trị |
|---|---|
| RUN_ID | detection-baseline-20261006-v1 |
| Run identity | de324ee7f19b3418ccf5940696bedb8819f6f204cd310ad31c96e7bf4aaaf4c3 |
| Model / input | YOLO11s COCO →1 class plate; A640 RGB letterbox /255 |
| Dữ liệu | 29.784 train, 3.723 validation; snapshot và source membership giữ như preflight |
| Môi trường đã kiểm trong phiên | A100-SXM4-40GB; Python 3.13.15; Torch 2.9.1+cu126 /TorchVision 0.24.1+cu126; Ultralytics 8.3.241 |
| Seed / batch / workers / accumulation | 20261006 /32 /2 /1 |
| Optimizer | AdamW theo protocol, LR peak 0,001, warmup +cosine theo cấu hình 100 epoch |
| Epoch / early stopping | Tối đa 100 epoch; patience 15; chọn best theo validation mAP50–95 của EMA |
| GPU budget | 10 giờ; không phải budget campaign S8 |
| Khởi tạo | Pretrained YOLO11s đã kiểm hash; train tạo model riêng, không dùng weights mini-run/pilot |
| Resume trước run này | Không; RESUME_CHECKPOINT rỗng |
| Local / Drive run | /content/plate_runs/detection-baseline-20261006-v1 / /content/drive/MyDrive/plate_runs/detection-baseline-20261006-v1 |

### Kết quả đã có từ train

Trạng thái trả về: early_stopped, completed_epochs=27. Best validation mAP50–95 ở epoch 12, các epoch 13–27 không vượt best: 15 epoch liên tiếp, đúng patience 15. Không phải dừng do hết budget hoặc exception.

| Metric validation | Best epoch 12 | Last epoch 27 |
|---|---:|---:|
| mAP50 | 0.995 (99,50%) | 0.9947933222210431 |
| mAP50–95 | 0.8474461812742342 (84,7446%) | 0.840379811845185 |
| Precision | 0.997586484312148 (99,7586%) | 0.9973204715969989 |
| Recall | 0.9991941982272361 (99,9194%) | 0.9997313994090787 |
| Global step | 11.162 | 25.121 |
| Train box /cls /dfl | 0.668511 /0.293343 /0.866535 | 0.382404 /0.219061 /0.787598 |
| Val box /cls /dfl | 0.705430 /0.266297 /0.880957 | 0.728128 /0.268398 /0.897134 |

Theo evaluator của helper, P/R dùng confidence 0,25 và matching IoU 0,5; AP dùng protocol AP riêng. Đây là metric detection trên validation, không phải accuracy OCR, test hay toàn pipeline. Các giá trị best là từ đánh giá EMA trong lịch sử epoch, chưa có lần re-evaluate checkpoint best độc lập sau train được ghi nhận.

Sau epoch 12, train loss vẫn giảm trong khi box/DFL validation loss và mAP50–95 xấu đi nhẹ. Đây là dấu hiệu mô hình khớp train hơn nhưng validation không tiếp tục cải thiện; best epoch 12 và early stopping phù hợp tiêu chí đã chọn. Không tự đổi optimizer/augmentation hoặc chạy model khác từ nhận xét này.

### Thời gian và tài nguyên đo được

- Tổng train_seconds cộng 27 epoch: 5.369,409422467997 giây, khoảng 89,49 phút.
- Tổng validation_seconds: 575,8616533910008 giây, khoảng 9,60 phút.
- Tổng compute +validation: 5.945,271075858998 giây, khoảng 99,09 phút; trung bình 220,1952 giây/epoch, khoảng 3,67 phút. Không coi đây là wall time toàn run vì chưa bao gồm toàn bộ setup, preflight, checkpoint, vẽ hình, đồng bộ Drive và thời gian chờ của người dùng.
- Peak VRAM allocated trong log: 7.534.215.680 bytes (7,0168 GiB); peak reserved 8.514.437.120 bytes (7,9297 GiB).
- Tổng 16 AMP skipped updates: epoch 1 có 8; epoch 9/11/13/16/18/19/23/25 mỗi epoch có 1. 27×931=25.137 batch, trừ 16 skipped =25.121 optimizer updates, khớp global_step cuối.
- Các overflow giảm scale rồi tiếp tục, không có nonfinite gây dừng; loss scale cuối 2.048. Không tính skipped updates là update thành công.

### Biểu đồ để dùng trong báo cáo

[Biểu đồ PNG](../artifacts/colab-experiments/DET-TRAIN-20261007-001/validation-and-loss-history.png) và [SVG](../artifacts/colab-experiments/DET-TRAIN-20261007-001/validation-and-loss-history.svg) được dựng bằng Matplotlib từ CSV trích output, gồm validation mAP50/mAP50–95 và train/validation box, cls, DFL loss. Đường dọc đánh dấu best epoch 12. Không dùng dữ liệu test hoặc chèn metric chưa đo.

![Lịch sử validation và loss 27 epoch](../artifacts/colab-experiments/DET-TRAIN-20261007-001/validation-and-loss-history.png)

### Checkpoint và export còn cần kiểm

Code train lưu last/best và đồng bộ Drive theo epoch, rồi sync cuối; cell train đã trả về bình thường nên các bước này đã qua theo output. Tuy nhiên chưa có readback độc lập checkpoint trong bằng chứng hiện tại.

Cell readback có execution count 28 và output 'Chưa có checkpoint last'; cell validation có execution count 29 và output 'Chưa có checkpoint đã train'; chúng chạy trước cell train count 33. Đây là output cũ, không phải bằng chứng checkpoint bị mất sau train. Cell test count 30 cũng là output cũ; cờ RUN_TEST=False được giữ ở cell count 32 và không có code test gọi trong train.

Cần chạy lại cell đọc checkpoint Drive, sau đó cell validation của checkpoint best và export ảnh prediction/metrics/summary. Chưa có summary.json sau train hoặc ảnh prediction sau train trong notebook gửi; preview trước train không thay thế ảnh dự đoán sau train. Không chạy lại cell Train từ đầu, không đổi RUN_ID của run đã kết thúc; giữ RUN_TEST=False. Chỉ mở test cuối sau khi kết quả validation và checkpoint selection được đóng băng đúng protocol.

### Đoạn có thể dùng trong báo cáo

Đã huấn luyện baseline Detection YOLO11s A640 trên Google Colab với GPU A100 40 GB, sử dụng 29.784 ảnh train và 3.723 ảnh validation. Cấu hình batch 32, AdamW, AMP và tối đa 100 epoch; cơ chế early stopping với patience 15 dừng sau 27 epoch. Kết quả validation tốt nhất theo lịch sử EMA đạt tại epoch 12: mAP50 99,50%, mAP50–95 84,74%, precision 99,76% và recall 99,92%. Tổng thời gian compute train và validation cộng từ log khoảng 99,09 phút, peak VRAM allocated 7,02 GiB. Chưa chạy test cuối; cần hoàn tất đọc lại checkpoint best/last và export validation sau train để chốt bộ kết quả báo cáo.

### Bổ sung ảnh Drive và điểm tiếp tục sau khi nghỉ

Ảnh Drive người dùng gửi sau train xác nhận nhìn thấy best.pt và last.pt (mỗi file hiển thị 156,3 MB), metrics.csv và thư mục figures cùng metadata/log khác trong run. Đã lưu [ảnh bằng chứng](../artifacts/colab-experiments/DET-TRAIN-20261007-001/drive-checkpoints-visible.png) và xác minh bản sao khớp ảnh nguồn. Có file trên giao diện không thay thế kiểm load checkpoint; readback/export validation vẫn chờ output mới.

Người dùng muốn nghỉ, làm tiếp ngày mai. Đã ghi [bàn giao 07/10/2026](ban-giao-colab-2026-10-07.md). Detection đã train xong; bước tiếp theo là load best/last và export validation best, rồi OCR. Trong notebook new3 phải tắt RUN_TRAIN ở cả cell bổ sung ngân sách, giữ RUN_TEST=False. Chưa có bằng chứng user đã ngắt runtime và không có lần train mới phát sinh từ việc ghi bàn giao.

## OCR-STAGING-20261007-001 — lỗi trước khi nạp dữ liệu

Ngày nhận bằng chứng: 07/10/2026 (Asia/Saigon). Người dùng đang trao đổi về notebook OCR và gửi [ảnh lỗi](../artifacts/colab-experiments/OCR-STAGING-20261007-001/path-not-defined.png); bản sao đã kiểm SHA256 khớp ảnh nguồn. Ảnh không hiển thị TASK, phiên bản notebook, GPU hoặc thời điểm bắt đầu phiên nên chưa xác nhận các thông tin đó.

Cell mount/stage có execution count 1: Drive mount thành công tại /content/drive, sau đó dừng ở `if not Path(LOCAL_DATA).exists()` với `NameError: name 'Path' is not defined`. Chưa gọi stage_archive, chưa xác minh ZIP/manifest/checksum hoặc dữ liệu train/validation; chưa có smoke, pilot, train hay metric OCR trong bằng chứng này.

Notebook bàn giao có `from pathlib import Path` và các biến dữ liệu ở cell cấu hình đầu. Lỗi chứng minh Path chưa có trong namespace hiện tại; có thể do bỏ qua cấu hình hoặc runtime vừa restart, chưa đủ bằng chứng phân biệt hai nguyên nhân. Hướng dẫn chạy lại cell cấu hình → helper; kiểm môi trường trước khi tiếp tục stage. Không chỉ thêm import rồi bỏ qua các biến cấu hình/helper còn thiếu.

Cấu hình bản local trỏ `/content/drive/MyDrive/TLCN/datasets/ocr_train_validation.zip`; danh sách Drive người dùng gửi trước đó có `20261005-v001-rd.zip`, chưa kiểm package.json. Cần kiểm ZIP hiện có sau mount để chốt đường dẫn và yêu cầu đóng gói, không tự đổi tên hay bỏ gate. Giữ RUN_TRAIN=False và RUN_TEST=False trong chẩn đoán.

## OCR-SETUP-20261007-001 — runtime Python chưa phù hợp

Ngày nhận bằng chứng: 07/10/2026 (Asia/Saigon). Đã lưu [ảnh setup OCR](../artifacts/colab-experiments/OCR-SETUP-20261007-001/unsupported-python.png), kiểm SHA256 bản sao khớp nguồn. Ảnh cho thấy cell setup vào nhánh RUN_SETUP, rồi AssertionError ở điều kiện `sys.version_info[:2] in [(3,10),(3,11),(3,12)]`, thông báo `Use a supported Python 3.10–3.12 runtime for this legacy OCR stack`. Python của phiên nằm ngoài khoảng đó; ảnh này chưa hiển thị phiên bản chính xác, nên không tự ghi là 3.13.15 từ phiên Detection trước.

Assertion xảy ra trước git clone và các lệnh pip: cell này chưa tải source, cài package hay train. Chưa có kết quả môi trường/smoke/pilot OCR, cũng chưa kiểm ZIP hiện hành. Đây là lỗi runtime nền, không phải bằng chứng đường dẫn hay dữ liệu OCR bị sai.

Đã kiểm [FAQ runtime chính thức của Google Colab](https://research.google.com/colaboratory/runtime-version-faq.html) ngày 07/10/2026: Runtime → Change runtime type có Runtime Version; danh sách công bố 2026.07 và 2026.04 dùng Python 3.12.13. Hướng dẫn chọn 2026.07 + A100, xác minh sys.version, rồi chạy setup stack OCR đã pin và restart session theo notebook. Chọn runtime cũ không đồng nghĩa phiên bản torch có sẵn đúng baseline; vẫn phải setup và kiểm lại torch 2.2.1/torchvision 0.17.1 cu121 cùng dependency. Không bỏ assertion hoặc tự nâng stack để né lỗi. Chưa có bằng chứng menu thực tế, đổi runtime hay setup thành công. Đã bổ sung hướng dẫn vào README.

### Bổ sung kiểm Python cùng ngày

Người dùng báo cell kiểm Python vẫn hiện `3.13.15`. Đây là output người dùng báo bằng tin nhắn, chưa có notebook hoặc ảnh mới; xác nhận phiên đang kiểm vẫn không đạt điều kiện Python 3.10–3.12. Chưa có bằng chứng Runtime Version đã chọn/lưu là 2026.07 hay nguyên nhân thay đổi chưa có hiệu lực. Hướng dẫn kiểm đúng trường Runtime Version (khác Runtime type: Python 3), lưu và kết nối lại, chạy sys.version lần mới; nếu vẫn 3.13.15 cần ảnh hộp chọn runtime. Chưa chạy setup tiếp, không sửa assertion hoặc stack; chưa phát sinh train/metric OCR.

## OCR-ENV-20261007-001 — Python phù hợp, import Pillow chưa qua

Ngày nhận bằng chứng: 07/10/2026 (Asia/Saigon). Lưu [ảnh kiểm môi trường](../artifacts/colab-experiments/OCR-ENV-20261007-001/pillow-import-error.png), xác minh SHA256 bản sao khớp nguồn. Cell execution count 9 in inventory: Python 3.12.13, GCC 11.4.0, CPU count 12, NVIDIA A100-SXM4-40GB (40960 MiB), driver 580.82.07. Không ghi RAM/disk vì ảnh không hiển thị đầy đủ. Không đủ bằng chứng xác định Runtime Version menu đã chọn.

Cell dừng ở common.check_environment với ImportError từ PIL/ImageFont.py: `cannot import name 'is_directory' from 'PIL._util'`, đường dẫn /usr/local/lib/python3.12/dist-packages/PIL/_util.py. Chưa có output PASS của kiểm môi trường, chưa có smoke/pilot/train OCR. Không suy ra dữ liệu đã stage hoặc được kiểm từ ảnh này.

Đối chiếu [ImageFont của Pillow 10.2.0](https://raw.githubusercontent.com/python-pillow/Pillow/10.2.0/src/PIL/ImageFont.py) và [_util cùng phiên bản](https://raw.githubusercontent.com/python-pillow/Pillow/10.2.0/src/PIL/_util.py): ImageFont import is_directory và _util có định nghĩa hàm đó. Suy luận: các module Pillow đang nạp không đồng bộ; có thể là cache của phiên trước setup hoặc bản cài có file lẫn phiên bản. Chưa phân biệt được hai nguyên nhân từ screenshot.

Hướng dẫn xử lý đầu tiên: Runtime → Restart session (không delete runtime), thử import PIL/Image/ImageFont và kiểm PIL.__version__=10.2.0; sau đó cấu hình RUN_SETUP=False, RUN_TRAIN=False, RUN_TEST=False → helper → kiểm môi trường. Chưa chạy lại toàn setup hoặc nâng Pillow. Nếu import vẫn lỗi sau restart cần output mới để kiểm/cài lại đúng pin; chưa xác nhận sửa thành công. Không chỉnh helper hoặc dataset từ lỗi này.

## OCR-ENV-20261007-002 — CUDA đã nhận, xung đột dependency Colab

Ngày nhận bằng chứng: 07/10/2026 (Asia/Saigon). Lưu nguyên [output người dùng gửi](../artifacts/colab-experiments/OCR-ENV-20261007-002/environment-and-pip-conflicts.txt), kiểm SHA256 bản sao khớp file đính kèm. Không thực thi code từ file log.

Inventory: Python 3.12.13/GCC 11.4.0, Linux/glibc 2.35, CPU count 12; A100-SXM4-40GB, nvidia-smi 40960 MiB, driver 580.82.07; torch 2.2.1+cu121, torch.version.cuda=12.1, cuda_available=True, capability [8,0], VRAM torch 42405855232 bytes. RAM hiển thị tổng 83 GiB, available 79 GiB; disk 242G, used 54G, available 189G tại lúc inventory. Không coi là tài nguyên cố định cho phiên sau.

Lần này check_environment đã đến check_dependencies: metadata các version pin chính, import Torch/TorchVision và các điều kiện một GPU/A100/CUDA build phía trước đã qua theo luồng code hiện hành. Lỗi Pillow cũ không còn chặn bước này. Chưa có PASS tổng thể: pip check trả dependency conflict; kiểm OpenCV và thao tác tensor CUDA cuối hàm chưa chạy. Chưa xác minh import Lightning/timm/model forward, smoke, pilot hoặc train OCR.

Output còn có cảnh báo Transformers 5.13.1 tắt hỗ trợ PyTorch vì yêu cầu >=2.4, và huggingface_hub cảnh báo không import được Pydantic. Đây là package cài sẵn mới; không suy ra PARSeq cần nâng Torch từ các cảnh báo đó.

Nguyên nhân cấu trúc: setup bản hiện tại cài toàn bộ requirements core/train/test bị khóa của PARSeq vào Python chung của Colab. Đối chiếu [core.txt tại commit đã pin](https://raw.githubusercontent.com/baudm/parseq/1902db043c029a7e03a3818c616c06600af574be/requirements/core.txt) xác nhận requests 2.31.0, typing-extensions 4.9.0, huggingface-hub 0.20.3, torchmetrics 1.3.1; [train.txt](https://raw.githubusercontent.com/baudm/parseq/1902db043c029a7e03a3818c616c06600af574be/requirements/train.txt) khóa SciPy 1.12.0/protobuf 4.25.3. Các khóa này không thể đồng thời đáp ứng mọi dependency package nền Colab trong output: google-colab cần requests==2.32.4; JAX/CuPy cần NumPy>=2 trong khi baseline khóa 1.26.4; nhiều package Google/Hugging Face cần dependency mới hơn. Restart không giải quyết mâu thuẫn version này.

Chưa thay stack, gỡ package hoặc bỏ pip-check gate. Giữ train/test tắt. Hướng xử lý cần tích hợp môi trường OCR tách biệt cho cả setup/check/smoke/train/resume/evaluation, hoặc một amendment dependency được kiểm cụ thể; chỉ tạo venv mà vẫn chạy cell ở kernel chung không giải quyết tích hợp. Chưa có bản notebook sửa theo hướng đó, chưa có resolver/CUDA/model-forward kiểm chứng trên runtime mới. Dataset ZIP/membership vẫn chưa được xác minh trong bằng chứng này. Không gộp lỗi môi trường với chất lượng dữ liệu và không ghi là OCR đã train.

## NOTEBOOK-OCR-ISOLATION-20261007-001 — sửa tích hợp, chưa là lần train

Ngày bàn giao sửa: 07/10/2026 (Asia/Saigon). Sau khi người dùng hỏi cách tiếp tục, đã sửa notebook OCR tại D:\TLCN\notebook\colab_ocr_parseq_tiny.ipynb và helper điều phối được nhúng trong notebook. Setup mới cài vào venv `/content/plate_ocr_env_v1`, không có system-site-packages; giữ Torch 2.2.1/TorchVision 0.17.1 cu121, Lightning 2.2.0.post0/timm 0.9.16/NumPy 1.26.4/Pillow 10.2.0 và requirements core/train/test tác giả. Không nâng requests của OCR lên version kernel; môi trường OCR giữ requests 2.31.0 riêng. Công cụ cài trong venv pin pip 24.0/wheel 0.42.0. Kernel Colab chỉ điều khiển, mount Drive và hiển thị; mọi phase OCR, bao gồm subprocess mini-run/resume, dùng Python riêng. Mọi failure giữ log và chặn bước tiếp theo.

Run mới mặc định OCR `ocr-baseline-20261007-v1`, train/test vẫn False. Preview xuất ảnh và ID để người dùng xác nhận hai ảnh real train một/hai hàng bằng sidecar; không suy bố cục hoặc sửa dataset. Preflight trước train lưu `<RUN_ID>-preflight/` trên Drive, tránh tạo thư mục run trước gate không ghi đè. Hash client/runner được lưu và đối chiếu khi OCR resume/readback/evaluation. Dataset count/split/nhãn/alphabet/preprocessing/token adaptation/optimizer và metric không đổi. Đường dẫn archive vẫn là packaged `ocr_train_validation.zip`; chưa giả định file OCR raw trên Drive đạt contract.

Đã chạy local: nbformat/AST/embedded bundle/default flags/test gate PASS; bản kiểm trung gian 42 fixture CPU/stdlib PASS in 6.47s, SHA256 OCR `203ce9b1c6d733de5aadcef9dbd33371afee1746fb58a922dcdac1c3475ac3cc`. Sau đó bổ sung sync command JSON/log/result lên Drive sau phase, kể cả failure, khi MyDrive đã mount; kiểm checksum bản copy. Bản cuối **43 fixture PASS in 6.94s**, OCR SHA256 `3c00b17875c43d84ae10d1f675d8694e0e49e4cc860e1a082d4c897916dee566`. Detection giữ nguyên byte/SHA256 `eb6fe9d58480bb06e87e44b361a9e207f57be93c08fa6767d98625aaddfe0030`; không đổi helper trainer cũ nên không làm mất compatibility Detection. Chi tiết các lần fixture và giới hạn trong D:\TLCN\notebook\VERIFICATION.md. Bằng chứng bản trung gian và bản cuối lưu riêng trong artifacts/colab-experiments/NOTEBOOK-OCR-ISOLATION-20261007-001 (bản cuối trong final/).

Chưa cài package, tải dataset/model, chạy CUDA/model forward/train local; chưa có người dùng chạy bản isolated trên Colab. Hướng dẫn bắt đầu: lưu output notebook cũ, Disconnect and delete runtime để có kernel sạch, chọn Runtime Version 2026.07/A100 và kiểm Python 3.12, mở notebook mới, RUN_SETUP=True → bundle → setup riêng → kiểm môi trường. Setup mới không cần restart. Sau setup đổi RUN_SETUP=False, giữ RUN_TRAIN=False/RUN_TEST=False, chỉ tiếp tục dữ liệu/smoke khi Isolated environment PASS. Nếu setup/ZIP lỗi, cần log mới để xử lý đúng phiên bản, không ghi là OCR train thành công.

## OCR-ENV-20261007-003 — worker riêng chạy nhưng chưa có Torch

Ngày nhận: 07/10/2026 (Asia/Saigon). Người dùng gửi traceback dạng tin nhắn; lưu [trích dẫn chuẩn hóa](../artifacts/colab-experiments/OCR-ENV-20261007-003/reported-error.md). Run ID hiện trong đường dẫn log là ocr-baseline-20261007-v1. Phase environment dừng ở common.inventory → import torch với ModuleNotFoundError. Parent client trả exit 1 và đường dẫn commands/1791389821971637358-environment.log. Gate venv của worker ở phía trước đã qua theo code bản gửi; chưa xác minh tên GPU, phiên bản Python cụ thể hoặc dependency trong phiên này vì inventory chưa hoàn tất. Chưa stage/check data, smoke, pilot hay train OCR trong bằng chứng này.

Chưa có output setup nên không khẳng định người dùng bỏ qua cell; có thể chưa bật RUN_SETUP, pip cài bị lỗi/ngắt, hoặc môi trường bị thay đổi. Hướng dẫn chạy lại setup riêng trong **cùng phiên**, giữ RUN_TRAIN/RUN_TEST=False, đợi thông báo Isolated setup completed rồi kiểm môi trường. Không pip install vào kernel, không xóa/restart runtime để sửa missing Torch; nếu setup lỗi cần gửi output setup để xác định dependency/wheel lỗi trước khi đổi stack.

Sửa diagnostic bản local isolation/2026.10.07.2: kiểm distribution/module của các package OCR chính bằng stdlib trước khi inventory import Torch; thiếu thì báo OCR_SETUP_INCOMPLETE kèm hướng dẫn setup/log, không còn chỉ ModuleNotFoundError. Setup mới giữ bản sao isolation_setup_history trước khi ghi log lần cài lại. Không thay model/stack/dataset hoặc helper Detection. Rebuild/nbformat/AST/bundle/gates PASS; **45 fixture CPU/stdlib PASS in 6.71s**, bao gồm thiếu metadata Torch và trường hợp metadata còn nhưng module mất. OCR notebook mới SHA256 ae66a2b4ca7a30bebbae046632121f4f4ef957a81ee505509752e017964e9edd; Detection SHA không đổi. Đây là cải thiện diagnostic, chưa cài được Torch trên Colab từ phía agent và chưa có environment PASS của người dùng.

## OCR-SETUP-20261007-002 — ensurepip thất bại trước khi cài Torch

Ngày nhận: 07/10/2026 (Asia/Saigon). Người dùng gửi [ảnh setup](../artifacts/colab-experiments/OCR-SETUP-20261007-002/ensurepip-failed.png), bản sao đã kiểm SHA khớp nguồn. Cell phía trước hiển thị RUN_SETUP=False; cell mới execution count 18 đặt RUN_SETUP=True, train/test False và gọi client.setup. Lỗi CalledProcessError từ subprocess: `/content/plate_ocr_env_v1/bin/python3 -m ensurepip --upgrade --default-pip` trả exit 1. Lệnh RUN_SETUP=False sau client.setup chưa thực hiện do exception. Ảnh không cung cấp stdout nội bộ ensurepip nên chưa kết luận nguyên nhân sâu hơn (module distro, quyền hay wheel bootstrap). Có bằng chứng setup đã được gọi và dừng khi tạo pip trong venv, trước các lệnh cài Torch/requirements tác giả. Chưa environment PASS/smoke/pilot/train/data QA.

Sửa bootstrap thành isolation/2026.10.07.3: venv.EnvBuilder(with_pip=False, system_site_packages=False), rồi gọi pip của host với `--python` trỏ tới Python venv để cài pip 24.0/wheel 0.42.0 vào venv. Sau đó mọi pip install/check và phase vẫn dùng Python venv; không đổi package kernel hoặc pin model/dependency. Đối chiếu [tài liệu chính thức pip](https://pip.pypa.io/en/stable/topics/python-option/): --python hỗ trợ từ pip 22.3 và dùng được cho venv chưa có pip. Gate host pip>=22.3, không tự nâng host. Receipt ghi phương thức bootstrap và version host pip; bảo toàn log setup cũ.

Rebuild nbformat/AST/embedded bundle/default flags/train-test gates PASS; **47 fixture CPU/stdlib PASS in 5.42s**. Fixture mock xác nhận tạo venv không ensurepip, bootstrap nhắm Python venv và host pip cũ bị chặn trước tạo môi trường. Không install/download/vision forward/train local. OCR notebook SHA256 ded0fd3b0da553da9c243279ce2c729bfc0d17dc37b99cf98d49301e19c79dc3, lưu cùng bằng chứng và báo cáo kiểm; Detection SHA giữ nguyên. Hướng dẫn dùng file OCR mới, chạy cấu hình/helper/setup/environment với RUN_SETUP=True và train/test False, không cần xóa runtime chỉ vì lỗi bootstrap này. Chưa có người dùng chạy bootstrap sửa trên Colab; không ghi là OCR đã cài/train thành công.

## OCR-STAGING-20261008-001 — môi trường isolated PASS, thiếu ZIP trên Drive

Ngày nhận bằng chứng: 08/10/2026 (Asia/Saigon). Người dùng gửi output qua tin nhắn; lưu [trích dẫn chuẩn hóa](../artifacts/colab-experiments/OCR-STAGING-20261008-001/reported-output.md). Run ID từ đường dẫn log là `ocr-baseline-20261007-v1`; chưa nhận notebook có outputs hoặc hash chính xác của notebook lần này. Không lấy ngày nhận làm thời điểm chạy và không suy timestamp thực nghiệm từ tên log.

Environment đã PASS: Python 3.12.13/GCC 11.4.0, CPU count 12; A100-SXM4-40GB, 40960 MiB theo nvidia-smi, driver 580.82.07. Torch 2.2.1+cu121, CUDA build 12.1, cuda_available=True, capability [8,0], VRAM torch 42405855232 bytes. RAM 83 GiB tổng, used 3.2 GiB, available 79 GiB; disk 242G/54G used/189G available tại lúc inventory. Không mặc định đây là tài nguyên cố định của Colab. `No broken requirements found.` và `Isolated environment PASS`; version đã kiểm: TorchVision 0.17.1+cu121, Lightning 2.2.0.post0, timm 0.9.16, NumPy 1.26.4, Pillow 10.2.0, OpenCV 4.9.0.80. Đây là bằng chứng kiểm môi trường thực tế, chưa là model forward, smoke, pilot, train hay kết quả đánh giá OCR.

Drive mount thành công. `DRIVE_ARCHIVE=/content/drive/MyDrive/TLCN/datasets/ocr_train_validation.zip`, exists=False; thư mục cha tồn tại. Phase stage dừng ở gate archive.is_file(), ValueError ARCHIVE_NOT_FOUND; worker exit 1, log `commands/1791393096554871071-stage.log`. Chưa giải nén hoặc kiểm ledger/dataset tại Colab. Không có bằng chứng dữ liệu hỏng và không cần sửa stack môi trường đã PASS.

Kiểm local: root OCR hiện hành tồn tại, chưa có ZIP OCR trong `D:\TLCN\notebook\input_packages`. Dry-run packager đã PASS metadata hash và số lượng 9.463 train (5.211 cropped/real +4.252 generated), 646 validation real; 10.109 ảnh, 10.113 payload files. Tiến hành tạo derivative ZIP train/validation bằng packager đã bàn giao, chỉ đọc source, kiểm hash ảnh trước ghi và giữ nguyên split/group/transcript. Không cài package, tải dataset/model hoặc chạy train local. Thông tin archive hoàn chỉnh/kiểm đọc lại được ghi ở phần bổ sung sau khi đóng gói kết thúc.

### Gói OCR đã tạo và kiểm đọc lại

Packager hoàn tất exit 0; [output đóng gói](../artifacts/colab-experiments/OCR-STAGING-20261008-001/packaging-output.txt). File mới: `D:\TLCN\notebook\input_packages\ocr_train_validation.zip`, 39.511.930 bytes; sidecar `.zip.sha256`. SHA256 `9c90890c3ddda4159e337f8de2657a915144e64d9bec29014a8e8c85ac52c77d`.

[Kiểm đọc lại ZIP](../artifacts/colab-experiments/OCR-STAGING-20261008-001/package-verification.json) PASS: archive SHA trùng sidecar; mọi 10.113 payload file khớp SHA ledger; exact membership/không entry trùng; metadata và snapshot hash; image ID duy nhất, membership split/group, TSV round-trip, alphabet hiện hành và validation chỉ real. Gói chứa 10.109 ảnh, không chứa payload test; giữ đủ generated trong train theo package contract, loader baseline vẫn chỉ chọn 5.211 real. Kiểm bằng stdlib, không decode/test model hoặc đọc ảnh/TSV test. Source không bị sửa. Đây là derivative archive local, chưa được upload/stage/xác minh ở Colab; không tuyên bố dữ liệu Colab đã PASS.

Hướng dẫn tiếp tục cùng phiên môi trường đã PASS: upload ZIP và sidecar vào `MyDrive/TLCN/datasets`, điền DRIVE_ARCHIVE đúng tên gói và ARCHIVE_SHA256 như trên; giữ RUN_SETUP=False/RUN_TRAIN=False/RUN_TEST=False. Chạy lại cell mount/stage rồi cell kiểm manifest/checksum/số lượng, preview và xác nhận layout trước pretrained/smoke. Không cài lại môi trường hoặc sửa/đổi tên archive raw để né ledger. README đã cập nhật trạng thái gói; notebook/model helper và checkpoint Detection không đổi.

## OCR-STAGING-20261008-002 — stage chạy lại, đường dẫn ZIP vẫn chưa tồn tại

Ngày nhận: 08/10/2026 (Asia/Saigon). Lưu [output chuẩn hóa](../artifacts/colab-experiments/OCR-STAGING-20261008-002/reported-output.md) từ tin nhắn mới. Notebook URL/run ID vẫn giống lần trước; tên log mới `1791393458228613728-stage.log` phân biệt bằng chứng lần chạy này. Không suy thời điểm chạy chính xác từ log. Runtime Python 3.12.13, A100-SXM4-40GB, driver 580.82.07, Torch 2.2.1+cu121/CUDA build 12.1, CUDA available=True; CPU 12, RAM 83 GiB (used 3.1 GiB, available 79 GiB), disk 242G (54G used, 189G available). `No broken requirements found.` và `Isolated environment PASS` với toàn bộ pin chính như lần trước.

Drive đã mount. ZIP `/content/drive/MyDrive/TLCN/datasets/ocr_train_validation.zip` vẫn exists=False, parent=True; stage dừng trước giải nén với ARCHIVE_NOT_FOUND/exit 1. Chưa có bằng chứng upload đã hoàn tất hoặc file nằm ở folder/account khác. Gói local đã tạo/kiểm ở lần OCR-STAGING-20261008-001 không tự xuất hiện trên Drive. Không tạo lại gói, sửa stack hoặc bỏ gate. Hướng dẫn upload đúng ZIP từ D:\TLCN\notebook\input_packages vào Drive → TLCN → datasets, chờ upload hoàn tất; kiểm danh sách file trực tiếp trong folder ở Colab để chốt đường dẫn thực tế. Giữ setup/train/test tắt, chưa stage/check dataset/model forward/smoke/pilot/train OCR thành công.

## OCR-LAYOUT-20261008-001 — cần xác nhận hai ảnh một/hai hàng

Ngày nhận: 08/10/2026 (Asia/Saigon). Đã lưu [ảnh bằng chứng](../artifacts/colab-experiments/OCR-LAYOUT-20261008-001/layout-ids-empty.png) và kiểm SHA bản sao khớp nguồn; [ghi nhận](../artifacts/colab-experiments/OCR-LAYOUT-20261008-001/observations.md). Cell execution count 30 có ONE_ROW_IMAGE_ID và TWO_ROW_IMAGE_ID đều trống, gọi phase layout; environment isolated vẫn PASS trên Python 3.12.13/A100 với stack pin. Dừng ở confirm_layout với LOOK_AT_REVIEW_IMAGES_AND_FILL_TWO_DISTINCT_IMAGE_IDS, exit 1. Theo luồng helper hiện hành, verify_stage và read_manifest nằm trước confirm_layout, nên đã tiến xa hơn lỗi ZIP cũ; ảnh không thay receipt hoặc output data đầy đủ. Chưa layout sidecar/smoke/forward/pilot/train OCR thành công.

Agent đọc manifest real train và trực tiếp xem ảnh, kiểm hash hai ảnh được đề xuất; [mapping ID/ảnh và kết quả kiểm](../artifacts/colab-experiments/OCR-LAYOUT-20261008-001/selected-images.json). Preview real-only mặc định index 1: 51H28711, một hàng, ID 00105b19d3275aa871115dc7c4bb2f3938c8a3ba216954f92f5b61fdf6f1b44c; index 2: 60CD00010, hai hàng, ID 001673ab61c9247c579f840fb2dbf429a5f0a51e4978e649eb9d090fc7d23270. Layout quan sát từ ảnh thực, không suy từ Type/folder/nhãn. Hướng dẫn người dùng nhìn lại hai ảnh trong preview rồi điền đúng ID và chạy cell xác nhận; chỉ đổi index nếu preview config khác, ID vẫn là khóa chính. Chưa nhận xác nhận human và không tự tạo sidecar human_confirmed hoặc sửa dataset/notebook/model. Sau layout PASS mới tiếp tục pretrained/smoke, giữ RUN_TRAIN=False/RUN_TEST=False.

## OCR-PREFLIGHT-20261008-001 — OCR smoke và resume đã PASS trên A100

Ngày nhận: 08/10/2026 (Asia/Saigon). Người dùng gửi `C:\Users\PC\Downloads\colab_ocr_parseq_tiny.ipynb`. Lưu [notebook nguyên trạng](../artifacts/colab-experiments/OCR-PREFLIGHT-20261008-001/colab_ocr_parseq_tiny.ipynb), SHA256 `f07219df10293f2c41e6979d91b0e84f49dbb606a6cbe498cc49829658be1679`, 1.979.083 bytes; bản sao hash khớp file nguồn. [Tóm tắt bằng chứng](../artifacts/colab-experiments/OCR-PREFLIGHT-20261008-001/evidence-summary.json), [toàn bộ output text](../artifacts/colab-experiments/OCR-PREFLIGHT-20261008-001/outputs.txt), [smoke report](../artifacts/colab-experiments/OCR-PREFLIGHT-20261008-001/smoke-report.json) và ba PNG preview trích trực tiếp từ notebook. Không suy giờ bắt đầu/kết thúc từ LastWriteTime file. Run ID `ocr-baseline-20261007-v1` không đổi dù ngày nhận là 08/10.

Kiểm local chỉ nbformat/AST và trích outputs: PASS; notebook 33 cell, không error output. Không thực thi cell, model hoặc train local. Embedded bundle SHA256 `53a83c66878c8ca919028d090cfee59d0689b8d93a5e8cf3ac565b3de3407b9c`; client và runner trùng byte bản bàn giao isolation/2026.10.07.3. Runner SHA `726205d3997fa8a07e43a33c3a3350f12a7610a50fc8333c3831e82bbec88d1c`, client SHA `f203deec202fdfd5f143abf0db1787b11840b2c8224638d524b43c04362f349b` cũng hiện trong output cfg. Giữ notebook người dùng làm bằng chứng, không ghi đè bản bàn giao hoặc source.

### Trạng thái và thứ tự thực thi

- Config execution 31, helper 32, setup 33: RUN_SETUP=True lúc setup; requirements đã có sẵn, pip check không có xung đột, `Isolated setup completed` dùng Python venv, không cần restart.
- Environment 34: Python 3.12.13/GCC 11.4.0, Linux/glibc 2.35, CPU 12, A100-SXM4-40GB/40960 MiB/driver 580.82.07; Torch 2.2.1+cu121, CUDA build 12.1, cuda_available=True, capability [8,0], VRAM torch 42405855232 bytes. RAM 83 GiB, available 79 GiB; disk 242G, used 54G, free 189G. Pin chính và isolated environment PASS.
- Stage 35: ZIP exists=True, phase trả source_version `20261005-v001-rd`; verify_stage theo helper trùng bản bàn giao đã kiểm toàn ledger payload. Cấu hình ARCHIVE_SHA256 còn trống ở config 31; cell bổ sung execution 36 mới điền SHA `9c90890c3ddda4159e337f8de2657a915144e64d9bec29014a8e8c85ac52c77d` và tắt setup/train/test. Không tuyên bố kiểm expected archive SHA ở lần stage 35, không nhận staging_receipt riêng trong notebook. Kiểm checksum payload/metadata và stage PASS vẫn có bằng chứng theo luồng helper.
- Data 37: **5.211 real train / 646 real validation**, USE_GENERATED=False; batch config 32, workers 2, seed 20261006, target64×192, peak LR1e-4, epochs20/patience8, AMP=True. Không đọc test. Preview 38 xuất train_batch, validation_batch, layout_review và ID.
- Layout 39: người dùng điền hai ID đã hướng dẫn (51H28711 một hàng; 60CD00010 hai hàng), chủ động chạy cell; phase trả cohort/count bình thường, sidecar human_confirmed và lựa chọn smoke đã qua gate theo code. Không thêm nhãn layout vào dataset nguồn hoặc suy từ Type/folder.
- Pretrained 40: cell hoàn thành build/adaptation và tokenizer round-trip `30Đ12345`, `DDĐĐ0011`, `1234567890`, giữ Đ khác D. Gate tải/kiểm pretrained prefix hash, source commit và strict chuyển weights đã qua theo helper. Chưa nhận file ocr_adaptation.json/pretrained.json riêng để trích mọi tensor hay full weights SHA.
- Smoke 41: FP32 và AMP forward/loss/backward đều PASS; mini-run và fresh-process resume PASS (chi tiết dưới).
- Pilot 42: `RUN_PILOT=False`; chưa throughput, pilot VRAM hoặc thời gian/epoch OCR.
- Train 43: `RUN_TRAIN=False: chưa chạy train`; chưa baseline fine-tune. Checkpoint 44: chưa last của run. Validation 45: chưa checkpoint đã train, không có metric baseline. Test 46: RUN_TEST=False, không mở archive/ảnh/nhãn test.

### Smoke/mini-run/resume thực tế

FP32 loss **1.6691863536834717**, 175 tensor gradient, finite, update ngay lần đầu. AMP loss **1.6695021390914917**, 175 tensor gradient, finite, update ngay lần đầu, loss scale 65.536 giữ nguyên. Không overflow/skip trong smoke và mini-run được báo.

Mini-run tám optimizer bước trên một batch train để kiểm wiring (batch tạm tối đa16 theo helper, không phải full train epoch). Loss lần lượt 1.965637445449829, 1.9802870750427246, 1.7827602624893188, 1.5855543613433838, 1.4515811204910278, 1.3613535165786743, 1.2665128707885742, 1.1487361192703247. Tất cả update thành công lần đầu, scale65.536. Chỉ là kiểm wiring, không kết luận khả năng tổng quát hoặc accuracy/CER từ loss này.

Process mới load đầy đủ optimizer/scaler/scheduler/RNG và model; continued_global_step=9, loss **1.0620133876800537**, gradient hữu hạn, update thành công. `new_process_full_state_restore`, `scheduler_restored`, `optimizer_and_scaler_restored`, `rng_restored` đều True. Smoke identity `aafc3e9bda74c406dfa875d3a590a1d7a7c19fd7d3b774f638b318078677757b`. Checkpoint smoke tạm là wiring artifact, không phải best/last baseline; train sẽ khởi tạo mới từ pretrained.

### Điểm tiếp tục

OCR đã đủ bằng chứng preflight/smoke trên A100, chưa baseline model fine-tune hoặc validation metric. Bước tiếp theo: chạy pilot để đo tài nguyên/thời gian, giữ RUN_SETUP=False/RUN_TRAIN=False/RUN_TEST=False. Không cần chạy lại config/helper/setup hoặc Run all trong phiên hiện tại. Sau output pilot mới chọn ngân sách riêng OCR và điền cả GPU_BUDGET_HOURS/cfg.gpu_budget_hours trước train (hiện None); không lấy ngân sách S8 hoặc mặc định 10 giờ Detection cho OCR. Chưa tác động runtime/Drive hay chạy pilot/train từ máy local.

### Đoạn có thể dùng trong báo cáo

Đã kiểm pipeline OCR PARSeq-Ti trên Google Colab A100 40 GB với môi trường riêng Torch 2.2.1/cu121, sử dụng 5.211 ảnh thực train và 646 ảnh thực validation. Dữ liệu hiện hành, preprocessing, tokenizer có Đ và chuyển pretrained đã qua kiểm tra. Smoke FP32/AMP có loss và gradient hữu hạn; mini-run tám bước cùng kiểm lưu/khôi phục đầy đủ trạng thái sang process mới đều thành công. Chưa huấn luyện baseline đầy đủ hoặc đánh giá exact plate accuracy/CER; pilot tài nguyên/thời gian là bước tiếp theo.

## OCR-PILOT-20261008-001 — pilot tài nguyên/thời gian OCR PASS

Ngày nhận: 08/10/2026 (Asia/Saigon). Người dùng gửi file text đính kèm; lưu [output nguyên trạng](../artifacts/colab-experiments/OCR-PILOT-20261008-001/pilot-output.txt), SHA256 `236b0b72e0d77b205cf3fd421948bc22f9d802ee3cb0647eea3b28bd4f0edf2b`, kiểm bản sao khớp nguồn; [report cấu trúc và phép tính](../artifacts/colab-experiments/OCR-PILOT-20261008-001/pilot-report.json). Không thực thi nội dung log. Chưa nhận notebook có execution count hoặc run_id in trong output lần này; smoke identity khớp preflight của ocr-baseline-20261007-v1, không dùng điều đó để suy một run train mới hoặc thời điểm chạy chính xác.

Environment PASS: Python3.12.13, CPU12, A100-SXM4-40GB/40960MiB/driver580.82.07, Torch2.2.1+cu121/CUDA build12.1, capability[8,0], cuda_available=True; pin chính đúng như preflight. RAM tổng83GiB/available79GiB, disk242G/used54G/available189G tại lúc inventory. Cohort5211realtrain/646validation. FP32 loss1.6691863536834717 và AMP1.6695021390914917, gradient175tensor finite, pass lần đầu. Mini-run8update và resume sang process mới bước9 PASS; optimizer/scaler/scheduler/RNG restored True, resume loss1.0623345375061035. Mini-run loss khác nhẹ so preflight trước; không sửa dữ liệu hoặc dùng chênh lệch này để kết luận chất lượng. Smoke identity `aafc3e9bda74c406dfa875d3a590a1d7a7c19fd7d3b774f638b318078677757b` giữ nguyên.

### Số đo pilot

20 warmup batch +100 timed batch, batch32, 3200ảnh đo; AMP skipped updates=0, loss scale65536. Mean compute0.10190840326999819s/batch; p950.11175127459993632s; max0.11770324799999798s. Mean loader wait0.0002922408600022663s/batch. Throughput313.1095725707522ảnh/s theo cửa sổ đo của helper, không phải throughput end-to-end gồm validation/Drive.

Peak VRAM allocated1.356.067.840bytes=1.2629365921020508GiB; reserved1.526.726.656bytes=1.421875GiB. RSS process chính1.965.124KiB=1.8740882873535156GiB, là Linux ru_maxrss peak từ đầu process, loại RSS worker active; không xem là RAM tổng cần cho training hoặc RSS chỉ pilot.

Probe toàn validation bằng model tạm mất1.9810680950000688s, không có điểm baseline. 163 train batch/epoch; estimate=163×(max compute +mean loader wait)+validation =21.214332779180108s/epoch. 20epoch≈424.28665558360217s≈7.0714phút cho phần compute/loader/probe validation theo công thức; chưa gồm checkpoint/readback, plots, Drive sync hoặc chi phí setup/preflight/chờ khác. Không cộng validation thêm lần nữa. Không bảo đảm walltime hoặc tính speedup với detector khác dataset/model.

### Điểm tiếp tục và ngân sách đề xuất

Đã đủ preflight và pilot để người dùng bắt đầu baseline real-only ở cùng phiên; chưa có output baseline train, accuracy/CER, checkpoint best/last hoặc test trong bằng chứng này. Hướng dẫn tạo cell mới, giữ cấu hình seed/batch/epochs/optimizer/real-only đã smoke, không Run all/config/setup lại. Đề xuất chừa tối đa1giờ tính từ lúc bấm train để bao gồm I/O; vì loop budget cộng preflight đã trôi qua, đặt GPU_BUDGET_HOURS=(time.perf_counter()-SESSION_GPU_START)/3600+1.0 và cfg.gpu_budget_hours cùng giá trị. Budget không nằm trong smoke identity; không cần smoke lại chỉ vì thay budget. Bật RUN_TRAIN=True, setup/pilot/test False, gọi phase train. Đây là hướng dẫn và ngân sách đề xuất, chưa được người dùng thực hiện/xác nhận; không báo train hoàn tất. Trần riêng OCR, không thuộc S8 hoặc thừa hưởng10giờ Detection. Trainer khởi tạo từ pretrained, không lấy weights pilot.

### Đoạn có thể dùng trong báo cáo

Pilot PARSeq-Ti trên Colab A10040GB với batch32 đạt khoảng313.11ảnh/s, peak VRAM allocated1.26GiB và reserved1.42GiB; không có AMP update bị bỏ qua trong pilot. Probe646ảnh validation mất khoảng1.98giây. Theo số đo compute và loader, train cộng validation ước lượng21.21giây/epoch cho5211ảnh real train. Đây là đo thử tài nguyên, chưa bao gồm toàn bộ chi phí ghi checkpoint/đồng bộ và không phải kết quả chất lượng baseline OCR.

## OCR-TRAIN-20261008-001 — baseline OCR đã train, readback và validation best thành công

Ngày nhận: 08/10/2026 (Asia/Saigon). Người dùng gửi colab_ocr_parseq_tiny1.ipynb. [Notebook nguyên trạng](../artifacts/colab-experiments/OCR-TRAIN-20261008-001/colab_ocr_parseq_tiny1.ipynb), SHA256 `3d2f7161000fbfbd91675e48499b92c649fd1ce6c43eafc1b9b234e67c01c165`, 2.799.072 bytes; bản sao khớp nguồn. Nbformat/AST PASS, 35 cell, không error outputs. Chỉ đọc và trích output, không chạy cells/model/GPU/train local. Bundle/client/runner/training/ocr trùng byte bản bàn giao. Bằng chứng: [CSV 18 epoch](../artifacts/colab-experiments/OCR-TRAIN-20261008-001/metrics-from-notebook.csv), [output text](../artifacts/colab-experiments/OCR-TRAIN-20261008-001/outputs.txt), [metrics validation](../artifacts/colab-experiments/OCR-TRAIN-20261008-001/validation-metrics.json), [summary và hash](../artifacts/colab-experiments/OCR-TRAIN-20261008-001/training-summary-from-notebook.json). Đã viết [báo cáo baseline OCR](ket-qua-baseline-ocr-2026-10-08.md) với hình thực tế trích từ notebook.

Run ID `ocr-baseline-20261007-v1`, identity `05886e8f91bd883aaa3d09a7379b82af243d97d22200b6e112eea62a3ed1c47a`. Environment Python 3.12.13/A100 40 GB, Torch 2.2.1+cu121/CUDA build 12.1 và pin OCR isolated PASS. Lần notebook này setup execution 3 có tải/cài trong Colab; không suy agent đã install local. Dữ liệu 5.211 real train/646 real validation, source20261005-v001-rd, không dùng generated. Seed20261006, batch32/workers2, whole-string 64×192, normalization amendment, AdamW peak LR1e-4/OneCycle, AMP, max20epoch/patience8 giữ nguyên. Pilot execution17 khớp output đã ghi OCR-PILOT-20261008-001.

### Kết quả và thứ tự thực thi

Cell bổ sung train index25 execution18 bật RUN_TRAIN=True, RUN_TEST=False và budget elapsed+1h; train kết thúc `early_stopped`, completed_epochs18. Best theo (exact_accuracy,-CER) từ lịch sử là epoch10 (step1630), không phải epoch5 có minimum validation loss. Epoch5 và10 cùng accuracy0.7956656346749226, CER epoch10 thấp hơn. Tám epoch11–18 không cải thiện best khiến patience8 dừng đúng protocol; không cần train tiếp để đủ20epoch.

Best validation nạp lại tại cell31 execution20: exact accuracy **79,57% (0.7956656346749226)**, **514/646** biển đúng toàn chuỗi, **132/646** biển sai; CER **6,53% (0.06528359345260754)**, val_loss0.40973687815756915, images646, seconds1.9711817490001522. Metric khớp best epoch10 trong log. Epoch18/last accuracy0.7848297213622291, CER0.06870955462504759, val_loss0.4577232194915212; không dùng last thay best để báo baseline.

Cell29 execution19 đọc last.pt trên Drive full-state/identity PASS: epoch nội bộ17, global_step2934, boundary=epoch, next_epoch18. Step2934=18×163; real_seen93798=18×5211; generated_seen0. Mọi epoch AMP skipped updates=0; loss scale65.536 ban đầu, tăng131.072 từ epoch13 theo GradScaler, không lỗi. Best.pt có mặt trên Drive theo guard cell validation; phase nạp ưu tiên local best, fallback Drive, cùng identity/provenance. Chưa nhận full checkpoint SHA/summary.json riêng từ Drive; không tuyên bố đã tải weights về máy local.

Cell train gốc index27 execution13 in 'chưa chạy train' là output trước cell train execution18, không chứng minh train bị bỏ qua. Test cell33 execution16 cũng chạy trước train và in RUN_TEST=False; cell train execution18 giữ test tắt; helper train/validation không gọi test. Không có test evaluation. Chưa có điểm toàn pipeline; không nhân Detection score với OCR accuracy.

### Diễn biến, tài nguyên và ảnh

Train loss giảm1.3785749463951764→0.030097284929934447; validation loss đạt minimum ở epoch5 rồi tăng, accuracy/CER không cải thiện sau epoch10. Đây là dấu hiệu tăng khớp train trong khi validation không cải thiện; chưa quy nguyên nhân cho nhãn hoặc dữ liệu. Tổng train compute304.54956677200107s +validation30.81396852899934s=335.3635353010004s≈5,59phút. Chưa gồm setup/preflight/Drive/checkpoint/plots/wait, không coi là walltime toàn run. Peak VRAM allocated1.2400288581848145GiB, reserved1.37890625GiB.

Trích tám PNG thật từ outputs: preview train/validation/layout và accuracy, CER, loss, LR, validation examples. Tên năm figure validation suy từ sorted figures glob và writer pinned, số lượng/order đã kiểm. Đã xem loss/accuracy PNG, khớp lịch sử; giữ nguyên ảnh. Validation có13biển chứaĐ, 4biển trong nhóm có prediction không exact; trường D_stroke_errors không chứng minh chính glyphĐ sai. Có28prediction ngắn hơn GT, 10prediction dài hơn GT; không loại khỏi mẫu số. Validation layout unknown646, subgroup một/hai hàng support0; chưa có thống kê riêng theo layout, không suy từ folder/transcript.

### Bàn giao

Baseline OCR đã hoàn tất train, readback last và validation best/export. Đã có model fine-tune, khác pilot tạm. Dùng best.pt; giữ last.pt để resume đúng protocol nếu có mục đích mới. Giữ artifact tại MyDrive/plate_runs/ocr-baseline-20261007-v1. Không chạy lại cell train bổ sung hoặc Run all vì RUN_TRAIN=True còn trong source cell đó; tắt RUN_TRAIN/RUN_PILOT/RUN_TEST khi chỉ xem kết quả. Bước tiếp theo là lưu checkpoint/summary/predictions/figures và xem lỗi validation để thiết kế thí nghiệm cải tiến riêng; test vẫn khóa. Không sửa dataset/model/notebook nguồn, không train thêm local hoặc triển khai demo.

## DET-RESUME-20261009-001 — Detection archive9 bị chặn ghi đè, người dùng muốn tiếp tục run bị ngắt

Ngày nhận: 09/10/2026 (Asia/Saigon). Lưu [ảnh lỗi](../artifacts/colab-experiments/DET-RESUME-20261009-001/run-exists.png), bản sao kiểm SHA khớp nguồn; [ghi nhận chi tiết](../artifacts/colab-experiments/DET-RESUME-20261009-001/observations.md). Người dùng xác nhận trực tiếp «Bị ngắt, muốn train tiếp». Không có RUN_ID/cohort/model thực tế, checkpoint epoch hay metrics mới trong ảnh.

Cell dùng RUN_TRAINING/CTX/CFG/helper colab_plate_runtime, khớp cấu trúc notebook Detection archive9 mới trong dự án; khác OCR isolated và baseline YOLO11s trước. Dừng ở build_run_metadata với ValueError 'Run đã có checkpoint. Chọn RUN_ID mới hoặc resume.' trước tạo Trainer/optimizer/trainer.train. Theo helper local hiện hành, đây là nhánh không resume và gate chặn thư mục weights tồn tại ở local hoặc Drive, chưa chứng minh checkpoint hợp lệ hoặc có file bên trong. Không báo đã train hoặc resume thành công.

Đã đối chiếu notebooks/colab_plate_runtime.py và README-colab-vnlp-archive9.md. Resume yêu cầu giữ RUN_ID/CFG/cohort/model/batch/epochs/môi trường; dùng DRIVE_RUN/weights/resume-last.pt có optimizer, cùng run-fingerprint.json. Callback lưu bản chưa strip trước kết thúc, không dùng best.pt để resume hoặc mặc định last.pt còn optimizer. Hướng dẫn đặt RESUME_PATH bằng Path(DRIVE_RUN)/weights/resume-last.pt ở cell mới ngay trước training, kiểm file và bật RUN_TRAINING=True rồi chạy training đã có. Nếu thiếu file thì cần output danh sách weights, không xóa run/checkpoint hoặc bỏ fingerprint gate. Chưa sửa notebook/helper/dataset/Drive và không load checkpoint/GPU/train local; chưa có kết quả resume thực tế của người dùng.

## DET-RESUME-20261009-002 — xác định checkpoint resume trên Drive

Ngày nhận: 09/10/2026 (Asia/Saigon). Người dùng gửi [output đường dẫn và danh sách file](../artifacts/colab-experiments/DET-RESUME-20261009-002/reported-output.txt). Run ID hiện rõ `merged-yolo11n-s20261007-20261008-v001`; RESUME_PATH trỏ `/content/drive/MyDrive/TLCN/runs/merged-yolo11n-s20261007-20261008-v001/weights/resume-last.pt`. Danh sách weights có last.pt, best.pt, resume-last.pt. Đây là bằng chứng file được liệt kê tại run cần tiếp tục, chưa có load checkpoint hoặc fingerprint/optimizer/epoch validation. Không ghi là resume đã thành công hoặc suy metrics/epoch từ tên run.

Điểm tiếp tục: giữ biến RESUME_PATH vừa đặt và cùng RUN_ID/CFG, chạy lại cell training đã có; không chạy lại cấu hình đặt RESUME_PATH=None giữa hai cell. Helper tự kiểm run-fingerprint/optimizer/epoch trước train. Chưa thao tác Drive, load checkpoint hoặc train trên máy local. Chờ output training/resume để ghi epoch bắt đầu, trạng thái và metrics thực tế.

## DET-ARCHIVE9-TRAIN-20261009-001 — resume và validation thành công; sửa cell prediction

Ngày nhận 09/10/2026 (Asia/Saigon). [Notebook nguyên trạng](../artifacts/colab-experiments/DET-ARCHIVE9-TRAIN-20261009-001/train_vnlp_archive9_colab2.ipynb), 4.180.509 bytes, SHA256 `fca8d4145030e0b610f078c9189676be33a27e19fc5c1000b537477ed8928e67`, bản sao khớp nguồn Downloads. 27 cell; một error ở prediction, train/validation không có error. Lưu output, metrics JSON, bảng epoch33–37, sáu PNG, summary và kiểm chứng. [Báo cáo có ảnh](ket-qua-detection-vnlp-archive9-2026-10-09.md).

Run `merged-yolo11n-s20261007-20261008-v001`, YOLO11n/cohort merged:29.942train/3.723validation, seed20261007/batch8/workers2/max50/patience10, SGD LR0,01/momentum0,937, FP32/AMPFalse. Python3.13.15/Torch2.11.0+cu130/TorchVision0.26.0+cu130/Ultralytics8.3.241/NumPy2.2.6/OpenCV4.12.0/Pillow11.0.0/A10040GB. Khác run YOLO11s cũ. Full hash/decode33.665ảnh train+val PASS,33.800bbox, test_payload_reads0; QA_PENDING/human_verifiedFalse,26partial-plate candidates còn cần review.

Execution11 resume từ epoch27, chạy27–37:11epoch trong1,319giờ (chỉ đoạn resume), dừng EarlyStopping37. Không cần train tiếp để đủ50. Tracker ghi best_epoch27 nhưng không dùng làm epoch gốc best.pt: mAP95epoch27≈0,842 thấp hơn best.pt nạp lại0,8482818656827347. Source8.3.241 khôi phục trainer.best_fitness nhưng khởi tạo lại EarlyStopping riêng; cần metadatacheckpoint/results.csv đầy đủ để xác nhận epoch best. Chưa nhận checkpoint bytes/hash hoặc truy cập Drive thực tế.

Execution12 validation best toàn3.723ảnh PASS: P0,999389603377566/R0,9994627988181574/mAP500,9949782062526062/mAP50–950,8482818656827347; test_evaluatedFalse. Biểu đồ có37epoch nhưng CSV chỉ5hàng hiển thị, không giả CSV đầy đủ từ hình. Chưa có đối chứng vnlp_only cùng stack/budget, không kết luận archive9 cải thiện từ so sánh với YOLO11s.

Execution13 lỗi NMS sửa tensor inference ngoài context, sau train/validation. Đã sửa builder/template và tạo `D:\TLCN\notebook\train_vnlp_archive9_colab2_fixed.ipynb`, tắt cả2cờ RUN_TRAINING; helper giữ SHA256 `f54f9d0028eef8ffabe31662eb78d49c50fdffd6f1508a569875ab5fb4d0594e`, không đổi dataset/weights/fingerprint. Forward+NMS cùng context, không đổi resize/normalize/threshold. Nbformat/AST PASS; fixtureCPU tái hiện lỗi cũ và NMS sửa PASS với bbox đúng; không khởi tạo/load model, train, cài hoặc download local. Chưa chạy patchGPU trên Colab. Bảngốc/evidence không bị sửa. Chỉ chạy lại mục11 trong phiên hiện tại; không Runall/train lại hoặc mở test.

## APP-CHECK-20261011-YOLO11N — kiểm môi trường và chạy model mới trong app local

Ngày11/10/2026, Asia/Saigon. Người dùng yêu cầu kiểm môi trường chạy model mới và xác nhận app tại D:\app. Đây là kiểm inference local, không phải thí nghiệm Colab mới. [Báo cáo có ảnh](kiem-tra-app-yolo11n-2026-10-11.md); bằng chứng máy đọc tại D:\app\outputs\model-update-20261011-yolo11n.

UI/Detection/OCR ba venv đều version/import/pip check PASS, CPU NMS PASS. Python3.11.9; Detection Torch2.9.1+cpu/TorchVision0.24.1+cpu/Ultralytics8.3.241; OCR Torch2.2.1+cpu/TorchVision0.17.1+cpu/timm0.9.16. Không cài hoặc đổi package, tải model/dataset, train hay đọc test. Stack inference khác stack train Colab2.11cu130, không coi là tái lập mAP.

Phát hiện models/detection/best.pt trùng OCR, task=ocr, SHA e17b251683af3cd853e15b5f2542a95e94936d79030812152348095307ac068a; đã giữ nguyên và loader từ chối sai task. Model mới Downloads/best (2).pt5.465.498bytes được copy/hash-match tới models/detection/yolo11n_vnlp_archive9_best.pt, SHA dad0c2b7ab12f01f7f46f6cecadf65ce952baeb5c24b2598c83ef4b23cbda235. Sửa loader hỗ trợ native Ultralytics8.3.241 YOLO11n một lớp plate, giữ kiến trúc/tensor; nhánh custom cũ strict load eval_state và OCR guards không đổi. Đổi đường dẫn config/nhãn UI; giữ models/OCR/source dữ liệu gốc. File native epoch=-1 do strip nên không suy epoch best.

28 kiểm hồi quy PASS; nạp native, forward/NMS và pipeline CPU thật PASS. Nạp checkpoint custom YOLO11s cũ Downloads/best.pt vẫn PASS. Một ảnh người dùng từng thử từ app outputs09/10 được chạy lại; output mới D:\app\outputs\20261011-163157-62a39799 có2prediction76B141873/59X139458, JSON/CSV/crop/overlay/source hashes. Không gọi score OCR là accuracy hoặc đo chất lượng tổng thể bằng một ảnh.

UI AppTest refresh/cảhai ready/nhãnYOLO11n/noexception PASS. Attempt đầu lỗi harness do import app.py ngoài context và kiểm nhầm service, đã lưu riêng; không phải model/app crash. Restart đúng server/worker theo receipt, healthHTTP200/ok. Người dùng tải lại trang localhost8501, bấm Kiểm tra/nạp lại model và thử ảnh; không cần setup/train lại.


## APP-DET-DIAG-20261011-001 — tìm hướng giảm bỏ sót và khung nhầm trong app

Ngày11/10/2026, Asia/Saigon. Người dùng xác nhận lỗi chính là «Bỏ sót biển số hoặc khung bị lệch». Đây là kiểm inference CPU local trên sáu ảnh app đã chạy16:40–16:42, không phải train/Colab/đánh giá test mới. [Báo cáo có ảnh và đề xuất](cai-thien-detection-trong-app-2026-10-11.md). Model YOLO11n mới SHA dad0c2b7ab12f01f7f46f6cecadf65ce952baeb5c24b2598c83ef4b23cbda235; source RGB/PNG và helper hashes, môi trường, bbox, thời gian lưu tại artifacts/app-detection-diagnostic-20261011-v001/results.json và verification.json. Script scripts/diagnose_app_detection.py có thể chạy lại bằng venv Detection hiện có; bản báo cáo cũng lưu tại D:\app\docs\cai-thien-detection-2026-10-11.md.

Bốn điều kiện:640/conf0,25;640/conf0,10 (reuse forward640);960/conf0,25;whole640+tiles640/conf0,25 (globalNMS0,5). NMS từng forward0,7.24bảng prediction từ42forward ảnh/crop+2warmup. Tổng prediction9/11/11/14; trung vị inference CPU79,5/79,5/164,5/477,0ms, không gồm load/OCR/save và không phải throughput benchmark. Không gọi số prediction là số biển đúng. Cùng workers/shared preprocessing; fixtures hình học/RGB/normalization tại640/960 và AST PASS; mốc640 tái tạo khớp cả6output app trong atol1e-3.

Quan sát:640 nhận nhầm nhà và bánh xe;960 tìm thêm biển xe đen và loại hai khung nhầm trên hai ảnh tương ứng, nhưng thêm khung nhầm ở ảnhVF9/Clip32. Tiles tìm thêm biển vàng xe tải, đồng thời tăng khung nhầm và latency. Không có GT được xác nhận nên không báo accuracy/precision/recall/mAP/IoU mới hoặc kết luận cấu hình thắng chung. Giữ sáu ảnh làm diagnostic, không dùng như test cuối độc lập sau khi đã chọn phương pháp trên chúng.

Đề xuất ưu tiên review26partial-plate candidates và QA nhãn, bổ sung cảnh thật/hard negatives đúng nhãn trong derivative mới, có tập kiểm ngoài miền độc lập; so640/960; train run mới augmentation phù hợp rồi mới xét tiles/model11s cùng protocol. Loader cũ có brightnessV±20%, không augmentation hình học. Không sửa dataset/split/nhãn/checkpoint/app config; không cài package/download/GPU/train/read dataset test. Mọi cải tiến train chưa thực hiện, cần Colab smoke/pilot trước run mới; không resume run cũ với cấu hình đổi.


## DET-AUG-RESEARCH-20261011-001 — nghiên cứu augmentation theo tài liệu Ultralytics

Ngày11/10/2026, Asia/Saigon. Người dùng yêu cầu tra cứu Train YOLOv5 on Custom Data để chọn augmentation phù hợp. [Báo cáo đề xuất](nghien-cuu-augmentation-detection-ultralytics-2026-10-11.md), bản sao tại D:\app\docs\nghien-cuu-augmentation-2026-10-11.md. Đã đọc tutorial được gửi, augmentation guide, tips training và mã tác giả tag8.3.241; đối chiếu adapter/loader dự án và code Ultralytics hiện có trong venvDetection. Các mức đề xuất là khởi điểm chưa kiểm hiệu quả, không phải kết quả paper cho biển số.

Hiện trạng: brightnessV gain0,8–1,2 là augmentation train thực chạy; geometry/Mosaic chưa có trong custom adapter, sửa stock hyperparameters chưa đủ. Adapter còn yêu cầu nhãn không rỗng; bổ sung hard-negative phải tích hợp empty-target có kiểm, không bỏ nhãn biển hiện rõ. Ưu tiênG1 scale0,7–1,3/rotate±5°/translate±5%, giữ brightness mốc; blur/JPEG nhẹ thử nhómG2 sau; Mosaic0,10–0,20 tùy chọn riêng. Tắtflip/MixUp/CutMix mạnh trong thử đầu theo lựa chọn miền dữ liệu, không khẳng định luôn vô ích.

Đây chỉ là nghiên cứu và thiết kế, không phải một lần train hoặc inference mới. Không sửa dataset/split/nhãn/checkpoint/adapter/notebook/appconfig, không cài/download/tạo ảnh augment/GPU/train/read test. Khi triển khai cần run mới và initialization đối chứng giống nhau, seed/version, overlaybbox/matrix, smoke/pilot; đo mAP95/recall/FP trên validation và tập ngoài miền mới cóGT. GiữS8protocol riêng. Không suy augmentation đã cải thiện model.

## DET-AUG-IMPLEMENT-20261011-001 — triển khai nhóm B và kiểm CPU

Ngày 11/10/2026, Asia/Saigon. Người dùng yêu cầu «lên kế hoạch rồi tiến hành đi» sau trao đổi về scale/rotation và cập nhật label. Đã tạo kế hoạch, helper hình học/runtime riêng, notebook tự chứa helper `D:/TLCN/notebook/train_vnlp_archive9_augmentation_b.ipynb`, README và [báo cáo có ảnh](ban-giao-augmentation-b-2026-10-11.md). Dùng sealed merged 20261007-v001:29.942 train/3.723 validation, 26 ứng viên partial-plate vẫn QA_PENDING. Baseline/adapter/dataset/split/nhãn/checkpoint/app giữ nguyên.

Thiết kế B: brightness V gain0,8–1,2 nền; p0,5 scale0,7–1,3/rotation±5°/translate±5%, single RGB bilinear warp640/pad114 và cùng ma trận bốn góc bbox. Clip polygon, visibility>=0,9/cạnh>=2px, retry8 rồi fallback sealed baseline; không bỏ bbox. Validation/A giữ byte adapter cũ. Fingerprint có profile/full knobs/3 helper hashes, cấu hình snapshot sâu, chặn resume đổi thí nghiệm trước load checkpoint. Run B mới COCO YOLO11n/batch8/seed20261007/SGD0,01/FP32/max50/patience10; đây không phải campaignS8.

Các lượt kiểm authoring local: pytest-01 có24 PASS+6 subtest nhưng6 lỗi harness do parent thư mục tạm chưa tồn tại; pytest-02 có29 PASS+6 subtest và1 lỗi mock fingerprint dùng chung dict; sửa fingerprint trả dict riêng; pytest-03 có30 PASS+6 subtest trong4,06s; sau bổ sung snapshot sâu config, pytest-04 có30 PASS+6 subtest trong4,89s. Bổ sung test đổi nested config sau prepare, pytest-05 đạt31 PASS+6 subtest trong5,47s; kết quả cuối ghi trong artifacts/augmentation-b-20261011-v001/tests.xml. Các lỗi trên là kiểm helper/harness, không phải train/GPU thất bại.

Hai lượt verifier thực tế đều PASS: verification-01.json72,983s và verification.json76,183s. 16 ảnh train+2validation,10geometry requested/applied,0fallback trong mẫu,0bbox dropped. NhánhA/validation tensor/nhãn khớp adapter cũ; inverse corners PASS; hash7metadata sealed và18cặp ảnh/nhãn bất biến. Epoch3/4 với2worker cho4batch khớp single process. Tiny random CPU detector forward/loss/backward loss18,759675979614258, gradient hữu hạn/có khác0, parameters không đổi. Zero-update fixture kiểm resume gate/readback; chưa kiểm native train/resume full qua phiên. Nbformat/AST30cell/helper embedded/delivery byte parity PASS, train/pilot/testFalse. Hình preview từ data train/val thật lưu6montage; đã xem preview-00/04, không phải prediction model B.

Môi trường verifier Python3.11.9/Torch2.9.1+cpu/OpenCV4.12.0/NumPy2.2.6; không coi là stack Colab train2.11cu130/vision0.26cu130. 0trainer.train/0optimizer update/0GPU/0package install/0download/0test payload read. Helper nền giữ SHA f54f9d0028eef8ffabe31662eb78d49c50fdffd6f1508a569875ab5fb4d0594e. Source/code/notebook hashes thực nằm trong verification.json; không ghi điểm quality mới hoặc tuyên bố augmentation đã hiệu quả.

Notebook chuẩn bị lưu audit/preview/smoke/pilot thành preflight có timestamp/config/hash/readback trên Drive; mỗi epoch train đồng bộ checkpoint/log/metrics/stats seen/applied/fallback/bbox/optimizer updates. Colab Drive sync, CUDA NMS, YOLO11n pretrained GPU smoke, pilot, trainB, validation full, đối chứngA và resume qua phiên chưa chạy. Bước tiếp theo: upload notebook mới, điền ZIP sealed đúng đường dẫn, chạy setup→audit→preview/xác nhận→smoke→pilot tùy chọn→chủ động bật train. Không resume run cũ với cấu hình B.

## DET-AUG-MOUNT-20261011-001 — phiên Colab bị chặn ở mount Drive

Ngày 11/10/2026, Asia/Saigon. Người dùng gửi `ValueError: mount failed` từ drive.mount('/content/drive'), không có extra_reason; path traceback python3.13, chưa có version chi tiết/GPU/RUN_ID. [Ghi nhận và hướng xử lý](../artifacts/colab-experiments/DET-AUG-MOUNT-20261011-001/observations.md). Notebook URL có authuser2 nhưng cần người dùng chọn tài khoản thực chứa ZIP khi xác thực; không suy mount đúng tài khoản từ chỉ số URL.

Cell chưa tới kiểm ZIP/copy/checksum/giải nén/train, không ghi dataset lỗi hoặc train thất bại. Chưa xác định nguyên nhân. Đã đọc FAQ/code Colab chính thức, hướng dẫn retry mount riêng force_remount=True/timeout_ms180000 và kiểm MyDrive; nếu PASS chạy lại stage. Không reset/xóa dữ liệu, đổi stack, sửa helper/notebook, cài/download/train local hay truy cập Drive bằng tool. Chưa có output retry hoặc xác nhận mount phục hồi.


## DET-AUG-PREVIEW-20261011-001 — chờ xác nhận ảnh/bbox

Ngày 11/10/2026, Asia/Saigon. Người dùng gửi AssertionError tại cell `PREVIEW_REVIEWED = False; assert PREVIEW_REVIEWED`, message «Cần xem và xác nhận ảnh/bbox trước train». URL notebook được gửi: https://colab.research.google.com/drive/1x2bIYO9VNti0zb5rLc5TemyKdK2UZ6XZ?authuser=2. Đây là gate xác nhận preview được thiết kế sẵn, không phải lỗi hình học/model. Output này chưa chứng minh ảnh đã được người dùng xem, audit/smoke đã PASS hay Drive mount trước đó phục hồi; chưa có kết quả train mới.

Hướng dẫn xem ảnh trước/sau ở mục7; nếu bbox đi đúng vùng biển, đổi False thành True trong chính cell xác nhận rồi chạy lại cell đó và chạy smoke kế tiếp. Nếu bbox sai thì giữ False và gửi ảnh để kiểm. Không sửa notebook/helper/nhãn, tự xác nhận thay người dùng, bỏ gate hoặc chạy train local. Chưa nhận xác nhận preview thực tế.


## DET-AUG-PREVIEW-20261011-002 — cell xác nhận True đã PASS

Ngày 11/10/2026, Asia/Saigon. Ảnh người dùng gửi cho thấy cell execution8 đặt PREVIEW_REVIEWED=False còn output AssertionError, và cell execution10 bên dưới đặt PREVIEW_REVIEWED=True/cùng assert đã chạy thành công (dấu xanh, 0s). Ghi nhận trạng thái xác nhận trong kernel đã True tại execution10; ảnh này không chứng minh chất lượng overlay hoặc smoke/train đã PASS. Hướng dẫn xóa cell False trùng phía trên, giữ cell True có assert; sau đó smoke rồi mới bật train nếu PASS. Chưa thao tác/xóa cell trên Colab, sửa notebook local hoặc chạy train.


## DET-AUG-WATCH-20261012-001 — train B đang chạy; hẹn tắt máy sau hoàn tất và lưu Drive

Ngày12/10/2026, Asia/Saigon. Người dùng trực tiếp yêu cầu tắt máy khi train xong. Đã đọc tabChrome hiện có, không reload/sửa cell/train config. [Bằng chứng quan sát và automation](../artifacts/colab-experiments/DET-AUG-WATCH-20261012-001/observations.md). Run merged-yolo11n-augB-s20261007-20261011-v001, execution27, epoch1–24 đã in kết quả, đang25/50≈12%; kernelExecuting. Validation epoch24 in làm tròn P1/R0,999/mAP500,995/mAP950,853, chưa phải best cuối hoặc test/điểm ngoài miền. Python3.13.15/Torch2.11cu130/vision0.26cu130/A10040GB/Ultralytics8.3.241. Audit full33.665ảnh+nhãn/33.800bbox/testreads0PASS; GPU forward/loss/backward/NMS smoke đãPASS (loss12,389227867126465, optimizersteps0). Đây là outputUI, chưa load/checksum checkpoint cuối trênDrive; QA_PENDING giữ nguyên.

Tạo heartbeat mỗi5phút t-t-m-y-khi-train-augmentation-b-ho-n-t-t, ACTIVE/readbackPASS trongchat này. Chỉ shutdown sau train thành công, validation/export xong, checkpoint/log sync đã kiểm và không còn tác vụCodex khác đang chạy; không tắt theoETA/idle thiếu bằng chứng/disconnected/lỗi. Lưu nhật ký/PAUSED chínhheartbeat trước shutdown.exe /s /t0, không /f/épđóng. Lịch shutdownConfiguration cũ cònACTIVE đượcPAUSED để tránh tắt trướctrain; giữ nguyêncác trườngkhác, cấuhìnhtrước lưuartifact/readbackPASS. Chưa chạy lệnh tắt máy, chưa xác nhận train đã xong. Máy/Codex/Chrome cần bật để theo dõi.

Theo dõi 12/10/2026 01:23:49 (Asia/Saigon): UI đang epoch26/50, 1.582/3.743 batch (42%); epoch25 hoàn tất, metrics in làm tròn P1/R0,999/mAP50 0,995/mAP50–95 0,853. Kernel Executing3h6m34s; chưa có output Checkpoint/Drive cuối và chưa kiểm readback Drive. Không tắt máy, không sửa/chạy cell. Chi tiết append progress-history.jsonl tại artifact của lượt theo dõi.

Theo dõi 12/10/2026 02:01 (Asia/Saigon): hoàn tất epoch30, đang31/50 (2.248/3.743 batch, 60%); metrics validation epoch30 in làm tròn P0,998/R1/mAP50 0,995/mAP50–95 0,854. Notebook báo All changes saved, kernel vẫn Executing3h44m16s. Chưa có output hoàn tất/sync cuối; không tắt máy. Các quan sát 5phút lưu progress-history.jsonl, không sửa/chạy cell.

Theo dõi 12/10/2026 03:01 (Asia/Saigon): epoch38 hoàn tất, đang39/50 (3.105/3.743 batch,83%); validation epoch38 in làm tròn P0,998/R1/mAP50 0,995/mAP50–95 0,854. Kernel Executing4h44m16s; trạng thái save chưa xác nhận trong AX lượt này (các lượt02:46/02:51 UTC+7 trước đó hiển thị Saving...). Chưa có output Checkpoint/Drive cuối, chưa kiểm checksum cuối; không tắt máy. Quan sát chi tiết lưu progress-history.jsonl.

## DET-AUG-COMPLETE-20261012-001 — train B và validation đã hoàn tất

Run merged-yolo11n-augB-s20261007-20261011-v001: execution27 thành công, earlystop46/50, bestepoch36,5,607giờ; output Checkpoint/Drive. Validation28/prediction29/stats30 kết thúc, kernelConnected khôngbusy; sau cell checksum32/Ctrl+S notebookAll changes saved. Validation3723ảnh: P0.9984394256471169,R1,mAP500.9947655117216887,mAP50–950.8540102728470019; QA_PENDING/testFalse. Thấy1.377.332lượt ảnh/23.576optimizerupdates,geometry688.052/fallback3,0bboxdropped. Không đối chứngA, chưa kết luận cải thiện app ngoài miền.

[Report và bằng chứng](../artifacts/colab-experiments/DET-AUG-WATCH-20261012-001/completion-report.md):98file allowlist khớpSHA256local/Drive,9file bắt buộcPASS,4predictionPNG. Kiểm mở rộng31 fail vì16JPGlocal-only ngoàiallowlist; sửa riêng read-onlycheck theo allowlist,32PASS; khôngsync/xóa/thayhelper/config/train. Đã lưu giới hạnJPG,hash và screenshot. KhôngtaskCodex khácactive,0host/sourceunavailable. Đủ điều kiện chuẩn bịpauseautomation/phátshutdown /s /t0 không/f; chưa phátlệnh lúc viếtentrynày, không tuyên bố máy đã tắt.

Heartbeat t-t-m-y-khi-train-augmentation-b-ho-n-t-t đã PAUSED/tool và TOMLreadbackPASS trướcshutdown; kiểm tasks lần cuối0Codexkhácactive,0source/hostunavailable. Chuẩn bị phát shutdown.exe /s /t0 không/f; không ép đóng và không tăng cưỡng bức nếu OS chặn.

## DET-AUGB-APP-20261012 — model B đã tích hợp app local

Ngày12/10/2026 Asia/Saigon. D:/app/modeldetectionbest.pt và Downloads/best (3).pt khớpSHA0ddd9fb2d951204ba73bc02fea7c754c7815e82a2db6c89dc93b42c295f5acc3 vớiDrive đãkiểm. Sửaapp_config.json/config.py defaultpathcũ sangmodelmới. SetupinferenceCPU đãpinPASS/pipcheck/NMSPASS; Python3.11.9/Torch2.9.1CPU/vision0.24.1CPU/Ultralytics8.3.241. MáyGPUAMD nênCPU; khácstacktrainColab, khôngcoitái lậpvalidation. Workerthậtforward/NMS/1ảnhappcũPASS1bbox≈99,99ms; UIAppTestrefreshmodelPASS. Cácthửharnessvàgiới hạnghitrong D:/app/docs/kiem-tra-detection-augmentation-b-2026-10-12.md vàoutputs/verification-detection-augB-20261012. Khôngtrainhoặcdownloadmodel/datasetlocal, khôngđổiOCR.

## 2026-10-12T23:35:25.768453+07:00 — APP-DET-QUALITY-20261012-001

So sánh oldYOLO11n vànewaugB trên10ảnhappthật/20forwardcùng640conf0,25NMS0,7CPU. Load/hashPASS/sourceunchanged. Mới sửa bỏbiểnxeđen/khungnhà vàbánhRangeRover; thêm1biểnDieu0096; vẫnmissbiểnnhỏ/xe tải vàFPđèn/mặtđường/bảngquảngcáo. KhôngGTđượcduyệt, khôngtínhaccuracy/mAPcho10ảnh, khôngtestdataset/đổiconfig/train. Bboxcounts10→15khôngnghĩa15biểnđúng. Report docs/danh-gia-model-detection-augmentation-b-2026-10-12.md tạiproject; verification.json/10figure/visual-review.json artifacts/app-detection-quality-20261012-v001.

## 2026-10-13T10:20:13.558169+07:00 — DET-SYNTHETIC-REVIEW-20261013-001

Đối chiếu lượt thửảnhAI tạo09:36:46ngày13/10; result.json/sourceimage/modelhashkhớp, đãxemảnhgốc vàoverlay. CheckpointaugB SHA0ddd9fb2d951204ba73bc02fea7c754c7815e82a2db6c89dc93b42c295f5acc3;1536×1024→input640/conf0,25/NMS0,7/CPU. Logthực có1bboxbiểnô tôconfidence0,8206276893615723, bỏbiểnxe máytrái/xe tảixa trong3biểnquan sát. ForwardNMSlượtgốc121,9122ms, khôngbenchmark. Lượtđối chiếu này0forwardmới/0train, không đổiconfig/dataset hoặcđưaảnhAIvàotrain.

Ca nàyphùhợp hạnchếbiểnnhỏ/xa đãthấytrênảnhappthật; khôngtáchđượcnguyênnhânkíchthước/ánh sáng/sai khácảnhAI. Khônggọi1/3làrecall/accuracytổngthể; chưacóbboxGTđượcngười dùngduyệt, transcriptAI khôngGT OCR. Bằngchứng artifacts/synthetic-detection-challenge-20261013-side-v001/result.json,observations.md,prediction.png,main-review.json.

## 2026-10-13T11:44:39.126256+07:00 — DET-SYNTHETIC-SCALE-20261013-001

Người dùng yêu cầu thửinput960 vàcrop. TrêncùngảnhAI/đúngcheckpointaugB/conf0,25NMS0,7:full640khớpbaseline1biểnôtô0,821;full9602biểnôtô0,867/xemáy0,694,missxetải. Ba cropvùngxe chọnthủcôngtrướcinference/input640:mỗi croptìm1biển (ôtô0,849,xemáy0,833,xetải0,854). Đãxemoverlay960 vàcrop.5forwardCPUthật,fixtureRGB/geometry/normalization/inverseoffsetPASS,hashmodel/ảnh/appconfigbấtbiến. Khôngtrain/OCR/cài/tải/testpayload/đổiconfigapp.

Kíchthướcđầuvào cóảnhhưởngtrênca này; cropđồngthờithayngữcảnh, chưa táchánh sáng/ảnhAI. Khôngcoicropthủcônglàpipeline3/3 hoặcaccuracytổngthể. Appinput640giữnguyên. [Bằngchứnglượtthử](../artifacts/synthetic-detection-scale-20261013-v001/report.md); verification.json/resultcoords/5overlayPNG/visual-review.json.

## 2026-10-13T12:04:51.293532+07:00 — DET-IMPROVEMENT-PROPOSAL-20261013-001

Đề xuất dựa trên10ảnhapp vàthửảnhAI640/960/crop: nhãnảnhthậtđượcduyệt→sowhole640/960/tiles tựđộng→bổsungbiểnnhỏ/xa/thiếusángvàảnhnềnkhó→trainrunmới cókiểmsoát. ĐãtraSAHIdocs/paper vàUltralyticsdocs; thôngsốtile512–640/overlap20% làkhởiđiểmthử, khôngkếtquảđãchạy. Khôngcoicropthủcônglàpipeline; khôngchốt960/tilesdefault, khôngđổidataset/config/train. [Đề xuất và nguồn](de-xuat-cai-thien-detection-2026-10-13.md); bảncopyD:/app/docs/de-xuat-cai-thien-detection-2026-10-13.md.

## 2026-10-13T14:09:42.128640+07:00 — APP-TILED-IMPLEMENTATION-20261013-001

Triển khai app2026.10.13.1: lựa chọn640/960/chia ảnh512 overlap20%, inverse/offset/gộp NMS, lọc tile diện tích20% và đường cắt4px; giữ mặc định640. Model Detection/OCR hash bất biến, không train/cài/tải/đổi dataset/test.46test cuối PASS; giữ2báo cáo test ban đầu có lỗi temp/kỳ vọng fixture. AppTest/AST/JSON/health200 PASS.

Synthetic đầu chưa lọc8bbox (3biển+5FP), sau lọc3bbox .712/.853/.821; pipeline thật3crop/OCR success. So10ảnh thật+1AI/33cấu hình/157forward, baseline640 parity1e-3 và sourcehashbất biến. Chia ảnh thêm biển nhỏ ở Dieu0096/DSC9543 nhưng vẫnmissxe tải/xe buýt vàFPđèn/mặtđường/biểnhiệu; khôngGT đầy đủ/khôngaccuracy tổng thể.

Chrome run 20261013-140305-9e78035e xử lý2bảncùngbyteảnhAI (1ảnhduynhất),26detforward/6OCRcrop, mỗi bản3bbox/OCRsuccess; đãxemoverlay/table vàlưu ui-browser.png. Báo cáo project docs/trien-khai-chia-anh-detection-2026-10-13.md vàapp docs/chia-anh-detection-2026-10-13.md. Artifacts D:\ChatGPT\TLCN-KLTN\artifacts\app-tiled-inference-20261013-v001; hồ sơ thô D:\app\outputs\tiled-inference-update-20261013. Nhật ký từng inference ởapp tựghi theoUUID.

## 2026-10-13T15:30:42.497723+07:00 — BUILDING-FALSE-POSITIVE-20261013-001

|standard640|1|2|#1 conf0.260: 560055023, #2 conf0.489: 79M185951|
|standard960|1|2|#1 conf0.423: 23N1876, #2 conf0.394: 53AC0038|
|tiled640|7|4|#1 conf0.478: 53HC00000, #2 conf0.260: 560055023, #3 conf0.435: 20HC0000, #4 conf0.667: 79M105951|

Đã xem ảnh người dùng/log và replay3profile pipeline CPU thật. Hai bbox nền tòa nhà #1/.478 và#2/.260; #2có sẵn640, chia ảnh thêm#1 vàbiểnxe ba bánh. OCR decode nền, score không phải xác suất đó là biển. Không chốtthreshold/regex, khôngtrain/sửaweights/dataset/config; chưaGTđầyđủ hoặc nguyênnhândữliệuđượcxácminh. Hồ sơ D:\ChatGPT\TLCN-KLTN\artifacts\building-false-positive-20261013-v001; logapp từngUUID tựghi.

Quan sát overlay960: một khung lan can/vỉa hè0,423 và một khung lớn bao xe/người/mặt đường0,394; không phải bbox biển đúng. Tăng input960 không khắc phục ca này. Tổng replay9forward Detection và8crop OCR thật, không đổi mã app.

## 2026-10-14T17:20:29.136244+07:00 — HARD-CASE-REVIEW-IMPLEMENTATION-20261014-001

Đã dựng app gán nhãn local8766 vàcorpusD:\TLCN\hard-cases\20261014-v001:23ảnh dedupdecodedpixels từ app, bỏ12quan sát AIđãbiết; tất cảpending/chưaảnhnàoagentphêduyệt. Cócanvasvẽ/move/resize/zoom/crop, predictioncamthamkhảo táchprofile, upload, draft/revision/audit, gatehuman/scene/source, YOLOexportnegative/UUID/SHA.26testPASS; Chromefixturedraw150%/delete/move/resize/save-reload/crop-pending/uploaddup/exportgatePASS; AST/JS/launcher/healthPASS. LỗiUTF8PowerShellđãsửaBOMvàretryPASS.0forward/0train/0cài/tải; checkpoint vànguồnảnhappgiữhash, khôngsửaold dataset/split. Chưaoverlapaudit/nhãnhuman/mergedderivative; training_readyfalse. Hồ sơ D:\ChatGPT\TLCN-KLTN\artifacts\hard-case-review-20261014-v001; hướngdẫn D:\ChatGPT\TLCN-KLTN\docs\huong-dan-duyet-anh-kho-2026-10-14.md.

## 2026-10-14T20:30:15.472638+07:00 — folder-import-20261014-202941-6da5b779

Nhập thư mục D:\TLCN\hard-cases\web-candidates-20261014-v001\unreviewed qua API app8766, giữ phiên mở. 85/85 file nhập thành công; thêm 85 ảnh khác pixel, 0 file trùng gộp ID. Tổng 108 ảnh. Nhãn/tiến độ cũ giữ nguyên=True; thay đổi duyệt đồng thời=[]. Ảnh mới pending,0train/0inference; ảnh nguồn và snapshot cũ giữ hash. Lỗi=[]. Receipt D:\ChatGPT\TLCN-KLTN\artifacts\hard-case-review-20261014-v001\folder-import-20261014-202941-6da5b779\receipt.json.

## 2026-10-14T20:45:18.613800+07:00 — HARD-CASE-DEFAULTS-20261014-001

Theo yêu cầu trực tiếp: UI ảnh chưa lưu mặc địnhtrain,3checkboxtrue,statusapproved; giữ giá trị đã lưu và tập cropcha. Chỉ đổi presentation, khôngauto-save/duyệt cả bộ; edit không tựreset lựa chọn. Node syntax/behaviorchecksPASS; Chrome thấy đủ5defaults, khôngsave. Saveddecisionsunchanged=True. Bằng chứng D:\ChatGPT\TLCN-KLTN\artifacts\hard-case-defaults-20261014-v001. Khôngtrain/inference/sửaweights/datasetnguồn.

## 2026-10-14T22:20:19.762489+07:00 — HARD-CASE-SAVE-REVIEWED-DRAFTS-20261014-001

Theo yêu cầu trực tiếp sau khi người dùng nói đãcheckxong: lưu1draftđãcóbbox thànhapproved/train, giữtọađộ/reviewer/group; khôngđổi17excluded vànhãnđãduyệt. Còn16ảnhchưacóbbox, khôngtựcoilàbackground. Đãhỏi người dùng chọnđểriêng haygán tiếp. Chưaexport/train. Receipt D:\ChatGPT\TLCN-KLTN\artifacts\hard-case-finalize-20261014-v001\save-reviewed-drafts.json.

## 2026-10-14T22:51:50.435339+07:00 — HARD-CASE-FINALIZE-20261014-001

Theo userauthđãcheck vàtạmđểriêng: save1draft4bbox train; giữ16thiếubbox ngoài; giữ17excluded. Screenhashbound37.387oldmetadata/3trainfixture,75reviewed; phát hiện1exactoldtestduplicate,khôngtrainảnhnày. Kếtquả74ảnh/304bbox/0negative; app74approved34excluded. Exportfullhash/YOLOroundtrip/ZIPreadbackPASS,sha7c4f21e6460d217c00a7d76142d639c2b5afc9de0674d3aa49f82060e4f6b183. Gói75prereviewmarkedNOT_FOR_TRAINING; gói74=D:\TLCN\hard-cases\20261014-v001\exports\supplement-20261014-224825-e23a4c2b.zip. Chưa fullpixel/sceneaudit/mergeddataset/notebookfine-tune/train. Testimage nàyđãdùngapptrướckhibiếtmembership,ghi exposureledger; lượtaudit0readsealedtestpayload/0forward/0train. Báocáo docs/goi-detection-bo-sung-da-duyet-2026-10-14.md; receipt D:\ChatGPT\TLCN-KLTN\artifacts\hard-case-finalize-20261014-v001\delivery.json.


## 2026-10-16T22:44:12.260366+07:00 — HARDCASE-FINETUNE-NOTEBOOK-20261016-001

Tạo notebook34cell/helper nhúng cho run mới YOLO11n640 từbest augmentationB SHA0ddd9fb2d951204ba73bc02fea7c754c7815e82a2db6c89dc93b42c295f5acc3; gộp29.942traincũ+74ảnh/304bbox=30.016train, giữ3.723val. Fulloldpixel33.665ảnh khôngtrùng74; fullmergedhash/decode/labels33.739cặp34.104bboxPASS. 4oldtrain+74supp+4val preprocessing, validation4mẫu exact, workers2/epoch2,3/4batchPASS. Nativeinitial nc1/stateexact, CPUloss/backward=13.930180finite,0optimizerupdates/0trainer.train/0GPU/cài/tải/testpayload.48testfixtures cuốiPASS, giữXMLfailbanđầu dofixturethiếufield. Source/dataset/split/nhãn/modelapp giữhash; derivative mới riêng.

Xemoverlay00/02 vàảnhgốc: nhãn img_ace47905dc39f4de45f9364849fd6d25 đangbao panelCOOLRAY tênmẫuxe; ghi cảnhbáo targetpolicy/labelreview trước train, giữnguyên74quyếtđịnh nguồn.0backgroundnegative; oldsemanticQA vẫnpending; cùngcảnhchưa chứngminh tuyệtđối/testexposurecũ giữledger. Notebook train/pilot/probe/eval defaultFalse; cầnsetupCUDAA100/mini-resume/train/fullvalColabthật. Khôngtựthaymodelapp hoặcchạytrain. Bàn giao D:/TLCN/notebook/train_yolo11n_hardcases_finetune.ipynb, README/VERIFICATION riêng. Report docs/ban-giao-notebook-hardcases-finetune-2026-10-16.md; artifacts/hardcase-finetune-20261016-v001/final-verification.json.


## 2026-10-16T23:00:35.359247+07:00 — HARDCASE-209-CORRECTION-20261016-001

Người dùng đínhchính đúng ZIP209v002 SHA3e4973991e1913a0d720552913221bc32e2b7cd6d802ea4027113652e72e8ca2; bản74trướcnhầm snapshot, chưatrain. Cậpnhật notebook/helper/README/Drivepath/hash/schema/runID:29.942+209(74cũ+135mới/639bbox)=30.151train/3.723val, khôngcộnglại74. Đủ209đúngmộtlượt, giữ50draft/5reincluded/14eval-relatedflags, khôngsuylànhãnhuman-certified/valđộclập. Sourceimmutable, noautofilter. ZIPCRC/checksums209PASS; fullmerged33.874cặp34.439bboxPASS, val4tensor/labelsparity, all209sampleloadPASS, workers2/2epoch4batchPASS. Nativeinitialnc1/stateexact/CPUlossbackward15.625826finite/parametersunchanged;48testPASS.0GPU/optimizersteps/trainer.train/cài/tải/testpayload. ChưaColabsetup/probe/train/fullval/resumequaruntime. Báocáo docs/ban-giao-notebook-hardcases209-finetune-2026-10-16.md; artifacts/hardcase-finetune-20261016-v002/delivery.json. GiữảnhCOOLRAYvàcờnguồnđểràtheoquyếtđịnh người dùng; khôngsửa209nhãn.


## 2026-10-17T07:40:40.023009+07:00 — HARDCASE-COLAB-SMOKE-20261017-001

Đọc notebook Colab người dùng gửi SHA373c0ba6eb37504f0acb3b894cacd2eda2efa2b73e11c65c54c7b439a1e65ade; snapshot artifacts/hardcase-colab-review-20261017-v001/submitted-notebook.ipynb, review.json. nbformat/AST PASS, không output exception. Output thực ghi nhận Python3.13.15/Torch2.11.0+cu130/vision0.26.0+cu130, A10040GB; stage và fullaudit33.874cặp/34.439bbox, train30.151(29.942+209/639bbox)/val3.723/testpayload0. Preview B có áp dụng; PREVIEW_REVIEWED=True. GPU smoke loss14.911625862121582, gradient finite/CUDA NMS PASS/FP32/0optimizer updates. Mini-run-resume/pilot/train chính/fullval/export CHƯA CHẠY vì các cờFalse; không có checkpoint fine-tune/metrics mới trong file. pipcheck exit1: thiếujedi, polarsruntime1.35.2 khác1.36.1, requests2.32.3 khác Colab/ADK2.32.4; không khẳng định môi trường sạch. Giữ50draft/14overlap/COOLRAYlabelwarning; không sửa dữ liệu/nhãn/model/stack. Lượt local chỉ đọc/copy/log,0train/GPU/cài/tải; không kiểm Drive/live runtime độc lập.


## 2026-10-17T09:23:38.851362+07:00 — HARDCASE-COLAB-TRAIN-PLOT-20261017-001

Log người dùng SHA14349d770fd2143ce6a02cb1ea7891f0a88af63df37ae31ee1de8a42d8cceee8: YOLO11n640/A10040GB/FP32/batch8 train11epoch/1.527h, earlystoppatience5,bestepoch6; bestval3.723ảnh P≈.999/R1/mAP50≈.995/mAP50–95≈.852 (consolelàmtròn). Savedbest/lastlocal5.5MBtheolog; CHƯAkiểmDrivehash/fullresume. Saufinalval lỗiPolarsPyDataFrame, rồiplot_resultsaxchưagán; trainer.trainraise,successstatus/on_train_endchưachạy. Khôngkếtluậnmodeltốthơnhoặcresumeđểép20epoch. Rootsetupthiếupolarsruntimepintrong--no-deps; notebookhiệnthêmpolars-runtime-32=1.36.1/backendCSVsubprocessgate,helper/recipe/dataset/weightsgiữnguyên.52fixturescuốiPASS; giữ28tempfixtureerrorslượtđầuvàlocalprobeModuleNotFoundError(Polarschưacài). Nbformat/AST/parityPASS; chưakiểmbinaryfixColab. Cellverify7artifact/Driveđãchuẩnbị, chưauserchạy.0trainlocal/cài/download. Hồsơ artifacts/hardcase-train-log-20261017-v001/review.json,submitted-train-log.txt,README.md.


## 2026-10-17T09:33:52.009090+07:00 — HARDCASE-COLAB-EVAL-EXPORT-20261017-001

Notebook cóoutput usergửi SHA3d2f446b129e7a418d727e1c1157e29ad2fd1ac4335f0b6ea66a4c01180bbbe8,38cell nbformat/ASTPASS. MiniresumeCUDAcùngruntimePASS9states/4updates. Train11epoch/best6/earlystop5/1.527h, giữlỗiplotPolars/axcuốitrain; khôngsửastatuscũ. Usercell29exec22SHAcheckpointbest/last/resume-last/results.csvlocal-DrivePASS; evalcell32exec24đủ3.723ảnh2modelPASS;4figurepredictioncell34exec25;exportcell36exec26syncreceipt/hashPASS. InitialP.998439/R1/mAP50.994766/mAP95.854010; finetunedP.998659/R.999840/mAP50.994690/mAP95.851524 (6decimaldisplay). mAP95giảm≈0.2486điểmphầntrăm, chưacóbằngchứngmodelmớitốthơn; giữmodelappcũ, chưaindependenthardcase/testeval.209ảnh11lượt=2.299supplementexposures;41.459mainupdates,profileB. ModelbestSHA5435e4f6571e2ddd35b9d95997f2050d515f7a85bcaccfc67329a66cd74341e2;Drivepath /content/drive/MyDrive/TLCN/runs/merged-yolo11n-hardcases209-s20261007-20261016-v002/weights/best.pt. Lượtkiểmchỉđọcoutput,khôngliveDrive;0train/forward/cài/tải/thayapp. Hồsơ artifacts/hardcase-colab-evaluation-20261017-v001/review.json/README.md vàsnapshotnotebook; giữnguyên50draft/14overlap/COOLRAYwarning.


## 2026-10-20T10:46:41.529517+07:00 — BACKGROUND-SOURCE-SEARCH-20261020-001

Theo userưu tiênảnhnềndễFP: tìm12liênkếtcụthể4nhóm,11trangfileđọcthôngtinnguồn/license/kíchthước,1trangtácgiảsearch-only. Lưu D:/TLCN/hard-cases/background-candidates-20261020-v001/{README.md,candidate-sources.csv,candidates.json,index.html} và artifact receipt. Chưa tảiảnh/pixelreview/chạy model/kiểmtrùng/split/gánlabel/approved;0ảnhtrain. HostAPICommonsDNSfail,webgốcảnhtimeout; webtextsearchnguồnvẫnđọcđược. Khôngtựcoicảnhcóxe/biểnxafullframe làbackground. LoạiVietcombankwatermark/diagram; giữnguyênnguồn/trainvaltest/nhãn/models. Chưa tựnhậpcorpusreview.

## 2026-10-21T00:53:54.982827+07:00 — BDD-BACKGROUND-MINING-20261021-001

User cung cấp thư mục BDD đã tải và yêu cầu xử lý rồi tắt máy. MD5 ZIP 10807adc4280714cbc38d4399f4a9352 khớp nguồn; 100k ảnh, chỉ quét 5.000 train bằng model app SHA 0ddd9fb2d951204ba73bc02fea7c754c7815e82a2db6c89dc93b42c295f5acc3, CPU standard640/conf0,25/IoU0,7. Thành công 5.000, lỗi0; 1481 ảnh có prediction/2311 bbox (không phải FP rate). Trung bình handle_predict 53.20 ms; pha tạo bộ duyệt 539.10s. Chọn 500 pending (400 heuristic ngoài vùng xe +100 đa dạng), 25 contact sheets, app8767 riêng. 0 trùng byte/RGB với cũ; 52 cờ pHash cần duyệt, chưa xác nhận trùng/cùng cảnh. Pixel index33.874 train/val và pHash37.596 metadata cũ khóa hash;0 đọc ảnh/nhãn test. 34 tests pass (lần đầu temp quyền truy cập lỗi, rerun artifact temp pass); 21 kiểm file/API pass, chặn export chưa duyệt. 0 annotation decisions/0 label mới/0train/0 đổi model hoặc nguồn. Dừng ở bước human review: biển nước ngoài vẫn phải gán nhãn; fullframe có xe không tự coi nền. Báo cáo docs/bdd100k-background-mining-2026-10-21.md; artifacts/bdd100k-mining-20261021-v001; bộ duyệt D:/TLCN/hard-cases/bdd100k-background-20261021-v001. Yêu cầu shutdown sẽ ghi riêng khi phát lệnh, chưa tuyên bố máy tắt.

## 2026-10-21T00:55:08.2997248+07:00 — BDD-BACKGROUND-SHUTDOWN-20261021-001

Đã lưu và xác minh bộ duyệt BDD500, báo cáo và cả hai nhật ký; không thấy tác vụ Codex local khác đang chạy. Phát lệnh shutdown.exe /s /t 0 theo yêu cầu user, không /f, không ép đóng app chưa lưu. Đây là ghi nhận phát lệnh, chưa xác nhận Windows đã tắt. Xem artifacts/bdd100k-mining-20261021-v001/shutdown-action.jsonl.


## 2026-10-21T22:11:14.292370+07:00 — BDD-AI-VISUAL-REVIEW-20261021-001

Người dùng nhờ AI duyệt bộ BDD500. Đã thực sự xem 25 sheet gồm 400 crop/ROI kèm context, 5 sheet tổng quan của 100 ảnh đối chứng và mở thêm 5 ảnh ở độ phân giải gốc. Ghi 400 quyết định AI: 299 nền rõ, 72 có biển hoặc rủi ro chứa biển, 29 chưa chắc. Trong 5 ảnh toàn cảnh xem kỹ, có 3 ảnh nền rõ và 2 ảnh có xe xa/ở mép nên không dùng làm âm. Đây chưa phải gán đầy đủ GT biển cho 500 toàn cảnh.

Tạo 302 ứng viên âm (299 crop + 3 toàn cảnh), label rỗng chỉ cho nhóm AI đánh giá rõ; không có data.yaml, annotation_origin=AI, human_confirmed=false, training_ready=false. Có 30 ứng viên mang cờ pHash từ ảnh cha; crop mới chưa hoàn tất đối chiếu với dữ liệu cũ/cùng cảnh. Kiểm 400/400 crop đúng pixel ảnh nguồn theo ROI; 0 trùng pixel nội bộ nhóm 302; hash model, manifest và tiến độ duyệt gốc giữ nguyên. 13 kiểm tra dữ liệu/toàn vẹn đạt, Node kiểm cú pháp gallery đạt; chưa kiểm giao diện bằng trình duyệt đồ họa.

Kết quả trong D:/TLCN/hard-cases/bdd100k-background-20261021-v001/ai-review-20261021-v001/KET-QUA-DUYET-AI.html. Bằng chứng artifacts/bdd100k-ai-review-20261021-v001. App duyệt gốc vẫn 500 pending vì các đánh giá AI được lưu riêng, không giả xác nhận của người dùng. Không train, không đổi model, chưa chứng minh giảm FP. Lần này không gửi lệnh tắt máy.


## 2026-10-22T22:18:04.032133+07:00 — BDD-EXTRA300-AI-REVIEW-20261022-002

User yêu cầu thêm 300 mẫu chắc chắn ngoài lượt AI trước. Đã xem thực 36 sheet: 568 crop/context từ 568 ảnh BDD train mới ngoài 500 nguồn cũ. Ghi 412 nền rõ theo AI, 28 xe/biển hoặc rủi ro, 128 chưa chắc. Loại cờ pHash ảnh cha/crop với dữ liệu cũ trước khi chọn; chọn 300 crop từ 300 nguồn khác nhau: 105 ROI model từng nhận nhầm theo log chuẩn640/conf0.25/IoU0.7 có sẵn, 90 vùng biển hiệu/đèn, 55 vùng cảnh phía trên, 50 vùng đường. Các nhóm không phải mined là nền thông thường, không tính là false positive của model.

Đã replay 568 crop theo đúng pixel nguồn. Kiểm độc lập 300 file PNG/label rỗng, SHA, nguồn không trùng byte/RGB với 500 nguồn cũ, không trùng pixel với 302 ứng viên cũ/nội bộ. Đối chiếu 33.874 RGB train/val và 37.596 metadata pHash cũ, loại mọi cờ cho 300 đã chọn; không đọc ảnh/nhãn test. Kiểm thêm pHash crop với 302 cũ/nội bộ >4. pHash là sàng lọc, không chứng minh độc lập cùng cảnh tuyệt đối.

19 kiểm tra cuối PASS, 0 lỗi; ZIP CRC và tất cả 603 thành viên khớp file trên đĩa. JavaScript đúng cú pháp và 6 bộ lọc gallery chạy qua DOM double; chưa kiểm trình duyệt đồ họa. ZIP 10.047.416 bytes, SHA256 4ee00ed50dca51055c0244e43863bd2ae1300e4d75947b177faa3838dbd79852. Có 300 PNG +300 label rỗng +manifest/README/checksums. AI_visual_review, human_confirmed=false; chưa gán split/ghép/train nên training_ready=false. Fullframe có thể chứa biển: chỉ crop là âm đề xuất.

Kết quả D:\TLCN\hard-cases\bdd100k-background-20261022-v002/KET-QUA-300-ANH.html; gói bdd100k_ai_background_extra300_20261022_v002.zip. Bằng chứng D:\ChatGPT\TLCN-KLTN\artifacts\bdd100k-extra300-20261022-v002; báo cáo docs/bdd100k-extra300-2026-10-22.md. Đã bảo toàn hash model app, manifest/tiến độ duyệt gốc và bộ AI cũ. Dùng lại inference đã có; không train, không thay model, chưa có bằng chứng cải thiện chất lượng. Không phát lệnh tắt máy trong yêu cầu này.


## 2026-10-23 — BACKGROUND-FINETUNE-PREP-20261023-001

User yêu cầu chuẩn bị fine-tune từbest.pt hiện tại, tính cả nền cũ và mới. Pool602(299crop+3full cũ+300mới); audit604source/croprecordscũ bằngcachedRGB33.874/pHash37.596,0testpixels;58mẫu cũ cócờpHashđểriêng,còn544,chia435train/109developmentholdout theo nhóm nguồn. Giữ3.723validation cũ; positive train30.150=29.942+208,loại1ảnhCOOLRAYsaiGT trongderivative mới,nguồn không sửa. Train30.585,mỗiảnh1lượt/epoch,nền≈1,42%,augmentationBgiữnhưtrước,SGDlr0.001/batch8FP32/20epochs/patience5;khởitạoSHA0ddd9fb2d951204ba73bc02fea7c754c7815e82a2db6c89dc93b42c295f5acc3,runmới,khôngresumehistorical.

TạoZIPgộp3.755.015.419bytes/SHA63eff1d766ea6210d702f621d9f30278d84bb1d2082e4e87f022f5dc9759bb8e,68.845files,notebook26cells/13codecellsnhúng5helpersriêng,negativeemptytargetchặt,smokemixed/allnegative,probe6ảnh/2epoch/fullstateresume,logging3nhómảnh,validationinitial/bestvàFP/ảnh109holdoutở.25/.4/.5. Tấtcảflags train/eval/probemặcđịnhFalse. Validationpositivegiữnguyên,QA/sourceflagsdươngcònlạivàAIprovenancenềnđượcghi,holdoutkhôngcoilàtestđộclập.

18CPUfixtures+18deliverychecksPASS;nativeemptytargetloss/backwardfinite,0optimizerupdates;toànZIPCRC/SHA/nbformat/AST/5helpers/outputclean/initialmodel/helpercũbảotoàn. Lầnđónggóiđầu thiếuQAlẻ:đãlấynguyênentrytừZIPgốcvàkiểmlạifinal;launcherPython-Iglobal thiếuNumPy,chạyfixturesbằngvenvdetectionđãcó,khôngcài. Chưa chạyColabsetup/CUDA/train/resumequa phiên/fullvalidation,khôngclaimmetricscảithiện.

Bàngiao D:\TLCN\notebook\background-finetune-20261023-v001:notebook+ZIP+best.ptsnapshot+README+VERIFICATION. Bằngchứng D:\ChatGPT\TLCN-KLTN\artifacts\background-finetune-20261023-v001. Nguồndataset/modelappgiữnguyên;khôngtrainlocal/đổimodel/traintựđộng/tắtmáy.


## 2026-10-23T18:25:05.947851+07:00 — BACKGROUND-SMOKE-ARGS-FIX-20261023-001

Người dùng gửi ảnh Colab lỗi mục 7: ultralytics/utils/loss.py truy cập self.hyp.box nhưng model.args là dict. Đã đọc source Ultralytics 8.3.241 và nạp best.pt thật; args chỉ có task/data/imgsz/single_cls/model. Test cũ dùng namespace giả lập nên bỏ sót bước nạp checkpoint này. Thêm regression chạy nguyên vòng smoke notebook trên CPU với input640, mixed4ảnh và all_background2ảnh: trước sửa lỗi AttributeError đúng ảnh người dùng.

Sửa duy nhất setup model tạm trong cell smoke: model.args=get_cfg(overrides=pr.training_args(CTX,PRETRAINED)); model.criterion=None trước tính loss. Sau sửa 19CPUfixtures PASS (14.909s), cả mixed/all_background loss/backward/gradient hữu hạn và gradient khác0; 0optimizerupdates, SHA best.pt không đổi. 19deliverychecks PASS gồm mọi68845ZIPentryCRC/SHA và nbformat/AST/5helpers. Đã cập nhật notebook ở project/top-level/thư mục bàn giao/artifact, kèm FIX-smoke-cell7.py và README. Bộ dataset, recipe, checkpoint và helpers giữ nguyên. Không train local, không cài/download, chưa chạy lại CUDA/Colab; người dùng chạy lại mục7 trong phiên hiện tại. Bằng chứng artifacts/background-finetune-20261023-v001/smoke-args-fix.


## 2026-10-23 — BACKGROUND-COLAB-SMOKE-PROBE-REVIEW-20261023-001

Đọc notebook có output người dùng gửi: C:\Users\PC\Downloads\train_yolo11n_background_finetune.ipynb, SHA256 1976edddcb9a413b6451a9d3f5c8a6961c4432396ff619661896d2b1a1b48d88. nbformat và AST code hợp lệ; 5 helper nhúng khớp bản bàn giao. Runtime output Python3.13.15/Torch2.11.0+cu130/TorchVision0.26.0+cu130, A10040GB. Inputaudit34417pairs/34438bbox/544nền,train30585,val3723,hold109. SmokeGPU[11] sau sửa PASS: mixed4ảnh/2targets/loss5.96238136 và all_background2ảnh/0target/loss17.07362747,0updates. Probe[17] PASS,6images/2epochs/6updates, khôi phục training_model/EMA/optimizer/scheduler/scaler/stopper/RNG/sampler/global_step=True; Drive preflight 20261023T113500Z-99287f92-resume-probe. Chỉ là diagnostic, không dùng mAP probe làm chất lượng model.

Trainchính[14] output vẫn 'Chưa train'; chạy trước probe[17]. Source đã sửa RUN_TRAINING=True và TRAIN_RAN=True nhưng output không chứng minh source đó đã thực thi. Hướng dẫn giữ RUN_TRAINING=True, trả TRAIN_RAN=False và chạy lại riêng cell train mục9; RESUME_EXISTING_RUN=False/RESUME_PATH=None hợp run mới. Chưa có best mới/metrics train chính trong file. Setup có pip_check_exit1 (jedi thiếu, requests2.32.3 khác yêu cầuColab/ADK2.32.4), không khẳng định pipcheckclean; GPU smoke/probe đã qua. Không sửa notebook có output, không chạy Colab/train local hay đổi môi trường. Hồ sơ artifacts/background-finetune-20261023-v001/colab-output-review/review.json.


## 2026-10-23 — BACKGROUND-COLAB-TRAIN-COMPLETE-20261023-001

Đọc file người dùng C:\Users\PC\Downloads\train_yolo11n_background_finetune (1).ipynb, SHA256 f9d8ca18e9f7910d52cd6f1fa6784f8e7416c208ca09dfe6d8e825295358094e; giữ bản có output trong artifacts/background-finetune-20261023-v001/colab-training-complete. nbformat/AST hợp lệ, không có erroroutput. Trainchính[28] hoàn tất20/20epoch, báo2.725giờ (~2giờ43phút30giây), A10040GB/Python3.13.15/Torch2.11.0+cu130/Ultralytics8.3.241,FP32batch8/640/SGDlr0.001,augmentationB. Dữ liệu30585train=30150dương+435nền,val3723;109nềngiữriêng. Validation best cuối log (số làm tròn): P0.999,R1.000,mAP50=0.995,mAP50-95=0.853; không suy ra model đã giảm nhận nhầm từ metrics dương này. Epoch16 có mAP50-95làmtròn0.853, chưa xác nhận bestepoch chính xác vì thiếu results.csv đầy đủ.

Traincell in best.pt/last.pt và Drive TLCN/runs/yolo11n-bg544-s20261007-20261023-v001. Mục11[32] hash-verification/export chạy xong theo output; bestSHA256 7e861ab33804f2c588a08e915dfc61a479be730f0c89b482f20bcc00aa67a00f, khởi tạo 0ddd9fb2d951204ba73bc02fea7c754c7815e82a2db6c89dc93b42c295f5acc3. Chưa tự đọc Drive bằng công cụ, bằng chứng là notebook output và cell kiểmhash đã hoàn tất. positive_validation_available=False/background_comparison_available=False,app_model_replaced=False,test_evaluated=False. Mục10[31] báo đánh giá tắt. Tiếp theo chạy riêng mục10 với RUN_EVALUATION=True để so model khởi tạo/best trên3723validation và109nền, sau đó mục11; không chạy lại train. Không trainlocal/đổimodelapp.


## 2026-10-23T23:01:28.936118+07:00 — BACKGROUND-EVALUATION-NMS-FIX-20261023-001

Người dùng gửi log mục10: initial validation3723ảnh P0.998/R1.000/mAP50.995/mAP50-95.854, sau đó ImportError non_max_suppression từ ultralytics.utils.ops. Đây là lỗi code đánh giá được tạo, không lỗi train/model. Source chính thức đã cài Ultralytics8.3.241 có hàm tại ultralytics.utils.nms; regression tái hiện lỗi cũ (1test16.192s). Sửa cell10 thêm alias tương thích trong bộ nhớ từ hàm canonical; không sửa helper đóng băng vì SHA tham gia fingerprint run đã train. Không thay thuốc bằng cài phiên bản khác.

Sau sửa20CPUfixtures PASS32.766s, gồm inference/NMS thật đủ109holdout từ checkpointkhởi tạo, kiểm tổngFP theo score từng ngưỡng. SHA helper/checkpoint không đổi,0optimizerupdates. 20deliverychecks PASS gồm ZIP CRC/SHA, nbformat/AST/canonicalNMScompat. Cập nhật4bản notebook chưa chạy và FIX-evaluation-cell10.py/README; không sửa notebook cóoutput người dùng. Chưa có kết quả nhận nhầm trước/sau từ Colab; hướng dẫn chạy lại riêng mục10(RUN_EVALUATION=True), rồi mục11; không train lại/setup/rerunhelper. Hồ sơ artifacts/background-finetune-20261023-v001/evaluation-nms-fix.


## 2026-10-23T23:48:57.363298+07:00 — BACKGROUND-COLAB-EVALUATION-COMPLETE-20261023-001

Đọc notebook C:\Users\PC\Downloads\train_yolo11n_background_finetune (2).ipynb, SHA256 dd7f92ba4bcd6ba85f2f14ee1703fc97a3855fb7c73d4e1f7e6e8ca1907012c1; nbformat/AST hợp lệ, khôngerroroutput. Mục10[34]so cảinitial/best và109ảnhnền hoàn tất. Trên3723validation: initialP.998439/R1.000000/mAP50.994766/mAP50-95.854010; mớiP.998776/R.999731/mAP50.995000/mAP50-95.852689 (display6digits). DeltaR=-0.0002686005909212641, deltaAP95=-0.0013211844124896288. Trên109nền conf.25: FPboxes78→3 (giảm96.1538%), ảnhcóFP61→2; conf.4 FP53→2;conf.5 FP40→2. Nền làAIreviewedBDDcropdevelopmentholdout,khôngphảitestcuối độc lập; chưa suy ra fullframe/ảnhVN/biểnnhỏtối đã cải thiện.

Mục11[35]export/hashcheck hoàn tất theooutput, so sánhpositive/backgroundavailable=true; modelSHA 7e861ab33804f2c588a08e915dfc61a479be730f0c89b482f20bcc00aa67a00f. Chưa tự đọcDrive hoặc triển khaiapp; testchưađánhgiá. Đã lưu nguyên notebookđãchạy/output/JSON trong artifacts/background-finetune-20261023-v001/colab-evaluation-complete; báo cáo docs/ket-qua-background-finetune-2026-10-23.md. Tiếp theo kiểm đối chiếu ảnh/video thực cùngconfig trước thayapp; không trainlại.


## 2026-10-25T14:42:26.582496+07:00 — BACKGROUND-REALCASE-APP-DIAGNOSTIC-20261025-001

User báo model vẫnnhậnnhầm. Đã kiểm đúngSHA7e861ab...trong app, Downloadsbest(5).pt và model_status hai run20261025-143604-847bed46/20261025-143624-fb491779. Xem2overlay thực cùng ảnh820×615: standard640 khoanh chữLUXURY, tiled thêm biểnquảngcáo. Conf.25 sốkhungstandard5/tiled10. Trongstandard2khungbiểnthật nhìnthấy cóconf.380266/.360382,nâng.4bỏhết; tiledcòn2khungconf.643721/.749083 tạihai vịtríbiểnđó. Không gánnhãn/toànGT hoặc suyra recall tổngtừảnh này.

Replay2model×3profileCPUthật;NMSappkhớpcanonicalv8.3.241trên2model×2input640/960tol1e-5;replaynew640/tiledkhớp logcũbbox/conf. Hashappconfig+2checkpoints giữnguyên. Khôngtrain/download/install/sửaapp. Đây là giới hạnchuyển từ109cropBDDdevelopmentholdout sangfullframeVN,không phủnhận78→3đãđo. Làmrõrecallvalidationlàmax-F1index(metrics.py832),khôngrecalltạiconf.25. Đềxuấtđánhgiá/gánnhãnfullframecùngkiểulỗivàgiữnhómcảnhđánhgiáriêngtrướctrainthêm. Hồsơartifacts/background-realcase-diagnostic-20261025-v001; reportdocs/kiem-nhan-nham-app-2026-10-25.md.


## 2026-10-25T15:06:56.367813+07:00 — FULLFRAME-IMPROVEMENT-PREP-20261025-001

User yêu cầu triểnkhai pipeline fullframe đểgiảm nhậnnhầm vàđoFNđúngngưỡngapp (annotation1). Dùngappreviewhiệncó, corpusmới D:/TLCN/hard-cases/fullframe-20261025-v001,server8767riêng. Quétappoutputs+190ảnhwebđãtảitrước. Chặnexacttrain/val/test/cờpHashgiữriêng từmetadatahash-bound,0testpixels. Tạo59ứngviên/58nhómnguồn,chia50train9val; xem3contactsheet,loại7render/ghép/cropcậnngoàimụctiêu,còn44train8developmentval pending. Ghép2biếnthểcùngảnhHoiAn vềcùngnhómđãkiểm bằngscreen;khôngclaimđộclậpcảnh. Khôngdownload/cài/train/sửa nguồn/modelapp/config/oldreview.

Chạy2modelCPUthậttrên59ảnh (118model-imagepasses),standard640/conf_floor.01/NMS.7,cócacheboundSHA vàgợiýref. ChưaquảngbánhãnGT:0approved,0negative,52pending,7AIintakeexcluded. Appthêmbuttoncopyref→draft/resetallconfirmed,lockedgrouppartition,exportchỉcompletetraingroups/khôngxuấtval,matcherconfidencefixed.25/.3/.35/.4/.5+IoUmatch.5đếmTPFPFNvàảnhcóFP. Phiênđánhgiáthiếunhãn bịblock,chưa cóqualitymetricsmới.

46testsPASS4.60s gồm20testsnewmetric/guards và26oldstoreHTTP;10handoffchecksPASS;NodecheckservedJS/PythonASTPASS. UIđãmởthựcIAB,ảnhcaLUXURYđầu,bậtoverlay,gọinútđánhgiáthấyblockthiếunhãn,khônglưunhãnthử. Screenshotartifacts/fullframe-improvement-20261025-v001/review-app.png. Đãgiữtabdeliverable. Verificationlauncher banđầunamespaceunittest sai đãsửa;PowerShell5UTF8khôngBOMparseerrorđãsửaBOM;pytest26fixtureerrorsdoTempWinError5đãchạyđạtlạitoàn46vớibasetempfreshworkspace.

Tiếptheocầnhoànthiệnnhãnfullframeđểđoqualityvàkhóadatasetfine-tunemới;khôngclaimdatasetđãtrain-readyhoặcmodelđãcảithiện. Báocáodocs/fullframe-improvement-2026-10-25.md;recipe/Colabnotebookmớichỉkhóasaunhãnđầyđủ.


## 2026-10-25 16:03 Asia/Saigon — FULLFRAME-AI-REVIEW-PAUSE-20261025-001

User yêu cầu làm tiếp khi reset token. Đã tạm dừng gán nhãn theo yêu cầu. Tạo52analysisviews độc lập không có prediction overlay; đã xem01–48, chưa xem49–52. Các nhận xét và bboxước lượng được lưu trong D:\ChatGPT\TLCN-KLTN\artifacts\fullframe-improvement-20261025-v001\RESUME-AI-REVIEW.md, chưa QA và chưa ghi nhãn vào API. Không claim đã duyệt thành công48ảnh; mới đọc ảnh và phân loại sơ bộ.

get_usage_limits báo90% cửa sổ5giờ, reset1792929935=19:05:35+07 ngày25/10. Đã tạo heartbeat ti-p-t-c-duy-t-to-n-c-nh-sau-reset-quota ACTIVE, bắtđầu từ19:06 sau khi xác nhận quotareset; giữ im lặng trước giờ/chưareset, tựPAUSED khi hoàn tất/hủy. Chưa train, không thay app/model/dataset, không tắt máy.


## 2026-11-03 — Ghi bổ sung lượt OCR-DBSCAN-REPACK-20261102-001

Ghi bổ sung vào nhật ký ngày 03/11 từ notebook có output của lượt mang run ID
`OCR-DBSCAN-REPACK-20261102-001`. Mốc bắt đầu/kết thúc thực tế chưa được xác định.
Notebook bằng chứng có SHA256
`b178b2cf6c96a774927a05ce3fd0b0964b7a0ef3b1a607f776720b92e10f1918`.
[Notebook đã chạy](../artifacts/colab-experiments/OCR-DBSCAN-REPACK-20261102-001/colab_ocr_parseq_dbscan_repack_executed.ipynb).

Colab dùng A100-SXM4-40GB, Python 3.13.16, Torch 2.11.0+cu130,
OpenCV 4.14.0 theo output. Train PARSeq-Ti với CC-DBSCAN repack trên
5.211 ảnh train và chấm trên 646 ảnh validation, nhãn chuỗi toàn biển,
34 ký tự giữ Đ khác D. Mã PARSeq ghim commit
`1902db043c029a7e03a3818c616c06600af574be`.
Ảnh sau repack hoặc fallback đều được ghi JPEG chất lượng 95 rồi đọc lại.

Train đủ 20 epoch, chọn epoch 7 theo exact accuracy. Checkpoint M2 có
SHA256 `4a0126a333ffeb4d11f590fb94f48ee5a59af107851504d25b78833cd1a134e5`,
đạt 526/646 biển đúng, 345/5.254 lỗi ký tự, CER 6,5664%.
M0 đối chứng đạt 514/646, 343 lỗi, CER 6,5284%.
M2 zero-shot trước fine-tune đạt 478/646, CER khoảng 8,03%.
Checkpoint M2 được xuất theo output tới
`MyDrive/TLCN-KLTN/artifacts/OCR-DBSCAN-REPACK-20261102-001/checkpoints/best_m2_dbscan_parseq.pt`.
Test giữ khóa.

## 2026-11-03 — Ghi bổ sung so sánh OCR local ngày 02/11

Đã chạy M0 và M2 trên cùng 646 ảnh validation trong môi trường CPU của app.
Manifest local SHA256
`b386faefc3073a201a95501ee07cfdd5b3a0cfbe5c6467ad4ad36fe082c40a44`.
M0 checkpoint SHA256
`e17b251683af3cd853e15b5f2542a95e94936d79030812152348095307ac068a`.

| Lượt đánh giá | M0 đúng / edit | M2 đúng / edit | CER M2 |
|---|---:|---:|---:|
| 001, đưa ảnh repack thẳng vào model | 514 / 343 | 518 / 361 | 6,8710% |
| 002, mô phỏng cache JPEG95 của notebook | 514 / 343 | 526 / 345 | 6,5664% |
| 003, chạy lại sau khi sửa preprocessing app | 514 / 343 | 526 / 345 | 6,5664% |

Trong lượt 002, nhánh M2 đưa ảnh thẳng vào model cũng được đo riêng và vẫn
đạt 518/646. Thay đổi JPEG95 giải thích chênh lệch 518 và 526 biển.
Lượt 003 có 19 ảnh M2 sửa đúng từ lỗi M0 và 7 ảnh M2 làm sai từ kết quả đúng M0.
Đây là đánh giá OCR trên crop với batch 16. Test giữ khóa.

Đã sao lưu các summary JSON và CSV dự đoán của cả ba lượt vào dự án,
đối chiếu SHA256 với file gốc trong app.
[Danh mục bằng chứng](../artifacts/ocr-m0-m2-local-20261102/evidence_manifest.json).
[Kết quả lượt 003](../artifacts/ocr-m0-m2-local-20261102/ocr-m0-vs-m2-validation-20261102-003/summary.json).

## 2026-11-03 — Ghi bổ sung lượt Colab OCR-CER-IMPROVE-20261102-002

Đã lưu nguyên notebook có output người dùng gửi và trích 24 dòng epoch.
SHA256 notebook
`fa4620752f49819bbc1088a508159816744fcd22b818d14f5b7c66403bde1660`.
[Notebook đã chạy](../artifacts/colab-experiments/OCR-CER-IMPROVE-20261102-002/colab_ocr_m2_cer_improvement_executed.ipynb).
[Lịch sử epoch](../artifacts/colab-experiments/OCR-CER-IMPROVE-20261102-002/epoch_metrics_from_outputs.csv).
[Bản kiểm tra và nguồn](../artifacts/colab-experiments/OCR-CER-IMPROVE-20261102-002/review.json).

Output xác nhận Tesla T4, Python 3.13.16, Torch 2.11.0+cu130, OpenCV 4.14.0.
M2 khởi tạo tái lập 526/646 và 345 edit. ZIP dữ liệu khóa SHA256
`9c90890c3ddda4159e337f8de2657a915144e64d9bec29014a8e8c85ac52c77d`.
Manifest của gói ZIP được notebook ghi là
`6d9527ad30cf6a6b6b07dcbfc5360cc34c1545b313ea80bcad01be0400e3f2d7`,
khác manifest thư mục local nêu ở trên. Notebook nhận nguồn theo SHA ZIP
và kiểm lại 5.211 train, 646 validation, alphabet và chỉ số M2.

| Nhánh | Epoch tốt nhất theo CER | Biển đúng | Edit | CER |
|---|---:|---:|---:|---:|
| A, augmentation nhẹ và lấy mẫu đều | 8 | 523/646 | 332 | 6,3190% |
| B, augmentation và tăng lấy mẫu fallback | 7 | 523/646 | 336 | 6,3951% |
| C, như B và smoothing 0,1 | 6 | 518/646 | 336 | 6,3951% |

Số edit của A/B/C được suy ra từ CER hiển thị và mẫu số 5.254.
Nhánh A có CER thấp nhất trong các lượt đã ghi, còn M2 giữ nhiều biển đúng hơn.
Phiên này chạy xong cả ba nhánh và xuất artifacts lên Drive theo output.
Gate lúc chạy là edit <=343 và exact >=526. Cả ba nhánh đều bị loại,
`selected=null`. Code phiên này chỉ lưu checkpoint vượt gate, nên thiếu file
trọng số A/B/C để tải về hoặc kiểm lại. Các bản notebook tiếp theo đã sửa
việc lưu ứng viên CER tốt nhất. Test giữ khóa.

## 2026-11-03 — Thử nghiệm inference M2 local

Dùng lại checkpoint M2, manifest local và 646 ảnh validation đã xác minh.
CPU chạy qua model và decoder PARSeq ghim nguồn, chỉ thay các cấu hình
inference hoặc tiền xử lý ảnh đã định trước.
[Script thử nghiệm](../scripts/experiment_ocr_m2_inference.py).
[Chỉ số](../artifacts/ocr-m2-inference-20261103-v001/summary.json).
Các CSV dự đoán từng ảnh nằm cùng thư mục với summary.

| Cấu hình | Biển đúng | Edit | CER |
|---|---:|---:|---:|
| M2 AR refinement 1, tái lập baseline | 526 | 345 | 6,5664% |
| M2 AR refinement 2 | 526 | 340 | 6,4713% |
| M2 AR refinement 3 | 526 | 342 | 6,5093% |
| M2 NAR refinement 1 | 508 | 498 | 9,4785% |
| Phóng lớn crop nhỏ trước CC-DBSCAN | 526 | 348 | 6,6235% |

Thử phóng lớn giúp thêm 27 crop được repack hai hàng nhưng CER tăng.
Refinement 2 giảm 5 edit và giữ nguyên tập biển đọc đúng của M2.
Refinement 3 là lượt kiểm tra tiếp sau refinement 2.
Summary hiện tại có SHA256
`bdffb04c5a9ee5ae0321ef67665f476d24341559c229c88ee914a01b339374c0`.
Đây là kết quả lựa chọn trên validation. Test giữ khóa.

## 2026-11-03 — Bản chuẩn bị OCR-FOCUSED-20261103-001

Đã tạo notebook train lại duy nhất A trong 8 epoch và đánh giá M2, A,
trộn trọng số 50/50, mỗi model dùng refinement 1 hoặc 2.
[Notebook focused](../notebooks/colab_ocr_m2_focused_improvement.ipynb).
Đã kiểm cấu trúc notebook, cú pháp, nội suy tensor và nạp strict trọng số M2.
Kết quả train focused và các tổ hợp A với refinement hoặc trộn trọng số
đang chờ thực thi Colab.

Theo yêu cầu mới nhất của người dùng, `best.pt` được lưu khi CER thấp hơn M2
khởi tạo, tức ít hơn 345 edit trên 5.254 ký tự, kể cả khi số biển đúng giảm.
Notebook giữ thêm `best_cer.pt` và `best_balanced.pt` để đối chiếu.
Checkpoint ghi inference_config, cần áp dụng refine_iters tương ứng khi nạp.
Các file sẽ được xuất qua mục 13 tới
`MyDrive/TLCN-KLTN/artifacts/OCR-FOCUSED-20261103-001/`.

## 2026-11-03 — OCR-FOCUSED-20261103-001 đã chạy xong

Đã nhận notebook có output từ người dùng, kiểm cú pháp các code cell và
lưu nguyên bản. SHA256 notebook
`be99a75006a1462128ae2e47aec1fa0213bceaaf191b084b2523f4ca39ee6171`.
[Notebook đã chạy](../artifacts/colab-experiments/OCR-FOCUSED-20261103-001/colab_ocr_m2_focused_improvement_executed.ipynb).
[Báo cáo trích từ output](../artifacts/colab-experiments/OCR-FOCUSED-20261103-001/focused_comparison_from_notebook.json).
[Lịch sử 8 epoch](../artifacts/colab-experiments/OCR-FOCUSED-20261103-001/epoch_metrics_from_outputs.csv).
Output text, hình gốc trích từ notebook và review.json được lưu cùng thư mục.

Colab dùng Tesla T4, Python 3.13.16, Torch 2.11.0+cu130, OpenCV 4.14.0.
Dữ liệu có 5.211 real train và 646 validation, 4.252 synthetic train được
bỏ qua, test giữ khóa. Manifest ZIP
`6d9527ad30cf6a6b6b07dcbfc5360cc34c1545b313ea80bcad01be0400e3f2d7`.
M2 khởi tạo tái lập đúng 526/646 và 345 edit. Mục 11 chạy xong 8 epoch A,
mục 12 chấm đủ 6 cấu hình, nạp lại các checkpoint và kiểm chỉ số,
mục 13 xuất và đối chiếu hash Drive hoàn tất theo output. Không có error output.

| Alpha trọng số A | Refinement | Biển đúng | Edit | CER |
|---:|---:|---:|---:|---:|
| 0,0 | 1 | 526 | 345 | 6,5664% |
| 0,0 | 2 | 526 | 340 | 6,4713% |
| 0,5 | 1 | 523 | 340 | 6,4713% |
| 0,5 | 2 | 522 | 336 | 6,3951% |
| 1,0 | 1 | 523 | 333 | 6,3380% |
| 1,0 | 2 | 523 | 343 | 6,5284% |

Theo quy tắc CER thấp nhất đã được người dùng chốt, best.pt chọn A hoàn toàn
và refinement 1, tương ứng epoch 8. Model giảm 12 edit so với M2 gốc và
đúng ít hơn 3 biển. Lượt A trước có 332 edit, lượt này 333 edit,
do đó lượt focused chưa vượt CER thấp nhất từng ghi trong nhật ký.
Trộn trọng số và tăng refinement trên A chưa cải thiện so với A refinement 1.
best_balanced.pt chọn M2 gốc và refinement 2, giữ 526 biển đúng và 340 edit.

File được xuất theo notebook tới
`MyDrive/TLCN-KLTN/artifacts/OCR-FOCUSED-20261103-001/`.
Các SHA256 dưới đây lấy từ báo cáo in trong notebook và cell kiểm hash
đã hoàn tất. Checkpoint vật lý đang chờ tải về để kiểm độc lập tại local.

- best.pt có SHA256 `6ac518eca24c7dad62579bf0d40451f779648b0611e15d9f286d273e870fd6ea`.
- best_cer.pt có SHA256 `4899321deb0a6c016c27102e0784d12cd8dff4e4591652be4b81d7e6e1ac1233`.
- best_balanced.pt có SHA256 `6c9aca57f8d0580446fa4849872201f527362071a8e376af0116526b07fa77c1`.

best.pt và best_cer.pt cùng cấu hình được chọn nhưng SHA file khác nhau
vì metadata khác nhau. App cần nạp inference_config trong checkpoint khi tích hợp.
Đánh giá hiện tại chọn model trên validation, test độc lập vẫn giữ khóa.

## 2026-11-03 — Kiểm môi trường và nạp focused OCR trong app local

Khi kiểm tra, app đã chứa checkpoint focused tại
`D:/app/models/ocr/best.pt`, SHA256
`6ac518eca24c7dad62579bf0d40451f779648b0611e15d9f286d273e870fd6ea`,
khớp `C:/Users/PC/Downloads/best (6).pt` và báo cáo Colab.
Đã đọc checkpoint bằng weights_only=True, xác nhận epoch 8,
CER 333/5.254 và exact 523/646, inference_config AR=True/refine_iters=1,
JPEG95, input 64×192.

Môi trường app `D:/app/.venv-ocr` đã đủ gói. Kiểm runtime thật đạt với
Python 3.11.9, Torch 2.2.1+cpu, TorchVision 0.17.1+cpu, timm 0.9.16,
scikit-learn 1.6.1, NumPy 1.26.4, Pillow 10.2.0, OpenCV 4.9.0.80.
pip check đạt. NMS compiled, hash mã PARSeq và helper repack đều qua kiểm tra.

Loader ban đầu chặn focused checkpoint vì chỉ ghim SHA M2 cũ. Đã bổ sung
SHA focused đã xác minh vào tập checkpoint tin cậy, kiểm inference_config và
cho worker áp dụng decode_ar/refine_iters từ metadata. Tập SHA vẫn giữ M2 cũ
để nạp lại khi cần. Test checkpoint, cấu hình inference, pipeline và source pin
đạt 20/20.

Đã chạy toàn bộ 646 ảnh validation qua OCRWorker thật trong môi trường app,
CPU batch 16. Worker báo ready và trả 523 biển đúng, 333 edit, CER 6,3380%,
khớp kết quả Colab. Đây là xác nhận độc lập tại local cho focused checkpoint
đã nhận. Test giữ khóa.
[Bằng chứng runtime](../artifacts/ocr-focused-app-runtime-20261103-001/summary.json).
[Dự đoán từng ảnh](../artifacts/ocr-focused-app-runtime-20261103-001/predictions.csv).

## 2026-11-05 — MULTICLASS-AUDIT-20261105-001: kiểm kê nguồn cho detector 6 lớp (Task 1)

Thực hiện Task 1 của [kế hoạch 6 lớp](superpowers/plans/2026-11-04-multiclass-plate-detection.md).
Chỉ đọc dữ liệu, không sửa nguồn, không train, không mở ảnh test BDD.

**Đã tạo:**
- `notebooks/multiclass_detection/contract.py`: map 6 lớp cố định
  (`0 plate, 1 car, 2 motorcycle, 3 truck, 4 bus, 5 traffic_sign`), schema record,
  luật chặn xuất (thiếu lớp chưa kiểm, gợi ý model, lệch split cùng nhóm).
- `scripts/audit_multiclass_detection_sources.py`: đọc stream JSON BDD (giới hạn 64 MiB/record,
  lỗi báo tên file + số frame).
- `tests/test_multiclass_detection_data.py`: **38/38 test đạt** (CPU).
- Kết quả: `artifacts/multiclass-detection-20261104-v001/`
  (`source-audit.json`, `class-map.json`, `annotation-policy.md`, `bdd-frame-index.jsonl.gz`).

**Kết quả kiểm kê (đo thật, chạy 51 giây):**

| BDD100K | train | val |
|---|---:|---:|
| Frame | 69.863 | 10.000 |
| Thiếu ảnh | 0 | 0 |
| Box car | 713.211 | 102.506 |
| Box motorcycle | 3.002 (2.284 frame) | 452 (334 frame) |
| Box truck | 29.971 | 4.245 |
| Box bus | 11.672 | 1.597 |
| Box traffic_sign | 239.686 | 34.908 |
| Box plate | 0 (BDD không có lớp biển số) | 0 |
| Frame ban đêm | 27.971 | 3.929 |

- 602 ảnh BDD đã dùng ở lượt fine-tune nền 23/10; **167 ảnh nguồn** (holdout + bị giữ riêng) không được vào train mới.
- Ảnh toàn cảnh VN (`fullframe-20261025-v001`): 59 ảnh gốc; AI duyệt 13 approved / 5 negative / 16 excluded / 26 uncertain,
  27 box plate (AI_visual_review, human_confirmed=false). Chưa có nhãn xe/biển báo.
- Thư mục ảnh khó VN khác có 257 / 87 / 75 / 721 / 209 file ảnh (đếm file, gồm cả bản dẫn xuất, chưa khử trùng).
- Checkpoint app M0 vẫn đúng SHA `7e861ab3…a67a00f` như kế hoạch.

**Nhận xét:**
- Hiện có **0 ảnh đủ nhãn 6 lớp**. Ảnh BDD còn thiếu kiểm plate; ảnh VN còn thiếu 5 lớp xe/biển báo.
- Xe máy rất ít trong BDD (khoảng 3% frame) trong khi là loại xe chính ở VN.
  Phần ảnh VN sẽ quyết định lớp `motorcycle`.

**Bước tiếp:** Task 2, tạo hàng chờ duyệt (mục tiêu pilot 300 ảnh) và công cụ gán nhãn 6 lớp.

## 2026-11-06 — MULTICLASS-QUEUE-20261106-001: hàng chờ pilot và công cụ gán nhãn 6 lớp (Task 2, phần chuẩn bị)

Thực hiện phần chuẩn bị của Task 2 trong [kế hoạch 6 lớp](superpowers/plans/2026-11-04-multiclass-plate-detection.md).
Chỉ đọc ảnh/nhãn nguồn; chưa gán nhãn mới, chưa train.

**Đã tạo:**
- `scripts/prepare_multiclass_detection_review.py`: tạo hàng chờ, không ghi đè nếu đã có record.
- `scripts/multiclass_detection_review.py` + `.html`: app gán nhãn 6 lớp tại http://127.0.0.1:8768.
  Mỗi lần lưu phải đúng revision (sai → 409, không ghi). Server tự quyết nguồn nhãn:
  người duyệt → `human_review`, `human_confirmed=true`; AI → `AI_visual_review`, `false`.
  Chỉ cho "Hoàn thành" khi đủ 6 lớp đã kiểm. Có `--gallery` xuất `gallery.html`.
- `tests/test_multiclass_detection_review.py`: cùng test Task 1, **49/49 đạt**.
- Thử giao diện trên bản sao hàng chờ: vẽ box ô tô, tích 6 lớp, Hoàn thành → record rev 1 đúng nguồn nhãn;
  lưu lại bằng revision cũ → 409. Hàng chờ thật không bị đụng.

**Hàng chờ:** `D:/TLCN/hard-cases/multiclass-detection-20261104-v001` (302 ảnh, tất cả `pending`).

| Nguồn | Ảnh | Nhãn có sẵn | Được dùng cho |
|---|---:|---|---|
| vn_hardcase_20261014 | 74 | Biển số, người dùng duyệt | train/validation |
| vn_web_20261016 (labeled) | 80 | Biển số, AI gán | train/validation |
| vn_fullframe_20261025 (approved+negative) | 18 | Biển số, AI duyệt | train/validation |
| bdd100k_train | 100 | Xe/biển báo BDD | train/validation/test |
| bdd100k_val | 30 | Xe/biển báo BDD | validation/test |

- BDD chọn ưu tiên: 55 có xe máy, 20 xe buýt, 20 xe tải, 35 ngẫu nhiên; 52 ảnh ban đêm.
  Bỏ qua cả 602 ảnh BDD đã dùng trước đây.
- Không lấy: 50 ảnh web nhãn nháp, 5 ảnh web bị loại, ảnh toàn cảnh `uncertain`/`excluded`.
- Ảnh VN từng dùng train/debug nên không được vào test.
- Box có sẵn: plate 486, car 1.313, motorcycle 67, truck 69, bus 46, traffic_sign 527.
  Gate pilot (plate ≥ 500, mỗi lớp phụ ≥ 100 ở train) **chưa đạt**; sẽ tăng khi gán xe cho ảnh VN và kiểm biển số ảnh BDD.

**Bước tiếp:** duyệt 302 ảnh (người dùng hoặc AI hỗ trợ, nhãn AI ghi rõ chưa xác nhận), rồi Task 3 đóng gói dataset.

## 2026-11-06 — MULTICLASS-AI-REVIEW-20261106-001: AI duyệt thử lô đầu (12/302 ảnh)

- Đề xuất box (chỉ tham khảo, không phải nhãn): `scripts/suggest_multiclass_boxes.py`, chạy CPU bằng venv app.
  - Ảnh VN: COCO `yolo11s_coco_initial.pt` (SHA `85a76fe8…`), imgsz 1280, conf 0,25 → 1.142 đề xuất xe.
  - Ảnh BDD: M0 (`7e861ab3…`), imgsz 960 + 1280, conf 0,05, gộp NMS 0,5, tối đa 20/ảnh.
  - Lần đầu dùng conf 0,25 thì bỏ sót biển rõ (xe van NYPD); đã hạ ngưỡng và chạy lại cho BDD.
- AI xem ảnh có vẽ đề xuất + crop phóng to, nhận/loại từng đề xuất; vẽ tay chỉ cho biển lớn, rõ (kiểm trên crop).
  Lưu qua API, `reviewer_kind=ai` → nhãn `AI_visual_review`, `human_confirmed=false`.
  Quyết định: `ai-review-20261106-v001/decisions.jsonl`.
- Kết quả 12 ảnh BDD: 7 complete, 4 in_review (biển có thể có nhưng không chắc), 1 uncertain (ảnh hầm mờ).
- Quan sát:
  - M0 nhận nhầm vành bánh xe (0,78), đèn hậu, biển chỉ đường, chữ trên mặt đường là biển số.
  - M0 bỏ sót biển vàng Israel rất rõ → model chỉ quen biển trắng VN.
  - Ảnh VN đông xe: COCO đề xuất ô tô tốt, xe máy bị che nhiều nên khó khẳng định đủ lớp `motorcycle`.
  - Ảnh `vn_img_01e893f1…` (nhóm người dùng đã duyệt biển) có một biển xe máy nhìn thấy nhưng chưa có box.
- Còn 290 ảnh `pending`.

## 2026-11-06 — App gán nhãn 6 lớp: thêm lớp gợi ý của model

- Server có thêm `/api/suggestions?id=…`, đọc `ai-review-*/suggestions/<id>.json`, chỉ đọc, không ghi vào record.
- Giao diện:
  - Gợi ý hiện dạng nét đứt; nhấp đúp hoặc ✓ để nhận, ✕ để bỏ; nút "Nhận tất cả ≥ ngưỡng" (mặc định 0,25); phím G bật/tắt.
  - Gợi ý nào trùng box cùng lớp (IoU ≥ 0,6) tự ẩn.
  - Box nhận từ gợi ý được lưu như box người duyệt vẽ (`human_review` khi người lưu).
- Sửa lỗi ảnh co còn 10% khi tab bị ẩn lúc tải; tự canh lại khi đổi cỡ cửa sổ.
- Test: **50/50 đạt**.
- Thử trên bản sao hàng chờ: nhận S0 bằng ✓, bỏ S1, nhấp đúp nhận S2, nhận tất cả, lưu nháp
  → record rev 1 có 5 car + 3 motorcycle + 2 plate, đúng nguồn nhãn. Hàng chờ thật không bị đổi.
- Server thật đã khởi động lại với code mới tại http://127.0.0.1:8768.

## 2026-11-06 — Tìm dataset ảnh toàn cảnh Việt Nam có biển số (chưa tải gì)

**Phát hiện về VNLP:** README VNLP ghi phần lớn ảnh chụp tại trung tâm đăng kiểm; ảnh 640×480, mỗi ảnh một xe, biển lớn.
Đây là nguyên nhân chính khiến M0 đạt mAP50 ≈ 99,5% trên validation nhưng nhận nhầm nhiều trong ảnh đường phố
(lệch miền dữ liệu). Validation VNLP không đo được lỗi gặp trong app.

| Dataset | Kiểm được | Kết luận |
|---|---|---|
| UIT-VinaDeveS22 (CTU J. 2022) | 1.364 frame CCTV, ~553×1012, nhãn xe; bài báo không có link tải | Không dùng: biển quá nhỏ, không công khai |
| PP4AV (HF `khaclinh/pp4av`) | 3.447 ảnh lái xe có nhãn biển số; ảnh châu Âu; `images.zip` 4,5 GB; CC BY-NC-ND | Không có biển VN; chỉ tham khảo |
| Kaggle `raidendg/license-plate-dataset` | 1.000 ảnh ~25 KB, thư mục "plates-picture-dataset", không thấy nhãn | Có vẻ ảnh cắt sát biển |
| Kaggle `miahuynh04/vietnamese-license-plate-detection` | 366 MB, YOLO, MIT; ảnh `CarLongPlate*.jpg` xe trong hầm gửi xe chụp sát | Không phải ảnh đường phố; giống GreenParking |
| Roboflow (ĐH Công nghiệp HN, …) | Bị chặn bởi xác minh chống bot | Chưa kiểm được |

Kết luận: chưa tìm thấy bộ công khai nào là ảnh đường phố VN toàn cảnh có nhãn biển số. Không tải dataset nào.
Hướng đề xuất: tự quay video đường phố bằng điện thoại, trích frame thưa, gán chỉ biển số làm bộ đánh giá độc lập.

## 2026-11-06 — Chuẩn bị bộ đánh giá đường phố tự quay (chỉ biển số)

Người dùng sẽ tự quay video đường phố VN. Đã chuẩn bị:

- **`scripts/extract_street_eval_frames.py`:** trích 1 ảnh mỗi 3 giây, chọn ảnh nét nhất (phương sai Laplacian) trong 5 ứng viên,
  bỏ ảnh gần giống ảnh trước (dHash ≤ 20/256 bit), các ảnh cách nhau ≥ nửa bước, tối đa 20 ảnh/video, cạnh dài tối đa 1920.
  Mỗi video là một nhóm (group).
- **`scripts/prepare_street_eval_queue.py`:** hàng chờ `required_classes: [0]`; split cho phép validation/test, không train.
- **App gán nhãn:** hỗ trợ `required_classes` (chỉ hiện và chỉ cho lưu lớp yêu cầu; Hoàn thành khi đủ lớp yêu cầu). Hàng chờ 6 lớp không đổi.
- **`scripts/suggest_multiclass_boxes.py`:** thêm `--plate-all`, `--out-name`, `--no-views`.
- **Test:** `tests/test_street_eval.py` (video tổng hợp có đoạn đứng yên), tổng **54/54 đạt**.
  Lần đầu phát hiện hai ảnh cách nhau 0,8 s ở biên cửa sổ → đã sửa.
- **Chạy thử** trên video ghép từ 6 ảnh VN có sẵn (thư mục nháp): 6 frame, hàng chờ 6 ảnh, gợi ý M0; app hiện đúng chế độ chỉ biển số.
- **Thư mục cho người dùng:** `D:/TLCN/street-eval-20261106-v001` (`videos/`, `HUONG-DAN-QUAY.md`,
  `1-XU-LY-VIDEO.cmd`, `2-MO-APP-GAN-NHAN.cmd`, app cổng 8771). Chưa có video.

## 2026-11-06 — Sửa script tải video YouTube (danh sách 22 video do Gemini tìm)

- **Nguồn danh sách:** `C:/Users/PC/Downloads/download_and_extract_frames.py` (người dùng cung cấp, đọc bằng `ast`, không chạy)
  → `D:/TLCN/street-eval-20261106-v001/youtube-video-list.json`. Cả 22 video đều dùng giấy phép chuẩn YouTube.
- **Lỗi trong bản gốc:**
  - Máy chưa có ffmpeg nhưng script chỉ cảnh báo.
  - Định dạng tải có thể rơi xuống bản `best` 360p mà không báo.
  - Hai đoạn của cùng một video thành hai nhóm (nguy cơ rò rỉ giữa các tập).
  - Lấy mỗi 2 s, không khử trùng → khoảng 4.200 ảnh.
- **Bản sửa `scripts/download_youtube_street_videos.py`:**
  - Chỉ tải hình, H.264 720–1080p.
  - Dừng nếu thiếu yt-dlp/ffmpeg.
  - Kiểm chiều cao thật sau tải (dưới 720p → đổi tên `.low-res.mp4`).
  - Đặt tên `yt_<id>_seg<k>_…`; ghi `nguon-video.csv`; không trích ảnh.
- **`extract_street_eval_frames.py`:**
  - Gộp nhóm theo YouTube ID; quota ảnh tính theo video, chia cho các đoạn theo thời lượng.
  - Rải đều ảnh suốt đoạn: bước = max(3 s, thời lượng / quota). Đây là lỗi cũ: quota nhỏ trên video dài chỉ lấy đầu video.
  - `1-XU-LY-VIDEO.cmd` đặt 10 ảnh/video.
- **Test: 56/56 đạt.** Chạy thử kiểm phụ thuộc: yt-dlp có, thiếu ffmpeg → script dừng đúng, chưa tải gì.
- **Thêm** `0-TAI-VIDEO-YOUTUBE.cmd` (mặc định 10 video #1–#10) và mục YouTube trong `HUONG-DAN-QUAY.md`.
- 2026-11-06: `0-TAI-VIDEO-YOUTUBE.cmd` đổi sang tải cả 22 video (video "chưa kiểm" sẽ được loại lúc gán nhãn nếu biển bị làm mờ).

## 2026-11-06 — Tải 22 video YouTube cho bộ đánh giá đường phố (người dùng yêu cầu chạy hộ)

- **ffmpeg:** máy không có ffmpeg hệ thống → `pip install --user imageio-ffmpeg` (ffmpeg 9.0.2 đóng gói sẵn);
  script tải tự chép binary vào `D:/TLCN/street-eval-20261106-v001/.tools/ffmpeg.exe` và truyền `--ffmpeg-location`.
  Không đổi PATH/cấu hình hệ thống.
- **yt-dlp:** 2026.08.19 có sẵn.
- **Tải thử #1** (`fm0cX7P6PSw`, 00:00–02:17): OK, 1080p, 93 MB, ~1,25 MiB/s
  (cắt ở keyframe nên yt-dlp mã hóa lại bằng libx264).
- **Tải cả 22 video:** đang chạy nền. Ổ D còn 253 GB.

**Kết quả tải (2026-11-06):**
- 18/22 video OK: 19 đoạn, 5,0 GB; 16 video 1080p, #4 và #8 là 720p.
- 4 video #19–#22 (`Jup5J9JLmQk`, `abWvve_9HPw`, `VLHtrRXofBU`, `oo36GGcwWGQ`) bị YouTube chặn
  "Sign in to confirm you're not a bot". Không dùng cookie để vượt kiểm tra; bỏ 4 video này.

**Trích ảnh và hàng chờ:**
- `extract_street_eval_frames.py --max-per-video 10` → **179 ảnh** từ 18 video (19 đoạn; #4 có 2 đoạn chung nhóm `street_yt_Fgqq5i1o0j8`).
- `prepare_street_eval_queue.py` → hàng chờ chỉ biển số, 179 record, split validation/test.
- Gợi ý M0 (`--plate-all`): 2.721 gợi ý, 1.024 gợi ý có conf ≥ 0,25 (chỉ tham khảo).

**AI xem nhanh 8 video "chưa kiểm" (#11–#18), mỗi video 2 ảnh:**
- Không video nào làm mờ biển.
- Ghi chú:
  - `uYbQLtD1Bfo` có chữ tên đường chèn trên hình.
  - `85g9sABZ2Tc`, `TdAeBJd-O7g`, `GxVioPEUHmU` thấy đồng hồ xe có số.
  - `qT5iftWtbhY`, `NCCcWQkOHvQ` có logo kênh ở góc.
  - `lhuwnBDGcP8` đường quê mưa, ít xe, có màn hình điện thoại bản đồ.
- Các chữ/số này không phải biển số; giữ lại vì là ca dễ nhận nhầm.

**App:** chạy tại http://127.0.0.1:8771 (`2-MO-APP-GAN-NHAN.cmd`). Sửa danh sách ảnh hiện tiến độ theo lớp yêu cầu (0/1).
Test 56/56 đạt. Chưa gán nhãn ảnh nào.
- 2026-11-06: AI duyệt 111/116 ảnh pending của bộ đường phố (AI_visual_review, human_confirmed=false); còn 5 ảnh cuối x9ftfgx7w2g. Quyết định: ai-review-street-20261106/decisions.jsonl.
- 2026-11-06: AI duyệt nốt 5 ảnh cuối; bộ đường phố 179/179 đã có trạng thái.

## 2026-11-07 — Sửa manifest bộ ảnh đường phố do Gemini tìm (street-train-google-20261106-v001)

- **Vấn đề của `gemini-manifest-original.csv` (300 dòng):** 298 dòng có link bọc `google.com/search?q=`; giấy phép khác Commons 85 dòng;
  tác giả ghi chung chung khác tác giả thật 227 dòng; 40 dòng trỏ trang báo, không phải ảnh. `downloads.csv` cũ (chỉ 15 ok) không khớp thư mục `images/`.
- **Script mới `scripts/build_street_train_manifest.py`** (dùng lại `clean()`/`query_commons()` của `resolve_gemini_street_manifest.py`):
  ghi `manifest.csv` + `manifest-summary.json` trong `D:/TLCN/street-train-google-20261106-v001/`. File Gemini gốc, `resolved.json`, `downloads.csv`, ảnh: **không sửa**. Không tải ảnh.
- **Kết quả (theo đĩa lúc chạy):** 183 ảnh ok (đọc được, có SHA256, cạnh dài ≥ 1000), 77 thiếu, 40 bỏ (trang báo). Không trùng SHA256.
  Giấy phép: 236 kiểm qua Commons API (232 theo trang + 4 tra theo tên file upload.wikimedia), 64 chỉ là khai báo của Gemini.
  Dùng được cho báo cáo/huấn luyện: trên đĩa **171 yes**, 8 check (Pexels — cần đọc điều khoản), **4 no** (g0253, g0254 thanhnien.vn; g0257 tuoitre.vn; g0260 vietnamnet.vn — ảnh báo chí, nên loại).
- **Chưa kiểm:** số biển, màu biển, watermark, thành phố trong manifest là ước lượng của Gemini. Chưa có nhãn bbox.
- 2026-11-07 (người dùng yêu cầu): chuyển 4 ảnh báo chí g0253, g0254, g0257, g0260 từ `images/` sang `excluded-editorial/` (không xóa).
  Script ghi trạng thái `excluded_editorial` (kèm SHA256). Chạy lại: 181 ok (173 yes, 8 check Pexels), 75 thiếu, 4 đã loại, 40 trang báo bỏ.
  Số ảnh trong `images/` tăng 179 → 183 trong lúc làm → có thể còn tiến trình tải chạy ở phiên khác; chạy lại script khi tải xong.

## 2026-11-07 — Tải ảnh đường phố (Gemini tìm) cho tập TRAIN

- **Nguồn:** danh sách 300 ảnh do Gemini tìm.
  - Bản 1 có lỗi: 298 link bọc Google, 227 link escape `\_`, 134 link `%25`, 40 dòng là trang báo.
  - Bản 2 (`gemini-manifest-v2.csv`): 283 Wikimedia + 17 link trực tiếp.
- **Kiểm và tải:**
  - `scripts/resolve_gemini_street_manifest.py` kiểm qua Commons API: 283/283 file có thật.
  - `scripts/download_resolved_street_images.py` tải ảnh, có chờ khi bị HTTP 429; ảnh Commons > 2048 px lấy bản thu nhỏ 2048 px.
  - Kết quả: **294 ảnh** (5 lỗi, 1 ảnh < 1000 px), 605 MB, tại `D:/TLCN/street-train-google-20261106-v001/images`.
- **Kiểm trùng** (`scripts/screen_street_train_overlap.py`, dHash 256 bit, ngưỡng ≤ 20):
  - 0 ảnh trùng bộ đánh giá đường phố (179 frame).
  - 0 ảnh trùng hard cases (442) và mẫu VNLP (6.000 ảnh).
  - 1 cặp gần trùng nội bộ (g0028/g0029).
- **M0 chạy thử** (imgsz 1280, conf 0,25, chỉ để ước lượng, chưa phải nhãn):
  - 268/294 ảnh có ≥ 1 box, tổng 1.435 box.
  - 211 ảnh có box conf ≥ 0,5.
- **Xem nhanh 7/19 trang tổng quan:**
  - Có chuỗi ảnh cùng một người chụp ở cùng ngã tư Hà Nội (gần giống nhau, dHash không bắt được).
  - Nhiều ảnh không có biển rõ (đường vắng, ghế nhựa, toàn cảnh thành phố về đêm).
  - Nhóm ảnh xe buýt TP.HCM chụp cận một xe.
  - Cần lọc khi gán nhãn.
- **Chưa gán nhãn, chưa đưa vào train.**

## 2026-11-07 — STREET-EVAL-M0-001: đo M0 trên bộ đánh giá đường phố YouTube

- **Model:** `D:/app/models/detection/best.pt` (M0).
- **Cấu hình:** imgsz 640, conf 0,25, NMS 0,7, ghép một-một IoU ≥ 0,5.
- **Dữ liệu:** 162 ảnh `complete` (18 video), 361 biển. Script `scripts/evaluate_street_eval_m0.py`.
- **Kết quả:**

| Nhóm | Ảnh | GT | TP | FP | FN | Precision | Recall | FP/ảnh |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Tất cả | 162 | 361 | 111 | 428 | 250 | 0,206 | 0,308 | 2,64 |
| Ban ngày | 86 | 222 | 74 | 237 | 148 | 0,238 | 0,333 | 2,76 |
| Ban đêm | 76 | 139 | 37 | 191 | 102 | 0,162 | 0,266 | 2,51 |
| Nhãn người | 52 | 113 | 44 | 164 | 69 | 0,212 | 0,389 | 3,15 |
| Nhãn AI | 110 | 248 | 67 | 264 | 181 | 0,202 | 0,270 | 2,40 |

- **Recall theo chiều cao biển trong ảnh gốc:**
  - ≥ 40 px: 61/80 = 0,76.
  - 20–40 px: 50/198 = 0,25.
  - < 20 px: 0/83 = 0.
- **FP:** 58/428 có conf ≥ 0,5; 370 nằm trong khoảng 0,25–0,5.
- **Ghi chú:**
  - Phần lớn nhãn là `AI_visual_review`. Hai nhóm nhãn người/AI cho kết quả tương tự.
  - Video 1080p bị thu về 640, nên biển cao 30 px chỉ còn khoảng 10 px khi vào model.
  - Đã sửa lỗi đặt tên file kết quả (dấu chấm trong conf).
  - Kết quả lưu ở `artifacts/street-eval-results/m0-imgsz640-conf025-run1.*`.

### STREET-EVAL-M0-002: cùng M0, imgsz 960 (conf 0,25)

| Nhóm | Ảnh | GT | TP | FP | FN | Precision | Recall | FP/ảnh |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Tất cả | 162 | 361 | 222 | 499 | 139 | 0,308 | 0,615 | 3,08 |
| Ban ngày | 86 | 222 | 140 | 301 | 82 | 0,318 | 0,631 | 3,50 |
| Ban đêm | 76 | 139 | 82 | 198 | 57 | 0,293 | 0,590 | 2,61 |

- **Recall theo cỡ biển:** ≥ 40 px 70/80 = 0,875; 20–40 px 141/198 = 0,712; < 20 px 11/83 = 0,133.
- **So với 640:**
  - Recall tăng gấp đôi (0,308 → 0,615), chủ yếu ở biển 20–40 px (0,25 → 0,71).
  - Precision cũng tăng (0,206 → 0,308).
  - FP tăng nhẹ (428 → 499).
- Kết quả: `artifacts/street-eval-results/m0-imgsz960-conf025-run1.*`.

### STREET-EVAL-M0-003: cùng M0, imgsz 1280 (conf 0,25)

| imgsz | TP | FP | FN | Precision | Recall | FP/ảnh | R < 20 px | R 20–40 px | R ≥ 40 px |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 640 | 111 | 428 | 250 | 0,206 | 0,308 | 2,64 | 0,000 | 0,253 | 0,763 |
| 960 | 222 | 499 | 139 | 0,308 | 0,615 | 3,08 | 0,133 | 0,712 | 0,875 |
| 1280 | 259 | 381 | 102 | 0,405 | 0,718 | 2,35 | 0,627 | 0,682 | 0,900 |

- **Ở 1280:**
  - Ban ngày: P 0,401, R 0,770.
  - Ban đêm: P 0,413, R 0,633, FP/ảnh 1,65.
- **1280 tốt nhất cả hai chỉ số:** recall cao hơn và FP ít hơn so với 640 và 960.
- Kết quả: `artifacts/street-eval-results/m0-1280-imgsz1280-conf025-20261107T033810Z.*`.
- **Chưa đo tốc độ trên CPU của app.** 1280 tốn khoảng 4 lần tính toán so với 640.

### STREET-EVAL-M0-004: M0 ở imgsz 800 và 896 (conf 0,25)

| imgsz | TP | FP | FN | Precision | Recall | FP/ảnh | R < 20 px | R 20–40 px | R ≥ 40 px |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 800 | 153 | 427 | 208 | 0,264 | 0,424 | 2,64 | 0,036 | 0,414 | 0,850 |
| 896 | 207 | 564 | 154 | 0,269 | 0,573 | 3,48 | 0,145 | 0,631 | 0,875 |

- Thứ tự recall: 640 (0,31) < 800 (0,42) < 896 (0,57) < 960 (0,62) < 1280 (0,72).
- 1280 có precision cao nhất (0,40) và ít FP nhất (2,35/ảnh). 800/896 không cân bằng tốt hơn.
- Kết quả: `artifacts/street-eval-results/m0-800-*` và `m0-896-*`.

## 2026-11-07 — Hàng chờ gán biển số cho ảnh đường phố TRAIN (Wikimedia)

- `scripts/prepare_street_train_queue.py` → `D:/TLCN/street-train-google-20261106-v001/records`.
  - 294 record, `required_classes [0]`, `allowed_splits ["train"]`.
  - Cặp gần trùng g0028/g0029 chung một nhóm.
- Gợi ý M0 (`--plate-all`, imgsz 960 + 1280, conf 0,05) đang chạy nền.
- App gán nhãn tại http://127.0.0.1:8772 (`MO-APP-GAN-NHAN.cmd` trong thư mục trên).
- Chưa gán nhãn ảnh nào.

## 2026-11-07 — Duyệt xong ảnh đường phố TRAIN và cắt ô 640

- **Người dùng (sang) duyệt 294 ảnh:**
  - 167 `complete` (253 biển, tất cả `human_review`; 26 ảnh không có biển).
  - 127 `excluded`.
  - Chiều cao biển trong ảnh gốc: trung vị 57 px (17–415 px).
- **Cắt ô** `scripts/build_street_train_tiles.py` → `D:/TLCN/derived/street-train-tiles-20261107-v001`:
  - Ảnh thu về cạnh dài 1280 và 1920, cắt ô 640×640 chồng 20%.
  - Giữ box nếu ≥ 60% diện tích nằm trong ô; bỏ cả ô nếu cắt biển < 60%.
  - Tối đa 2 ô nền mỗi ảnh mỗi cỡ.
  - Kết quả: **1.453 ô = 817 ô có biển (1.095 box) + 636 ô nền**; 155 ô bị bỏ vì cắt ngang biển.
  - Test logic cắt ô đạt; xem 12 overlay mẫu: box đúng biển vật lý, số sơn trên thân xe buýt không bị gán.
- **Toàn bộ là TRAIN.** Chưa ghép vào dataset, chưa train.

## 2026-11-07 — STREET-FT-001: dataset ghép + notebook fine-tune M0 → M1 (CHƯA TRAIN)

- **Mục đích:** fine-tune từ M0 (`D:\app\models\detection\best.pt`, SHA `7e861ab3…`) với train cũ + ô đường phố (bàn giao `docs/ban-giao-street-finetune-2026-11-07.md`, bước 1–3). Chưa chạy Colab, chưa train, chưa đo kết quả mới.
- **Dataset ghép** `D:\TLCN\derived\vnlp-bdd-street\20261107-v001` (bản sao hardlink từ `vnlp-bdd-background\20261023-v001`, bộ cũ không sửa), tạo bởi `scripts/build_street_finetune_dataset.py`:
  - Train duy nhất **32.038** = 30.585 cũ + 1.453 ô đường phố (817 có biển/1.095 box; 636 nền; nhãn `human_review`). Validation 3.723 và 109 nền holdout giữ nguyên (so khớp từng dòng với bộ cũ). Tổng bbox train+val = 35.533.
  - **Ô đường phố ×3 bằng lặp trong danh sách train** (không nhân bản file trong ZIP; `street_repeat=3` trong hợp đồng) → mỗi epoch **34.944** mẫu (ô đường phố ≈ 12,5%). Mỗi bản lặp dùng `draw`=0/1/2 nên geometry/độ sáng khác nhau.
  - **Không đóng gói test** (ZIP không có `/test/`; dòng test chỉ còn trong `master_split.csv`). Ảnh `street-eval` không nằm trong train: 179 file hash khung eval không trùng ảnh nguồn train/ô; không trùng group.
  - 19 nhãn ô đường phố vượt khung ô ~3e-4 px do làm tròn 6 chữ số (vi phạm ngưỡng 1e-6 px của runtime) → kẹp vào trong khung **ở bản sao dataset ghép**; thư mục ô gốc không đổi; danh sách ô nằm trong `source-provenance.json`.
  - ZIP: `artifacts/street-finetune-20261107-v001/vnlp_street_20261107_v001_colab.zip`, 71.751 mục, 4.009.414.799 byte, SHA-256 `89a1dadd…86ca` (+ file `.sha256`).
- **Notebook:** `notebooks/train_yolo11n_street_finetune.ipynb` (bản giao `D:\TLCN\notebook\`), sinh bởi `scripts/build_colab_street_finetune_notebook.py` từ generator background-finetune; helper mới `notebooks/street_finetune/` (bản sao có sửa, helper cũ không đụng). Run ID `yolo11n-street-x3-m1-s20261007-20261107-v001`; imgsz 640, augmentation B, 20 epoch/patience 5/batch 8/SGD lr 0,001 (giữ recipe run 23/10, chưa tune). `RUN_TRAINING`/`RUN_TEST`/`RUN_EVALUATION`/`RUN_RESUME_PROBE` = False.
  - Khác run cũ: INITIAL_SHA đổi thành M0 `7e861ab3…` (run 23/10 dùng `0ddd9fb2…`; notebook từ chối bản cũ); đếm `street_pos_seen`/`street_bg_seen` mỗi epoch.
- **Kiểm CPU (không train, không optimizer step):**
  - `tests/test_street_finetune_cpu.py`: **16/16 pass** (số lượng/lặp ×3, không test trong ZIP, street-eval tách biệt, validation/holdout không đổi, mọi nhãn qua kiểm runtime, draw khác nhau giữa các bản lặp, loader trộn/toàn nền, smoke notebook trên checkpoint M0 thật 0 optimizer update, cờ notebook mặc định False). Log: `artifacts/street-finetune-20261107-v001/cpu-fixtures.log`.
  - `full-stage-audit.json`: stage ZIP thật như Colab (ràng buộc checksum/contract/allowlist, 40 s) rồi hash đầy đủ + decode 35.870 cặp (557 s): bbox 35.533, ảnh nền 1.180 — **đạt**.
- **Chưa làm / chưa kiểm:** chạy Colab (setup, GPU smoke, resume probe, train); upload Drive; hiệu quả M1 trên street-eval 1280 (mốc M0: P 0,405/R 0,718) và validation cũ. Lặp ×3 trên tập nhỏ (167 ảnh nguồn) có rủi ro overfit — cần đo, chưa có số.
- Hướng dẫn upload: `notebooks/README-street-finetune.md`.

## 2026-11-07 — STREET-FT-002: kết quả train M1 trên Colab (số từ log người dùng dán; chưa đo street-eval)

- **Run** `yolo11n-street-x3-m1-s20261007-20261107-v001`, A100-SXM4-40GB, Ultralytics 8.3.241, torch 2.14.1+cu130, imgsz 640, batch 8 FP32, SGD lr 0,001, seed 20261007. Dataset `vnlp_street_20261107_v001` (ZIP SHA `89a1dadd…`), khởi tạo từ M0 (`7e861ab3…`). 4.368 bước/epoch (≈ 9 phút 54 giây/epoch + ≈ 32 giây validation).
- **Diễn biến:** epoch 1–8 chạy rồi run được **resume** từ generation `8c7edcb805e1…` (epoch 9). Lý do ngắt trước đó không có trong log đã dán. Epoch 9–10 chạy sau resume; **EarlyStopping dừng sau epoch 10** (patience 5, không cải thiện sau epoch 5). Tổng 10/20 epoch.
- **Validation cũ (3.723 ảnh, 3.723 instance) theo từng epoch** (precision / recall / mAP50 / mAP50-95): epoch 1: 0,9999 / 0,9992 / 0,9950 / 0,8406; epoch 5 (tốt nhất): 0,9981 / 0,9997 / 0,9945 / **0,8504**; epoch 8: 0,9971 / 1,0000 / 0,9931 / 0,8489; epoch 9 (resume): 0,995 / 1 / 0,992 / 0,848; epoch 10: 0,994 / 1 / 0,991 / 0,846.
- **best.pt = epoch 5.** Validate cuối: P 0,998 / R 1 / mAP50 0,995 / mAP50-95 0,85.
- **Nhận định (suy luận, chưa kiểm chứng):** validation cũ đã bão hòa (mAP50 ≈ 0,995) nên không phân biệt được M0 và M1 ở mức đường phố, và `best.pt` được chọn theo validation cũ chứ không theo street-eval. Mất mAP50-95 nhẹ sau epoch 5 là biến động nhỏ, chưa kết luận overfit ô đường phố.
- **Chưa có:** số đo street-eval 1280 của M1 (mốc M0: P 0,405 / R 0,718); kết quả mục 10 (so M0/M1 trên validation cũ + 109 nền); hash Drive mục 11. Chưa thay model app.

## 2026-11-07 — Fine-tune M1 (street ×3) trên Colab A100: kết quả train

- **Run:** `yolo11n-street-x3-m1-s20261007-20261107-v001`.
  - Fine-tune từ M0, imgsz 640, batch 8, SGD lr0 0,001, epochs 20, patience 5, seed 20261007.
  - Mosaic/flip/HSV tắt (augmentation B qua loader riêng).
  - Train: 4.368 batch/epoch.
- **Quá trình:** bị ngắt sau epoch 8, resume từ `resume-last.pt` (SHA `8c7edcb8…`), chạy tiếp epoch 9–10.
  Early stopping ở epoch 10; **best = epoch 5**. Mỗi epoch khoảng 10 phút.
- **Validation cũ (3.723 ảnh VNLP), `best.pt`:** P 0,998, R 1,000, mAP50 0,995, **mAP50–95 0,850**.
  Theo epoch: 0,841 / 0,848 / 0,847 / 0,850 / 0,850 (best) / 0,850 / 0,850 / 0,849 / 0,848 / 0,846.
  Tham chiếu M0: mAP50–95 khoảng 0,853 → **không tệ đi** trên ảnh đăng kiểm.
- **Checkpoint:** Drive `MyDrive/TLCN/runs/yolo11n-street-x3-m1-s20261007-20261107-v001/weights/best.pt` (5,5 MB).
- **Chưa đo trên bộ đánh giá đường phố** (chỉ số chính). Cần tải `best.pt` về máy.

### STREET-EVAL-M1-001: M1 (street ×3, best epoch 5) trên bộ đánh giá đường phố, imgsz 1280, conf 0,25

| Model | TP | FP | FN | Precision | Recall | FP/ảnh | R < 20 px | R 20–40 px | R ≥ 40 px |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M0 | 259 | 381 | 102 | 0,405 | 0,718 | 2,35 | 0,627 | 0,682 | 0,900 |
| **M1** | 256 | **111** | 105 | **0,698** | 0,709 | **0,685** | 0,530 | 0,712 | 0,888 |

- **Ngày:** P 0,773, R 0,734, FP/ảnh 0,56.
- **Đêm:** P 0,596, R 0,669, FP/ảnh 0,83.
- **Nhãn người:** P 0,624, R 0,735. **Nhãn AI:** P 0,739, R 0,698.
- **Kết luận:**
  - **FP giảm 71%** (381 → 111); recall gần như giữ nguyên (0,718 → 0,709).
  - Biển < 20 px giảm recall (0,63 → 0,53).
  - Validation cũ không tệ đi (mAP50–95 0,850).
- **Model:** `D:/TLCN/notebook/m1-street-best.pt`.
- **Kết quả:** `artifacts/street-eval-results/m1-1280-imgsz1280-conf025-20261107T150157Z.*`.

### STREET-EVAL-M1-002: M1 imgsz 640

| Model | imgsz | TP | FP | FN | P | R | FP/ảnh |
|---|---:|---:|---:|---:|---:|---:|---:|
| M0 | 640 | 111 | 428 | 250 | 0,206 | 0,308 | 2,64 |
| M1 | 640 | 103 | 107 | 258 | 0,491 | 0,285 | 0,66 |
| M0 | 1280 | 259 | 381 | 102 | 0,405 | 0,718 | 2,35 |
| M1 | 1280 | 256 | 111 | 105 | 0,698 | 0,709 | 0,69 |

- Ở 640, M1 giảm FP 75% nhưng recall vẫn thấp (biển 20–40 px chỉ 0,20; < 20 px là 0).
- **Cấu hình tốt nhất đã đo: M1 + imgsz 1280.**
- Kết quả: `artifacts/street-eval-results/m1-640-imgsz640-conf025-20261107T150316Z.*`.

### STREET-EVAL-M1-003: so sánh M1 và M0 (imgsz 1280), bootstrap theo video

- **Cách tính:** 2.000 lần lấy mẫu lại theo 18 video; CI95% của hiệu M1 − M0.
- **Kết quả:**
  - Precision: +0,29 [0,203; 0,361].
  - Recall: −0,01 [−0,047; 0,040] (không khác biệt có ý nghĩa).
  - FP/ảnh: −1,67 [−2,358; −0,947].
- **16/18 video** có FP/ảnh giảm.
- **FP còn lại của M1:** 40/111 có conf ≥ 0,5. Tập trung nhất ở `X9FtFgX7W2g` (đêm, đồng hồ xe), `85g9sABZ2Tc` (đêm), `61KRdoMhb4g` (mưa).
- **Giới hạn:**
  - 110/162 ảnh có nhãn AI chưa được người xác nhận.
  - Bộ đánh giá nhỏ (18 video).
  - Ảnh train và bộ đánh giá khác nguồn (Wikimedia ≠ YouTube).

## 2026-11-08 — Tổng hợp các lượt train baseline và cải tiến

Đối chiếu nhật ký Colab, báo cáo baseline/archive9, augmentation B, hardcases209, background-finetune, street-finetune và các lượt OCR thực sự train. Đã lập bảng theo run gồm dataset/số lượng ảnh, checkpoint khởi tạo, thay đổi phương pháp/augmentation/optimizer/thông số, epoch/early stopping, kết quả validation hoặc holdout và giới hạn so sánh tại [docs/tong-hop-cac-luot-train-2026-11-08.md](tong-hop-cac-luot-train-2026-11-08.md). Tách preflight/smoke/pilot, lần bị gate chặn và inference-only khỏi train. Không chạy lại train, không sửa dataset/model.

## 2026-11-08 — Danh mục checkpoint và phân loại cách cải thiện

- Đọc `train_args`/`date`/`epoch` trong 9 file `.pt` ở `Downloads\model detection best`, ghép với run và SHA256 đầy đủ:
  mục "Danh mục checkpoint" trong [tong-hop-cac-luot-train-2026-11-08.md](tong-hop-cac-luot-train-2026-11-08.md).
- Phát hiện: `best (4).pt` là resume-probe (không phải model); 2 file định dạng `plate-training-state/1`
  (YOLO11s baseline, OCR baseline) không có tên run nên chỉ nhận diện bằng epoch và kích thước.
- Bổ sung mục "Phân loại cách cải thiện" vào cùng tài liệu; hai phần đã gộp thành một file.
- Chỉ đọc file, không chạy train, không sửa model.

## 2026-11-09 — Test holdout VNLP: M1 (lần chạy đầu tiên trên tập test khóa)

- **Mục đích:** số liệu test cuối cho báo cáo; không dùng để chọn model.
- **Tập test:** VNLP split-v1 holdout, 3.722 ảnh. Seal: 7.446 file khớp hash. Kiểm leak trước khi chạy: 0 ảnh test trùng (ID hoặc SHA256) với 33.784 ảnh train VNLP+nền BDD và 1.453 ô đường phố (chỉ bắt được ảnh trùng y hệt, không bắt ảnh gần giống).
- **Model:** M1 `D:\app\models\detection\best.pt`, SHA256 `cdc80f9f…`. Script `scripts/evaluate_detection_test_holdout.py`, imgsz 640, conf 0,001, NMS IoU 0,7, CPU.
- **Kết quả (đo, 1 lần):** Precision 0,9967 · Recall 0,9989 · mAP50 0,9930 · **mAP50–95 0,8396**. Tốc độ: 0,6 ms tiền xử lý, 31,0 ms suy luận, 0,3 ms hậu xử lý mỗi ảnh (CPU, 640).
- **So với validation cũ của M1:** mAP50–95 validation ≈ 0,850 → test 0,8396 (thấp hơn ≈ 1 điểm). Không thấy dấu hiệu overfit validation nghiêm trọng; chênh lệch nhỏ.
- **Giới hạn:** test cùng domain với validation (ảnh đăng kiểm), nên không phản ánh lỗi ngoài đường phố; một seed, một lần chạy.
- **Chưa làm:** M0 trên test (lệnh `--tag m0` chưa chạy).
- **File:** `artifacts/test-holdout-results/test-m1-imgsz640-20261109T121758Z.json`; đã ghi dòng truy cập vào `holdout_access.jsonl`.

## 2026-11-09 — Test holdout VNLP: M0 (mốc so sánh với M1)

- **Model:** M0 `best (det-M0-bg544-20261023).pt`, SHA256 `7e861ab3…`. Cùng script, cùng tập test 3.722 ảnh, imgsz 640, conf 0,001, NMS IoU 0,7, CPU. Lần chạy đầu bị lỗi đường dẫn (file đã đổi tên) trước khi mở model, không tính là lượt đánh giá.
- **Kết quả (đo, 1 lần):** Precision 0,9985 · Recall 0,9989 · mAP50 0,9947 · **mAP50–95 0,8414** · 34,3 ms suy luận/ảnh.
- **Bảng test (640):**

| Model | Precision | Recall | mAP50 | mAP50–95 |
|---|---|---|---|---|
| M0 | 0,9985 | 0,9989 | 0,9947 | 0,8414 |
| M1 | 0,9967 | 0,9989 | 0,9930 | 0,8396 |
| M1 − M0 | −0,0018 | 0,0000 | −0,0017 | −0,0018 |

- **Đọc kết quả:** M1 thấp hơn M0 khoảng 0,2 điểm mAP50–95 trên ảnh đăng kiểm. Chênh lệch rất nhỏ, một seed, không có khoảng tin cậy, nên viết là "không khác biệt rõ", không viết là kém hơn. Cải thiện của M1 nằm ở ảnh đường phố (xem mục street-eval), không phải ở tập này.
- **File:** `artifacts/test-holdout-results/test-m0-imgsz640-20261109T142944Z.json`.

## 2026-11-10 — OCR-TEST-20261110: test holdout archive8 (lần mở test OCR duy nhất)

- **Mục đích:** số liệu test cuối cho báo cáo; model chính F đã chốt trên validation và ghi trước trong `preregistration.json`. Không dùng test để chọn model.
- **Tập test:** archive8 `20261005-v001-rd`, 654 crop thật, manifest SHA `b386faef…`. 0 ảnh/nhóm/chuỗi trùng với train/validation. Nhãn test là nhãn nguồn, **chưa được người duyệt** (khác validation); không sửa nhãn sau lượt này.
- **Cách chạy:** người dùng tự chạy `scripts/evaluate_ocr_test_holdout.py` bằng `D:\app\.venv-ocr` (CPU, batch 16, cùng tiền xử lý với app). Gate validation đạt cả 4 model (F 523/333, M2-R2 526/340, M2 526/345, M0 514/343). Một lượt trước do agent khởi chạy đã bị dừng ở bước kiểm validation, chưa mở test.
- **Kết quả (đo, 1 lần, 5.317 ký tự):**

| Model | Biển đúng | Độ chính xác (CI95) | Edit | CER (CI95) |
|---|---|---|---|---|
| F (chính, app) | 509/654 | 77,83% (74,62–80,89) | 398 | 7,49% (6,09–8,99) |
| M2 tinh chỉnh 2 vòng | 506/654 | 77,37% (74,16–80,58) | 429 | 8,07% (6,40–9,74) |
| M2 (CC-DBSCAN) | 506/654 | 77,37% (74,31–80,28) | 407 | 7,65% (6,29–9,11) |
| M0 (không gom cụm) | 494/654 | 75,54% (72,32–78,75) | 408 | 7,67% (6,33–9,15) |

- **So cặp (McNemar chính xác):** F vs M0: sửa 29, làm sai 14, p = 0,032. M2 vs M0: 27/15, p = 0,088. CER F − M0 = −0,19 điểm, CI95 [−0,70; +0,32] → chưa khác rõ về CER. F vs M2-R2: CER −0,58 điểm, CI95 [−1,37; −0,04].
- **Theo nhánh repack (F):** ghép hai hàng 196 ảnh → 178 đúng (90,8%); giữ crop gốc 458 ảnh → 331 đúng (72,3%).
- **Đọc kết quả:** test thấp hơn validation ~3,6 điểm độ chính xác và ~1,2 điểm CER cho cả 4 model. Tinh chỉnh 2 vòng chọn trên validation lại kém trên test.
- **File:** `artifacts/test-holdout-results/ocr-test-20261110T140254Z/` (summary.json, test_predictions.csv, preregistration.json, validation-gate.json); log `ocr_holdout_access.jsonl`.

## 2026-11-11 — AUDIT-VNLP-OCR-20261111: VNLP có dùng làm dữ liệu OCR được không (chỉ đọc, không train)

- **Mục đích:** tìm dữ liệu OCR thật để fine-tune tiếp (biển nghiêng/mờ/hai hàng). Không train, không dùng test, không sửa dữ liệu gốc; crop ghi vào bản sao.
- **Script:** `scripts/vnlp_ocr_audit.py` (chạy bằng `D:\app\.venv-ocr`, CPU, chỉ suy luận F `D:\app\models\ocr\best.pt`, 124 s cho 1.000 crop). Seed mẫu 20261111; mẫu 400 một hàng + 400 hai hàng + 200 hai hàng xe máy từ `D:\TLCN\detection`.
- **Kết quả đo được** (`artifacts/vnlp-ocr-audit-20261111/summary.json`, `sample_predictions.csv`, `contact_sheet_random24.png`):
  - Hộp trong tên file là (x1, y1, x2, y2): 1.000/1.000 hợp lệ; diễn giải (x, y, rộng, cao) trong readme chỉ hợp lệ 112/1.000.
  - Chuỗi biển toàn tập (từ tên file, 37.297 ảnh): 20.941 chuỗi khác nhau; trùng chuỗi với archive8 chỉ 6 chuỗi (10 ảnh), đều ở train archive8, 0 ở validation/test.
  - Kích thước crop VNLP (mẫu): rộng min 30 / median 135 / max 628 px; archive8 train: min 11 / median 93 / max 460 px.
  - F trên mẫu 1.000 crop VNLP: 952 đúng (95,2%), CER 0,70% (tổng 56 edit). Một hàng 98,75%; hai hàng 95,0%; hai hàng xe máy 88,5%. Cùng F trên validation archive8: 523/646 (80,96%), CER 6,34%.
  - Độ nghiêng ước lượng từ hàng ký tự (chỉ có khi tìm đủ ký tự): không crop nào ≥ 14°; 251/1.000 không ước lượng được (F đúng 91,2%).
  - 0 nhãn ngoài bảng chữ; 48 lỗi, gồm nhiễu nhãn có thể thấy (ví dụ nhãn `36MD501190` vs biển có Đ; `36D00500` vs đọc `36D000500`) và crop rất nhỏ (rộng ≈ 35–60 px).
  - Trùng ảnh gần (dHash ≤ 4) với archive8: 1 ở train, 1 ở validation (dHash thô, chưa kiểm bằng mắt).
- **Điều chưa kiểm:** nhãn từ tên file chưa người duyệt; mẫu 1.000/37.297; chưa kiểm trùng ảnh trên toàn VNLP; chưa kiểm VNLP train/val/test split nào đã dùng cho detector.
- **Đọc kết quả:** VNLP "dễ" với F (95% so với 81%), ảnh chủ yếu chụp tại trạm đăng kiểm (theo readme), nghiêng nhẹ. Không phải nguồn tốt để dạy biển nghiêng nhiều.

## 2026-11-11 — AUDIT-ROBOFLOW-CHAR-20261111: hai bộ Roboflow YOLO theo ký tự (chỉ đọc, không copy, không train)

- **Đầu vào:** `C:\Users\PC\Downloads\Viet Nam OCR plate.v1i.yolov11` (Public Domain, workspace license-plate-reg) và `C:\Users\PC\Downloads\My First Project.v1i.yolov11` (CC BY 4.0, workspace yahallo). Script: `scripts/roboflow_char_audit.py`. Kết quả: `artifacts/roboflow-char-audit-20261111/` (summary.json, hai file `*_rebuilt.csv`, `montage12.png`).
- **Đo được:**
  - Hai bộ là **cùng 3.819 ảnh** (3.819/3.819 file trùng hoàn toàn; train 3.054–3.056 + valid 763–765), chỉ khác tên class: bộ "Viet Nam OCR plate" dùng id số (0–29), bộ "My First Project" dùng ký tự (0–9 và 20 chữ cái: A B C D E F G H K L M N P S T U V X Y Z; không có R, J, Đ...).
  - Ảnh 640×640; 8 hộp ký tự/ảnh (median, min 1, max 30); 2.434 ảnh hai hàng, 1.385 một hàng.
  - Ghép chuỗi từ hộp ký tự (sắp theo hàng/cột): 2.759/3.819 khớp định dạng biển (hai chữ số + 1–2 chữ cái + 4–6 chữ số, regex tự đặt); 2.525 chuỗi khác nhau.
  - Chuỗi ghép trùng chuỗi của archive8: 568 ảnh (train), **69 (validation)**, **59 (test)**. Ảnh gần trùng (dHash ≤ 4): 88 train, 33 validation, 2 test.
  - Xem 12 ảnh ngẫu nhiên: có biển Cộng hòa Séc (CZ) và Croatia (ZG), không phải biển Việt Nam; có ảnh có góc đen kiểu xoay/biến dạng; có biển thiếu hộp cho chữ cái ngoài danh sách class (ví dụ R, J), nên chuỗi ghép thiếu ký tự. Có ảnh "bảng chú giải" liệt kê toàn bộ ký tự.
- **Chưa kiểm:** tỉ lệ chính xác biển Việt Nam / không phải Việt Nam trên toàn bộ 3.819 ảnh; việc các ảnh có được tăng cường (augmentation) từ Roboflow hay không; chất lượng từng hộp ký tự.
- **Đọc kết quả:** không dùng trực tiếp làm dữ liệu OCR (lẫn biển nước ngoài, nhãn thiếu ký tự, trùng chuỗi với validation/test của archive8). Có tiềm năng làm nguồn hộp ký tự biển Việt Nam hai hàng sau khi lọc.

## 2026-11-12 — PHAN-TICH-LOI-F-THEO-DO-RONG: lỗi của F trên validation theo chiều rộng crop (phân tích lại file có sẵn, không chạy model)

- **Nguồn:** `artifacts/ocr-focused-app-runtime-20261103-001/predictions.csv` (F, 646 ảnh validation) ghép với `manifest.csv` của archive8 (cột width). Tổng edit 333.
- **Đo được (chiều rộng crop → số ảnh / số ảnh sai / phần trăm tổng edit):** < 30 px: 91 / 59 (65%) / 172 (52%), CER 0,244; 30–45 px: 207 / 39 (19%) / 87 (26%), CER 0,052; 45–70 px: 206 / 22 (11%) / 70 (21%), CER 0,041; 70–120 px: 118 / 3 (3%) / 4 (1%); ≥ 120 px: 24 / 0 / 0.
- **Loại lỗi (ký tự, trên các ảnh sai):** thay 288, thiếu 37, thừa 39. Nhầm hay gặp: 0↔9, 0↔8, 5↔6, 1→0, 2→0/3.
- **Đọc kết quả:** lỗi tập trung ở crop nhỏ (< 45 px chiếm 78% tổng edit), không phải ở biển nghiêng. Lỗi theo lý do repack (từ notebook TILT3D): `too_few_components` 152 ảnh / 72 sai / 234 edit.

## 2026-11-12 — OCR-RESIZE-PROBE-20261112: phóng ảnh crop nhỏ / đổi nội suy có giúp F không (chỉ suy luận)

- **Cách làm:** `scripts/ocr_resize_probe.py` chạy F (`D:\app\models\ocr\best.pt`, CPU, chỉ suy luận) trên 646 ảnh validation archive8, đổi tiền xử lý trước mô hình; không train, không dùng test, không sửa dữ liệu. Kết quả: `artifacts/ocr-resize-probe-20261112/` (summary.json, predictions.csv). Mỗi biến thể ~65 s.
- **Đo được (đúng / edit tổng):** A baseline (app hiện tại) **523 / 333** (tái lập đúng mốc); B phóng 2× cubic trước repack 513 / 356; C phóng 3× cubic 515 / 351; D phóng 2× Lanczos 512 / 368; E phóng 2× cubic chỉ khi rộng < 45 px 518 / 348; F resize cuối bằng cubic 514 / 355; G resize cuối bằng Lanczos 509 / 374; H phóng 2× cubic + resize cuối cubic 516 / 355; TTA trung bình softmax A+B+F 521 / 360; TTA A+E 523 / 342.
- **Theo nhóm rộng crop (baseline → tốt nhất của các biến thể trong nhóm):** < 30 px: sai 59/91, edit 172, không biến thể nào tốt hơn (172 là thấp nhất, TTA A+B+F bằng baseline); 30–45 px: edit 87 → 81 (TTA A+E), nhưng tổng edit vẫn tăng.
- **Đọc kết quả:** không biến thể nào đạt hơn baseline (edit thấp nhất vẫn là 333 của baseline); phóng ảnh hoặc đổi nội suy làm kém đi vì mô hình F được huấn luyện với tiền xử lý hiện tại (bilinear, fit-pad). Hướng cải thiện crop nhỏ bằng chỉ-suy-luận không có tác dụng ở thí nghiệm này. Số này đo trên validation, đã được dùng để chọn mô hình.

## 2026-11-12 — T2-NOTEBOOK: thêm nhánh T2 (T1 + thu nhỏ crop) vào notebook TILT3D — chưa chạy

- **Việc làm (chỉ mã, chưa train):** `notebooks/ocr_tilt3d/augment3d.py` thêm `lowres_p` (mặc định 0) và `lowres_width` (16–48 px) cùng hàm `lowres_downscale` (chỉ thu nhỏ, giữ tỉ lệ; khi `lowres_p=0` không tiêu thụ số ngẫu nhiên nên T0/T1 không đổi); `scripts/build_ocr_tilt3d_notebook.py` thêm `LOWRES_P=0.35`, `RUN_ARMS` nhận `T2`, mục 12b (xem trước), mục 16/17/18 xử lý T2. Notebook sinh lại: 40 cell.
- **Kiểm tra:** `python -m pytest tests/test_ocr_tilt3d_augment.py` → 10 passed; runner bằng `.venv-ocr` → các test pass (test nbformat bị bỏ qua). Hai test mới: `lowres_only_downscales_and_is_off_by_default`, `t2_chain_on_real_images`.
- **Lý do:** F sai ở crop nhỏ (< 45 px: 78% tổng edit; xem mục PHAN-TICH-LOI-F-THEO-DO-RONG); thử chỉ-suy-luận (OCR-RESIZE-PROBE-20261112) không giúp được.
- **Chưa kiểm:** T2 có tốt hơn T1 hay không (chưa train); `LOWRES_P=0.35` và dải 16–48 px là giá trị đề xuất, chưa chỉnh theo số đo.

## 2026-11-12 — OCR-TILT3D-20261112-001: nhánh T2 (T1 + thu nhỏ crop), seed 20261006 (Colab A100, notebook `colab_ocr_tilt3d_finetune (2).ipynb`)

- **Cấu hình:** init từ F (SHA `6ac518ec…d6ea`), 8 epoch, batch 32, lr 2e-5, wd 0,01, `num_workers=0`; T2 = T1 (cùng cấu hình 3D) + `lowres_p=0.35`, rộng đích 16–48 px. Chỉ train T2 (`RUN_ARMS=("T2",)`). Dữ liệu 5.211 crop thật. Test không dùng.
- **Preview/pilot (đo được):** áp dụng thu nhỏ 163/500 mẫu, rộng đích min/median/max = 16/26/48 px; pilot 0,2005 s/step, chờ DataLoader 52,2%, VRAM đỉnh 1,36 GB, ~33 s/epoch; gate F tái lập 523/646.
- **Kết quả theo epoch (val_real đúng/edit | val_tilt đúng/edit):** 1: 527/326 | 199/1909; 2: 529/323 | 221/1792; 3: 530/321 | 224/1736; 4: 532/319 | 229/1724; 5: 533/313 | 233/1681; 6: 532/319 | 233/1662; 7: 532/325 | 234/1652; 8: 533/323 | 234/1650. Đạt gate ở cả 8 epoch. Quyết định notebook: `best_pt_created`, chọn `T2/best_tilt_candidate.pt` (epoch 8).
- **So cùng seed 20261006 (epoch 8):** F 523/333 | 192/1921; T1 528/316 | 233/1666; T2 533/323 | 234/1650. T1 seed 20261007 (đo ở lần trước): 533/323 | 232–233/1656–1658.
- **Đọc kết quả:** T2 so với T1 cùng seed: đúng nhiều hơn 5 ảnh nhưng edit cao hơn 7 (323 so với 316); `val_tilt` thấp hơn 16 edit. T2 gần như bằng T1 seed 20261007. Chưa thấy bằng chứng T2 hơn T1; chênh lệch nằm trong cỡ nhiễu giữa các seed. Chưa kiểm tách theo nhóm rộng crop (cần file predictions trên Drive).
- **Lỗi nhỏ phát hiện:** mục 18 chạy trước bước xuất lên Drive nên không thấy run mới; đã sửa thứ tự trong script build (xuất trước, gộp seed sau).

## 2026-11-12 — NOTEBOOK-MULTISEED: chạy nhiều seed trong một phiên (chỉ mã, chưa chạy)

- **Thay đổi:** `scripts/build_ocr_tilt3d_notebook.py` thêm `EXTRA_SEEDS` (mặc định rỗng); `train_arm(arm, seed)` lưu seed phụ vào `<arm>_seed<seed>/`, seed chính giữ tên cũ; history ghi thêm trường `seed`; mục 18 quét cả thư mục `*_seed*`. Mục 18 chuyển xuống sau bước xuất lên Drive (trước đó chạy trước nên không thấy run mới). Notebook sinh lại: 40 cell; pytest 10 passed.
- **Chưa kiểm:** chưa chạy trên Colab; `EXTRA_SEEDS` chưa thử thực tế.

## 2026-11-12 — OCR-TILT3D-20261112-002: T1 và T2, seed 20261007 (Colab A100, notebook `colab_ocr_tilt3d_finetune (3).ipynb`)

- **Cấu hình:** `RUN_ARMS=("T1","T2")`, `SEED=20261007`, 8 epoch, batch 32, lr 2e-5, `num_workers=0`; gate F tái lập 523/646. Test không dùng.
- **Lưu ý:** notebook đã chạy là bản cũ (chưa có vòng lặp `EXTRA_SEEDS`, mục 18 nằm trước bước xuất Drive); người dùng thêm dòng `EXTRA_SEEDS=(20261008,)` bằng tay nhưng bản cũ bỏ qua dòng này, nên **seed 20261008 chưa được train**. Output mục 15 chỉ có "T1 resume từ epoch 8", "T2 resume từ epoch 8" (đã train xong ở lượt chạy trước cùng RUN_ID, lần này chỉ khôi phục từ Drive).
- **Kết quả epoch 8 (val_real đúng/edit | val_tilt đúng/edit):** T1 seed 20261007: 535/320 | 233/1663; T2 seed 20261007: 530/310 | 228/1660. F: 523/333 | 192/1921.
- **Gộp theo seed (số đo, mục 18):** T1 seed 20261006: 528/316 | 233/1666, seed 20261007: 535/320 | 233/1663 (n=2; val_real đúng trung bình 531,5, edit trung bình 318,0; val_tilt edit trung bình 1664,5). T2 seed 20261006: 533/323 | 234/1650, seed 20261007: 530/310 | 228/1660 (n=2; val_real đúng trung bình 531,5, edit trung bình 316,5; val_tilt edit trung bình 1655,0). T0 chỉ có seed 20261006: 519/333 | 197/1905.
- **Đọc kết quả:** mọi run T1/T2 đều trên F ở val_real (đúng 528–535 so với 523; edit 310–323 so với 333). Giữa T1 và T2 không thấy khác biệt vượt nhiễu seed (trung bình đúng bằng nhau 531,5; T1 hơn 5 ảnh ở seed 007, T2 hơn 5 ở seed 006; edit trung bình T2 thấp hơn 1,5). Quyết định `best.pt` của notebook chọn `T2/best_tilt_candidate.pt` chỉ vì val_tilt edit thấp hơn T1 3 đơn vị (1660 so với 1663) — không đủ làm cơ sở nói T2 tốt hơn.

## 2026-11-13 — OCR-SPLIT-FALLBACK-PROBE-20261113 và phân tích lỗi theo gom hàng (chỉ suy luận, không train)

- **Phân tích lại file có sẵn** (`artifacts/ocr-focused-app-runtime-20261103-001/predictions.csv` ghép `manifest.csv`): trong 646 ảnh validation, F rơi về `fallback_original` ở 411 ảnh và gom hàng thành công (`repacked_two_row`) ở 235 ảnh. Nhóm gom hàng thành công: 16/235 sai (7%), 38 edit. Nhóm `fallback_original` có crop vuông (rộng/cao < 2): 232 ảnh, 90 sai (39%), **240/333 edit (72%)**; nhóm `fallback_original` rộng/cao ≥ 2: 179 ảnh, 17 sai, 55 edit. Rộng trung vị: fallback 42 px, repacked 55 px. (Gán "vuông = biển hai hàng" là suy luận, chưa kiểm từng ảnh.)
- **Thí nghiệm:** `scripts/ocr_split_fallback_probe.py` — khi gom hàng thất bại và crop vuông, cắt đôi crop theo chiều ngang rồi ghép thành một dòng (4 biến thể), chạy F chỉ suy luận trên 646 ảnh validation. Kết quả: `artifacts/ocr-split-fallback-probe-20261113/`.
- **Đo được (đúng / edit toàn bộ; tập đích 232 ảnh):** baseline 523 / 333 (tập đích 142 đúng, 240 edit; tái lập mốc); cắt giữa 475 / 569; cắt giữa có chồng 6% 498 / 475; cắt theo "thung lũng" mực 443 / 748; thung lũng + chồng 6% 466 / 644.
- **Đọc kết quả:** cắt hình học đơn giản làm kém hơn baseline ở mọi biến thể; giả thuyết "chỉ cần cắt đôi khi gom hàng thất bại" bị bác ở dạng này (mô hình F chưa học loại ảnh ghép đó và/hoặc nhóm này lẫn biển một hàng). Số đo trên validation, đã dùng để chọn mô hình.

## 2026-11-13 — OCR-ERROR-REVIEW-20261113: xem tay 123 ảnh F đọc sai trên validation (theo góp ý của thầy: crop vào OCR đã thẳng/chỉnh phối cảnh chưa?)

- **Cách làm:** `scripts/ocr_error_review.py` (chỉ đọc; F = `D:\app\models\ocr\best.pt`, dự đoán có sẵn của F ở `artifacts/ocr-focused-app-runtime-20261103-001/predictions.csv`) dựng 6 trang ảnh ghép (ảnh gốc cạnh ảnh sau gom hàng) cho 123 ca sai; AI (Claude) xem và gán **một nguyên nhân chính** cho mỗi ca. Kết quả: `artifacts/ocr-error-review-20261113/` (`val_metrics.csv` 646 dòng, `wrong_causes.csv`, `wrong_page_1..6.png`). Không train, không dùng test.
- **Đo được:** 107/123 ca sai (87%) có trạng thái repack `fallback_original`, tức ảnh vào OCR là crop gốc, không qua bước nắn nào. Phân nhóm (số ảnh / % ảnh sai / tổng edit / % trong 333 edit): chéo/méo 29 (24%) / 58 (17%); quá nhỏ 58 (47%) / 140 (42%); tối/mờ/tương phản thấp 16 (13%) / 63 (19%); cháy sáng 4 (3%) / 27 (8%); crop sai nội dung 3 (2%) / 20 (6%); nhãn nghi sai hoặc có `??` 5 (4%) / 17 (5%); ảnh khá rõ nhưng nhầm ký tự 8 (7%) / 8 (2%).
- **Hạn chế:** phân nhóm do một người gán (AI), mắt nhìn, mỗi ca một nhóm nhưng nhiều ca chồng nhóm (ảnh nhỏ thường cũng nghiêng/bẩn); ngưỡng chưa được thầy duyệt; chưa có người xác nhận. Crop validation là crop của bộ dữ liệu (archive8), không phải đầu ra của detector YOLO, nên chất lượng detect + căn chỉnh trong pipeline đầy đủ **chưa được đo** ở đây.

## 2026-11-13 — KE-HOACH-CAI-THIEN-OCR: lập kế hoạch cải thiện OCR (chưa chạy)

- Kế hoạch: `docs/superpowers/plans/2026-11-13-ocr-improvement-plan.md` (giai đoạn A không train; B tập đánh giá chéo/nhỏ thật cần bạn gán; C train có đối chứng 3 seed; D rectify chỉ khi đủ điều kiện). Dựa trên góp ý của thầy, phân tích lỗi 123 ảnh sai và các thử nghiệm đã chạy. Ngưỡng thành công/dừng là đề xuất, chưa chạy.

## 2026-11-13 — OCR-PIPELINE-PROBE-20261113 (A2): YOLO → crop → OCR so với crop theo hộp nhãn trên ảnh nguyên khung VNLP (chỉ suy luận)

- **Cách làm:** `scripts/ocr_pipeline_probe.py` (3 bước: `sample`, `detect` bằng `.venv-detection`, `ocr` bằng `.venv-ocr`). Mẫu 500 ảnh ngẫu nhiên (seed 20261113) từ phần **validation** của detector VNLP (`D:\TLCN\derived\vnlp-archive9-yolo\20261007-v001/master_split.csv`; không dùng test); khớp 500/500 với tên file gốc để lấy chuỗi biển và hộp nhãn. Detector `D:\app\models\detection\best.pt` với tiền xử lý của app (letterbox 640, conf 0,25, NMS 0,7, crop lề 0); OCR = F (`best.pt` OCR). Kết quả: `artifacts/ocr-pipeline-probe-20261113/` (summary.json, pipeline_probe.csv, crops).
- **Đo được:** cả 500 ảnh có ≥ 1 phát hiện (499 ảnh đúng 1 hộp, 1 ảnh nhiều hộp); IoU tốt nhất với hộp nhãn ≥ 0,5 ở 500/500, ≥ 0,75 ở 495/500, IoU trung bình 0,9071. OCR crop theo hộp nhãn: 473/500 đúng, edit 39; OCR crop YOLO (hộp độ tin cậy cao nhất): 483/500 đúng, edit 29. Ghép cặp: nhãn-đúng/YOLO-sai 7 ảnh; nhãn-sai/YOLO-đúng 17 ảnh; cả hai sai 10 ảnh.
- **Đọc kết quả:** trên ảnh VNLP (chụp chính diện, chủ yếu tại trạm đăng kiểm) khâu detect + cắt **không** là điểm nghẽn: crop YOLO không kém crop theo hộp nhãn. Kết quả này **không** áp dụng cho ảnh chéo/ngoài đường (VNLP dễ với F: ~95%); chưa có nhãn chuỗi biển cho ảnh khó để đo hộ pipeline.
- **Chưa kiểm:** nhãn chuỗi từ tên file chưa người duyệt; chưa chạy trên ảnh đường phố (không có chuỗi biển).
- **A1 (ensemble T1+T2):** chưa chạy; checkpoint T1/T2 chỉ có trên Drive Colab, không có trên máy local. Đã soạn cell Colab: `notebooks/ocr_tilt3d/colab_cell_ensemble.py`.

## 2026-11-13 — OCR-ENSEMBLE-A1: ensemble trung bình softmax T1/T2 (Colab, chỉ suy luận, notebook mục 19)

- **Cách làm:** nạp 4 checkpoint `best_tilt_candidate.pt` (T1 seed 20261006 và 20261007; T2 seed 20261006 và 20261007), trung bình softmax rồi giải mã, trên 646 ảnh validation (ảnh repack đã cache). Không train, không dùng test. Cột cuối = tổng edit của ảnh rộng dưới 45 px.
- **Đo được (đúng/646, edit, edit dưới 45 px):** T1_s006 528/316/247; T1_s007 535/320/247; T2_s006 533/323/251; T2_s007 530/310/242; T1_s006+T1_s007 530/324/253; T2_s006+T2_s007 532/322/251; T1_s006+T2_s006 532/317/248; T1_s007+T2_s007 533/318/248; cả 4 gộp 531/332/264. Mốc F 523/333.
- **Đọc kết quả:** không tổ hợp nào có edit thấp hơn checkpoint đơn tốt nhất (T2_s007: 310). Gộp cả 4 cho edit 332 (cao hơn mọi checkpoint đơn). Ensemble không giúp ở crop nhỏ (edit dưới 45 px không giảm: 242–264). Hướng ensemble bị bác trên validation.

## 2026-11-13 — HUMAN-READ-SMALL-20261113: bộ 50 crop nhỏ (< 30 px) để người đọc mù — chuẩn bị, chưa có kết quả

- **Mục đích:** kiểm giả thuyết "lỗi crop nhỏ là trần thông tin của ảnh": nếu người cũng đọc sai nhiều thì mô hình không còn nhiều chỗ để cải thiện từ chính ảnh đó.
- **Cách làm:** `scripts/human_read_small_crops.py prepare` chọn ngẫu nhiên 50 trong 91 ảnh validation rộng < 30 px (seed 20261113), dựng 5 trang ảnh không có nhãn (`sheet_1..5.png`, phóng bằng cubic chỉ để hiển thị), `answers_template.csv` để người đọc điền và `key_private.csv` (nhãn + dự đoán của F, không mở trước khi đọc). Thư mục: `artifacts/human-read-small-20261113/`. Chấm bằng `... score` sau khi có `answers.csv`.
- **Chưa có kết quả:** chưa có người đọc. Nhãn validation là nhãn đã được người xác nhận.

## 2026-11-15 — HUMAN-READ-SMALL-20261113: KẾT QUẢ đọc mù 50 crop nhỏ (< 30 px)

- **Cách làm:** một người đọc 50 crop theo `sheet_1..5.png` (không thấy nhãn/dự đoán), điền `answers.csv`, chấm bằng `scripts/human_read_small_crops.py score` (`score.json` cùng thư mục). So với F (`ocr-focused-app-runtime-20261103-001`) trên đúng 50 ảnh đó.
- **Đo được (n = 50, một người đọc):**
  - Đọc đúng hoàn toàn: người 8/50, F 16/50.
  - Người bỏ cuộc (ghi "không đọc được") 33/50 ảnh; chỉ đọc thử 17 ảnh, đúng 8/17. Trên 33 ảnh bỏ cuộc, F vẫn đúng 4 ảnh.
  - Trên 17 ảnh có đọc: edit người 17, edit F 7 (F đúng 12/17).
  - Cặp: cả hai sai 34; người đúng – F sai 0; người sai – F đúng 8.
  - Chiều rộng crop trung vị: ảnh có đọc 27 px, ảnh bỏ cuộc 22 px.
  - `human_edit` = 275 và `F_edit` = 95 trong `score.json` **không so sánh được trực tiếp**: ảnh bỏ cuộc được tính là chuỗi rỗng (edit = độ dài nhãn, 258 ký tự). Dùng số trên 17 ảnh có đọc.
- **Đọc kết quả:** trên crop < 30 px, người đọc không thắng F ở ảnh nào (0/50) và bỏ cuộc 2/3 số ảnh. Điều này ủng hộ giả thuyết phần lớn lỗi ở crop rất nhỏ là giới hạn thông tin của ảnh, chứ không chỉ là điểm yếu của mô hình; nên cải thiện thêm ở nhóm này khó đến từ đổi kiến trúc/augment. 34/50 ảnh mà cả hai cùng sai là phần khó có thể cứu.
- **Hạn chế (chưa kiểm):** chỉ 50 ảnh, một người đọc, người đọc không có kinh nghiệm đọc biển (có thể đọc kém hơn người quen); ảnh phóng cubic để hiển thị; nhãn gốc archive8 có thể sai (4–5% ảnh sai ở phân tích trước); phép đo chỉ cho nhóm < 30 px (91 ảnh validation), không đại diện nhóm 30–45 px. F đọc đúng 4 ảnh người không đọc được cho thấy F khai thác được tiên nghiệm định dạng biển ngoài thông tin nhìn thấy, nên "người không đọc được" không bằng "không có thông tin".

## HUMAN-READ-MID-20261115 (chuẩn bị, chưa có kết quả)
- Mục đích: lặp lại phép đọc mù của HUMAN-READ-SMALL-20261113 cho nhóm crop validation rộng 30–44 px (207 ảnh; lấy mẫu 50, seed 20261115).
- Script: `scripts/human_read_mid_crops.py` (bản sao của script cũ, chỉ đổi khoảng rộng, seed, thư mục). Đầu ra: `artifacts/human-read-mid-20261115/` (sheet_1..5.png, answers_template.csv, key_private.csv).
- Chỉ suy luận/đọc, không train, không dùng test. Kết quả: chưa có, chờ người đọc điền `answers.csv`.
- KẾT QUẢ (người đọc: 1 người, 50 crop validation 30–44 px, `score.json`): người đúng 30/50, F đúng 43/50; bỏ cuộc 9; cả hai sai 6; người đúng F sai 1; người sai F đúng 14. Tổng edit (bỏ cuộc tính chuỗi rỗng): người 80, F 19. Số trên tập ảnh có đọc xem bảng trong báo cáo phiên.

## VAL-HARD-20261115 (chuẩn bị tập gán nhãn, chưa có nhãn người)
- Nguồn: 2000 ảnh khung VNLP thuộc phần validation của detector (seed 20261115), detector YOLO của app (ngưỡng 0,25), lấy crop có độ tin cậy cao nhất (đều có ≥1 phát hiện). Pool: `artifacts/val-hard-pool-20261115/`.
- Loại 2/2000 crop gần trùng archive8 (dHash ≤4 so với 10.763 ảnh). Chưa kiểm trùng bằng cách khác.
- Chọn theo tiêu chí khách quan (không theo F đúng/sai): rộng <45 px: 99 (hết, chỉ có 99); nghiêng ≥6° (đo bằng repack): 100/726; rộng 45–70 px: 50/434. Tổng 249, xáo ngẫu nhiên, 25 trang `artifacts/val-hard-20261115/sheet_01..25.png`.
- `key_private.csv` = chuỗi trong tên file VNLP (chưa ai xem lại). Cần người gán `answers.csv`; chưa đo model nào trên tập này.
- Script: `scripts/val_hard_pool.py`, `scripts/val_hard_select.py`. Chỉ suy luận, không train, không dùng test.
- KẾT QUẢ GÁN NHÃN (Antigravity, nhãn AI, chưa người xác nhận), so với chuỗi tên file VNLP: 249 ô. #1–#40: AI ghi "bỏ cuộc" (nhưng ảnh rõ, có vẻ chưa xử lý sheet_01–04, cần gán lại). #41–#249: 209 ô có chữ; 176 ô đọc đầy đủ, khớp tên file 176/176 (0 lệch); 33 ô ghi `?` đều là biển một hàng dài (rộng 349–543 px) bị cắt mất ký tự cuối, và phần đã đọc khớp phần đầu chuỗi tên file 33/33. Hộp YOLO trùng hộp nhãn VNLP (lệch trung vị 0,3% bề rộng) nên cắt mất ký tự là do hộp nhãn VNLP, không phải detector. Mình tự đọc độc lập #41–#50 (không dùng key) khớp với AI. Chi tiết: `artifacts/val-hard-20261115/compare_ai_vs_filename.csv`. Chưa chạy model nào.
- GÁN LẠI #1–#40 (Antigravity): cả 249 ô đã có chữ, không còn "bỏ cuộc". Tổng: 210 ô đọc đầy đủ và khớp tên file VNLP (0 lệch); 39 ô có `?`: 38 ô là biển một hàng dài bị cắt mất ký tự cuối (phần đã đọc khớp phần đầu tên file), 1 ô (#16, rộng 138 px) có `?` giữa chuỗi (AI `33M?2772`, tên file `33M52772`). Nhãn vẫn là nhãn AI, chưa người xác nhận; chỉ có 10 ô (#41–#50) được mình tự đọc độc lập đối chiếu. Bảng: `artifacts/val-hard-20261115/compare_ai_vs_filename.csv`. Chưa chạy model nào trên tập này.

## VAL-HARD-F-20261115 (F trên val_hard, chỉ suy luận)
- Cấu hình: F = `D:\app\models\ocr\best.pt`, đường repack của app, crop = đầu ra YOLO (`artifacts/val-hard-pool-20261115/yolo_crops`). Tập chấm: 210 ô nhãn AI đọc đầy đủ và khớp tên file VNLP (loại 39 ô có `?`). Nhãn AI, chưa người xác nhận; không dùng test. Script `scripts/val_hard_eval_f.py`, kết quả `artifacts/val-hard-20261115/F_on_val_hard.csv`.
- Kết quả (đo được): F đúng 194/210, tổng edit 20. Theo rộng: <45 px 87/99 (edit 14); 45–69 px 82/84 (edit 3); ≥70 px 25/27 (edit 3). Nghiêng ≥6°: 114/117 (edit 4). Repack hai hàng 123/126; fallback_original 71/84 (edit 15).
- 16 ảnh sai; 14/16 ở crop rộng <45 px hoặc fallback. Hai ca nhãn nghi vấn: #37 gt `29MD371566` vs F `29MĐ37156` (AI viết D thay Đ); #35 gt `90B100130`.
- Chưa chạy T1/T2 trên tập này.

## VAL-STREET-20261115 (chuẩn bị tập crop đường phố, chưa có nhãn)
- Nguồn: `D:\TLCN\street-eval-20261106-v001` (khung từ video YouTube đường phố, bộ đánh giá detector). Chỉ đọc; không dùng để train OCR.
- Lấy crop theo hộp biển do người duyệt (`human_confirmed=true`, reviewer sang) trong khung `complete`: 113 crop từ 8 video. Bỏ 248 hộp do AI đề xuất chưa người xác nhận và 6 hộp trong khung `excluded`.
- Rộng crop (px): <20: 9; <30: 30; <45: 74; <70: 105; <100: 112. Các crop cùng video/ngã tư có thể tương quan (nhiều biển của cùng xe/khung gần nhau).
- Chuẩn bị: `scripts/val_street_prepare.py`; trang ảnh không nhãn + `PROMPT.md` ở `artifacts/val-street-20261115-for-labelling/` (12 trang); key riêng (hộp, video, kích thước) ở `artifacts/val-street-20261115/key.csv`. Chưa có nhãn chữ, chưa chạy model.

## AI-COLLECTED-1000-20261115: kiểm định độc lập (Claude, 2026-11-15)
- Bộ do Antigravity thu thập/gán nhãn: chỉ 237 ảnh (mục tiêu 1000). Kiểm tự động: khớp file/nhãn, kích thước, định dạng, trùng text đều đạt; dHash không thấy cặp trùng nhưng xem mắt thấy 1 cặp cùng xe (0186/0188).
- Xem mắt 237 ảnh (một người đọc, ảnh ghép thu nhỏ): 24 ảnh nên loại (không đọc được/nhãn lệch/trùng xe), 28 ảnh nghi sai nhãn hoặc cần kiểm tay; tổng 52/237 có vấn đề. Cột "Claude đọc" chỉ là ước lượng.
- Nguồn: 113/237 ảnh từ bộ Kaggle tên `vietnamese-traffic-signs` (vượt giới hạn 15 ảnh/nguồn, gốc và giấy phép chưa xác minh); 15 ảnh GitHub chưa so trùng VNLP. Báo cáo: `artifacts/ai-collected-1000-20261115/claude_audit_report.md`. Chưa dùng để train.

## AI-COLLECTED-FILTERED-20261115 (lọc + so trùng, chưa train)
- Bản sao sạch `artifacts/ai-collected-filtered-20261115/`: 213 ảnh (loại 24 theo báo cáo kiểm định). Nhãn vẫn là nhãn AI chưa kiểm thủ công; 28 ảnh đánh dấu nghi sai.
- So trùng (dHash 8x8, ngưỡng Hamming ≤8) với 15.404 ảnh: archive8 toàn bộ 10.763, crop pool VNLP (2.015 YOLO + 2.000 theo hộp nhãn + 513 probe), val-street 113: có 128 cặp khớp hash ở 22 ảnh, nhưng ở mọi cặp archive8 chuỗi biển KHÁC nhau và không có chuỗi biển nào trùng archive8 hay mẫu VNLP (0 trùng) → các khớp hash là biển trắng trông giống nhau, không có bằng chứng trùng ảnh. Hạn chế: VNLP chỉ so với 2.500 khung đã lấy mẫu, không phải toàn bộ; dHash 8x8 thô; chưa so data6 (chỉ có overlay ký tự).
- Danh sách kiểm tay: `manual_check.csv` (28 nghi sai + 50 `high` ngẫu nhiên seed 20261115 = 78 dòng) + `manual_check_sheets/page_01..07.png`. Chưa có kết quả kiểm tay.
- KẾT QUẢ KIỂM TAY (người dùng báo "đúng hết"): 78 ảnh (28 nghi sai + 50 `high` ngẫu nhiên) không có sửa nào và không loại ảnh nào; `manual_check.csv` để trống. Ghi nhận trong `labels_checked.csv`: 78 ảnh `nguoi_xac_nhan_dung`, 135 ảnh còn lại `chua_kiem_thu_cong`. Trên mẫu 50 ảnh `high` ngẫu nhiên: 0 sai (khoảng tin cậy 95% trên tỉ lệ sai của nhóm `high` ≈ tới 6% theo quy tắc ba, ước lượng thô). Lưu ý: kiểm định của Claude nghi 28 ảnh này sai nhưng người dùng xác nhận nhãn đúng → các "nghi sai" của Claude là đọc nhầm ảnh nhỏ. Chưa train.

## VAL-STREET-20261115: nhãn AI + F (chưa người xác nhận)
- 113 crop (hộp do người duyệt, khung đường phố YouTube, 8 video). Antigravity gán: 27 ô đọc đầy đủ, 13 ô có `?`, 73 ô bỏ cuộc (65%; bỏ cuộc tập trung ở crop nhỏ, rộng trung vị 33 px; không phải bỏ cả đoạn trang). Chỉ 40/113 ô có nhãn chữ.
- F (app OCR, inference) vs nhãn AI: trên 27 ô đọc đầy đủ F trùng 18/27, edit 10 (9 ô lệch đều 1 ký tự). Trên 13 ô có `?`: F tương thích (cùng độ dài, `?` khớp mọi ký tự) 8/13. Tổng 14 ô lệch cần người quyết: `artifacts/val-street-20261115-review/` (page_01..02.png, review.csv). Số đo F vs nhãn AI chưa phải độ chính xác thật.
- Script: `scripts/val_street_eval_f.py`; kết quả `artifacts/val-street-20261115/F_vs_ai.csv`. Chưa chạy T1/T2.
- QUYẾT ĐỊNH (người dùng): bỏ bước xem 14 ô lệch của `val-street` vì không đọc được ảnh. `val-street` giữ nguyên trạng thái nhãn AI chưa kiểm thủ công, chỉ 40/113 ô có nhãn; chỉ dùng tham khảo/định tính, không dùng làm tập đánh giá chính thức hay để so T1/T2/F.

## FINETUNE-EXTRA-DESIGN-20261115 (thiết kế + code nhánh T3, CHƯA chạy)
- Đóng gói bộ train bổ sung: `scripts/package_extra_train_set.py` → `artifacts/extra-train-20261115/` (bản sao; nguồn không đổi). 207 ảnh = 213 ảnh lọc − 6 ảnh nhãn có `?`; trạng thái nhãn 76 `nguoi_xac_nhan_dung` / 131 `chua_kiem_thu_cong`; `labels.tsv` SHA256 `a096730d58c63c5267604b718fbd95ab0e2638f6218c5140800beda24cf91ad5`. Nguồn (đếm từ `labels_checked.csv`): Kaggle `maitam/vietnamese-traffic-signs` 94 ảnh (giấy phép chưa xác minh), Wikimedia Commons 79, GitHub 20, Kaggle bộ khác 14.
- Code: `scripts/build_ocr_tilt3d_notebook.py` thêm `EXTRA_TRAIN_DIR`, `EXTRA_REPEAT`, `load_extra_train_records`, nhánh `T3` (train = 5.211 + ảnh bổ sung, augmentation y hệt T1, cùng siêu tham số); mở rộng assertion, gate/so sánh/seed-stability sang T3; checkpoint ghi `augmentation.extra_train` (số ảnh, trạng thái nhãn). Notebook `notebooks/colab_ocr_tilt3d_finetune.ipynb` dựng lại (42 cell, cú pháp OK); `tests/test_ocr_tilt3d_augment.py` 10 pass. Chưa chạy notebook, chưa train.
- Kế hoạch: `docs/superpowers/plans/2026-11-15-ocr-finetune-extra-data.md` (T1 đối chứng vs T3, ≥3 seed mỗi nhánh, cổng val_real/val_tilt giữ nguyên; val_street/val_hard chỉ tham khảo). Kỳ vọng nêu trong kế hoạch là suy luận, chưa đo.

## APP-DETECTION-PROFILE-1280-20261115 (đo trên đường chạy của app, CPU)
- Mục đích: app đang đặt `standard640` trong khi model trong app là M1; đo M1 theo từng profile bằng chính `DetectionWorker` của app (letterbox vuông của app, khác một chút so với `ultralytics.predict`) rồi đổi mặc định.
- Model: `D:\app\models\detection\best.pt` = M1 (SHA256 `cdc80f9f0bfe47990b3b17d6bfb75478ee444142e3dfa9ec957b9bc8ab124e1e`, trùng `D:\TLCN\notebook\m1-street-best.pt`). Dữ liệu: 162 ảnh đường phố hoàn tất (361 biển; phần lớn nhãn AI chưa người xác nhận). conf 0,25, NMS 0,7, khớp IoU 0,5, CPU. Script `scripts/benchmark_app_profiles_street.py`; kết quả `artifacts/street-eval-results/m1-app-profiles-20261115T144720Z.json`.
- Kết quả đo (đường chạy của app):

| Profile | TP | FP | FN | Precision | Recall | FP/ảnh | Latency trung bình / p95 (ms/ảnh) |
|---|---|---|---|---|---|---|---|
| standard640 | 126 | 172 | 235 | 0,423 | 0,349 | 1,06 | 79 / 113 |
| standard960 | 206 | 140 | 155 | 0,595 | 0,571 | 0,86 | 135 / 183 |
| standard1280 | 253 | 124 | 108 | 0,671 | 0,701 | 0,77 | 251 / 273 |

- Latency = `latency_ms` của worker (decode + tiền xử lý + forward + NMS), không gồm khởi động tiến trình/nạp model; một máy, một lần chạy, đã warm-up.
- Đối chiếu: đo bằng `ultralytics.predict` ngày 2026-11-07 cho M1 là 640: P 0,49 / R 0,29; 1280: P 0,70 / R 0,71. Hai đường tiền xử lý cho số khác nhau ở 640, gần nhau ở 1280; số của app là số cần báo khi nói về app.
- Thay đổi trong app: thêm profile `standard1280` (`workers/detection_views.py`, `app.py`), `app_config.json` → `inference_profile: standard1280` (bản cũ `app_config.json.bak-20261115`), README, test tham số hoá thêm 1280. Test app 66/66 PASS khi bỏ `tests/test_ui.py` (môi trường thiếu protobuf nên không chạy được; chưa kiểm UI).
- Giới hạn: tập đánh giá đã được dùng để chọn M1/độ phân giải; nhãn chưa kiểm hết; chưa mở giao diện app, người dùng cần bấm "Kiểm tra / nạp lại model" hoặc khởi động lại app.

## KHÓ KHĂN VÀ HƯỚNG GIẢI QUYẾT — GIẢM NHẬN NHẦM BIỂN SỐ NGOÀI ĐƯỜNG PHỐ (2026-11-04 → 2026-11-15)
Ghi lại để đưa vào báo cáo. Mọi số liệu lấy từ các mục nhật ký và file kết quả đã nêu; mục "chưa giải quyết" là điều chưa làm.

| # | Khó khăn | Hướng giải quyết đã làm | Kết quả / ghi chú |
|---|---|---|---|
| 1 | Model M0 đạt mAP50 ≈ 99,5% trên validation VNLP nhưng nhận nhầm ngoài đường phố (bánh xe, đèn hậu, biển hiệu, chữ trên xe). Nguyên nhân tìm được: README VNLP nói phần lớn ảnh chụp tại trung tâm đăng kiểm (640×480, một xe, biển lớn), lệch miền với ảnh đường phố. | Không dùng validation VNLP để đo lỗi của app; dựng tập đánh giá đường phố riêng, độc lập, chỉ có nhãn biển số. | M0 trên tập này: P 0,21 / R 0,31 (640), P 0,40 / R 0,72 (1280). |
| 2 | Không có tập biển số toàn cảnh đường phố Việt Nam công khai dùng được (UIT-VinaDeveS22 không công khai, PP4AV là châu Âu, Roboflow chặn bằng kiểm tra bot). | Dùng video YouTube do Gemini tìm (giấy phép YouTube chuẩn, chỉ dùng riêng cho luận văn, ghi nguồn trong `nguon-video.csv`), cắt khung hình thưa theo từng video. | Tải 18–19/22 video; #19–22 bị YouTube yêu cầu đăng nhập chống bot, không vượt qua (không dùng cookie). |
| 3 | Chất lượng video và khung hình: dễ rơi về 360p; hai khung giữ lại cách nhau 0,8 s; video dài chỉ lấy khung đầu; khung trùng. | Tải H.264 720–1080p và kiểm chiều cao thật sau tải; đặt khoảng cách tối thiểu giữa khung, hạn mức theo thời lượng, chọn khung nét nhất trong 5, loại trùng dHash, gom nhóm theo video, chỉ chia val/test. | 179 khung → 162 ảnh hoàn tất (361 biển), 14 loại, 2 chưa chắc. |
| 4 | Công gán nhãn lớn; người dùng chỉ kịp duyệt 63 ảnh đầu. Phần còn lại do AI xem ảnh nên không phải nhãn người xác nhận. | Quy tắc duyệt cố định (biển thật ≥ ~12 px; số sơn trên xe tải, phụ đề, đồng hồ, biển hiệu không phải biển số); nhãn AI ghi `AI_visual_review`, `human_confirmed=false`; báo cáo tách `labels:human` và `labels:ai`; hộp vẽ tay chỉ cho biển lớn rõ và kiểm trên ảnh cắt phóng to. | Trên nhãn người, M1 · 1280 thấp hơn trên nhãn AI (P 0,62 so với 0,74). Cần người kiểm lại một phần trước khi dùng số làm kết quả cuối. |
| 5 | Có thể làm hỏng giao diện duyệt khi ảnh rộng (cột phải trôi khỏi màn hình), canvas co còn ~10% khi tab ẩn, lưu chồng nhãn. | Sửa grid (`minmax(0,1fr)`), `fit()` thử lại đến khi có kích thước, lưu theo `revision` (409 khi nhãn cũ). | Test tự động 56/56 tại thời điểm đó. |
| 6 | M1 (fine-tune thêm ảnh đường phố) giảm nhận nhầm nhưng app vẫn đặt `standard640`, trong khi số đo tốt của M1 là ở 1280; app chưa có profile 1280. | Thêm profile `standard1280`, đo bằng chính `DetectionWorker` của app, đổi mặc định sang 1280. | Xem bảng ở mục APP-DETECTION-PROFILE-1280-20261115. |
| 7 | Hai đường suy luận cho số khác nhau: `ultralytics.predict` và tiền xử lý letterbox vuông của app. Ở 640, M1: P 0,49 / R 0,29 (ultralytics) so với P 0,42 / R 0,35 (app). | Báo số đo bằng đường chạy của app khi nói về app; số ultralytics chỉ để so các model với nhau. | Ở 1280 hai đường gần nhau (P 0,70 / R 0,71 so với P 0,67 / R 0,70). |
| 8 | Môi trường: không nạp được `test_ui.py` (thiếu protobuf); pytest không ghi được thư mục temp mặc định. | Chạy bỏ `test_ui.py` và đặt `--basetemp` vào thư mục tạm riêng; không cài thêm gói. | Test app 66/66 PASS (trừ UI); UI chưa kiểm bằng test tự động. |
| 9 | Nhận xét bằng mắt của người dùng khi thử trong app: 960 ít nhận nhầm hơn, 1280 bắt được nhiều biển hơn. Số đo trên 162 ảnh: 1280 recall cao hơn (0,70 so với 0,57) nhưng cũng ít box sai/ảnh hơn (0,77 so với 0,86). | **Chưa giải quyết:** chưa quét ngưỡng confidence, chưa xem ảnh người dùng thử. Đề xuất, chưa làm: quét confidence ở 960/1280 trên 162 ảnh; xem các ảnh người dùng thấy nhầm. | Ảnh người dùng thử khác tập đo; không kết luận được nguyên nhân. |

Tóm tắt kết quả cuối phần này (đo qua đường chạy của app, CPU, 162 ảnh, conf 0,25): M1 640 P 0,42 / R 0,35 / 79 ms; 960 P 0,60 / R 0,57 / 135 ms; **1280 P 0,67 / R 0,70 / 251 ms**. Giới hạn cần nêu trong báo cáo: tập này đã được dùng để chọn M1 và độ phân giải nên chưa phải tập kiểm cuối; phần lớn nhãn do AI duyệt, chưa người xác nhận; chưa đo chia ảnh (`tiled640`) với M1.

## OCR-TILT3D-20261115-T3-001 (Colab L4, đo được: T1 vs T3, 3 seed mỗi nhánh)
- Cấu hình: init F (SHA `6ac518eca2…d3`), 8 epoch, batch 32, LR 2e-5, wd 0.01, `NUM_WORKERS=0`, seed 20261006/20261007/20261008, `EXTRA_REPEAT=1`. T1 = train 5.211; T3 = 5.211 + 207 ảnh (`extra-train-20261115`: 76 người xác nhận, 131 chưa kiểm thủ công; nhãn AI). ~37 s/epoch (T3 170 step/epoch). Notebook đã chạy: `C:\Users\PC\Downloads\colab_ocr_tilt3d_finetune (4).ipynb`; xuất Drive `…/artifacts/OCR-TILT3D-20261115-T3-001`. F đo lại trong phiên: val_real 523/646 edit 333; val_tilt 192/646 edit 1921 (khớp mốc cũ).
- Kết quả epoch 8, từng seed (val_real đúng/edit | val_tilt đúng/edit):
  - T1: 530/319 | 231/1669; 535/320 | 233/1663; 529/322 | 232/1677 → val_real mean 531,3 / 320,3; val_tilt edit mean 1669,7.
  - T3: 529/322 | 232/1657; 532/321 | 232/1660; 536/316 | 235/1647 → val_real mean 532,3 / 319,7; val_tilt edit mean 1654,7.
- Đọc kết quả (suy luận từ số đo, n=3): val_real T3 − T1 ≈ +1 ảnh đúng, −0,7 edit → nằm trong nhiễu seed (khoảng giá trị chồng lấn hoàn toàn). val_tilt (tập TỔNG HỢP) edit T3 thấp hơn T1 ~15 (khoảng 1647–1660 vs 1663–1677, không chồng lấn) nhưng chênh <1%; chưa có tập ảnh thật nghiêng/nhỏ do người xác nhận để kiểm. Cùng seed 20261006 T1 cho 530/319 ở phiên này nhưng 528/316 ở phiên 20261110 → chạy lại không tái lập chính xác, nhiễu thật lớn hơn chênh T3−T1. Chưa chạy McNemar, chưa phân theo bin rộng.
- Gate: cả T1 và T3 đều eligible. Notebook tạo `best.pt` = `T3/best_tilt_candidate.pt` (seed chính, epoch 7: val_real 529/324, val_tilt 232/1655); **chưa kiểm lại và chưa đưa vào app** (cần SHA trong `OCR_TRUSTED_REPACK_CHECKPOINTS`). Chọn theo val_tilt tổng hợp, không có bằng chứng tốt hơn T1 trên ảnh thật.
- Mục 18 gộp: T1 n=5 (gồm 2 seed run cũ), T2 n=2, T0 n=1 (519/333); ensemble T1+T2 không tốt hơn đơn lẻ (như đã ghi trước).
- Lưu ý: T3 dùng ảnh Kaggle `maitam` giấy phép chưa xác minh; chưa dùng làm kết quả báo cáo.

## AI-HARD-FIND-20261116: kiểm tập ảnh khó do Antigravity tìm (Claude kiểm, chưa dùng)
- Tập: `artifacts/ai-hard-find-20261116/` 300 crop (`images/`), 25 nguồn (22 video YouTube CC BY 3.0 theo metadata `yt-dlp`, 2 GitHub MIT, 1 Wikimedia), khung gốc `frames/`, khung tham chiếu `refs/`. `scratch/` (3,0 GB: video tải về + script) nằm trong thư mục tập; `README.md` còn là số cũ (153 ảnh, 17 nguồn).
- Kiểm tự động (đo được): file/kích thước khớp `labels.csv` (0 lệch); ký tự nhãn hợp lệ, không nhãn nào >2 `?`, không trùng chuỗi nhãn; dHash 8x8 (≤4): 0 trùng với VNLP YOLO crop, val-street, ai-collected-filtered, 1 khớp archive8 (`hard_0154`, ô nhãn rỗng, video `wnwvhlujGSU`; trùng ảnh giả định, nhãn khác phân phối); trong tập 0 cặp trùng; 22 mã video không có trong val-street/street-eval (kiểm trên 400 record đầu).
- Nhãn: 115/300 có chữ (84 `direct_read`, 31 `ref_frame`), 185 rỗng. Có chữ theo độ rộng: <30 px 16, 30–44 px 75, ≥45 px 24. Tilt ≥20°: 53/300 (17,7%, dưới mục tiêu 30%).
- Xem mắt mẫu ngẫu nhiên 24 nhãn có chữ (12 `ref_frame`, 12 `direct_read`; một người xem, ảnh thu nhỏ; lưu ý các lần đọc ảnh nhỏ của Claude từng sai): ít nhất 10/24 crop KHÔNG chứa biển đọc được (ô đen/xám/mờ, đèn xe, biển bị cắt) nhưng vẫn có nhãn 7–9 ký tự, kể cả mức `high` (vd `hard_0186`, `0213`, `0222`, `0041`, `0044`, `0011`, `0169`, `0012`). Với `ref_frame`, khung tham chiếu là cả khung ngoài đường (xe rất nhỏ), không kiểm chứng được nhãn bằng mắt. KẾT LUẬN: nhãn của tập này chưa đáng tin; không dùng làm tập đánh giá khi chưa người xác nhận; không chạy F/T1/T3 lên.

## AI-HARD-FIND-20261116: lọc crop có biển (Claude xem mắt 300 crop, chưa người xác nhận)
- Cách làm: xem mắt cả 300 crop (8 trang ảnh ghép, thu nhỏ), gán mỗi crop một nhóm `plate_presence`: Y = biển nguyên, còn thấy một phần chữ; P = biển bị cắt; B = có hình biển nhưng không thấy chữ; N = không có biển. Do một người (Claude) gán, ảnh nhỏ nên có thể sai ở ca mờ. Kết quả `artifacts/ai-hard-find-20261116/plate_presence.csv`.
- Đếm: Y 91, P 47, B 38, N 124. Trong 115 crop có nhãn: Y 55, P 32, N 27, B 1. Tức 27 nhãn gán cho crop không có biển, 32 nhãn gán cho biển bị cắt.
- Tập giữ lại `labels_plate_visible.csv`: 55 crop có biển nguyên và có nhãn AI (48 `direct_read`, 7 `ref_frame`; độ rộng <30 px: 4, 30–44: 35, ≥45: 16; chưa người xác nhận). Trang kiểm cho người: `review_plate_visible/page_01..06.png` + `review.csv` (chưa điền). 36 crop Y chưa có nhãn.
- Chưa chạy mô hình lên tập này.

## AI-HARD-FIND-20261116: người xác nhận 55 nhãn + F trên 55 ảnh (đo được, chỉ suy luận)
- Người dùng xác nhận (chat 2026-11-16): cả 55 nhãn ở `labels_plate_visible.csv` đúng; `review_plate_visible/review.csv` ghi `dung` cho 55 dòng. Lưu ý: 23/55 nhãn có `?` ở ký tự người xác nhận cũng không đọc được (nhãn đúng = giữ `?`), 32 nhãn đủ ký tự. Tập 55 ảnh biển nguyên (do Claude lọc bằng mắt), 36 ảnh Y chưa có nhãn bị bỏ.
- F (app OCR `D:\app\models\ocr\best.pt`, đường repack của app; `scripts/hard_find_confirmed_eval_f.py`, kết quả `F_on_confirmed55.csv`): trên 32 nhãn đủ ký tự F đúng 12/32 (37,5%), edit 61; trên 23 nhãn có `?` F không có chuỗi nào khớp tuyệt đối (khớp tuyệt đối không thể, xem dòng tương thích dưới); theo độ rộng (cả 55): <30 px 0/4, 30–44 px 8/35, ≥45 px 4/16. Tổng 12/55 chính xác, edit 132. Chưa chạy T1/T3. Tập nhỏ (n=55), nhiều ca crop 27–50 px, một nguồn video lặp nhiều xe; chỉ tham khảo, không đủ so sánh mô hình.
- Tương thích (`?` khớp mọi ký tự, cùng độ dài): trên 23 nhãn có `?` F tương thích 5/23 (14/23 cùng độ dài); gộp 55 ảnh: đúng hoặc tương thích 17/55.

## AI-HARD-FIND-20261116: F vs T1 vs T3 trên 55 ảnh người xác nhận (đo được, chỉ suy luận, 1 seed)
- Checkpoint: `C:\Users\PC\Downloads\T1_best_tilt_candidate.pt` (SHA256 `8ae9c3ff…3025`, arm T1, epoch 6, val_real 530/319) và `T3_best_tilt_candidate.pt` (SHA256 `e1168326…e73e`, arm T3, epoch 7, val_real 529/324), run `OCR-TILT3D-20261115-T3-001`, seed chính 20261006. Nạp trực tiếp state_dict (không qua danh sách tin cậy của app). Script `scripts/hard_find_confirmed_eval_ckpts.py`, kết quả `artifacts/ai-hard-find-20261116/F_T1_T3_on_confirmed55.csv`.
- Kết quả (đúng hoặc tương thích với `?` khớp mọi ký tự; nhãn đủ ký tự: đúng tuyệt đối/edit): F 17/55; 12/32, edit 61. T1 18/55; 13/32, edit 54. T3 17/55; 13/32, edit 52. Theo rộng (số đúng/tương thích): <30 px (4 ảnh) F1 T1 1 T3 1; 30–44 px (35) F10 T1 11 T3 11; ≥45 px (16) F6 T1 6 T3 5.
- Ghép cặp: T1 đúng F sai 1, F đúng T1 sai 0; T3 đúng F sai 1, F đúng T3 sai 1; T3 đúng T1 sai 0, T1 đúng T3 sai 1. Chênh lệch ≤1 ảnh trên 55 ảnh, một seed, một checkpoint → không phân biệt được F/T1/T3 ở tập này. Không dùng để kết luận cải thiện.

## VAL-REAL-MCNEMAR-20261116: McNemar + theo độ rộng trên val_real (646 ảnh, đo được, chỉ suy luận, 1 seed)
- Mô hình: F (`D:\app\models\ocr\best.pt`), T1 và T3 `best_tilt_candidate.pt` seed 20261006 (SHA256 `8ae9c3ff…3025`, `e1168326…e73e`). Đường repack của app, nạp state_dict trực tiếp. Script `scripts/val_real_mcnemar.py`; dự đoán `artifacts/val-real-mcnemar-20261116/val_real_predictions.csv`, `mcnemar.json`. Không dùng test. Kiểm khớp notebook Colab: F 523/333, T1 530/319, T3 529/324 (khớp).
- Theo rộng (exact / edit): <30 px (n=91) F 32/172, T1 32/171, T3 30/177; 30–44 (207) F 168/87, T1 172/79, T3 172/77; 45–59 (150) F 133/55, T1 134/52, T3 135/53; 60–99 (164) F 156/19, T1 158/17, T3 158/17; ≥100 (34) 34/0 cả ba.
- McNemar chính xác hai phía (chỉ A đúng / chỉ B đúng / p): T1 vs F 12/5, p=0,144; T3 vs F 13/7, p=0,263; T3 vs T1 3/4, p=1,0. Không bin nào có p<0,05 (nhỏ nhất 0,289). Kết luận: T1/T3 cao hơn F 6–7 ảnh nhưng chưa có ý nghĩa thống kê; T3 không khác T1. Phần lớn lỗi nằm ở <30 px (F edit 172/333 = 52% tổng edit); T1/T3 không cải thiện nhóm này (T3 còn kém hơn F 2 ảnh). Một seed mỗi nhánh; chưa đo 2 seed còn lại.

## TRAIN-LEDGER-VERIFY-20261117 — kiểm sổ huấn luyện do Antigravity lập (`artifacts/train-ledger-20261117/`)

- Phạm vi kiểm (đo, tự đối chiếu bằng script/đọc nguồn): runs.csv 25 dòng; tất cả dòng OCR mới (T0–T3, F, T1/T2 các phiên, OCR-TILT3D-20261115-T3-001 ×6) và 3 dòng detection (DET-TRAIN-20261007-001, DET-ARCHIVE9, HARDCASE) cùng 3 dòng OCR-CER-IMPROVE A/B/C.
- Kết quả: **không phát hiện số sai**. Khớp: F 523/333; T1 3 seed 530/319, 535/320, 529/322 (epoch 8); T3 529/322, 532/321, 536/316; T1/T2 phiên cũ 528/316, 535/320, 533/323, 530/310; T0 519 (edit 330 ở best_tilt_candidate vs 333 ở epoch 8, sổ tự ghi mâu thuẫn); OCR-CER-IMPROVE A/B/C khớp `epoch_metrics_from_outputs.csv`; DET-TRAIN best epoch 12 mAP50-95 0.84745 khớp json; 55 ảnh F/T1/T3 = 17/18/17, edit 61/54/52 khớp nhật ký L1646; McNemar p=0.1435/0.2632/1.0 khớp kết quả tính lại; SHA256 T1 (8ae9c3ff…) và T3 (e1168326…) khớp `sha256sum` file tải về.
- Chưa kiểm: các ô dưới dạng văn bản mô tả (ngày, nguồn khởi tạo, ghi chú), 12 ô SHA "KHÔNG TÌM THẤY" (checkpoint chỉ trên Drive), detection M0/M1 còn lại ngoài mẫu, changes.csv (56 dòng) chỉ đọc lướt.
- Lưu ý khi dùng: kết quả "best" của T1/T3 seed 20261006 ở McNemar/55 ảnh là epoch 6/7 (best_tilt_candidate), còn bảng seed là epoch 8; phải nêu rõ epoch khi báo cáo. `?` và trung bình T1 n=5 (notebook) vs n=3 (nhật ký) khác nhau do phạm vi gộp, không phải lỗi.

## OCR-HARD-FINETUNE-PACK-20261118 — đóng gói dữ liệu bổ sung sạch (0% rò rỉ, sạch giấy phép) và dựng notebook nhánh T4 (CHƯA chạy Colab)

- **Chuẩn hóa & đánh giá chẩn đoán tiền đề (đo trên CPU, không train, không chạm test khóa 654 crop):**
  - Xuất bản bộ nhãn chuẩn `char_yolo_to_text/out_20261118_v3/` (`SHA256 = d7f865b4…4740`, `2.850` biển VN sạch / `923` nước ngoài / `46` loại bỏ = `3.819` ảnh; chia `split_vehicle` chống rò rỉ 100% cùng xe `train=2.196` / `valid=491` / `test=163` với giao tập `0/0/0`; khôi phục `Đ ≠ D` với `114` ảnh `Đ`; sửa `plate_chars_v3.py` cứu `19/19` biển VN 2 dòng nghiêng và hỏng `0/18` biển châu Âu).
  - Dựng tập tổng hợp có kiểm soát `artifacts/synthetic-stress-20261118/` (`600` ảnh = `100` xe `valid/test` × `6` tiers, tách biệt tuyệt đối khỏi `ai-hard-find-20261116`) và chấm 4 checkpoint `F`, `M2`, `T1`, `T3` tại `artifacts/ocr-eval-20261118/`: trên `v3 valid` (`blind_ar_restore` chốt trên `valid`), `F` đạt `464/491` (`94,50%`, CER `1,01%`); trên `v3 test` (chạy khóa 1 lần), `F` đạt `150/163` (`92,02%`, CER `1,60%`). Trên `synthetic-stress-20261118`, `F` giảm từ `92,00%` (`00_clean_ref`) xuống `79,00%` (`36 px`), `68,00%` (`28 px`, gãy `CC-DBSCAN` `11/79`) và `59,00%` (`tilt 22°–28°`), trong khi `T1` đạt `73,00%` ở tầng nghiêng (`+14` điểm %). Chi tiết: `docs/ket-qua-chuan-hoa-v3-va-stress-test-2026-11-18.md`.
- **Đóng gói dữ liệu fine-tune sạch (`artifacts/ocr-finetune-pack-20261118/`, bản sao, nguồn gốc giữ nguyên):**
  - `ocr_extra_train_clean_20261118.zip` (`37.413.666` bytes, `SHA256 = e07248bf812f19f124bbbfe7e917300bef980fa6ced27e75667e7f14570dd9a8`; `labels.tsv` `SHA256 = 5af33441…f702`): **939 ảnh sạch** (`851` `v3_deleak` đã khôi phục tỷ lệ `190×140` / `240×56` `.png` `CC BY 4.0` + `88` `ai_collected_clean` màu gốc; `705` mã nhóm xe / `698` chuỗi biển duy nhất; `82` ảnh có `Đ`, `10` ảnh có `R`; trạng thái nhãn: `26` `nguoi_xac_nhan_dung` / `913` `chua_kiem_thu_cong`; **0 ảnh `maitam/vietnamese-traffic-signs`**, 100% giấy phép mở). Đã duyệt mắt toàn bộ `129` ca `F` & `M2` cùng lệch nhãn (`51` `FIX_TYPO`, `27` `KEEP_GT`, `51` `REJECT`) và kiểm định độc lập **0% rò rỉ** (chuỗi NFC/ASCII, wildcard `?`, `SHA256`, `dHash 8×8 ≤ 6`) với toàn bộ `12.679` ảnh của `archive8` (`10.763` ảnh `train+val+test`), `ai-hard-find`/`confirmed55` (`300`), `val-hard` (`249`), `val-street` (`113`), `v3 valid+test` (`654`) và `synthetic-stress` (`600`).
  - `ocr_eval_pack_20261118.zip` (`21.705.383` bytes, `SHA256 = 2e861190f5dfb0121c86f7fcb30052fe7daad4ee4fcc45fa7e2fca4c7c880279`): gói chẩn đoán chỉ-đọc sau train gồm `synthetic_stress_600` (`600`), `confirmed55` (`55`: `32` full GT + `23` có `?`), và `v3_valid_deleak` (`221` ảnh `v3 valid` lọc trùng `archive8`).
- **Notebook Colab A100 & kiểm thử (CHƯA chạy trên Colab, chưa train):**
  - `scripts/build_ocr_hard_finetune_notebook.py` sinh `notebooks/colab_ocr_hard_finetune_20261118.ipynb` (`42` cells, `SHA256 = 25c704d2dacac9516f5ee2d0b4167622ad143acea32a75a240e058e77978ed57`): định nghĩa đủ `T0..T4` (nhánh chính `T4` = `archive8` `5.211` + `extra_train` `939` + `3D warp` + `lowres_downscale` `16–48 px`, `LOWRES_P = 0.35`); mặc định an toàn `RUN_ARMS = ("T1", "T4")`, `RUN_SETUP = False`, `RUN_TRAIN = False`, `TEST_LOCKED = True` (`unlock_test_split = False`), `RepackConfig()` mặc định tương thích `D:\app`, stage `.zip` xuống SSD local `/content/work/<RUN_ID>/`, cổng chọn `best.pt` chỉ xét `archive8` `val_real` (`exact ≥ 523`, `edit ≤ 333`) + `val_tilt` (`edit < F`) tách biệt hoàn toàn khỏi `eval_pack`.
  - Kiểm thử tự động: `python -B -m pytest tests/test_ocr_hard_finetune_20261118.py tests/test_ocr_tilt3d_augment.py` → **`15 passed`**. Tài liệu bàn giao & hướng dẫn: `docs/ban-giao-finetune-ocr-2026-11-18.md`, `docs/huong-dan-chay-colab-finetune-ocr-2026-11-18.md`. **Chưa chạy Colab, chưa có số đo huấn luyện `T4`.**

## OCR-HARD-FT-20261118-001 (Colab L4, đo được: T1 vs T4 đa seed 20261006/20261007/20261008 + chẩn đoán `eval_pack`)

- **Nguồn bằng chứng & phạm vi lưu trữ:**
  - Người dùng gửi notebook đã chạy xong toàn bộ Mục 1–20; đã lưu bản sao nguyên vẹn tại [colab_ocr_hard_finetune_20261118.ipynb](../artifacts/colab-experiments/OCR-HARD-FT-20261118-001/colab_ocr_hard_finetune_20261118.ipynb) (`4.102.866` bytes, `42` cells, `0` output lỗi, `SHA256 = bdb465f94a64b04301a7b0c0b77d919e530efdf734d0cc6c6a4e7f897ee53300` khớp 100% tệp gốc). Ngày ghi nhận: `18/11/2026` (Asia/Saigon; notebook không in mốc giờ thực tế).
  - Các tệp CSV/JSON và 4 hình PNG trong `artifacts/colab-experiments/OCR-HARD-FT-20261118-001/` là dữ liệu dẫn xuất (`derivative`) trích từ `stdout`/`display_data` của `.ipynb` bằng `scripts/extract_ocr_hard_ft_colab_20261118.py` (không thực thi lại mã). Các tệp trọng số `.pt` (`best.pt`, `<arm>/best_tilt_candidate.pt`, `<arm>/best_eligible.pt`, `<arm>/last.pt`) và `summary.json` gốc đã xuất và kiểm khớp hash trên Google Drive (`/content/drive/MyDrive/TLCN-KLTN/artifacts/OCR-HARD-FT-20261118-001`, Mục 18); **chưa tải tệp `.pt` của `T4` về ổ đĩa cục bộ và chưa nạp vào `D:\app`**.
- **Môi trường, dữ liệu & tài nguyên đo được:**
  - GPU `NVIDIA L4`, Python `3.12.13`, PyTorch `2.11.0+cu128`, OpenCV `4.13.0`, `scikit-learn = True`; PARSeq commit `1902db043c02`, bảng 34 ký tự NFC (`Đ ≠ D`), `RepackConfig()` mặc định.
  - Khởi tạo từ `F` (`SHA256 = 6ac518eca2…d6ea`, tái lập đúng mốc `val_real` `523/646` edit `333` CER `6,338%` và `val_tilt` tổng hợp `192/646` edit `1.921` CER `36,563%`).
  - Dữ liệu: `ocr_train_validation.zip` (`SHA256 = 9c90890c…c77d`, manifest `6d9527ad…f2d7`: `5.211` train thật / `646` validation / `0` test; `TEST_LOCKED = True`, không đụng tập test khóa `654` crop) + `ocr_extra_train_clean_20261118.zip` (`SHA256 = e07248bf…d9a8`: `939` ảnh = `851` `v3_deleak` + `88` `ai_collected_clean`; `26` `nguoi_xac_nhan_dung` / `913` `chua_kiem_thu_cong`; `0` ảnh `maitam`; cổng chống rò rỉ lúc chạy xác nhận `val_real ∩ extra_train = 0` trên NFC, ASCII và `SHA256`) + `ocr_eval_pack_20261118.zip` (`SHA256 = 2e861190…0279`: `600` synthetic + `55` confirmed55 + `221` `v3_valid_deleak`, chỉ đọc sau huấn luyện).
  - Siêu tham số & tài nguyên: `RUN_ARMS = ('T1', 'T4')`, `SEED = 20261006`, `EXTRA_SEEDS = (20261007, 20261008)`, `8` epoch/lượt (`48` epoch tổng), batch `32`, AdamW `lr = 2e-5`, `wd = 0,01`, `NUM_WORKERS = 0`. Smoke `T4` (`6.150` mẫu): `loss = 1,6423`, `grad_norm = 14,6084`. Pilot 100 step (`T4`): `0,2080 s/step` (`data_wait = 54,33%`), VRAM đỉnh **`1,36 GB`** (`1,3566 GB`). Thời gian thực tế: `T1` `34 s/epoch` (`163` step), `T4` `40–48 s/epoch` (`193` step, `1.728–1.846` mẫu `lowres`/epoch); tổng `48` epoch = **`1.852 s` (`30,87` phút)**.
- **Kết quả huấn luyện đa seed & cổng chọn `best.pt` (`val_real` đúng/edit | `val_tilt` tổng hợp đúng/edit):**
  - **Tại epoch 8 cố định (Mục 15 & Mục 19):**
    * `T1`: seed `20261006` `530/319 | 230/1674`; seed `20261007` `535/320 | 233/1664`; seed `20261008` `530/320 | 230/1676` → `val_real` TB `531,7` đúng, edit **`319,7 ± 0,58` `[319..320]`**; `val_tilt` edit TB **`1.671,3 ± 6,43` `[1.664..1.676]`**.
    * **`T4`**: seed `20261006` `530/310 | 232/1620`; seed `20261007` `531/311 | 237/1633`; seed `20261008` `533/311 | 232/1622` → `val_real` TB `531,3` đúng, edit **`310,7 ± 0,58` `[310..311]`**; `val_tilt` edit TB **`1.625,0 ± 7,00` `[1.620..1.633]`**.
  - **Tại cổng chọn checkpoint (Mục 16, chỉ xét `val_real` + `val_tilt` của seed chính):** ở cả 6 lượt, `best_tilt_candidate.pt` và `best_eligible.pt` trùng nhau (`T1`: ep6 `530/318 | 231/1664`, s007 ep7 `535/321 | 233/1663`, s008 ep7 `530/321 | 231/1674`; `T4`: cả 3 seed đều đạt đỉnh ở ep8). Quyết định tự động: `best_pt_created`, chọn **`T4/best_tilt_candidate.pt`** (seed `20261006`, epoch `8`: `val_real 530/646, edit 310, CER 5,900%`; `val_tilt 232/646, edit 1.620, CER 30,834%`).
  - **Theo chiều rộng `< 45 px` trên `val_real` & ensemble softmax (Mục 20):** edit `< 45 px` (`298` ảnh): `F` `259` → `T1` `[248..250]` → **`T4` `[240..244]`** (`T4` s006: `240`). Gộp ensemble trung bình softmax cả 6 model (`T1+T4` × 3 seed) cho `531/646`, edit `333`, edit `< 45 px` `264` (kém mọi model đơn, xác nhận lại kết luận `OCR-ENSEMBLE-A1`).
- **Kết quả chẩn đoán chỉ-đọc trên `eval_pack` (Mục 17 — độc lập, không tham gia chọn `best.pt`):**
  - `synthetic_stress_600` (`600` ảnh, `5.220` ký tự): `F` `478/600` (`79,67%`, edit `234`, CER `4,48%`) | `T1` 3 seed **`[498..499]/600`** (`83,00%–83,17%`, edit **`[190..194]`**, CER `3,64%–3,72%`) | **`T4` 3 seed `[507..508]/600` (`84,50%–84,67%`, edit `[178..183]`, CER `3,41%–3,51%`; `selected/best`: `508/600`, edit `178`, CER `3,41%`)**. Theo tầng (`selected/best` vs `F`): `00_clean_ref` `92%` vs `92%` (edit `15` vs `17`); `01_small_36px` **`86%` vs `79%`** (cả 3 seed `T4` đều `86/100`, edit `25–26` vs `37`); `02_small_28px` **`72%` vs `68%`** (`[72..73]` vs `T1` `[69..70]`, edit `49–50` vs `66`); `03_tilt_25deg` **`77%` vs `59%`** (`[76..77]` vs `T1` `[73..74]`, edit `52–58` vs `78`); `04_blur_lowlight` `90%` vs `89%` (edit `17` vs `19`); `05_weather_dirt` `91%` vs `91%` (edit `18` vs `17`).
  - `confirmed55` (`55` ảnh đường phố người xác nhận): trên `full_32_cer` (`32` ảnh đủ nhãn, `271` ký tự), `F` `12/32` edit `61` (`22,51%`) | `T1` `[12..13]/32` edit `[54..54]` (`19,93%`) | **`T4` `[13..13]/32` edit `[50..52]` (`18,45%–19,19%`; `selected/best`: `13/32`, edit `50`, CER `18,45%`)**. Trên `all_55_wildcard` (gộp `23` ảnh có `?`): `F` `17/55`, `T1` `[17..18]/55`, `T4` `[17..18]/55` (`selected/best`: `18/55` — chồng lấn hoàn toàn với `T1` do trần thông tin vật lý ở crop video nén cực nhỏ).
  - `v3_valid_deleak` (`221` ảnh `v3 valid` lọc trùng `archive8`): `F` `204/221` (`92,31%`, edit `25`, CER `1,31%`), `T1` `[204..205]/221` (edit `24–25`), `T4` `205/221` (`92,76%`, edit `22–24`, CER `1,15%–1,25%`); nhóm `has_eth=1` (`Đ`) giữ nguyên `22/24` (`91,67%`, edit `2`) ở mọi mô hình.
- **Lưu ý về bảng quét đa phiên ở Mục 19 (`seed_stability`) & dọn cảnh báo AMP sau chạy:**
  - Mục 19 quét toàn bộ thư mục Drive thu được `17` dòng epoch `8` gồm `6` lượt của `OCR-HARD-FT-20261118-001` và `11` lượt của các run `OCR-TILT3D-*` trước đó (trong đó có `OCR-TILT3D-20261115-T3-001` gồm `3` seed `T1` + `3` seed `T3` đã ghi nhận ngày `15/11`). Cần lưu ý: (1) thống kê gộp `T1 (n=8)` trong Mục 19 tính cả các lần chạy lặp lại cùng seed `20261006`/`20261007` ở nhiều phiên khác nhau (xét riêng 3 seed cùng phiên `18/11` là `[319..320]` edit; xét cả 8 lượt là `[316..322]` edit — khoảng `[310..311]` của `T4` vẫn tách biệt không chồng lấn với cả hai cách tính và với `T3` `[316..322]`); (2) nhánh `T3` dùng gói `207` ảnh cũ chứa `94` ảnh `maitam` chưa rõ giấy phép nên chỉ giữ để đối chiếu nhân tố kỹ thuật nội bộ, không dùng làm mô hình báo cáo.
  - Phiên Colab phát sinh `17.302` dòng `FutureWarning` `stderr` từ `torch.cuda.amp.GradScaler`/`autocast` trên PyTorch `2.11` (và `1` `UserWarning` in scalar từ tensor có `requires_grad` ở Smoke; không ảnh hưởng kết quả số). Sau khi lưu trữ nguyên bản `.ipynb` đã chạy, `scripts/build_ocr_hard_finetune_notebook.py` đã được cập nhật sang `torch.amp.GradScaler('cuda', ...)` / `torch.amp.autocast('cuda', ...)` (có fallback `torch 2.2.1`) + `.detach().item()`, dựng lại `notebooks/colab_ocr_hard_finetune_20261118.ipynb` (`SHA256 = 2f64d695ca7f690dc2517834eadb3ad836426bc9a59d2dde4cbdfc6e28050f48`, `15/15 pytest PASS`, `5/5 .venv-ocr PASS`). Báo cáo phân tích chi tiết phục vụ Chương 4: [ket-qua-colab-ocr-hard-ft-2026-11-18.md](ket-qua-colab-ocr-hard-ft-2026-11-18.md).

## OCR-T4-LOAD-CHECK-20261118 (kiểm nạp checkpoint, không phải đánh giá)
- File: `D:\app\models\ocr\best.pt`, 24.237.597 byte, SHA256 `873e62dbbcA1945E9AF1DE1D2341A0C887578778318ED4B9AF17A5CFDE3D40ED` (chữ thường khi so sánh), run_id `OCR-HARD-FT-20261118-001`, arm T4, epoch 8, parent = F (`6ac518ec…`).
- Môi trường: dùng lại `D:\app\.venv-ocr` (Python 3.11.9, torch 2.2.1+cpu, timm 0.9.16); không cài thêm gói nào.
- Kết quả: `validate_checkpoint` + `build_parseq_model().load_state_dict(strict=True)` thành công, `weights_only=True` nạp được. Chưa chạy suy luận/đánh giá.
- Số trong checkpoint (tự ghi lúc train, chưa kiểm lại ở máy này): val_real 530/646 (82,04%), CER 5,90%; val_tilt 232/646 (35,91%), CER 30,83%.
- Lưu ý: app (`config.py`, `OCR_TRUSTED_REPACK_CHECKPOINTS`) chỉ tin SHA của M2 và F nên sẽ từ chối file này (`OCR_M2_CHECKPOINT_HASH_DRIFT`); chưa sửa app.

## OCR-T4-VALREAL-EVAL-20261118 (đo trên validation, chỉ suy luận, không dùng test)
- Script: `scripts/val_real_t4_eval.py` (venv `D:\app\.venv-ocr`); đầu ra `artifacts/val-real-t4-20261118/{results.json,val_real_predictions.csv}`. Checkpoint nạp trực tiếp từ state_dict, không sửa app. Dữ liệu: val_real 646 crop archive8 / 5.254 ký tự; cùng repack config và inference config (AR, refine 1).
- Checkpoint: F `6ac518ec…` (bản trong Downloads), T1 `8ae9c3ff…`, T3 `e1168326…`, T4 `873e62db…` (parent F, run OCR-HARD-FT-20261118-001).
- Kết quả (validation): F 523 đúng (80,96%) CER 6,34% · T1 530 (82,04%) CER 6,07% · T3 529 (81,89%) CER 6,17% · T4 530 (82,04%) CER 5,90%.
- McNemar chính xác hai phía: T4 vs F 15/8, p = 0,21; T4 vs T1 6/6, p = 1,0; T4 vs T3 5/4, p = 1,0. Chưa có ý nghĩa thống kê.
- Theo độ rộng crop: <30 px: F 32/91, T4 33/91 (nhóm khó nhất, gần như không đổi). Các nhóm còn lại chênh ≤ 4 ảnh.
- F tái hiện đúng số cũ (523, CER 6,34%); T4 khớp val_metrics ghi trong checkpoint (530, CER 5,90%).
- Chưa chạy: tập test (khóa), val_tilt, ảnh hard-find. App chưa nhận T4 (whitelist SHA).

## OCR-T4-APP-WHITELIST-20261118
- Theo yêu cầu, thêm `OCR_T4_CHECKPOINT_SHA256` (`873e62db…`) vào `OCR_TRUSTED_REPACK_CHECKPOINTS` trong `D:\app\config.py` (F và M2 vẫn giữ). `models/ocr/best.pt` hiện là T4; F gốc còn ở `Downloads\model detection best\best (ocr-03-focused-20261103).pt` (SHA `6ac518ec…`).
- Kiểm: SHA file khớp hằng số; `inspect_checkpoint_state` nạp được (epoch 8, 175 tensor). Chưa mở app, chưa chạy pytest (venv OCR không có pytest). README/`MODEL_STATUS.json` của app chưa cập nhật.

## APP-PROFILE-VNLP-VAL-E2E-20261126 (đo app theo profile, validation, chỉ suy luận)
- Lý do: người dùng thấy profile "Chính xác · 1280" của app đọc sai nhiều hơn 640/960.
- Script: `scripts/benchmark_app_profiles_vnlp_val_e2e.py` (chạy bằng `D:\app\.venv-detection`, gọi đúng `detection_worker` + `ocr_worker` của app qua `WorkerClient`, CPU; không ghi gì vào `D:\app`). Đầu ra: `artifacts/app-profile-vnlp-val-e2e-20261126-v001/summary-20261126T150548Z.json`, `per-plate-20261126T150548Z.csv` (lượt smoke 20 ảnh: `…T145510Z`, chỉ là smoke).
- Dữ liệu: 600 ảnh lấy ngẫu nhiên (seed 20261126) từ split **validation** VNLP (`master_split.csv`, partition=validation); không dùng test. Kích thước: 501 ảnh 640×480, 70 ảnh 640×352, 28 ảnh 640×360, 1 ảnh 480×640. Chuỗi đúng = `normalized_plate` (nhãn nguồn, `structure_valid_unverified`); khung đúng = nhãn YOLO. conf 0,25, NMS 0,7, khớp IoU ≥ 0,5. Model: detector D6 (`models/detection/best.pt`, SHA `cdc80f9f…`), OCR T4 (`873e62db…`).
- Kết quả (validation, 600 biển):
  | Profile | Recall | Precision | Khung thừa/ảnh | IoU TB | Đọc đúng cả chuỗi | CER TB | ms/ảnh (detector) |
  |---|---|---|---|---|---|---|---|
  | 640 | 100% | 97,9% | 0,02 | 0,903 | 582/600 (97,0%) | 0,56% | 79 |
  | 960 | 99,8% | 84,4% | 0,19 | 0,870 | 512/600 (85,3%) | 2,94% | 158 |
  | 1280 | 94,7% | 60,9% | 0,61 | 0,795 | 343/600 (57,2%) | 14,53% | 257 |
- Theo bố cục (đúng/tổng): một hàng 640 316/322 · 960 247/322 · 1280 **83/322**; hai hàng 175/180 ở cả ba; xe máy 91 · 90 · 85 /98. Ảnh có >1 khung: một hàng 1280 là 214/322 (640 chỉ 1/322).
- Cặp lệch: 640 đúng mà 1280 sai 245 biển, ngược lại 6 biển. 640 đúng mà 960 sai 75, ngược lại 5.
- Nguyên nhân (đọc code + soi ca lỗi): `letterbox` của app dùng `scaleup=True`, nên ảnh 640×480 bị **phóng to gấp 2** khi chọn 1280. Biển một hàng vốn rộng 300–520 px thành 600–1.000 px, vượt cỡ biển model thấy khi train ở 640 → detector **tách một biển thành 2 khung**, crop chỉ còn nửa biển (vd. `36A16150` → đọc `16150`). Profile 1280 chỉ có lợi khi ảnh nguồn lớn và biển nhỏ (đo 15/11 trên 162 ảnh đường phố 1920×1080: 1280 P 0,67/R 0,70 so với 640 P 0,42/R 0,35).
- Hạn chế: chỉ đo ảnh miền đăng kiểm (≤640 px); nhãn chuỗi là nhãn nguồn chưa duyệt; một lượt, một seed mẫu. Chưa sửa app.

## APP-NOUPSCALE-FIX-20261126 (sửa app theo yêu cầu + đo lại, validation)
- Sửa `D:\app\workers\detection_views.py` (bản cũ: `detection_views.py.bak-20261126`): thêm `whole_input_size()` — kích thước profile chỉ là **trần**: `input = max(640, min(profile, cạnh dài ảnh làm tròn lên bội 32))`. Ảnh ≤640 px luôn chạy ở 640; ảnh 1920×1080 vẫn 960/1280 như cũ; ảnh 900×600 với 1280 → 928. Tile 640 và profile 640 không đổi. Thêm test `test_whole_view_never_upscales_beyond_source` (8 trường hợp) vào `D:\app\tests\test_detection_views.py`.
- Test app: `test_detection_views.py` + `test_pipeline_service.py` + `test_native_detection_checkpoint.py` → **38 passed** (venv detection, mượn pytest 9.1.1 của Python hệ thống qua `sys.path.append`, `--basetemp` ở scratchpad; không cài gói).
- Đo lại VNLP validation (cùng 600 ảnh, seed 20261126; `artifacts/app-profile-vnlp-val-e2e-20261126-v002/summary-20261126T151444Z.json`): cả 640/960/1280 giờ **giống hệt** nhau vì ảnh ≤640 px: recall 100%, precision 97,9%, đọc đúng 582/600 (97,0%), CER 0,56%, ~66 ms/ảnh. Trước sửa 1280: 343/600 (57,2%), 960: 512/600.
- Đo lại 162 ảnh đường phố 1920×1080 (`artifacts/street-eval-results/m1-app-noupscale-profiles-20261126T151612Z.json`, nhãn phần lớn chưa kiểm thủ công): TP/FP/FN **trùng khớp** lượt 15/11 ở cả ba profile (640 P 0,4228/R 0,3490 · 960 P 0,5954/R 0,5706 · 1280 P 0,6711/R 0,7008) → sửa không làm mất lợi ích 1280 ở ảnh lớn. Chỉ latency đổi do tải máy.
- Lưu ý: app đang chạy phải khởi động lại (hoặc nạp lại worker) mới nhận code mới. README/`MODEL_STATUS.json` của app chưa cập nhật.

## APP-REMOVE-1280-20261126 (sửa app theo yêu cầu)
- Người dùng chạy app với ảnh chụp màn hình đường phố mưa 1764×985 (`D:\app\outputs\20261126-221841-d802ad5c`), profile 1280 → 0 biển. Ảnh này lớn hơn 1280 nên bị thu nhỏ, không liên quan tới lỗi phóng to đã sửa.
- Chạy lại đúng ảnh đó bằng `DetectionWorker` (CPU, một ảnh, không có nhãn → chỉ là quan sát): 640 và tiled640 ra 3 khung ở conf 0,25 (0,68 / 0,35 / 0,31), ra 6 khung ở conf 0,1; **960 và 1280 ra 0 khung kể cả conf 0,1**. Có thể do ảnh mờ (frame video phóng to) nên càng giữ nhiều pixel càng kém; chưa kiểm thêm.
- Sửa: bỏ lựa chọn "Chính xác · 1280" khỏi `D:\app\app.py` (selectbox); `app_config.json` đổi `inference_profile` mặc định `standard1280` → `standard640`. Bản cũ: `app.py.bak-20261126`, `app_config.json.bak-20261126`. Worker vẫn hiểu `standard1280` (cho script benchmark); nhãn hiển thị cũ giữ để đọc kết quả cũ.
- Test: `test_ui.py` + `test_detection_views.py` + `test_pipeline_service.py` + `test_native_detection_checkpoint.py` → 41 passed.
- Lưu ý: trên 162 ảnh đường phố 1920×1080 (nhãn phần lớn chưa kiểm), 1280 từng cho P/R cao nhất (0,67/0,70) và 640 thấp nhất (0,42/0,35) → bỏ 1280 đánh đổi recall ở ảnh đường phố lớn. Chương 3/4 và README app đang ghi profile 1280 cần cập nhật.

## APP-SCALE-PROBE-20261126 (vì sao 960/1280 ra 0 biển ở ảnh mưa 1764×985; một ảnh, không nhãn → chỉ quan sát)
- Script: `scripts/probe_app_scale_single_image_20261126.py` (venv detection, gọi thẳng model D6 của app, CPU). Ảnh: `D:\app\outputs\20261126-221841-d802ad5c\image-001\source-rgb.npy`. Mốc: biển xe máy phía trước, khung [212,787,331,860] (rộng 119 px ở ảnh gốc).
- A. Quét cỡ input (conf cao nhất ứng với biển này): 512 → 0,67 · 640 → 0,68 · 768 → 0,73 · 832 → 0 · 896 → 0,05 · 960 → 0,03 · 1088 → 0 · 1280 → 0. Conf cao nhất trên toàn ảnh: ≥ 0,62 từ 512 đến 768, 0,25 ở 896, ≤ 0,05 từ 960 trở lên.
- B/C. Làm mờ (thu về 640 rồi phóng lại) hoặc làm nét (unsharp) đều **không** cứu được 960/1280 (≤ 0,05), còn 640 vẫn ~0,65–0,72 → không phải do độ nét.
- E. Giữ input 640, đổi cửa sổ cắt quanh biển (chỉ đổi cỡ biển): biển rộng 43 px → 0,68 · 64 px → 0,04 · 77 px → 0,02 · 95 px → 0,70 · 119 px → 0,21 · 152 px → 0,00 · 190 px → 0,01. F. Input 960 nhưng thu ảnh trước để biển còn ~35 px → 0,76. ⇒ Yếu tố quyết định là **cỡ biển tính theo pixel**, không phải cỡ input hay mã app; phản hồi theo cỡ không đơn điệu.
- Phân bố bề rộng biển (quy về 640) trong tập train `vnlp-bdd-street` (mẫu 3.186 biển): 55–80 px chiếm 19,1%, 100–150 px chiếm 12,0%, >150 px chiếm 50,3% ⇒ cỡ này **không** thiếu trong dữ liệu train; giả thuyết "chưa thấy cỡ này" bị loại.
- Crop phóng to của biển: ký tự nhòe hoàn toàn, không đọc được bằng mắt. Giả thuyết (chưa kiểm): ở cỡ ~43 px model nhận nó như biển xa trong ảnh đường phố (vốn mờ); ở cỡ 60–80 px+ biển trong dữ liệu train (chủ yếu VNLP) đều nét, có ký tự rõ, nên một khối trắng không ký tự bị chấm thấp. Dù phát hiện được, OCR cũng khó đọc được biển này.

## APP-CHECK-SCREENSHOT-20261127 (kiểm ca người dùng báo lỗi; một ảnh, không nhãn)
- Run app `D:\app\outputs\20261127-093432-ab5564d9` (profile 960, ảnh `Screenshot 2026-10-13 152809.png`, 846×580). Ảnh nguồn `original.png` là **ảnh chụp màn hình kết quả app cũ**: đã có sẵn khung xanh + chữ (`0.67 · 79M105951`, `0.48 · 53HC00000`, `0.26 · 56005…`) và chữ "Kết quả" ở đáy → khung trong panel "ảnh gốc" không phải do app vẽ thêm.
- Chạy lại detector trên chính ảnh đó: input 640 → 2 khung (0,76; 0,71), 864 (cách mới, 960 bị giới hạn theo cạnh 846) → cùng 2 khung (0,78; 0,75), 960 (cách cũ) → cùng 2 khung (0,84; 0,81). Bản sửa không làm mất biển nào ở ảnh này.

## APP-VIDEO-TRIAL-20261127 (thử pipeline app trên video; không nhãn → chỉ quan sát)
- App hiện chỉ nhận ảnh (`st.file_uploader` JPG/PNG/WebP), không có xử lý video. Thử bằng script `scripts/app_video_trial.py` (venv detection; gọi `detection_worker` + `ocr_worker` của app qua `WorkerClient`, CPU; lấy mẫu 5 fps; xuất MP4 có khung + CSV + tóm tắt chuỗi). Không sửa app. Đầu ra: `artifacts/app-video-trial-20261127-v001/`. Model: D6 + T4, profile standard960, conf 0,25.
- Video 1 (đêm, dashcam): `yt_cfvnS93bHt0_seg1_000043-000235.mp4` giây 10–30 → 100 frame, 69 khung, 52 chuỗi khác nhau; nhiều chuỗi kiểu `…HC0000`, `…LD0000` (dấu hiệu OCR đoán khuôn khi crop không đọc được); bề rộng biển trung vị 43 px, 25% < 40 px. Detector ~102 ms/frame, OCR ~116 ms/frame có biển.
- Video 2 (ngày): `yt_WKnwbsPpCOo_seg1_000004-000248.mp4` giây 40–60 → 100 frame, 86 khung, 60 chuỗi; bề rộng trung vị 73 px. `51C09505` đọc giống nhau ở 22 frame (OCR score tới 0,9998), xuất hiện thêm biến thể `61C09505` (3 frame); `52H71664` (3), `54T22460` (2). Xem crop phóng to bằng mắt (Claude, chưa kiểm thủ công): `51C09505` khớp chữ trên biển; hai biển kia khớp gần đúng, ký tự mờ. Phần lớn 60 chuỗi còn lại chỉ xuất hiện 1 frame, conf thấp → nhiễu.
- Nhận xét: chạy từng frame độc lập cho rất nhiều chuỗi rác; cần theo dõi biển qua các frame (tracking) + bỏ phiếu theo đa số/điểm OCR + ngưỡng số frame tối thiểu mới ra kết quả dùng được. Đề xuất, chưa làm.

## LIVE-PLATE-TRACK-VOTE-20261127 (đọc biển trực tiếp từ camera/video: tracking + bỏ phiếu; không nhãn → chỉ quan sát)
- Mục đích: thử khả năng đọc biển trực tiếp từ camera bằng model hiện có (D6 + T4), không train lại, không sửa `D:\app`, không cài package.
- Script mới: `scripts/live_camera_plate.py` (nguồn: webcam số / RTSP / HTTP / file video; gọi `detection_worker` + `ocr_worker` của app; camera dùng luồng đọc frame mới nhất; `--realtime` với file = bỏ frame theo thời gian xử lý thật; `--show` mới mở cửa sổ OpenCV) và `scripts/plate_track_vote.py` (thư viện chuẩn: nối khung theo IoU / khoảng cách tâm ≤2,5 bề rộng và tỉ lệ kích thước ≤1,8; bỏ phiếu từng vị trí ký tự có trọng số điểm OCR; chốt khi ≥3 lần đọc với crop ≥30 px, đồng thuận ≥0,5 và chuỗi chốt đọc y hệt ≥2 lần; track đã ổn định thì bỏ qua OCR). Test: `tests/test_plate_track_vote.py` 9/9 pass (Python hệ thống).
- Dữ liệu: 2 đoạn video 20 s đã dùng ở `APP-VIDEO-TRIAL-20261127` (`D:\TLCN\street-eval-20261106-v001\videos`, chỉ đọc). CPU.
- v001 (nối khung ≤1,0 bề rộng, chưa có điều kiện "y hệt ≥2 lần"): ngày → chỉ chốt `51C09505`; đêm → chốt nhầm `29T8085` (crop gần như trắng, 4 lần đọc khác nhau). Đã sửa thành v002.
- v002, `artifacts/live-plate-20261127-v002/` (MP4 có khung, `*-plates.csv`, `*-summary.json`, crop tốt nhất mỗi biển):
  | Video | Chế độ | frame xử lý | fps xử lý | Biển chốt | So với chạy từng frame (APP-VIDEO-TRIAL) |
  |---|---|---|---|---|---|
  | Ngày (WKnwbsPpCOo, s40) | 5 fps, standard960 | 100 | 3,28 | `51C09505` (24 lần đọc, đồng thuận 0,80), `52H71664` (12 lần, 0,56; 10 chuỗi khác nhau) | 60 chuỗi → 2 |
  | Ngày | realtime, standard640 | 53 | 2,81 | `51C09505` (9 lần, 0,78) | — |
  | Đêm (cfvnS93bHt0, s10) | 5 fps, standard960 | 100 | 3,04 | không chốt biển nào | 52 chuỗi → 0 |
  | Đêm | realtime, standard640 | 38 | 1,94 | không chốt biển nào | — |
- Kiểm crop bằng mắt (Claude, chưa kiểm thủ công): `51C09505` khớp rõ; `52H71664` khớp gần đúng, ký tự mờ. `54T22460` (2 frame ở lượt cũ) không đủ 3 lần đọc nên không chốt. Không có nhãn video → không tính được precision/recall; chỉ là quan sát.
- Nhận xét: tracking + bỏ phiếu loại gần hết chuỗi rác; ban đêm từ chối thay vì đoán bừa. Chế độ realtime trên file chậm hơn (1,9–2,8 fps) một phần do nhảy frame (`cap.set`) trong file; với camera thật dùng luồng đọc nên không có chi phí này — chưa đo trên camera thật. Ở 640 realtime, OCR mỗi lần gọi ~190–300 ms (nhiều crop/frame ở video đêm).
- Chưa làm: chạy với camera thật (cần người dùng chọn nguồn và đồng ý mở cửa sổ); đưa vào app.


## PKG-APP-SYNC-640-20261201 (đồng bộ app trong gói nộp `D:\TLCN-Sang` sang bản 640; không train, không chạy test khóa)
- Lý do: kiểm gói nộp 01/12/2026 thấy `D:\TLCN-Sang\01_app_demo` là bản trước 26/11 (mặc định `standard1280`, còn lựa chọn "Chính xác · 1280", chưa có `whole_input_size`), lệch với `D:\app` sau APP-NOUPSCALE-FIX / APP-REMOVE-1280-20261126.
- Việc đã làm (theo yêu cầu người dùng): chép từ `D:\app` (chỉ đọc) sang gói, đổi CRLF → LF cho khớp gói: `app.py`, `workers/detection_views.py`, `tests/test_detection_views.py` (sau khi chép, `diff --strip-trailing-cr` = giống hệt `D:\app`). Giữ `config.py` của gói (tự tìm `../02_models`, khác `D:\app` có chủ đích). `app_config.json` của gói chỉ đổi `inference_profile` `standard1280` → `standard640` (giữ đường dẫn `../02_models/`). Sửa câu nói 1280 trong `README.md`, `DANH_MUC_DONG_GOP.md`, `01_app_demo/README.md` của gói.
- Bản cũ sao lưu: `artifacts/pkg-app-sync-640-20261201-v001/backup-truoc-sync/`.
- Kiểm SHA256 6 trọng số trong `D:\TLCN-Sang\02_models` khớp bảng `02_models/README.md` (D6 `cdc80f9f…`, D3 `0ddd9fb2…`, D5 `7e861ab3…`, T4 `873e62db…`, F `6ac518ec…`, M2 `4a0126a3…`). Gói OCR bổ sung `ocr_extra_train_clean_20261118.zip` (943 mục) không có tệp tên `maitam`.
- Test app trong gói (CPU, mượn pytest 9.1.1 của `D:\app\.venv-ui` qua `PYTHONPATH`, `--basetemp` ở scratchpad; không cài gói): `.venv-detection` chạy `test_detection_views.py` + `test_native_detection_checkpoint.py` → **32 passed**; `.venv-ocr` chạy các test còn lại → **45 passed**. Tổng 77 passed. Lượt đầu ở `.venv-ocr` báo 13 error do `PermissionError` thư mục tạm mặc định của pytest (`pytest-of-PC`), không phải lỗi mã; chạy lại với `--basetemp` thì qua hết.
- Chưa làm: chưa thử `setup_cpu.cmd` trên máy sạch; không mở app.


## DEIM-NOTEBOOK-20261202 (soạn notebook DEIM-D-FINE-N trên dữ liệu D6; ĐỀ XUẤT, chưa chạy Colab, chưa train)
- Lý do: D6 = YOLO11n Ultralytics (AGPL-3.0 phủ cả trọng số) → không dùng được trong sản phẩm ParkingSystem bán đóng mã khi chưa mua Enterprise. Ứng viên thay: DEIM-D-FINE-N (Apache-2.0, 4M tham số, 7 GFLOPs theo README repo; độ trễ README đo GPU, **chưa đo CPU**).
- File: `notebooks/train_deim_dfine_n_plate.ipynb` (+ bản upload `D:\TLCN\notebook\train_deim_dfine_n_plate.ipynb`), helper `notebooks/deim_plate/` (`deim_plate_helpers.py`, `deim_plate_torch.py`, `yolo_predict.py`), builder `scripts/build_colab_deim_notebook.py`, test `tests/test_deim_plate_helpers.py`, hướng dẫn `notebooks/README-deim-dfine-n.md`.
- Dữ liệu: đúng ZIP D6 `vnlp_street_20261107_v001_colab.zip` (SHA `89a1dadd…`), ô đường phố ×3 như D6; validation 3.723; nền holdout 109; không có/không đọc test. Mốc so sánh D6 `cdc80f9f…`, chỉ dự đoán trong venv YOLO riêng.
- Kiểm local (chỉ đọc `D:\TLCN\derived\vnlp-bdd-street\20261107-v001`, ghi ra scratchpad): chuyển COCO → train 34.944 mục / 34.000 box / 2.343 mục nền; validation 3.723 ảnh / 3.723 box; nền 109 / 0 box; box train+val duy nhất 35.533 (khớp hợp đồng D6); kích thước 35.870 ảnh khớp `master_split.csv` (0 lệch); `master_split.csv` SHA khớp. pytest 9 passed. Chỉ số trên 3.723 ảnh × 300 dự đoán giả: ~30 s. Mọi cell `ast.parse` OK.
- Chưa kiểm: phần torch/DEIM/ONNX (không có môi trường local, không cài); checkpoint COCO DEIM-N chưa tải, SHA chưa có; thời gian train chưa biết (pilot mục 7 sẽ ước).
- Công thức khởi đầu (chưa tinh chỉnh): batch 32, lr 2e-4/backbone 1e-4, 48 epoch (mosaic/mixup 2–23, aug tới 41), lr_gamma 0,5, AMP+EMA, seed 20261202, DEIM commit `09d35d53`.

## DEIM-NOTEBOOK-KAGGLE-20261202 (thêm bản Kaggle cho notebook DEIM; ĐỀ XUẤT, chưa chạy)
- Lý do: Colab (tài khoản không đăng ký, còn 203,61 compute units) chờ cấp GPU rất lâu. Đã bỏ ghim A100 trong metadata notebook Colab; thêm bản Kaggle.
- File: `notebooks/train_deim_dfine_n_plate_kaggle.ipynb` (+ `D:\TLCN\notebook\`), cùng builder `scripts/build_colab_deim_notebook.py` (chạy không tham số → dựng cả Colab + Kaggle). Helper thêm `find_dataset_root`, `verify_extracted` (Kaggle tự giải nén ZIP → kiểm `checksums.json` SHA `8bf668d7…` + SHA từng file), `find_by_sha`. Train dùng `torchrun --nproc_per_node=số GPU (tối đa 2)`; `TIME_BUDGET_HOURS=11` dừng êm trước giới hạn 12 giờ/phiên của Kaggle; resume bằng output version trước (`RESUME_FROM`); mục đánh giá/ONNX tự bỏ qua khi train chưa `completed`.
- Kiểm local: pytest 12 passed; mọi cell 2 notebook `ast.parse` OK, không có tên chưa định nghĩa theo thứ tự cell (kiểm tĩnh thô); trên dữ liệu thật đã giải nén: kiểm SHA 71.750/71.750 file khớp (70 s), tìm được D6 theo SHA.
- Chưa kiểm: chạy thật trên Kaggle (DEIM/torch/DDP 2 GPU/ultralytics venv), hạn mức GPU tuần của Kaggle.

## DEIM-PILOT-COLAB-20261202-001 (pilot lần 1 trên Colab; LỖI, chưa train)
- Người dùng chạy mục 1→7 notebook `train_deim_dfine_n_plate.ipynb` trên Colab. Nạp checkpoint COCO bằng `-t` chạy được: `missed = decoder.denoising_class_embed.weight`, `unmatched = enc_score_head + 3 dec_score_head` (đúng mong đợi khi đổi 80 lớp → 1 lớp).
- Lỗi: `ValueError: DistributedDataParallel device_ids ... module parameters {device(type='cpu')}` → DEIM exit 1, log `MyDrive/TLCN/runs/deim-dfine-n-plate-d6data-s20261202-v001/pilot/stdout.log`.
- Nguyên nhân (suy từ mã DEIM `engine/solver/_solver.py` + `engine/misc/dist_utils.py`, chưa xem log đầy đủ): tiến trình con không thấy CUDA → model ở CPU; `init_process_group` vẫn thành công (gloo) nên DDP vẫn bọc model với `device_ids=[0]` và báo lỗi. Tức runtime lúc đó **không có GPU**.
- Sửa notebook: `run_deim` kiểm `torch.cuda.is_available()` và báo rõ "Runtime đang KHÔNG có GPU". Dựng lại cả 2 notebook. Không có checkpoint/kết quả nào.

## DEIM-PILOT-KAGGLE-20261202-001 (pilot lần 1 trên Kaggle; LỖI, chưa train)
- Người dùng chạy notebook `train_deim_dfine_n_plate_kaggle.ipynb` trên Kaggle. Trước đó mục 4 lỗi vì chưa Add Input dataset (`/kaggle/input` trống); gắn dataset xong thì qua. Pilot: batch 32, `h.schedule(5, 3, 4)`, seed 20261202, DEIM commit `09d35d53`, dữ liệu D6; Python 3.13, 2 tiến trình (2 GPU).
- Chạy được tới "Start training": Params 3.723.305, 7,1185 GFLOPS (số DEIM tự in với đầu 1 lớp).
- Lỗi: `NotImplementedError` trong DataLoader worker (`torchvision/transforms/v2/_transform.py` → `transform`) → DEIM exit 1. Không có checkpoint/kết quả. Phiên bản torch/torchvision trên Kaggle chưa ghi lại (chờ output mục 2).
- Nguyên nhân: torchvision mới gọi `transform()`/`make_params()`, còn `engine/data/transforms/_transforms.py` của DEIM (đọc đúng commit trên GitHub) chỉ định nghĩa `_transform()`/`_get_params()` ở `PadToSize`, `ConvertBoxes`, `ConvertPILImage`.
- Sửa: helper thêm `patch_deim_transforms` (gắn alias vào cuối file, chạy một lần, không đổi phép tính), mục 3 notebook gọi và ghi SHA file đã vá vào `ENV`; sửa dòng gợi ý P100 trong notebook Kaggle. Dựng lại cả 2 notebook.
- Kiểm local: pytest `tests/test_deim_plate_helpers.py` 14 passed; trên torchvision 0.24.1 CPU (`D:\app\.venv-detection`, bản sao rút gọn của lớp DEIM): trước vá `NotImplementedError`, sau vá chạy ra `Image` float32. **Chưa chạy lại pilot trên Kaggle**; có thể còn lỗi tương thích khác ở bước sau.

## DEIM-PILOT-KAGGLE-20261202-002 (pilot lần 2 trên Kaggle; PASS, chưa train chính)
- Cấu hình: sau khi vá transform bằng cell chèn tay sau mục 3; `torchrun --nproc_per_node=2`, batch 32, AMP, `h.schedule(5, 3, 4)`, 512+ ảnh train / 128+ ảnh validation, seed 20261202, DEIM `09d35d53`, `-t` checkpoint COCO DEIM-N. Dataset Kaggle `tlcn-d6-plate-detection-data-20261107`. Phiên bản torch/torchvision, SHA checkpoint COCO: chưa được gửi lại.
- Nạp checkpoint: missed `decoder.denoising_class_embed.weight`; unmatched `enc_score_head` + 3 `dec_score_head` (đúng mong đợi khi 80 → 1 lớp).
- Kết quả: PASS, 134,5 s; s/it theo epoch 0..4 = 1,1127 / 0,8422 / 1,5154 / 1,3154 / 0,8677; lưu `best_stg1.pth`, `last.pth`; chuyển giai đoạn ở epoch 4 (nạp lại best_stg1) chạy được. `best_stat` coco_eval_bbox 0,027 (epoch 2): chỉ là pilot, **không dùng để đánh giá chất lượng**.
- Ước thời gian train 48 epoch (1.092 iter/epoch, chưa tính validation): 22,1 h theo s/it lớn nhất; 12,3 h theo s/it nhỏ nhất. Pilot chỉ ~17 iter/epoch nên số s/it còn gồm chi phí khởi động; tốc độ thật **chưa đo**.
- Đọc mã `engine/solver/det_solver.py` đúng commit: `last.pth` chỉ lưu ở epoch < 42, bản cuối là sau epoch 41; resume từ đó sẽ vào epoch 42, nạp `best_stg1.pth` rồi chạy lại 6 epoch cuối. Câu cũ "ngắt trong 6 epoch cuối thì không resume được" là quá chặt (mất phần 6 epoch cuối, không mất cả run). **Chưa chạy thử resume.**

## DEIM-NOTEBOOK-A100-20261202 (thêm bản Colab A100; chưa chạy)
- File: `notebooks/train_deim_dfine_n_plate_a100.ipynb` (+ bản upload `D:\TLCN
otebook\`), cùng builder.
- Khác bản batch 32: `BATCH=64`, lr 4e-4 / backbone 2e-4 (tỉ lệ tuyến tính), `warmup_iter=1000` (giữ số epoch warmup), workers tối đa 12, bắt buộc GPU A100, cờ pilot/train/đánh giá/ONNX bật sẵn, pilot ghi `max_mem_mb`; `RUN_ID` `deim-dfine-n-plate-d6data-a100-b64-s20261202-v001`. EMA warmup, lịch epoch, seed, dữ liệu giữ nguyên. Đặt `BATCH=32` → đúng công thức bản Kaggle.
- Kiểm local: pytest 15 passed; 3 notebook `ast.parse` OK; chạy ô cấu hình bản A100 ra đúng các giá trị trên. **Chưa chạy trên Colab**; bộ nhớ và tốc độ batch 64 trên A100 chưa đo.
- Cùng lúc: bản Kaggle (batch 32) đã vào train chính, chưa có dòng epoch nào được gửi lại.

## DEIM-TRAIN-A100-B64-20261202-001 (train chính trên Colab A100; ĐANG CHẠY, số tới epoch 20)
- `RUN_ID` `deim-dfine-n-plate-d6data-a100-b64-s20261202-v001`, notebook `train_deim_dfine_n_plate_a100.ipynb`; 1 GPU, batch 64, lr 4e-4 / backbone 2e-4, warmup 1000 iter, 48 epoch (mosaic/mixup 2–23, aug tới 41), AMP+EMA, workers 12, seed 20261202, DEIM `09d35d53` (đã vá transform), `-t` checkpoint COCO DEIM-N, ZIP D6.
- Nguồn số: log `torchrun` người dùng dán. Thời gian là phần train của epoch (chưa gồm validation). "AP tốt nhất" = `best_stat coco_eval_bbox` DEIM tự tính trên validation 3.723 (COCO AP50-95).

| Epoch | Train | s/it | AP tốt nhất mới |
|---|---|---|---|
| 0 | 8:20 | 0.9175 | 0.7868 |
| 1 | 8:19 | 0.9153 | 0.8013 |
| 2 | 9:49 | 1.0789 | không tăng |
| 3 | 9:50 | 1.0808 | không tăng |
| 4 | 9:51 | 1.0827 | 0.8032 |
| 5 | 9:56 | 1.0917 | không tăng |
| 6 | 9:53 | 1.0876 | 0.8033 |
| 7 | 9:51 | 1.0834 | 0.8043 |
| 8 | 9:57 | 1.0937 | 0.8048 |
| 9 | 9:56 | 1.0932 | 0.8063 |
| 10 | 9:54 | 1.0892 | 0.8076 |
| 11 | 9:57 | 1.0945 | không tăng |
| 12 | 9:50 | 1.0813 | 0.8076 |
| 13 | 9:51 | 1.0839 | 0.8079 |
| 14 | 9:54 | 1.0885 | 0.8084 |
| 15 | 9:54 | 1.0897 | 0.8106 |
| 16 | 9:54 | 1.0894 | 0.8118 |
| 17 | 9:58 | 1.0954 | không tăng |
| 18 | 10:00 | 1.1003 | 0.8119 |
| 19 | 10:03 | 1.1051 | 0.8124 |
| 20 | 10:00 | 1.0998 | 0.8126 |

- Chưa có: kết quả cuối, test (khóa), đánh giá cùng mã với D6 (mục 9–10), độ trễ ONNX, units đã tiêu, `max_mem_mb` của pilot. Chưa so được với D6.

## DEIM-EVAL-A100-20261203-001 (mục 9 trên Colab A100: lỗi tạo venv YOLO)
- Output người dùng dán: DEIM dự đoán xong validation 3.723 ảnh (43,3 s) và 109 ảnh nền (1,2 s) → mục 9 đã qua cổng `status completed` (train xong). Chưa nhận số AP cuối.
- Lỗi: `python3 -m venv --system-site-packages /content/venv-yolo` exit 1 (Python 3.13, `/usr/bin/python3`). Thông báo gốc không có trong phần dán; nguyên nhân khả năng cao là thiếu `ensurepip` — CHƯA xác nhận.
- Sửa trong builder: tạo venv `--without-pip`, cài bằng `pip --python`, kiểm đúng `ultralytics 8.3.241`, xóa venv dở trước khi tạo lại, in stderr khi lỗi. Dựng lại 3 notebook (ast OK), 15 test pass. Chưa chạy trên Colab.
- Phiên đang chạy: đưa người dùng 1 ô vá tạo venv rồi chạy lại mục 9.

## DEIM-EVAL-A100-20261203-002 (kết quả đánh giá DEIM-N so với D6; train ĐÃ XONG)
- `RUN_ID` `deim-dfine-n-plate-d6data-a100-b64-s20261202-v001`. Train: `status completed`, 8,07 giờ (train-status.json, trên A100, batch 64).
- Đánh giá chạy lại ở phiên mới trên **Tesla T4** (nhãn `platform=a100` chỉ là tên biến thể notebook); `RUN_PILOT=False`, `RUN_TRAINING=False`; Python 3.13.16, torch 2.14.1+cu130, torchvision 0.29.1; DEIM `09d35d53`. `pilot` trong run-record rỗng ở phiên này (bản pilot nằm ở `pilot/pilot-report.json` trên Drive).
- Bản sao notebook có output: `artifacts/deim-plate-a100-20261203/` (SHA-256 `e54a7f17285f8a39fc810d1c64973eaf814de5938efdf1460c6e905c1cbd3b76`).
- Validation 3.723 ảnh / 3.723 box, cùng một đoạn mã tính; nền holdout 109 ảnh. Test KHÓA, không đọc.

| Model | AP50 | AP75 | AP50-95 | conf | P | R | F1 | FN | FP/ảnh nền |
|---|---|---|---|---|---|---|---|---|---|
| D6 YOLO11n | 0.9995 | 0.9884 | 0.8278 | 0.25 | 0.9933 | 1.0000 | 0.9967 | 0 | 0.0183 |
| D6 YOLO11n | | | | 0.40 | 0.9957 | 1.0000 | 0.9979 | 0 | 0.0092 |
| D6 YOLO11n | | | | 0.50 | 0.9965 | 1.0000 | 0.9983 | 0 | 0.0092 |
| DEIM-N | 0.9996 | 0.9866 | 0.8196 | 0.25 | 0.9976 | 0.9995 | 0.9985 | 2 | 0.0275 |
| DEIM-N | | | | 0.40 | 0.9989 | 0.9995 | 0.9992 | 2 | 0.0275 |
| DEIM-N | | | | 0.50 | 0.9995 | 0.9995 | 0.9995 | 2 | 0.0275 |

- Theo ảnh (conf 0,25): D6 trúng 3.723, DEIM 3.721; chỉ D6 trúng 2, chỉ DEIM trúng 0; McNemar p = 0,5.
- ONNX CPU Colab (x86_64, 8 nhân, `session.run`, 100 lần, trung vị / p90): DEIM 1 luồng 137,0 / 152,5 ms, 4 luồng 70,6 / 79,2 ms; D6 1 luồng 86,1 / 91,7 ms, 4 luồng 39,8 / 54,1 ms. DEIM đã gồm top-k, D6 chưa gồm NMS. Lệch điểm torch↔ONNX DEIM lớn nhất 1,19e-7 trên 8 ảnh.
- ONNX SHA-256: DEIM `d5a9e262306507783312a7bcfdd0d7c24ab50250e22fd942d6eba4a8049162c5` (opset 17); D6 `5869c7ffaa189e69561894990da7a222362aaa591641fd97c42b59d24362c858`.
- Nhận xét (suy luận): trên validation này DEIM không hơn D6 về AP50-95 (thấp hơn 0,008) và chậm hơn khoảng 1,6–1,8 lần trên CPU Colab; precision cao hơn ở cả 3 ngưỡng. AP50 ~0,9995 ở cả hai nên validation đã bão hòa, chưa đại diện camera bãi xe.
- Chưa có: đánh giá `street-eval`, độ trễ trên máy làn, tích hợp app. Model trong app chưa thay.


## 2026-12-14 — Đối chứng đơn lẻ vs kết hợp đôi một (`M0`, `M1`, `M2`, `F`, `T4`, CPU inference-only)

- **Phạm vi & quy tắc:** Chỉ suy luận trên CPU bằng runtime `D:\app`, không train, không sửa dữ liệu gốc, không đụng tập test đã khóa. Báo cáo đầy đủ: `docs/ket-qua-ket-hop-doi-mot-2026-12-14.md`; artifact: `artifacts/pairwise-model-combination-20261214/`.
- **Thí nghiệm 1 — End-to-End VNLP validation (`600` ảnh `seed=20261126`, `standard640`, `conf=0,25`):** `scripts/exp1_pairwise_e2e_vnlp.py`.
  - `Det_M0`: TP=600, FP=8, FN=0 (det 46,1 ms) → E2E với `OCR_M0`: 564/600 (94,00%, CER 0,0101); `OCR_M2`: 573 (95,50%, CER 0,0073); `OCR_F`: 578 (96,33%, CER 0,0060); `OCR_T4`: 582 (97,00%, CER 0,0054); `Cascade(M2->M0_fb)`: 579 (96,50%, ocr 96,7 ms); `ScoreMax(M2,M0)`: 581 (96,83%, ocr 115,6 ms).
  - `Det_M1`: TP=600, FP=13, FN=0 (det 45,4 ms) → E2E với `OCR_M0`: 557/600 (92,83%, CER 0,0111); `OCR_M2`: 575 (95,83%, CER 0,0073); `OCR_F`: 575 (95,83%, CER 0,0071); `OCR_T4`: 582 (97,00%, CER 0,0056); `Cascade(M2->M0_fb)`: 579 (96,50%, ocr 95,4 ms); `ScoreMax(M2,M0)`: 579 (96,50%, ocr 114,2 ms).
- **Thí nghiệm 2 — Detection đường phố (`162` ảnh / `361` GT của `street-eval-20261106-v001`):** `scripts/exp2_pairwise_det_street.py`.
  - Tại `imgsz=1280`: `Single M0` P=0,4047 R=0,7175 F1=0,5175 (FP=381, 95,5 ms); `Single M1` P=0,6975 R=0,7091 F1=0,7033 (FP=111, 100,6 ms); `Union+NMS` P=0,4215 R=0,7812 F1=0,5476 (FP=387); `WBF w=[0.35,0.65]` P=0,6633 R=0,7202 F1=0,6906 (FP=132); `Consensus` P=0,7918 R=0,6427 F1=0,7095 (FP=61) — các phương án kết hợp đều tốn ~196,1 ms/ảnh.
- **Thí nghiệm 3 — OCR validation (`646` crop `archive8-ocr`):** `scripts/exp3_pairwise_ocr_val.py`.
  - Đơn lẻ: `M0` 514 (79,57%, edit 343, 96,8 ms), `M2` 526 (81,42%, edit 345, 92,5 ms), `F` 523 (80,96%, edit 333, 93,8 ms), `T4` 530 (82,04%, edit 310, 93,5 ms).
  - Đôi một `ScoreMax`: `(M0, M2)` 526 (edit 326, CER 6,20%); `(M0, T4)` 531 (edit 305, CER 5,81%); `(M2, F)` 524; `(M2, T4)` 524; `(F, T4)` 523. Trần lý thuyết `Oracle(M0, T4)` đạt 542/646 (p=0,0005).
  - `Cascade(OCR_T4->OCR_M0 | score<0.90)` gọi `M0` ở 10,2% mẫu (103,4 ms): đạt 532/646 (82,35%, CER 5,79%), W/L = 4/2 (p=0,6875, chưa có ý nghĩa thống kê).
- **Thí nghiệm 4 — Kết hợp thực tiễn (2026-12-14):** `scripts/exp4_practical_combinations.py`, artifact `artifacts/pairwise-model-combination-20261214/exp4_practical/`.
  - **Cổng đồng thuận OCR (`Agree & score>=0,95`) trên 646 validation:** Single `M0` 92,07% (cov 83,9%), `M2` 91,25% (86,7%), `F` 91,31% (87,3%), `T4` 94,82% (83,7%); ghép đôi `M0+M2` đạt **95,16%** (517/646, cov 80,0%, lỗi lọt 4,84%), `M2+T4` **95,98%** (cov 80,8%), `M0+T4` **96,63%** (505/646, cov 78,2%, lỗi lọt 3,37%). `Format+ScoreMax(M0,M2)` đạt **527/646 (81,58%, edit 325)**.
  - **Detection Two-Zone Gate (`162` ảnh `street-eval`, `imgsz 1280`):** `Single M1` P=0,6975 R=0,7091 F1=0,7033 (FP=111); `Two-Zone (M1>=0,45 direct; 0,25..0,45 & M0>=0,25)` đạt TP=246 FP=77 FN=115, P=0,7616 R=0,6814 **F1=0,7193** (giảm 30,6% FP); `Two-Zone (M1>=0,35; 0,15..0,35 & M0>=0,25)` đạt TP=261 FP=115 R=0,7230 F1=0,7083.
  - **End-to-End 84 khung hình đường phố thực tế (`ai-hard-find-20261116/frames/`):** `standard640` `Det_M1` ít khung nhiễu hơn `Det_M0` (2,38 vs 3,68 dets/ảnh), `Det_M1+OCR_T4` hit **36/84 (42,86%)** vs `Det_M0+OCR_M0` 32/84 (38,10%). `standard1280` `Det_M1+OCR_T4` hit **42/84 (50,00%, 3,07 dets/ảnh)**, `Det_M0+Format+ScoreMax(M0,T4)` hit **43/84 (51,19%, 4,19 dets/ảnh)**. *(Xem mục đính chính ngày 2026-12-15 bên dưới: phần 84 khung này đã bị rút khỏi Chương 4 v12 do lẫn 52/84 mẫu P/N chưa xác nhận và 10 lượt lặp khung hình.)*

## 2026-12-15 — Tổng hợp kiểm định thống kê, KTC tái lập, đo đồng chuẩn D6 trên 109 ảnh nền và đính chính 84 khung (`scripts/compute_thesis_stats.py`)

- **Phạm vi & kỷ luật khóa tập test:** Chạy `scripts/compute_thesis_stats.py` trên CPU (`D:\app\.venv-detection\Scripts\python.exe`, `91,72 s`, `seed = 20261110`, `2.000` lần bootstrap bách phân vị `2,5%–97,5%`). Đầu ra lưu tại `artifacts/thesis-stats-20261215/{stats_summary.json, stats_report.md, street_pairwise_per_video.json, bdd109_per_image.csv}` (kiểm chứng độc lập sai khác `0,00e+00`, `0` NaN/Inf). **Xác nhận 0 đụng 2 tập test khóa (`locked_test_inference_run = false`):** `holdout_access.jsonl` VNLP test (`3` dòng, cuối `2026-11-09`) và `ocr_holdout_access.jsonl` archive8 OCR test (`2` dòng, `2026-11-10`) bất biến; phần A.4 chỉ đọc tệp `artifacts/test-holdout-results/ocr-test-20261110T140254Z/test_predictions.csv` đã lưu ngày 10/11/2026, tái kiểm khớp 100% (`max_abs_diff = 0,00e+00`) 4 cặp đã công bố kèm `p_Holm` (`0,1262`, `0,2653`, `0,2653`, `0,5811`), không thêm kiểm định hậu nghiệm.
- **Bảng 4.4 — Đo đồng chuẩn `D3`, `D5`, `D6` trên 109 ảnh nền holdout BDD100K (`bdd109_per_image.csv`, `109` `group_id` duy nhất):** Suy luận CPU đúng quy trình `colab_background_finetune.py` (`warp_original` `640 × 640`, FP32, `conf = 0,001`, `NMS = 0,70`), khớp 100% `D3` (`78/61`, `53/46`, `40/38`) và `D5` (`3/2`, `2/2`, `2/2`), bổ sung đầy đủ `D6`: **`2` khung / `2` ảnh (`0,25`)**, **`1` khung / `1` ảnh (`0,40`)**, **`1` khung / `1` ảnh (`0,50`)** (khớp lượt `DEIM-EVAL-A100-20261203-002` ngày 03/12/2026). Kiểm định có cặp: ở `0,25`, `D5 vs D3` (`McNemar 59/0, p = 3,47e-18`; `Wilcoxon FP/ảnh 60/1/48, W = 26,5, p = 7,73e-13`), `D6 vs D3` (`McNemar 59/0, p = 3,47e-18`; `Wilcoxon 60/0/49, W = 0,0, p = 2,74e-13`), còn `D6 vs D5` không khác biệt (`p = 1,0000` ở cả 3 ngưỡng `0,25 / 0,40 / 0,50`).
- **Bảng 4.11 — 162 ảnh đường phố (`18` video, `361` biển, `D6 vs D5`, tập phát triển ngoài miền):**
  - `imgsz 1280`: cluster bootstrap 18 video `ΔP = +0,293 [+0,211; +0,363]`, `ΔR = -0,008 [-0,046; +0,038]`, `ΔF1 = +0,186 [+0,140; +0,227]`, `ΔFP/ảnh = -1,667 [-2,457; -0,965]` (`-70,87% [-79,73%; -56,87%]`); Wilcoxon 18 video `FP/ảnh` giảm `16/18` (`W = 8,0, p = 0,0007`, exact perm `0,0002`), `F1 (G = 17)` `p = 4,58e-05`, `R (G = 17)` `p = 0,7168`. Độ nhạy trên `8` video / `52` ảnh đã kiểm thủ công (`113` biển): `FP/ảnh` giảm `6/8` (`W = 1,0, p = 0,0312`), `P` và `F1` đều `p = 0,0312`.
  - `imgsz 640`: cluster bootstrap 18 video `ΔP = +0,285 [+0,192; +0,383]`, `ΔR = -0,022 [-0,067; +0,021]`, `ΔF1 = +0,114 [+0,063; +0,167]`, `ΔFP/ảnh = -1,981 [-2,628; -1,352]` (`-75,00% [-82,14%; -65,65%]`); Wilcoxon 18 video `FP/ảnh` giảm `17/18` (`W = 1,0, p = 0,0002`, exact perm `1,53e-05`), `F1 (G = 17)` `p = 0,0003`, `R (G = 17)` `p = 0,6772`. Độ nhạy `8` video / `52` ảnh: `FP/ảnh` giảm `7/8` (`W = 2,0, p = 0,0234`), `P (G = 7)` `p = 0,0312`, `F1` `p = 0,0625`.
- **Bảng 4.13 & 4.15 — 600 ảnh mẫu VNLP validation E2E (`550` cụm biển số duy nhất):** Bảng 4.13 trước sửa mức trần: `640 vs 1280` `ΔAcc = +39,83% [+36,09; +43,59]%` (`McNemar 245/6, p = 1,85e-64`), `640 vs 960` `ΔAcc = +11,67% [+8,94; +14,38]%` (`75/5, p = 4,25e-17`); sau sửa `0/0 (p = 1,0000)`. Bảng 4.15 (`D6 vs D5` trên 4 OCR đơn): không khác biệt có ý nghĩa (`p_Holm ≥ 0,6683`; `D6+T4 vs D5+T4`: `3/3, p = 1,0000`).
- **Bảng 4.16 — Kết hợp đôi một `D5 + D6` trên 162 ảnh đường phố (`1280`, `street_pairwise_per_video.json`, khớp 100% TP/FP/FN):**
  - `Two-Zone (0,45) − D6`: `ΔFP/ảnh = -0,210 [-0,335; -0,102]` (`-30,6%`, giảm `10/0/8` video, Wilcoxon `p = 0,0020`) và `ΔP = +0,064 [+0,031; +0,101]` (`p = 0,0068`) có ý nghĩa thống kê, nhưng đổi lại giảm nhẹ Recall (`ΔR = -0,028 [-0,045; -0,010]`, `p = 0,0312`) và **`ΔF1 = +0,016 [-0,003; +0,038]` chứa 0 (Wilcoxon `G = 17`, `p = 0,1294`)** nên chưa vượt nhiễu thống kê.
  - `Two-Zone (0,35) − D6`: mọi KTC chứa 0 (`ΔF1 = +0,005 [-0,015; +0,023]`, Wilcoxon `FP/ảnh 4/6/8, p = 0,6973`, `F1 p = 0,8926`). `Consensus (1–1) − D6`: giảm FP/ảnh (`12/0/6, p = 0,0005`) và giảm Recall (`p = 0,0005`), `ΔF1 = +0,006 [-0,021; +0,038]` (`p = 0,7197`).
- **Bảng 4.6 & 4.17 — 646 ảnh archive8 OCR validation (`validation / exploratory`):**
  - So sánh cặp chuỗi chính (Holm 6 cặp): `M2 vs M0` `19/7` (`p_raw = 0,0290`, `p_Holm = 0,1448`), `T4 vs M0` `28/12` (`p_raw = 0,0166`, `p_Holm = 0,0995`, `ΔCER = -0,63% [-1,17; -0,08]%`), `T4 vs F` `15/8` (`p_raw = 0,2100`, `p_Holm = 0,6301`, `ΔCER = -0,44% [-0,82; -0,06]%`). Bỏ dùng McNemar cho trần lý thuyết `Oracle` (chỉ nêu `+7` và `+12` ca bù trừ).
  - **Đối chiếu ngang độ phủ Bảng 4.17 (`505/646 = 78,2%`):** `M0 + T4 (agree & >= 0,95)` đạt `488/505 = 96,63%` (lọt lỗi `17/505 = 3,37% [1,84; 4,98]%`), còn **`T4` đơn lẻ top-505 (`score >= 0,9810`, `0` tie)** đạt **`489/505 = 96,83%`** (lọt lỗi `16/505 = 3,17% [1,72; 4,65]%`; hiệu tỉ lệ lọt lỗi Đôi − Đơn `+0,20% [-1,00; +1,49]%`, McNemar lọt lỗi trên `n = 646`: `5/6, p = 1,0000`). Tại độ phủ `80,0%` (`517/646`), `M0 + M2` (`95,16%`, lọt lỗi `4,84%`) so với `M2 >= 0,9803` (`94,20%`, lọt lỗi `5,80%`) cho McNemar `11/6, p = 0,3323`. Do đó, mức giảm `34,9%` lỗi lọt của `M0 + T4` so với `T4 >= 0,95` chủ yếu đến từ việc siết độ phủ (`78,2%` vs `83,7%`); khi giữ ngang độ phủ `78,2%`, chỉ cần nâng ngưỡng `T4` đơn lẻ lên `0,9810` cho độ chính xác tương đương với một nửa chi phí tính toán.
- **Đính chính lỗi dữ liệu ngày 14/12 (`hard_street_frames_e2e.csv` — 84 khung đường phố khó):** Kiểm tra đối chiếu `scripts/exp4_practical_combinations.py` với `artifacts/ai-hard-find-20261116/plate_presence.csv` xác nhận script ngày 14/12 đọc thẳng `labels.csv` và bỏ qua bước lọc duyệt ảnh: trong `84` dòng chỉ có `32/84` (`38,1%`) mẫu `Y` (biển nguyên đã xác nhận), còn lại lẫn **`52/84` (`61,9%`) mẫu chưa xác nhận** gồm `27/84` (`32,1%`) `P` (biển bị cắt) và `25/84` (`29,8%`) `N` (crop không có biển — từng ghi nhận ở mục `2026-11-16` là chưa đáng tin để đánh giá). Ngoài ra `84` dòng chỉ nằm trên `74` ảnh khung hình duy nhất (`10` lượt lặp khung hình từ `8` ảnh lặp `2–4` lần) và hàm chấm `any(p == gt)` thiên vị detector sinh nhiều khung dư. Quyết định: rút hoàn toàn mục `4.4.5d` & Bảng 4.18 cũ khỏi `chuong-4.md` v12, chỉ lưu số liệu gốc kèm đính chính trong tài liệu nội bộ.

## 2026-12-16 — Đo bổ sung `tiled640` tầng phát triển (162 ảnh cũ) & Đánh giá xác nhận khóa 1 lần ngoài miền đường phố Việt Nam độc lập (150 ảnh, `D6` & `D6 + T4`, CPU)

- **1. Đo tách riêng `tiled640` ở tầng phát triển trên 162 ảnh đường phố cũ (`D:\TLCN\street-eval-20261106-v001`, `361` biển, `18` video; phần lớn nhãn `AI_visual_review`, `human_confirmed = false`):**
  - Chạy `scripts/benchmark_app_profiles_street.py` trên CPU (`D:\app\.venv-detection\Scripts\python.exe`, `D6` SHA-256 `cdc80f9f0bfe47990b3b17d6bfb75478ee444142e3dfa9ec957b9bc8ab124e1e`, `conf = 0,25`, `NMS = 0,70`, `IoU = 0,50`). Bằng chứng: `artifacts/street-eval-results/m1-app-with-tiled-profiles-20261215T184009Z.json`.
  - Ba cấu hình toàn ảnh tái lập khớp 100% số đếm `TP / FP / FN` của Bảng 4.12: `standard640` `126 / 172 / 235` (`P = 0,4228`, `R = 0,3490`, `FP/ảnh = 1,062`, CPU `59,4 / 58,5 / 70,9 ms`); `standard960` `206 / 140 / 155` (`P = 0,5954`, `R = 0,5706`, `FP/ảnh = 0,864`, CPU `115,8 / 114,1 / 137,2 ms`); `standard1280` `253 / 124 / 108` (`P = 0,6711`, `R = 0,7008`, `FP/ảnh = 0,765`, CPU `184,6 / 181,1 / 205,6 ms`).
  - Cấu hình chia ô `tiled640` (`tile_size = 512`, `overlap = 0,20`, `global_nms_iou = 0,50`): **`TP = 273, FP = 427, FN = 88`**, `P = 0,3900`, `R = 0,7562`, **`FP/ảnh = 2,636`**, CPU **`703,7 / 725,9 / 860,2 ms`** (tăng Recall thêm `+0,0554` so với `standard1280` nhưng tăng `3,44×` nhận nhầm và tốn `~3,8×` thời gian CPU).

- **2. Tập test đường phố Việt Nam độc lập mới (`D:\TLCN\street-test-independent-202612-v001`) — Kiểm rò rỉ 0%, gán nhãn 2 bước trung thực và niêm phong:**
  - **Nguồn & cổng rò rỉ 0%:** Tuyển chọn `20` video YouTube `1080p` mới độc lập (`12` video ban ngày / `91` ảnh; `8` video ban đêm / `59` ảnh; đa vùng miền, kiểm trực quan `0` kênh làm mờ biển), trích đúng **`150` ảnh** (`1920 × 1080`, JPEG q95, `step_s = 4,0`, khử trùng toàn cục `dHash > 20/256`, `min_internal_dhash = 25`). Báo cáo `leak-check-report.json` (`SHA-256 = 9abd26ee60a4ccce865ec38254e1198311557dda776467cfae455f5ee7945681`): `passed = true` trên `109.451` ảnh tham chiếu của đủ 6 nguồn lịch sử (`0` trùng trên `45` `video_id` cũ, `0` URL, `0` SHA-256, `0` cặp `dHash <= 20` cả ngoài lẫn nội bộ).
  - **Quy trình nhãn 2 bước mù model & niêm phong:** Bước 3A tạo nhãn nháp trực quan mù model 100% (`AI_visual_review`, `human_confirmed = false`, `in_review`, không gọi bất kỳ mô hình phát hiện hay OCR nào); Bước 3B người dùng trực tiếp mở xem duyệt giao diện 15 trang × 10 ảnh trên web cục bộ `http://127.0.0.1:8775/` và phê duyệt xác nhận theo lô toàn bộ `150` bản ghi (`reviewer = sang`, `annotation_status = complete`, `334/334` hộp đạt `human_confirmed = true`, `annotation_origin = human_review`, giữ nguyên vết `source_origin = AI_visual_review`; `label-audit-report.json` `f130333a876edb28865136ae61995006d5941489e4575a0b9d17be951bf274a3` đạt `passed = true`). Cơ cấu tập `150` ảnh: **`113` ảnh giao thông có biển** + **`35` ảnh nền khó `0` biển** (`has_lookalike_distractors = true` kèm `note` mô tả biển hiệu/số điện thoại/số nhà/hộp đèn) + **`2` ảnh giao lộ rộng `0` biển**; tổng **`334` hộp biển vật lý** (`203` biển `< 20 px`, `87` biển `20–40 px`, `44` biển `>= 40 px`; `41` `1_row`, `288` `2_row`, `5` `unknown`), gồm **`35` biển `readable` / `ocr_eval_eligible`** (`0` `out_of_alphabet`, tổng `293` ký tự chuẩn NFC 34 ký tự) và **`299` biển `unreadable`**. Bản niêm phong `seal.json`: `seal_sha256 = cb8167aefe8507cad7025f6cfeb37c45b5446783a2899d14fa2cc0602562c1a5`.

- **3. Kết quả đánh giá xác nhận khóa 1 lần (`street-confirmatory-20261216T005119Z`, chỉ `D6` & `D6 + T4`, CPU):**
  - **Cấu hình & khóa sổ:** Trọng số cuối của `D:\app`: `D6` (`cdc80f9f0bfe47990b3b17d6bfb75478ee444142e3dfa9ec957b9bc8ab124e1e`) và `T4` (`873e62dbbca1945e9af1de1d2341a0c887578778318ed4b9af17a5cfde3d40ed`), loại trừ `D3/D5/M0/M2/F`; `conf = 0,25`, `NMS = 0,70`, ghép 1–1 tham lam `IoU >= 0,50` trên toàn bộ `334` GT vật lý trước khi chấm E2E trên `35` biển `ocr_eval_eligible`; cluster bootstrap `2.000` lần theo `20` cụm video (`seed = 20261110`, KTC 95% bách phân vị `2,5%–97,5%`). Artifact: `artifacts/test-holdout-results/street-confirmatory-20261216T005119Z/` (`preregistration.json`, `raw_predictions.json`, `summary.json` `3781db83…`, `stats_report.md` và 5 tệp CSV). Sổ khóa `artifacts/test-holdout-results/street_holdout_access.jsonl` ghi đúng `2` dòng (`unlock_started` và `completed`); kiểm chứng chỉ-đọc `--recompute-only` đạt `max_abs_numeric_diff = 0,00e+00` (`exact_match = true`), `0` NaN/Inf; hai sổ khóa cũ (`holdout_access.jsonl` = `3` dòng, `ocr_holdout_access.jsonl` = `2` dòng) bất biến.
  - **Tầng 1 — Phát hiện `D6` (toàn tập `150` ảnh / `334` GT vật lý & riêng `35` ảnh nền khó `0` biển, KTC 95%):**
    - `ultralytics_1280`: `TP = 122, FP = 65, FN = 212`, `P = 0,652 [0,543; 0,737]`, `R = 0,365 [0,280; 0,457]`, `F1 = 0,468 [0,375; 0,555]`, `FP/ảnh = 0,433 [0,315; 0,568]`; riêng `35` ảnh nền khó `0` biển: `8` FP (`0,229 [0,041; 0,500]` FP/ảnh), `6/35` ảnh có FP (`17,14%`).
    - `ultralytics_640`: `TP = 56, FP = 60, FN = 278`, `P = 0,483 [0,365; 0,600]`, `R = 0,168 [0,120; 0,213]`, `F1 = 0,249 [0,184; 0,303]`, `FP/ảnh = 0,400 [0,269; 0,554]`; nền khó `0` biển: `9` FP (`0,257 [0,083; 0,390]` FP/ảnh), `9/35` ảnh có FP (`25,71%`).
    - `standard640` (mặc định ứng dụng): `TP = 60, FP = 100, FN = 274`, `P = 0,375 [0,260; 0,476]`, `R = 0,180 [0,131; 0,227]`, `F1 = 0,243 [0,178; 0,293]`, `FP/ảnh = 0,667 [0,510; 0,821]`; nền khó `0` biển: `20` FP (`0,571 [0,231; 0,815]` FP/ảnh), `16/35` ảnh có FP (`45,71%`).
    - `standard960`: `TP = 95, FP = 69, FN = 239`, `P = 0,579 [0,451; 0,681]`, `R = 0,284 [0,219; 0,353]`, `F1 = 0,382 [0,301; 0,455]`, `FP/ảnh = 0,460 [0,338; 0,589]`; nền khó `0` biển: `15` FP (`0,429 [0,130; 0,645]` FP/ảnh), `12/35` ảnh có FP (`34,29%`).
    - `standard1280`: `TP = 123, FP = 70, FN = 211`, `P = 0,637 [0,519; 0,730]`, `R = 0,368 [0,289; 0,455]`, `F1 = 0,467 [0,377; 0,555]`, `FP/ảnh = 0,467 [0,359; 0,570]`; nền khó `0` biển: `13` FP (`0,371 [0,100; 0,731]` FP/ảnh), `10/35` ảnh có FP (`28,57%`).
    - `tiled640`: `TP = 168, FP = 199, FN = 166`, `P = 0,458 [0,366; 0,530]`, `R = 0,503 [0,417; 0,589]`, `F1 = 0,479 [0,398; 0,542]`, `FP/ảnh = 1,327 [1,079; 1,621]`; nền khó `0` biển: `33` FP (`0,943 [0,571; 1,214]` FP/ảnh), `21/35` ảnh có FP (`60,00%`).
  - **Tầng 1 — Toàn quy trình `D6 + T4` trên `35` biển `ocr_eval_eligible` (`293` ký tự) & độ trễ CPU (TB / trung vị / p95):**
    - `standard640`: E2E Exact **`24/35` (`68,57%` `[47,82%; 87,19%]`)**, Corpus CER `25,60% [5,58%; 48,08%]` (`75/293`), Macro CER `26,43% [5,50%; 48,94%]`, FP đẩy vào OCR `0,667`/ảnh; CPU Det `162,4 / 159,7 / 190,2 ms`, OCR `197,0 / 182,4 / 549,7 ms`, Tổng `359,4 / 343,3 / 698,6 ms`.
    - `standard960`: E2E Exact **`31/35` (`88,57%` `[78,95%; 100,00%]`)**, Corpus CER `11,26% [0,00%; 20,80%]` (`33/293`), Macro CER `11,43% [0,00%; 21,05%]`, FP đẩy vào OCR `0,460`/ảnh; CPU Det `245,3 / 241,0 / 275,0 ms`, OCR `200,2 / 180,9 / 721,4 ms`, Tổng `445,5 / 421,2 / 955,9 ms`.
    - `standard1280`: E2E Exact **`31/35` (`88,57%` `[79,31%; 100,00%]`)**, Corpus CER **`6,14% [0,00%; 16,56%]`** (`18/293`), Macro CER **`6,43% [0,00%; 16,93%]`**, FP đẩy vào OCR `0,467`/ảnh; CPU Det `440,9 / 436,5 / 477,4 ms`, OCR `233,6 / 180,4 / 722,9 ms`, Tổng `674,4 / 616,8 / 1164,7 ms`.
    - `tiled640`: E2E Exact **`32/35` (`91,43%` `[83,33%; 100,00%]`)**, Corpus CER `5,80% [0,00%; 12,13%]` (`17/293`), Macro CER `6,07% [0,00%; 12,50%]`, FP đẩy vào OCR `1,327`/ảnh; CPU Det `1472,0 / 1465,9 / 1531,7 ms`, OCR `443,9 / 362,8 / 1253,8 ms`, Tổng `1915,8 / 1845,9 / 2700,4 ms`.
  - **Tầng 2 — Kiểm định có cặp Wilcoxon cụm video (làm tròn `12` chữ số thập phân + hoán vị dấu chính xác `k <= 22`) + Holm (`m = 3`, `per_endpoint_family`):**
    - `standard1280 vs standard640`: `ΔF1 = +0,224 [+0,154; +0,297]` (`16` tăng / `1` giảm / `1` hòa trên `G = 18` video có GT, `W = 1,0`, `p_raw = 3,052e-05`, **`p_Holm = 6,104e-05`**); `ΔE2E Exact = +20,00% [+6,67%; +37,51%]` (`5/0/5` trên `G = 10` video có biển eligible, `W = 0,0`, `p_raw = 0,0625`, `p_Holm = 0,1875`; `ΔCorpus CER = -19,45% [-41,74%; -3,81%]`); `ΔFP/ảnh = -0,200 [-0,417; 0,000]` (`p_exact = 0,0974` trên `G = 20`).
    - `tiled640 vs standard640`: `ΔF1 = +0,236 [+0,187; +0,275]` (`17/0/1` trên `G = 18`, `W = 0,0`, `p_raw = 1,526e-05`, **`p_Holm = 4,578e-05`**); `ΔE2E Exact = +22,86% [+8,69%; +38,89%]` (`5/0/5` trên `G = 10`, `W = 0,0`, `p_raw = 0,0625`, `p_Holm = 0,1875`); nhưng tăng nhận nhầm trên cả `20/20` video (`ΔFP/ảnh = +0,660 [+0,484; +0,873]`, `W = 0,0`, `p_exact = 1,907e-06`).
    - `tiled640 vs standard1280`: không khác biệt có ý nghĩa về `Detection F1` (`ΔF1 = +0,013 [-0,050; +0,067]`, `10/6/2` trên `G = 18`, `W = 48,0`, `p_raw = p_Holm = 0,3225`) và `E2E Exact` (`ΔE2E = +2,86% [-8,00%; +10,64%]`, `2/1/7` trên `G = 10`, `W = 3,0`, `p_raw = p_Holm = 1,0000`), trong khi `tiled640` tăng mạnh nhận nhầm ở `18/20` video (`ΔFP/ảnh = +0,860 [+0,603; +1,129]`, `W = 1,0`, `p_exact = 7,629e-06`) và tốn gấp `2,84×` tổng thời gian CPU (`1915,8` vs `674,4 ms/ảnh`).
  - **Tầng 3 — Chẩn đoán độc lập `T4` trên crop bbox GT `ocr_eval_eligible` & phân tầng (chỉ KTC 95%, không tính p-value):**
    - **`T4` trên `35` crop cắt thẳng từ bbox GT `ocr_eval_eligible` đạt `35/35` (`100,00%`, KTC 95% `[100,00%; 100,00%]`, Corpus CER `0,00%`, Macro CER `0,00%`)**. Phân rã nguồn lỗi E2E xác nhận `0%` lỗi từ bản thân `T4` khi có khung cắt chuẩn, `100%` lỗi E2E đến từ khâu Phát hiện: `standard640` (`11` lỗi) = `9` bỏ sót `FN` (`81,82%`) + `2` lệch khung cắt (`18,18%`); `standard960` (`4` lỗi) = `4` bỏ sót `FN` (`100,00%`); `standard1280` (`4` lỗi) = `2` bỏ sót `FN` (`50,00%`) + `2` lệch khung cắt (`50,00%`); `tiled640` (`3` lỗi) = `2` bỏ sót `FN` (`66,67%`) + `1` lệch khung cắt (`33,33%`).
    - Theo chiều cao biển vật lý tại `standard1280` (đặt cạnh `standard640`): `< 20 px` (`203` biển, `0` eligible) Recall `0,148 [0,082; 0,228]` (`640`: `0,000`); `20–40 px` (`87` biển, `15` eligible) Recall `0,667 [0,536; 0,781]` (`640`: `0,276`), E2E Exact `73,33% [57,14%; 100,00%]` (`640`: `40,00%`); `>= 40 px` (`44` biển, `20` eligible) Recall `0,795 [0,694; 0,892]` (`640`: `0,818`), E2E Exact `100,00% [100,00%; 100,00%]` (`640`: `90,00%`).

## 2026-12-16 (Đối chứng mô hình cơ sở hậu nghiệm D5 trên 150 ảnh test đường phố độc lập)

- **Phân định phương pháp luận & kỷ luật kiểm toán 1 lần:**
  - Lượt mở khóa đăng ký trước (`street-confirmatory-20261216T005119Z`) đánh giá duy nhất hệ thống triển khai cuối `D6` và `D6 + T4`. Phép đo dưới đây là **đối chứng mô hình cơ sở bổ sung hậu nghiệm (*post-hoc baseline control*)** theo ủy quyền trực tiếp cho trọng số lịch sử `D5` (`Det_M0`, `yolo11n-bg544-s20261007-20261023-v001/weights/best.pt`, SHA-256 `7e861ab33804f2c588a08e915dfc61a479be730f0c89b482f20bcc00aa67a00f`) đi cùng `T4` (`D:\app\models\ocr\best.pt`, SHA-256 `873e62dbbca1945e9af1de1d2341a0c887578778318ed4b9af17a5cfde3d40ed`) tại đúng điểm vận hành cố định `conf = 0,25`, `NMS = 0,70`, ghép 1–1 `IoU >= 0,50` (`d6_rerun = false`, `threshold_tuning = false`).
  - Thực thi đúng 1 lần trên CPU bằng `D:\app\.venv-detection\Scripts\python.exe -X utf8 scripts/run_street_posthoc_d5_control.py --i-understand-posthoc-d5-is-one-shot` (kiểm thử TDD `tests/test_street_posthoc_d5_control.py` + 6 tệp cũ đạt `36/36 PASS`). Không chạy lại `D6`, không chạy lại `T4` trên crop của `D6` hay trên crop GT; đọc trực tiếp dự đoán `D6` đã khóa từ `artifacts/test-holdout-results/street-confirmatory-20261216T005119Z/raw_predictions.json` (khớp SHA-256 `0543c8bceebef6955db065aa24824fd382c4207dcbf06060b8a6190bd8eb7b43`) và kiểm `verify_street_test_seal` khớp `seal_sha256 = cb8167aefe8507cad7025f6cfeb37c45b5446783a2899d14fa2cc0602562c1a5`.
  - Artifact đầu ra: `artifacts/test-holdout-results/street-posthoc-d5-control-20261216T043512Z/` gồm `posthoc_protocol.json` (`82d68909…`), `d5_raw_predictions.json` (`6ab41338…`), `d6_vs_d5_summary.json` (`6cfc6933…`), `d6_vs_d5_report.md` (`34313930…`), `d6_vs_d5_per_video.csv` (`d5b99203…`), `d6_vs_d5_e2e_per_plate.csv` (`ff1406df…`). Sổ khóa `artifacts/test-holdout-results/street_holdout_access.jsonl` giữ nguyên 2 dòng gốc và nối thêm 2 dòng kiểm toán `posthoc_d5_control_started` / `posthoc_d5_control_completed` (chặn chạy lặp lần 2); kiểm chứng `--recompute-only` đạt `max_abs_numeric_diff = 0,00e+00` (`exact_match = true`), `0` NaN/Inf; SHA-256 của `street-confirmatory-20261216T005119Z/summary.json` (`3781db83…`), `seal.json` (`0697ebc5…`), `holdout_access.jsonl` (`3` dòng, `ca05f53f…`) và `ocr_holdout_access.jsonl` (`2` dòng, `e3277835…`) bất biến 100%.

- **1. Khâu phát hiện — Đối chiếu có cặp `D6 − D5` trên 4 đường chạy (`150` ảnh / `20` video / `334` GT vật lý & `35` ảnh nền khó `0` biển; `seed = 20261110`, `2.000` cluster bootstrap, Wilcoxon làm tròn `10^{-12}` + hoán vị dấu chính xác `k <= 22` + Holm `m = 4`):**
  - `ultralytics_1280`:
    - `D5`: `TP = 121, FP = 356, FN = 213`, `P = 0,254 [0,193; 0,305]`, `R = 0,362 [0,282; 0,455]`, `F1 = 0,298 [0,234; 0,355]`, `FP/ảnh = 2,373 [1,800; 2,934]`; riêng `35` ảnh nền khó `0` biển: `70` FP (`2,000 [1,121; 2,839]` FP/ảnh), `24/35` ảnh có FP (`68,57%`).
    - `D6` vs `D5` (`122 / 65 / 212`): **giảm `81,74%` `[72,84%; 87,85%]` tổng FP**, `ΔFP/ảnh = -1,940 [-2,517; -1,329]` (`1` tăng / `19` giảm / `0` hòa trên `G = 20`, `W = 1,5`, `p_raw = 5,722e-06`, **`p_Holm = 1,526e-05`**); trên `35` ảnh nền khó `0` biển: giảm `88,57%` `[67,65%; 98,04%]` FP (`70 -> 8`), `ΔFP/ảnh = -1,771 [-2,697; -0,818]` (`1/7/2` trên `G = 10` cụm có nền khó, `W = 2,5`, `p_raw = 0,03125`, `p_Holm = 0,0625`; McNemar mức ảnh tham khảo `20/2`, `p = 0,0001211`); `ΔP = +0,399 [+0,306; +0,476]` (`16/1/2` trên `G = 19`, `W = 1,0`, `p_raw = 3,052e-05`, **`p_Holm = 0,0001221`**); `ΔR = +0,003 [-0,035; +0,039]` (`4/5/9` trên `G = 18`, `p_raw = 0,7617`, `p_Holm = 1,0000`); `ΔF1 = +0,170 [+0,116; +0,222]` (`14/3/1` trên `G = 18`, `W = 9,0`, `p_raw = 0,0005035`, **`p_Holm = 0,0009766`**).
  - `ultralytics_640`:
    - `D5`: `TP = 56, FP = 308, FN = 278`, `P = 0,154 [0,104; 0,203]`, `R = 0,168 [0,113; 0,217]`, `F1 = 0,160 [0,112; 0,203]`, `FP/ảnh = 2,053 [1,537; 2,629]`; nền khó `0` biển: `56` FP (`1,600 [0,875; 2,308]` FP/ảnh), `21/35` ảnh có FP (`60,00%`).
    - `D6` vs `D5` (`56 / 60 / 278`): **giảm `80,52%` `[73,40%; 86,51%]` tổng FP**, `ΔFP/ảnh = -1,653 [-2,169; -1,169]` (`0/19/1`, `W = 0,0`, `p_raw = 3,815e-06`, **`p_Holm = 1,526e-05`**); nền khó `0` biển: giảm `83,93%` FP (`56 -> 9`), `ΔFP/ảnh = -1,343 [-2,053; -0,581]` (`0/8/2` trên `G = 10`, `W = 0,0`, `p_raw = 0,007812`, **`p_Holm = 0,03125`**; McNemar `15/3`, `p = 0,007538`); `ΔP = +0,329 [+0,244; +0,424]` (`14/0/6`, `p_raw = 0,0001221`, **`p_Holm = 0,0002441`**); `ΔR = 0,000 [-0,021; +0,023]` (`p_raw = 0,7578`, `p_Holm = 1,0000`); `ΔF1 = +0,088 [+0,058; +0,120]` (`13/1/4`, `W = 1,0`, `p_raw = 0,0002441`, **`p_Holm = 0,0009766`**).
  - `standard1280` (tiến trình `DetectionWorker` đường phố):
    - `D5`: `TP = 118, FP = 348, FN = 216`, `P = 0,253 [0,194; 0,300]`, `R = 0,353 [0,274; 0,450]`, `F1 = 0,295 [0,233; 0,352]`, `FP/ảnh = 2,320 [1,740; 2,883]`; nền khó `0` biển: `66` FP (`1,886 [0,909; 2,829]` FP/ảnh), `21/35` ảnh có FP (`60,00%`).
    - `D6` vs `D5` (`123 / 70 / 211`): **giảm `79,89%` `[70,18%; 86,31%]` tổng FP**, `ΔFP/ảnh = -1,853 [-2,447; -1,241]` (`0/19/1` trên `G = 20`, `W = 0,0`, `p_raw = 3,815e-06`, **`p_Holm = 1,526e-05`**); nền khó `0` biển: giảm `80,30%` `[53,33%; 94,51%]` FP (`66 -> 13`, ảnh có FP `21/35 -> 10/35`), `ΔFP/ảnh = -1,514 [-2,487; -0,565]` (`1/6/3` trên `G = 10`, `W = 3,0`, `p_raw = p_Holm = 0,07812`; McNemar mức ảnh `12/1`, `p = 0,003418`); `ΔP = +0,384 [+0,288; +0,466]` (`15/1/4` trên `G = 20`, `W = 1,0`, `p_raw = 6,104e-05`, **`p_Holm = 0,0001831`**); `ΔR = +0,015 [-0,028; +0,053]` (`7/5/6` trên `G = 18`, `W = 33,0`, `p_raw = 0,6621`, `p_Holm = 1,0000`); `ΔF1 = +0,172 [+0,118; +0,224]` (`14/3/1` trên `G = 18`, `W = 7,0`, `p_raw = 0,0002899`, **`p_Holm = 0,0009766`**).
  - `standard640` (cấu hình mặc định ứng dụng):
    - `D5`: `TP = 61, FP = 371, FN = 273`, `P = 0,141 [0,098; 0,181]`, `R = 0,183 [0,127; 0,232]`, `F1 = 0,159 [0,113; 0,196]`, `FP/ảnh = 2,473 [1,932; 3,080]`; nền khó `0` biển: `68` FP (`1,943 [1,310; 2,367]` FP/ảnh), `23/35` ảnh có FP (`65,71%`).
    - `D6` vs `D5` (`60 / 100 / 274`): **giảm `73,05%` `[66,55%; 78,64%]` tổng FP**, `ΔFP/ảnh = -1,807 [-2,333; -1,329]` (`0/19/1`, `W = 0,0`, `p_raw = 3,815e-06`, **`p_Holm = 1,526e-05`**); nền khó `0` biển: giảm `70,59%` `[57,14%; 85,30%]` FP (`68 -> 20`), `ΔFP/ảnh = -1,371 [-1,767; -0,867]` (`0/8/2` trên `G = 10`, `W = 0,0`, `p_raw = 0,007812`, **`p_Holm = 0,03125`**; McNemar `9/2`, `p = 0,06543`); `ΔP = +0,234 [+0,158; +0,308]` (`14/0/6`, **`p_Holm = 0,0002441`**); `ΔR = -0,003 [-0,021; +0,017]` (`p_Holm = 1,0000`); `ΔF1 = +0,084 [+0,057; +0,112]` (`13/1/4`, **`p_Holm = 0,0009766`**).
  - **Phân tầng chiều cao biển & ngày/đêm tại `standard1280` (`D5 -> D6`):** `< 20 px` (`203` biển) Recall `0,153 -> 0,148` (`ΔR = -0,005 [-0,053; +0,042]`); `20–40 px` (`87` biển) Recall `0,632 -> 0,667` (`ΔR = +0,034 [-0,044; +0,132]`); `>= 40 px` (`44` biển) Recall `0,727 -> 0,795` (`ΔR = +0,068 [0,000; +0,136]`). Ban ngày (`91` ảnh / `172` GT): `FP/ảnh` giảm `2,154 -> 0,407` (`Δ = -1,747 [-2,522; -0,969]`), `F1` tăng `0,316 -> 0,496` (`ΔF1 = +0,181 [+0,099; +0,271]`); ban đêm (`59` ảnh / `162` GT): `FP/ảnh` giảm `2,576 -> 0,559` (`Δ = -2,017 [-3,000; -1,015]`), `F1` tăng `0,270 -> 0,434` (`ΔF1 = +0,164 [+0,087; +0,230]`).

- **2. Toàn quy trình `(D6 + T4) − (D5 + T4)` trên `35` biển `ocr_eval_eligible` (`293` ký tự), khung `FP` đẩy sang `OCRWorker` và độ trễ CPU (Holm `m = 2`):**
  - `standard1280`:
    - `D5 + T4`: E2E Exact `35/35` (`100,00% [100,00%; 100,00%]`), Corpus CER `0,00%`, Macro CER `0,00%` (`0` lỗi E2E); nhưng đẩy oan **`348` khung FP** sang `OCRWorker` (**`2,320` khung/ảnh**; riêng nền khó `1,886` khung/ảnh), làm thời gian CPU của `OCRWorker` vọt lên **`759,8 / 562,1 / 2.415,8 ms`** (TB / TV / p95), Det `453,8 / 443,0 / 569,0 ms`, Tổng **`1.213,5 / 1.004,3 / 2.854,4 ms/ảnh`**.
    - `(D6 + T4) − (D5 + T4)`: `D6 + T4` đạt `31/35` (`88,57% [79,31%; 100,00%]`, Corpus CER `6,14%`, Macro CER `6,43%`; cả `20/20` biển `>= 40 px` đều đạt `100,00%` ở cả hai hệ thống, còn `4` ca chênh đều nằm ở nhóm `20–40 px` gồm `2` biển `25–29 px` `D6` bỏ sót ở ngưỡng `0,25` mà `D5` bắt ở `conf = 0,314 / 0,513` và `2` biển `25–38 px` cắt sát biên lệch `1` ký tự `75K94600 -> 75K84600`, `51K94411 -> 51K9441`). Hiệu số `ΔE2E Exact = -11,43% [-20,69%; 0,00%]` (`0/3/7` trên `G = 10` cụm có biển eligible, `W = 0,0`, **`p_raw = p_Holm = 0,25`**; McNemar mức biển `0/4`, `p = 0,125`) và `ΔCorpus CER = +6,14% [0,00%; +16,56%]` (`p_Holm = 0,25`) **không có ý nghĩa thống kê**; đổi lại `D6 + T4` **cắt giảm `79,89%` `[70,18%; 86,31%]` số khung nhận nhầm đẩy sang `OCRWorker`** (`348 -> 70` khung, `Δ = -1,853 [-2,447; -1,241]` khung/ảnh, `0/19/1`, **`p_Holm = 7,629e-06`**), giúp **giảm `-526,2 ms` thời gian OCR/ảnh (`759,8 -> 233,6 ms`) và giảm `-539,1 ms` (`-44,4%`) tổng thời gian CPU/ảnh (`1.213,5 -> 674,4 ms`)**.
  - `standard640`:
    - `D5 + T4`: E2E Exact `28/35` (`80,00% [61,53%; 95,65%]`), Corpus CER `16,72% [0,97%; 35,41%]`, Macro CER `17,50%` (`7` lỗi = `6` bỏ sót `FN` + `1` lệch cắt + `0` lỗi `T4`), đẩy oan **`371` khung FP** sang `OCRWorker` (`2,473` khung/ảnh), CPU Det `111,5 / 110,0 / 128,0 ms`, OCR `626,4 / 509,9 / 1.784,1 ms`, Tổng **`737,9 / 618,8 / 1.894,8 ms/ảnh`**.
    - `(D6 + T4) − (D5 + T4)`: `D6 + T4` đạt `24/35` (`68,57%`, `11` lỗi = `9 FN + 2 lệch cắt + 0 lỗi T4`), `ΔE2E Exact = -11,43% [-16,28%; -4,00%]` (`0/4/6` trên `G = 10`, `W = 0,0`, `p_raw = 0,125`, **`p_Holm = 0,25`**; McNemar `0/4`, `p = 0,125`), trong khi **cắt giảm `73,05%` `[66,55%; 78,64%]` khung FP đẩy sang `OCRWorker`** (`371 -> 100` khung, `Δ = -1,807` khung/ảnh, **`p_Holm = 7,629e-06`**) và **giảm `-378,5 ms` (`-51,3%`) tổng thời gian CPU/ảnh (`737,9 -> 359,4 ms`)**.

- **3. Lọc hai vùng `Two-Zone Gate (0,45)` và `Consensus (0,25 & 0,25)` tính trực tiếp từ khung đã lưu ở cỡ `1280` (không chạy lại OCR):**
  - `ultralytics_1280`: `Two-Zone (0,45)` đạt `TP = 118, FP = 51, FN = 216`, `P = 0,698`, `R = 0,353`, `F1 = 0,469`, `FP/ảnh = 0,340` (nền khó `0,229`); so với `Single D6` (`122 / 65 / 212`): giảm thêm `21,54% [10,71%; 31,58%]` FP (`ΔFP/ảnh = -0,093 [-0,152; -0,040]`, `0/8/12`, `p_raw = 0,007812`), `ΔP = +0,046 [+0,017; +0,076]` (`p_raw = 0,007812`), `ΔR = -0,012 [-0,025; 0,000]` (`p_raw = 0,25`), **`ΔF1 = +0,001 [-0,013; +0,014]` (`p_raw = 0,25`, KTC chứa `0`)**. `Consensus` (`108 / 44 / 226`, `Consensus_1to1`: `108 / 42 / 226`) giảm `32,31%–35,38%` FP nhưng làm tụt Recall có ý nghĩa (`ΔR = -0,042`, `p_raw = 0,003906`) khiến `F1` giảm nhẹ (`0,444–0,446`).
  - `standard1280` (tái sử dụng kết quả `T4` đã lưu của từng khung `D6`): `Two-Zone (0,45) + T4` đạt `TP = 116, FP = 55, FN = 218`, `P = 0,678`, `R = 0,347`, `F1 = 0,459`, `FP/ảnh = 0,367` (nền khó `0,314`), **E2E Exact `31/35` (`88,57%`, `ΔE2E Exact = 0,00% [0,00%; 0,00%]`, `p = 1,0000`)**; so với `Single D6 + T4` (`123 / 70 / 211`): giảm thêm `21,43% [13,04%; 30,00%]` FP (`ΔFP/ảnh = -0,100 [-0,145; -0,054]`, `0/11/9`, `p_raw = 0,0009766`) và `ΔP = +0,041 [+0,017; +0,064]` (`p_raw = 0,0376`), nhưng giảm nhẹ Recall (`ΔR = -0,021 [-0,038; -0,007]`, `p_raw = 0,03125`), **`ΔF1 = -0,007 [-0,024; +0,007]` (`p_raw = 0,5693`, không vượt `Single D6`)**, đồng thời phải gánh thời gian chạy cả hai detector làm tổng độ trễ CPU tăng từ **`674,4 ms` lên `1.101,5 ms/ảnh`** (Det `894,6 ms` + OCR `206,9 ms`). `Consensus + T4` (`103 / 46 / 231`, `E2E Exact = 31/35`) giảm mạnh Recall (`ΔR = -0,060`, `p_raw = 0,0009766`) và làm tụt `F1` (`ΔF1 = -0,040`, `p_raw = 0,01508`). Kết quả hậu nghiệm này nhất quán hoàn toàn với Bảng 4.16 trên tập phát triển: `D6` đơn lẻ ở `standard1280` là điểm cân bằng tối ưu giữa kiểm soát nhận nhầm và độ trễ CPU.



## STREET-EVAL-CONFIRM-20261222 (cập nhật cờ xác nhận nhãn 162 ảnh đường phố phát triển; không chạy mô hình)

- **Lý do:** người dùng xác nhận 22/12/2026 đã tự xem hết 162 ảnh và yêu cầu cập nhật cờ.
- **Việc đã làm:** `python -X utf8 scripts/confirm_street_eval_labels_20261222.py --apply` đặt `human_confirmed = true` cho **84 file / 248 khung** trong `D:\TLCN\street-eval-20261106-v001\records`, tăng `revision`, thêm sự kiện `human_confirmation` (đặt cờ theo lô, không phải duyệt lại từng khung trong công cụ).
- **Giữ nguyên:** tọa độ khung, `annotation_origin = AI_visual_review`, `reviewer`, `class_checks` (nhóm con 52 ảnh/113 biển ở kiểm định độ nhạy dựa vào trường này), 95 bản ghi còn lại. 26 ảnh không có biển không có cờ để đổi, `class_checks` của chúng vẫn ghi người kiểm ban đầu là AI.
- **Kiểm:** 162 ảnh `complete`, 361 biển, 0 cờ `false`; nội dung khác không đổi. Các số đã đo không bị ảnh hưởng vì khung không đổi.
- **Sao lưu:** `D:\TLCN\street-eval-20261106-v001\backup-truoc-xac-nhan-20261222\`. Ghi chú "Mostly AI_visual_review (human_confirmed=false)" trong script và JSON kết quả cũ phản ánh trạng thái lúc chạy, không sửa.
