# Bắt đầu fine-tune YOLO11n từ best.pt của bạn

Bộ chuẩn bị ngày **23/10/2026**, chưa chạy train. Notebook mới tạo run riêng và giữ nguyên model đang dùng trong app.

## 1. Upload đúng hai file lên Google Drive

| File local trong thư mục này | Nơi đặt trên Drive |
|---|---|
| vnlp_bdd_background_20261023_v001_colab.zip — khoảng **3,75 GB** | MyDrive/TLCN/datasets/vnlp_bdd_background_20261023_v001_colab.zip |
| best.pt | MyDrive/TLCN/models/detection/best.pt |

ZIP mới **đã gộp dữ liệu cũ, bổ sung dương và nền cả hai lượt**. Không nạp thêm ZIP209, ZIP300 hay dataset cũ vào notebook này. Nếu Drive có file cùng tên nhưng khác SHA, dùng file mới được bàn giao.

Mở https://colab.research.google.com → **File → Upload notebook** → chọn **train_yolo11n_background_finetune.ipynb** trong thư mục này. Chọn một GPU trong **Runtime → Change runtime type**; A100 nếu tài khoản có. Mount đúng tài khoản chứa hai file trên. Nếu dùng đường dẫn khác, sửa ZIP_DATA_PATH và INITIAL_WEIGHTS tại mục 1.

## 2. Chạy notebook theo thứ tự

1. Chạy **mục 1–5**: cấu hình, setup, helper, mount/stage, kiểm dữ liệu. Nếu setup yêu cầu Restart session, làm theo rồi đặt RUN_SETUP=False và chạy lại từ mục 1. Setup giữ Torch/vision của Colab và kiểm binary/NMS; không tự thay CUDA.
2. Chạy preview **mục 6**, xem ảnh dương và nền. Sửa **PREVIEW_REVIEWED=True** trong chính cell xác nhận bên dưới, rồi chạy cell đó. Không tạo thêm cell False trùng phía sau.
3. Chạy smoke **mục 7**. Cả batch mixed và all_background phải đạt, không có optimizer update.
4. Tại **mục 8**, sửa **RUN_RESUME_PROBE=True** rồi chạy. Probe dùng 6 ảnh/2 epoch/6 updates ở run riêng; phải PASS. Không dùng checkpoint probe làm model chính.
5. **Mục 9 là train chính.** Lần đầu giữ RESUME_EXISTING_RUN=False và RESUME_PATH=None. Trong cell train, sửa **RUN_TRAINING=True** rồi chạy. Không chạy lại cấu hình giữa lúc train.
6. Khi train kết thúc, ở **mục 10** sửa **RUN_EVALUATION=True** rồi chạy. Chạy tiếp **mục 11** để so hash bản lưu Drive và xuất receipt. Giữ notebook có output và thư mục run để báo cáo.

## Dữ liệu được dùng

- Cả hai lượt có **602 mẫu**: 299 crop + 3 toàn cảnh cũ + 300 crop mới.
- Sau kiểm bổ sung, **58 mẫu cũ có cờ pHash được để riêng**; cờ này chưa phải xác nhận trùng. Còn **544 mẫu nền AI duyệt**: **435 train**, **109 development holdout** để đo nhận nhầm trước/sau.
- Train có **30.585 ảnh = 30.150 ảnh dương + 435 nền**. Ảnh dương gồm 29.942 gốc và 208 bổ sung. Loại riêng một ảnh có bbox khoanh bảng tên COOLRAY đã biết sai trong derivative này; không sửa dữ liệu gốc.
- Validation cũ giữ nguyên **3.723 ảnh** để chọn best. 109 ảnh nền giữ riêng không được train hay dùng chọn checkpoint. Test cũ chỉ có metadata, không có ảnh/nhãn test trong ZIP.
- Nền ghi AI_visual_review, human_confirmed=false. Các cờ QA và nguồn dương còn lại được lưu trong source-provenance.json. Không coi checksum là bằng chứng mọi nhãn đều đúng.

## Recipe và checkpoint

Khởi tạo từ best.pt của bạn, reset optimizer và tạo run mới. Recipe khởi điểm: **640, batch 8, FP32, SGD lr0=0.001, 20 epoch, patience 5**. Mỗi ảnh một lượt/epoch, nền khoảng 1,42%, không oversample ngầm.

Giữ augmentation B: sáng 0,8–1,2; xác suất hình học 0,5; scale 0,7–1,3; xoay ±5°; dịch ±5%. Nhãn dương được biến đổi theo ảnh và không rơi bbox; target nền vẫn rỗng. Nguyên tắc dùng nền để giảm FP tham khảo [tài liệu Ultralytics](https://docs.ultralytics.com/yolov5/tutorials/tips-for-best-training-results); chưa có bằng chứng recipe này cải thiện model của bạn.

Run trên Drive: **TLCN/runs/yolo11n-bg544-s20261007-20261023-v001**. Mỗi epoch lưu results.csv, train.log, augmentation-epochs.json với số lượt ảnh từng nhóm, updates và LR; lưu checkpoint cùng generation/receipt được đọc lại SHA. Preflight và probe ở thư mục riêng.

Nếu bị ngắt: giữ cùng notebook/config/run ID/stack, chạy lại các bước kiểm rồi bật RESUME_EXISTING_RUN=True ở mục 9 để lấy generation verified. Sau đó bật train. **Không dùng best.pt để resume**, không resume run cũ hoặc run đã completed. resume-last.pt giữ training model, EMA, optimizer FP32, scheduler, scaler, RNG, sampler và early stop.

## Đọc kết quả

Mục 10 so initial và best mới trên cùng validation cũ, cùng 640/FP32/NMS 0,7. Tập nền báo FP/ảnh và tỷ lệ ảnh có FP ở confidence 0,25/0,4/0,5; không báo mAP/precision giả trên tập chỉ có âm. Xem cả nhận nhầm lẫn bỏ sót trước khi thay model app. Notebook không tự thay model.

109 ảnh nền là development holdout sau mining và AI duyệt, không phải test cuối độc lập. Validation cũ còn hạn chế QA/cờ nguồn; không chứng minh độc lập cảnh tuyệt đối. Chưa chạy setup/CUDA/train/full validation trên Colab; CPU fixtures không chứng minh run A100 sẽ hoàn tất.

## Kiểm chứng và SHA

Đã đạt **20 CPU fixtures + 20 kiểm tra bàn giao**, kiểm CRC/SHA của cả 68.845 thành viên ZIP, nbformat/AST và helper nhúng. Không cài package, tải model/dataset hay train local.

- ZIP SHA256: `63eff1d766ea6210d702f621d9f30278d84bb1d2082e4e87f022f5dc9759bb8e`
- best.pt SHA256: `0ddd9fb2d951204ba73bc02fea7c754c7815e82a2db6c89dc93b42c295f5acc3`
- Bằng chứng: D:/ChatGPT/TLCN-KLTN/artifacts/background-finetune-20261023-v001.

Xem thêm VERIFICATION.md trong cùng thư mục. Dữ liệu và model nguồn giữ nguyên; không phát lệnh tắt máy ở lần chuẩn bị này.


## Sửa lỗi smoke mục 7 (23/10/2026)

Nếu notebook đã mở gặp `AttributeError: 'dict' object has no attribute 'box'`, thay toàn bộ code cell mục 7 bằng nội dung `FIX-smoke-cell7.py` trong thư mục bàn giao, rồi chạy lại cell đó. Giữ phiên Colab hiện tại; không cần chạy lại setup hoặc giải nén.

Bản notebook mới đã thêm `get_cfg(overrides=pr.training_args(CTX, PRETRAINED))` vào model tạm và đặt `model.criterion=None` trước khi tính loss. Checkpoint nạp để inference chỉ có dict cấu hình rút gọn; loss cần namespace chứa đầy đủ box/cls/dfl. Đây là lỗi ở cell smoke được tạo, không phải bằng chứng checkpoint hỏng.

Đã tái hiện lỗi với best.pt thật trước sửa. Sau sửa, vòng smoke đúng từ notebook chạy CPU với ảnh 640 cho cả mixed và all_background, loss/backward hữu hạn, gradient khác 0, không cập nhật optimizer và SHA checkpoint giữ nguyên. 19 CPU fixtures và 19 kiểm tra bàn giao đạt. Chưa xác nhận lại CUDA trong phiên Colab của bạn.


## Sửa import NMS khi đánh giá mục 10 (23/10/2026)

Ultralytics 8.3.241 đặt non_max_suppression trong ultralytics.utils.nms. Nếu mục 10 lỗi ImportError từ ultralytics.utils.ops, thêm ba dòng sau vào đầu chính cell mục 10, giữ RUN_EVALUATION=True rồi chạy lại cell đó:

```python
from ultralytics.utils.nms import non_max_suppression
import ultralytics.utils.ops as ultra_ops
ultra_ops.non_max_suppression = non_max_suppression
```

Hoặc thay toàn bộ code mục 10 bằng FIX-evaluation-cell10.py. Không chạy lại train/setup/helper. Bản sửa thêm tên tương thích trong bộ nhớ, dùng chính NMS chuẩn của phiên bản đã pin; giữ nguyên nội dung/hash helper để không làm sai fingerprint của run đã hoàn tất. Notebook bàn giao mới đã có sửa này, mặc định đánh giá vẫn tắt. Đã kiểm đủ 109 ảnh nền trên CPU với best.pt khởi tạo thật, không cập nhật trọng số, helper/checkpoint hash không đổi; chưa chạy lại phần so sánh model fine-tune trên CUDA.
