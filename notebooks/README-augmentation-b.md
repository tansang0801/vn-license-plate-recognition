# Notebook thử augmentation hình học — 11/10/2026

File chạy: `D:/TLCN/notebook/train_vnlp_archive9_augmentation_b.ipynb`.
Notebook tự chứa ba helper có SHA256; không cần upload helper riêng.
Baseline và checkpoint cũ vẫn giữ nguyên. Chưa có model B được train.

## Cách chạy trên Colab

1. Upload notebook mới lên Colab, chọn GPU A100. Dùng **gói sealed VNLP+archive9** đã dùng cho run YOLO11n: `vnlp_archive9_20261007-v001_colab.zip`; không dùng ZIP detection/OCR cũ chỉ vì cùng loại ảnh. Gói có 29.942 train và 3.723 validation, cùng manifest/runtime/QA. SHA256: `d755dfce3aaa03745a8ae633fb268d7195356379083f5d412471f1fbdd7259fa`.
2. Trong cấu hình, điền `ZIP_DATA_PATH` đúng file Drive hiện có. Kiểm `DRIVE_RUN` là thư mục run mới. Lần đầu giữ `AUGMENTATION_PROFILE='B'`, `RESUME_PATH=None`, `RUN_TRAINING=False`, `RUN_PILOT=False`, `RUN_TEST=False`. Batch 8, workers 2, seed 20261007, input 640, tối đa 50 epoch/patience 10 giống baseline merged.
3. Chạy lần lượt setup → helper → Mount Drive/stage → manifest → audit checksum → ảnh/bbox trước và sau. Dữ liệu được giải nén vào `/content`; train đọc local, Drive lưu kết quả. Setup chỉ dành Colab. Nếu setup yêu cầu restart, chạy lại các cell khởi tạo sau restart.
4. Nhìn các ảnh minh họa và bảng `applied/retries/fallback`. Sau khi xác nhận khung bao đúng, đổi `PREVIEW_REVIEWED=True` **trong cell xác nhận ngay dưới ảnh** rồi chạy cell đó. Nếu sửa cấu hình, chạy lại manifest/audit/preview; không bỏ gate.
5. Chạy forward, CUDA NMS và smoke loss/backward FP32. Những bước này không cập nhật optimizer và không tạo model đã fine-tune. Có thể bật `RUN_PILOT=True` để đo 5 batch warmup + 20 batch; pilot dùng model tạm rồi bỏ.
6. Khi các kiểm trên đạt, tạo cell ngay trước cell train với `RUN_TRAINING=True`, rồi chạy cell train có sẵn. Không lấy model smoke/pilot hoặc checkpoint cũ làm initialization B. Run mới dùng pretrained COCO YOLO11n cùng provenance/hash.
7. Sau train chạy validation best và biểu đồ. Notebook lưu precision, recall, mAP50, mAP50–95, loss/LR/epoch, checkpoint và ảnh prediction validation. Không có loader đánh giá test trong notebook này; test cuối cần protocol riêng sau khi chốt mô hình.

Torch/TorchVision tham chiếu là `2.11.0+cu130 / 0.26.0+cu130`, Ultralytics `8.3.241`, theo output run YOLO11n đã nhận. Notebook không tự đổi Torch/CUDA; nếu core khác, cell train dừng để chốt stack thí nghiệm trước. Phân biệt driver GPU với CUDA build của Torch. Đây là stack train Colab, khác môi trường inference CPU trong app.

## B làm gì với ảnh và nhãn?

Giữ brightness V gain 0,8–1,2 như baseline. Mỗi lượt ảnh train có 50% cơ hội thêm scale 0,7–1,3, xoay ±5°, dịch ±5%. Letterbox và hình học được gộp trong một phép warp bilinear từ RGB gốc, padding 114. Bốn góc của từng bbox dùng cùng ma trận với ảnh; lấy khung chữ nhật bao ngoài phần còn thấy và đưa về YOLO normalized xywh. RGB và `/255` thực hiện một lần; trainer không resize/normalize hoặc augment thêm.

Nếu bất kỳ bbox bị cắt hơn 10% diện tích hình chữ nhật đã biến đổi hoặc cạnh nhỏ hơn 2 px, lấy lại phép biến đổi tối đa 8 lần; nếu vẫn không đạt, dùng preprocessing baseline. Không bỏ bbox hay sửa file nhãn. Do lấy lại/fallback, phân bố các phép được chấp nhận có thể khác phân bố lấy mẫu ban đầu, nhất là ảnh nhiều biển/chạm biên; log ghi rõ. Bbox xoay là khung bao theo annotation ban đầu, không phải nhãn polygon biển số được gán lại bằng người.

Nhánh A và toàn validation dùng chính adapter sealed cũ. Khi B không được chọn/fallback, tensor cũng đi qua adapter cũ. Áp dụng B không phải triển khai chiến dịch S8; không đổi protocol S8. 26 ứng viên partial-plate vẫn có trạng thái `QA_PENDING`, không tự sửa/loại.

## Lưu kết quả và resume

Mỗi epoch đồng bộ `results.csv`, log, fingerprint/environment/membership, checkpoint `best.pt`, `last.pt`, `weights/resume-last.pt`; `augmentation-epochs.json` lưu ảnh đã thấy, số phép thử/áp dụng/fallback/cắt bbox, bbox bỏ và optimizer updates. Một số matrix/visibility mẫu được lưu riêng theo epoch. Các ảnh preview, full resolved versions và source helper được chép vào inputs của run.

Mỗi mốc audit, preview, smoke và pilot hoàn tất cũng lưu một thư mục riêng có thời gian UTC tại `MyDrive/TLCN/preflight/RUN_ID/`, kèm event/config/hash và kiểm bản sao đọc lại. Vì vậy có bằng chứng trước khi train và khi mất phiên. Khi một cell lỗi trước khi hoàn tất mốc lưu, giữ output lỗi hoặc tải notebook có output để bổ sung nhật ký; không coi mốc đó đã PASS.

Khi mất phiên: mở lại **cùng notebook/profile/RUN_ID/config**, chạy setup/helper/stage/audit/preview/smoke trước, đặt `RESUME_PATH = DRIVE_RUN/'weights'/'resume-last.pt'` trong cell mới ngay trước train, rồi bật `RUN_TRAINING=True`. Không chạy lại cấu hình đặt `RESUME_PATH=None` ở giữa. Dùng `resume-last.pt` còn optimizer; không dùng best hoặc last đã strip. Fingerprint kiểm dataset, helper, pretrained, profile, tham số và môi trường; đổi bất kỳ điều kiện thí nghiệm phải dùng run mới.

Resume native khôi phục optimizer/epoch/scheduler, không chỉ load weights. Augmentation và thứ tự sampler xác định theo seed/epoch/image ID. Không cam kết bitwise GPU hoặc khôi phục toàn bộ global RNG; tracker EarlyStopping native qua phiên có giới hạn như baseline. Bản đồng bộ gần nhất theo epoch không chứa các bước dở dang sau mốc đó.

## Đối chứng A/B

Chạy chính notebook với profile A và RUN_ID khác, cùng model COCO, seed, dataset, preprocessing nền, optimizer và stack. Không resume checkpoint B sang A hay lấy model B làm initialization A. Giữ cùng cấu hình giới hạn epoch/patience; báo cả số epoch, optimizer updates và ảnh đã thấy thực tế, vì early stopping có thể làm hai run khác ngân sách. Nếu cần kết luận ở cùng số bước, phải chốt phép thử fixed budget riêng trước khi chạy.

Không kết luận augmentation cải thiện chỉ từ ảnh preview hoặc so với run cũ khác môi trường. Theo dõi recall/mAP50–95 và lỗi bỏ sót/khung lệch trên validation; muốn chứng minh ứng dụng ngoài miền cần bộ ảnh thật có GT độc lập. Sáu ảnh đã dùng để chọn hướng cải tiến không còn là test độc lập.

## Kiểm local đã có

Xem [báo cáo có ảnh](D:/ChatGPT/TLCN-KLTN/docs/ban-giao-augmentation-b-2026-10-11.md) và [kiểm chứng CPU](D:/ChatGPT/TLCN-KLTN/artifacts/augmentation-b-20261011-v001/verification.json). 31 test + 6 subtest đạt; đã kiểm 16 ảnh train và 2 ảnh validation thật. Tách kiểm CPU/fixtures khỏi smoke CUDA, train, validation toàn bộ và resume qua phiên Colab còn phải chạy. Không cài package, tải model/dataset hay train local.
