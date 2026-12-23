# Dùng notebook trên Google Colab

1. Mở [Google Colab](https://colab.research.google.com/), chọn **Upload notebook**, tải `train_vnlp_archive9_colab.ipynb`.
2. Chọn **Runtime → Change runtime type → GPU**.
3. Upload `artifacts/colab-detection-20261008/vnlp_archive9_20261007-v001_colab.zip` vào **MyDrive/TLCN/**. Gói khoảng 3,5 GB, chỉ có ảnh/nhãn train–validation cùng manifest, runtime và QA. Không cần tải tập test.
4. Chạy lần lượt cấu hình, thư viện, Drive, giải nén, manifest, audit, overlay và forward. Nếu phiên đã import thư viện cũ, notebook yêu cầu restart session rồi chạy lại.
5. Giữ mặc định để thử bản gộp. Sau khi xem kiểm tra và QA, đổi **RUN_TRAINING=True**, chạy lại cell cấu hình rồi chủ động chạy cell training. Nếu đổi cohort/run ID, chạy lại từ phần manifest.
6. Kết quả nằm ở **MyDrive/TLCN/runs/<RUN_ID>/**. Đánh giá chỉ dùng validation VNLP chính.

`FULL_HASH_CHECK=True` kiểm toàn bộ ảnh/nhãn của cohort. Nếu False, mọi nhãn vẫn kiểm toàn bộ, hash/decode ảnh chỉ là mẫu; báo cáo ghi đúng phạm vi. Adapter xác minh hash từng ảnh/nhãn khi nạp training.

Nếu đã có thư mục giải nén trên Drive: đặt `COPY_TO_LOCAL=False`, sửa `DATA_ROOT` tới thư mục đó. Cấu trúc gói có `master_split.csv`, `benchmark_dataset/images/{train,validation}`, `benchmark_dataset/labels/{train,validation}`, `runtime`, `qa`, `docs` ngay dưới DATA_ROOT. Các đường dẫn Windows trong manifest chỉ giữ provenance, không dùng để đọc ảnh trên Colab.

Để tiếp tục sau khi Colab ngắt, dùng cùng **RUN_ID** và cấu hình, đặt:

```python
RESUME_PATH = DRIVE_ROOT / 'runs' / RUN_ID / 'weights' / 'resume-last.pt'
RUN_TRAINING = True
```

Notebook kiểm fingerprint trước khi resume và khôi phục từ epoch đã lưu hoàn chỉnh. `resume-last.pt` giữ optimizer trước bước strip cuối của Ultralytics; `last.pt` sau khi hoàn tất có thể đã mất optimizer. Run hoàn tất không resume. Nếu thay batch/model/phiên bản hoặc dataset, dùng RUN_ID mới; notebook không âm thầm đổi tham số để né OOM.

Để so sánh baseline, đổi `COHORT='vnlp_only'`, RUN_ID mới, giữ các tham số và pretrained initialization. Hai cohort dùng cùng 3.723 ảnh validation. Điền hai thư mục kết quả thực vào `COMPARE_RUNS` để tạo bảng so sánh; không có số liệu trước khi chạy.

**Nhãn còn chờ QA nội dung.** 26 ứng viên partial plate được hiển thị nhưng không tự loại hay sửa. Precision/recall/mAP so với nhãn hiện tại không chứng minh nhãn hoàn toàn đúng, cũng không chứng minh archive9 giúp tăng chất lượng trước khi có kết quả.

Tác vụ tạo notebook không huấn luyện dài, không cập nhật optimizer, không đọc payload test hoặc sửa dataset đã chốt. Bằng chứng local nằm trong `artifacts/colab-detection-20261008/local-verification.json`; mount Drive/GPU Colab và full training cần được xác minh trên phiên Colab thực.

Tham khảo: [Ultralytics custom trainer](https://docs.ultralytics.com/usage/engine/), [training/resume](https://docs.ultralytics.com/modes/train/), [Colab FAQ](https://research.google.com/colaboratory/faq.html). Mã tích hợp được đối chiếu với Ultralytics 8.3.241; tài liệu hiện tại có thể khác phiên bản đã pin.
