# App duyệt ảnh S3

App chạy trên máy này và mặc định đọc gói S3 `PASS` có version lớn nhất trong `D:\TLCN\derived\vnlp-yolo`. Hiện tại đó là gói `-s3-v4` gồm 979 ảnh. Ảnh và CSV trong gói S3 được giữ nguyên; tiến độ lưu ở `artifacts/vnlp-s3-review/`.

## Chạy

Tại thư mục `TLCN-KLTN`:

```powershell
python -m scripts.vnlp_s3_review_app
```

Trình duyệt sẽ mở `http://127.0.0.1:8765/`. Nếu không tự mở, nhập địa chỉ đó. Dừng bằng `Ctrl+C` trong terminal. Có thể chọn gói khác bằng `--package <đường-dẫn-S3>` và nơi lưu khác bằng `--work <thư-mục>`.

## Cách duyệt

1. Lọc theo ưu tiên, trạng thái hoặc lý do; kiểm tra ảnh thu nhỏ, bbox và crop. Với exact/near group, mở **Ảnh liên quan** để so sánh.
2. Chọn kết luận và lưu. Chỉ cần một người duyệt; không cần nhập lý do hay đính kèm bằng chứng. `corrected_in_derived` cần biển số hoặc bbox đề xuất. Trạng thái `uncertain` vẫn giữ ảnh cách ly.
3. Nhấn **Xuất CSV** để tải file và lưu bản gốc tại `artifacts/vnlp-s3-review/review_decisions.csv`. CSV chứa các dòng đã được duyệt. Cột `reason` và hai cột reviewer thứ hai để trống; ba đường dẫn ảnh bằng chứng được điền tự động từ gói S3 để kiểm tra tính toàn vẹn. Tiến độ nháp nằm trong `review_progress.json`.

App từ chối gói S3 thay đổi queue/evidence manifest và kiểm hash ba ảnh trước khi lưu hoặc xuất quyết định. Không có tự động phê duyệt. CSV chưa hoàn chỉnh vẫn có thể xuất để giữ bản sao tiến độ, nhưng cần duyệt hết queue để hoàn tất lượt review. Sau đó chạy lại `vnlp_adjudicate.py` với `--decisions` trỏ tới CSV này và `--evidence-package` trỏ tới gói S3 đã xem, xuất vào thư mục version mới.
