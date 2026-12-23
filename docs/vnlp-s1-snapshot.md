# Snapshot VNLP giai đoạn S1

Phần triển khai này chỉ bao gồm giai đoạn S1 trong `D:\TLCN\detection\audit\_raw_report\10_preprocessing_plan.md`. Giai đoạn này không tạo nhãn ảnh, xóa bản trùng, thay đổi kích thước ảnh, chia tập, tăng cường dữ liệu hoặc huấn luyện mô hình.

## Kiểm tra chỉ đọc

```powershell
python scripts\vnlp_snapshot.py --source 'D:\TLCN\detection' --inventory 'D:\TLCN\detection\audit\_raw_report\inventory.csv' --preflight
```

Lệnh `--preflight` loại toàn bộ cây thư mục `audit` ở cấp đầu của nguồn, rồi đối chiếu đường dẫn, dung lượng và thời điểm sửa đổi của 37.301 file với `inventory.csv`. Lệnh cũng tái tạo digest audit cũ theo đúng thứ tự dòng và cách ghép trường bằng tab, xuống dòng của audit. Giá trị `content_sha_verified: false` cho biết bước này **chưa hash byte nội dung nguồn**.
Vì chưa có output được duyệt và chưa đối chiếu SHA-256, `--preflight` ghi G01–G03 là `NOT_RUN`, không tuyên bố các gate này đã đạt.

## Tạo snapshot đầy đủ sau khi đường dẫn output được duyệt

Chỉ định thư mục output **đã được phê duyệt** và nằm ngoài nguồn. Đường dẫn dưới đây mới là phương án đề xuất, chưa được duyệt:

```powershell
python scripts\vnlp_snapshot.py --source 'D:\TLCN\detection' --inventory 'D:\TLCN\detection\audit\_raw_report\inventory.csv' --output-root 'D:\TLCN\derived\vnlp-yolo'
```

Lệnh đọc và tính SHA-256 cho từng file hai lượt, theo khối 1 MiB. Nó đối chiếu đường dẫn, dung lượng, thời điểm sửa đổi và SHA-256 với audit; kiểm tra file mới hoặc file bị mất; rồi xuất bản nguyên tử từ `.vnlp-s1-staging` sang `<output-root>/<snapshot_id>`. Lệnh từ chối ghi đè snapshot đã xuất bản. Nếu có lỗi, `checks.json` và `run.jsonl` trong thư mục staging ghi kết quả để máy đọc được.
Khi chạy đầy đủ thành công, `checks.json` ghi G01–G03, số byte nguồn thực đọc ở từng lượt hash và thời gian chạy. Kết quả CLI còn báo tổng số byte của các file output đã xuất bản.

Để tiếp tục sau khi xử lý nguyên nhân khiến lần chạy trước gián đoạn, thêm `--resume`. Khi tiếp tục, chương trình hash lại mọi file nguồn và so sánh từng shard đã có theo byte trước khi tin dùng. Vì vậy, `--resume` bảo đảm kiểm tra lại dữ liệu nhưng không tiết kiệm thời gian đọc nguồn.

Output gồm `source_snapshot.json`, `source_files.csv`, `checks.json`, `run.jsonl`, `config.json` và `shards/*.json`. `snapshot_id` mới là SHA-256 của JSON UTF-8 dạng gọn: khóa được sắp xếp, đường dẫn POSIX chuẩn hóa Unicode NFC, các bản ghi được sắp theo byte UTF-8 của đường dẫn, có `schema_version` và `serialization_version` tường minh. Digest audit cũ lại hash các dòng phân tách bằng tab theo thứ tự trong CSV. Hai digest dùng cách tuần tự hóa khác nhau; việc chúng khác nhau **không phải bằng chứng nguồn bị thay đổi**.

## Phạm vi đã kiểm tra và dung lượng

Kiểm tra chỉ đọc ngày 2026-09-23 đã đạt: 37.301 file nguồn, trong đó có 37.297 file JPG. Digest audit cũ tái tạo được là `0a57be01b19bfccafb41389465cc755bda8a693031043e9155e1e6951070875d`. Tổng dung lượng byte nguồn là 3.736.151.581 byte (khoảng 3,736 GB hệ thập phân); lần chạy đầy đủ sẽ đọc ít nhất hai lần lượng này.

Theo các bản ghi audit, manifest canonical dài 7.806.619 byte và `source_files.csv` dự kiến dài 5.419.294 byte. Tổng metadata, gồm cả các shard, ước tính khoảng 21–25 MB. Việc xuất ảnh ở giai đoạn sau nằm ngoài S1 và sẽ cần thêm khoảng 3,736 GB cùng dung lượng dự phòng. Lệnh `--preflight` không tạo đường dẫn output đề xuất.

Chạy fixture test bằng `python -m unittest discover -s tests -p test_vnlp_snapshot.py -v`.
