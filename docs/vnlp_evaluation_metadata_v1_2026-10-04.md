# VNLP — cập nhật metadata đánh giá, phiên bản v1

Ngày tạo: 04/10/2026, múi giờ Asia/Saigon.

Đã tạo phiên bản metadata đánh giá riêng và **áp dụng đúng 5 đính chính layout từ hai hàng sang một hàng** cho các ảnh được giữ trong train/validation. Đây là thay đổi metadata dùng phân nhóm đánh giá; không phải thay đổi class detection, bbox, chuỗi ký tự biển số hoặc ảnh. Snapshot nguồn vẫn là `ba4aff09677284e7da8725a40fec95570bc63d72a600c598865c285a59ccda43`.

Artifact mới nằm trong thư mục `D:\TLCN\derived\vnlp-yolo\ba4aff09677284e7da8725a40fec95570bc63d72a600c598865c285a59ccda43-evaluation-metadata-v1`. Việc cập nhật chỉ đọc CSV, JSON và code nguồn audit để đối chiếu provenance. Không decode/rehash ảnh hoặc nhãn YOLO, không chạy preprocessing, không train và không đọc payload holdout.

| Phạm vi / chỉ tiêu | Bản cũ | Bản mới | Ý nghĩa |
|---|---:|---:|---|
| Tổng ảnh trong metadata train/validation | 33.507 | 33.507 | Giữ nguyên tập thành viên |
| Train | 29.784 | 29.784 | Không đổi partition/group |
| Validation | 3.723 | 3.723 | Không đổi partition/group |
| Train: layout một hàng | 98 | 102 | 4 record được đính chính |
| Train: layout hai hàng | 145 | 141 | Giảm đúng 4 record tương ứng |
| Validation: layout một hàng | 14 | 15 | 1 record được đính chính |
| Validation: layout hai hàng | 14 | 13 | Giảm đúng 1 record tương ứng |
| Train: layout chưa xác minh | 29.541 | 29.541 | Không suy từ tên thư mục |
| Validation: layout chưa xác minh | 3.695 | 3.695 | Không suy từ tên thư mục |
| Đính chính cho test | 0 | 0 | Giữ nguyên metadata test trong artifact cha |

Năm record thay đổi là M001, M070, M082, M116 thuộc train và M069 thuộc validation. M003 và M123 đã bị reviewer loại: chỉ giữ record quan sát trong phụ lục để truy xuất, không đưa lại vào dataset. M259 không thuộc tập đính chính layout và nhãn hiện có của ảnh đó được giữ nguyên.

Nguồn xác minh layout được ghi riêng trong `layout_provenance.csv`: 5 record từ xem toàn cảnh native và crop bbox bằng AI, 266 record có giá trị lịch sử từ heuristic của audit, 33.236 record chưa xác minh. Tên cột `layout` trong bảng tương thích cũ được giữ để thuận tiện join; người dùng bảng phải đọc kèm provenance. Không gọi cả 271 giá trị layout đã biết là nhãn ground truth được người xác minh.

Các nhóm layout chỉ được dùng để mô tả kết quả khi chưa có signoff độc lập của người. Số nhóm đủ lớn theo policy cũ không tự chứng minh đúng semantic của layout. Ngưỡng hỗ trợ 20 nhóm được kế thừa từ protocol cha, không phải cutoff chất lượng ảnh mới; những ô ít nhóm vẫn được báo là thiếu hỗ trợ. Không đổi group hoặc split để làm đẹp số lượng mẫu.

## File dùng cho lượt đánh giá tiếp theo

- [evaluation_slices.csv](D:/TLCN/derived/vnlp-yolo/ba4aff09677284e7da8725a40fec95570bc63d72a600c598865c285a59ccda43-evaluation-metadata-v1/evaluation_slices.csv): cùng schema bảng slices train/validation cũ, đổi đúng 5 ô `layout`.
- [layout_provenance.csv](D:/TLCN/derived/vnlp-yolo/ba4aff09677284e7da8725a40fec95570bc63d72a600c598865c285a59ccda43-evaluation-metadata-v1/layout_provenance.csv): image ID, source SHA-256, snapshot, layout trước/sau, cơ sở đánh giá và trạng thái human signoff.
- [evaluation_protocol.json](D:/TLCN/derived/vnlp-yolo/ba4aff09677284e7da8725a40fec95570bc63d72a600c598865c285a59ccda43-evaluation-metadata-v1/evaluation_protocol.json): bản bổ sung protocol, ràng buộc SHA-256 của protocol cha, master split và bảng mới.
- [changes.json](D:/TLCN/derived/vnlp-yolo/ba4aff09677284e7da8725a40fec95570bc63d72a600c598865c285a59ccda43-evaluation-metadata-v1/changes.json): danh sách 5 thay đổi và 2 record bị loại không được đưa lại.
- [slice_support.csv](D:/TLCN/derived/vnlp-yolo/ba4aff09677284e7da8725a40fec95570bc63d72a600c598865c285a59ccda43-evaluation-metadata-v1/slice_support.csv): số ảnh và số group cho từng nhóm train/validation, tính lại từ metadata mới.
- [checks.json](D:/TLCN/derived/vnlp-yolo/ba4aff09677284e7da8725a40fec95570bc63d72a600c598865c285a59ccda43-evaluation-metadata-v1/checks.json): trạng thái `PASS_METADATA_ONLY` và hash các đầu ra. `provenance.json` lưu hash đầu vào, code và phạm vi yêu cầu.

Khi tích hợp evaluator, chọn bảng mới qua `evaluation_protocol.json`, kiểm hash và join bằng `image_id`, đối chiếu `group_id`/partition; đọc cả `layout_provenance.csv`. Những trường small, brightness, prefix, folder, plate validation status và các policy không liên quan layout vẫn theo bản cha. **Bản mới chưa được tự động nạp vào loader/evaluator hiện hữu**, và bản bổ sung này không kế thừa hoặc tự gia hạn phê duyệt thực thi benchmark gắn với artifact cũ.

## Kiểm chứng đã hoàn tất

- 10 kiểm tra logic cập nhật đạt: chặn test, sai SHA, sai snapshot, duplicate record, sai layout gốc, giả human signoff và đổi partition; giữ ảnh bị loại ngoài bảng.
- Kiểm tra độc lập đầu ra bằng chương trình không import builder: 33.507 ID khớp bảng cha; đúng 5 ô thay đổi và toàn bộ ô khác giống hệt; không có ID test trong bảng mới; partition/group giữ nguyên; số ảnh và số group từng slice tính lại khớp.
- SHA-256 của 10 file đầu ra được xác minh; hash các metadata đầu vào không thay đổi trong lượt tạo và kiểm tra. Đây là kiểm chứng metadata, không phải kiểm lại toàn bộ byte ảnh/nhãn hiện tại. S7/split PASS vẫn là bằng chứng kiểm định lịch sử.

[Kết quả kiểm chứng độc lập](C:/Users/PC/OneDrive/Documents/ChatGPT/TLCN-KLTN/docs/vnlp_evaluation_metadata_v1_verification_2026-10-04.json).

Code tạo phiên bản: [vnlp_version_evaluation_metadata.py](C:/Users/PC/OneDrive/Documents/ChatGPT/TLCN-KLTN/scripts/vnlp_version_evaluation_metadata.py). Script từ chối ghi đè version đã tồn tại. Kiểm tra logic từ project bằng runtime Python đã cấu hình:

```powershell
& 'C:\Users\PC\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' -B -X utf8 -m unittest discover -s tests -p test_vnlp_version_evaluation_metadata.py -v
```

Rollback bằng chọn lại `benchmark_dataset/slices.csv` và protocol cha của split-v1; không cần sửa ảnh hoặc chia lại dataset. Runtime readiness chưa được kiểm trong tác vụ này. Bước kế tiếp là tích hợp và xác minh loader/evaluator đọc đúng các artifact đã chọn, trước khi bắt đầu train. Chưa có kết quả mAP, accuracy hoặc CER mới.
