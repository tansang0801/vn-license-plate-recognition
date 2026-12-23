# Đánh giá độ đầy đủ ngữ cảnh và tư liệu để viết tiểu luận

> **Cập nhật 06/11/2026:** người dùng chốt tiểu luận viết theo **những gì đã làm thực tế**, không theo kế hoạch 13 tuần / câu hỏi nghiên cứu tháng 9. Bản nháp theo hướng này: [tieu-luan/ban-nhap-tieu-luan-2026-11-06.md](tieu-luan/ban-nhap-tieu-luan-2026-11-06.md). Các mục "còn thiếu" bên dưới chỉ còn là gợi ý bổ sung, không phải yêu cầu bắt buộc; quan trọng nhất vẫn là kết quả test.

Ngày kiểm: 06/11/2026 (Asia/Saigon). Phạm vi: các phiên Claude Code trong dự án, memory, `docs/`, `plans/`, `reports/`, `D:\app`. Không sửa dữ liệu, không chạy model.

## 1. Kết luận ngắn

- **Ngữ cảnh: chưa đầy đủ từ đầu.** Các phiên đã nắm giai đoạn 04/10 → 06/11/2026. Giai đoạn **tháng 9/2026** (chốt đề tài, đề cương, kế hoạch 13 tuần, báo cáo tiến độ 14–15/09) có trong thư mục `plans/`, `reports/` nhưng trước hôm nay chưa phiên nào đọc và chưa có trong memory.
- **Tư liệu: đủ để viết khoảng 60–70% tiểu luận** (tổng quan, dữ liệu, phương pháp, kết quả trên validation, app). **Chưa đủ để viết chương kết quả cuối** vì còn thiếu các số đo mà chính đề cương đã cam kết (mục 4).

## 2. Các phiên trong dự án đã đọc gì

| Phiên | Nội dung đã nạp |
|---|---|
| `4c0b3954` (phiên chính, detection) | Link ChatGPT `cx_6aecaef9…` → file lịch sử `docs/lich-su-chatgpt-codex-2026-11-05.md` (04/10–04/11); kế hoạch detection 6 lớp; câu hỏi fine-tune vs xử lý nhiễu (06/11) |
| `36592428` (phiên OCR) | Link `cx_6aecb40b…`; thống nhất phiên này chuyên OCR |
| `899743ce` (phiên này) | 3 link "Kiểm tra chất lượng hai bộ dữ liệu" (04–08/10); bản kiểm này |
| `4d12eed7`, `aeea17f6` | Câu hỏi "Claude Code là gì"; fork của phiên chính, không thêm nội dung |

Nguồn nhật ký thực nghiệm đầy đủ: `docs/nhat-ky-thuc-nghiem-colab.md` (từ DET-PREFLIGHT-20261006).

## 3. Giai đoạn tháng 9 chưa được nạp (cần đưa vào tiểu luận)

- **Tên đề tài** (`plans/khao-sat-chot-de-tai-thiet-ke-giai-phap-vnlp.md`, 08/09): *Tối ưu hóa quy trình nhận dạng biển số xe Việt Nam một hàng và hai hàng trên ảnh tĩnh bằng YOLO, OCR và thuật toán gom cụm.* (Bản 07/09 trong `plans/README.md` ghi tên hơi khác — cần chốt một tên thống nhất với đề cương đã nộp.)
- **Câu hỏi nghiên cứu**: gom cụm theo tọa độ dọc để tách một/hai hàng rồi sắp thứ tự có giảm CER, tăng Full Plate Accuracy so với thứ tự OCR mặc định không, đặc biệt với biển hai hàng, mà không làm giảm biển một hàng.
- **Thiết kế ban đầu**: YOLO → **PaddleOCR** → **K-Means 1D** → sắp thứ tự → chuẩn hóa; demo **Streamlit + SQLite quản lý xe Vào/Ra**.
- **Kế hoạch 13 tuần** (`plans/tlcn-13-tuan.md`) với mốc bằng chứng từng tuần.
- **Dữ liệu ban đầu**: `data/VN-LicensePlate-Raw-v1` (6.788 ảnh Kaggle sau lọc trùng), blueprint VNLP 37.297 ảnh.
- **Báo cáo tiến độ**: `reports/Bao-cao-tien-do-tim-hieu-VNLP.docx`, `reports/Bao-cao-tien-do-ALPR-cap-nhat.docx`.

Thực tế triển khai đã đổi: PaddleOCR → **PARSeq-Ti**, K-Means 1D → **DBSCAN** trên connected components + repack hai hàng (lý do ở `docs/danh-gia-baseline-ocr-va-gom-cum-2026-11-01.md`). Tiểu luận phải giải thích sự thay đổi này.

**Xác nhận của người dùng ngày 06/11/2026:** K-Means, PaddleOCR và demo Vào/Ra + SQLite **không bắt buộc**. Chỉ cần trình bày chúng là thiết kế ban đầu, nêu lý do đổi sang PARSeq-Ti + DBSCAN. App hiện tại (Detection / OCR / Detection+OCR) đủ làm phần demo.

## 4. Đối chiếu với cấu trúc tiểu luận

| Chương | Trạng thái | Tư liệu có sẵn |
|---|---|---|
| 1. Tổng quan, bài toán, phạm vi | **Đủ** | `plans/khao-sat-chot-de-tai…` (khó khăn, phạm vi, tài liệu tham khảo), `docs/danh-gia-baseline-ocr-va-gom-cum…` §4 |
| 2. Cơ sở lý thuyết (YOLO, PARSeq, DBSCAN/K-Means, metric) | **Đủ phần lớn** | Định nghĩa Precision/Recall/mAP/CER/FPA ở `khao-sat` §5; tài liệu DBSCAN, Laroca, Baek… |
| 3. Dữ liệu | **Đủ** | Báo cáo QA nguồn `docs/chat-luong-du-lieu-nguon-*`, `ket-qua-xu-ly-du-lieu-2026-10-05.md`, `gop-vnlp-archive9-2026-10-07.md`, `kiem-tra-khop-anh-nhan-ban-gop-2026-10-08.md`, `docs/dataset-plan/phases/` |
| 4. Phương pháp | **Đủ** | Pipeline detection, augmentation B, `thiet-ke-baseline-ocr-yolo-dbscan-2026-11-01.md` |
| 5. Thực nghiệm & kết quả | **Một phần** — chỉ có validation | `nhat-ky-thuc-nghiem-colab.md`; các mục thiếu ở §5 |
| 6. Ứng dụng demo | **Đủ** (Vào/Ra không bắt buộc) | `D:\app` (Detection / OCR / Detection+OCR, Streamlit), tài liệu trong `D:\app\docs` |
| 7. Kết luận, hạn chế | Viết được sau khi có §5 | |

## 5. Các phần còn thiếu (đo lường chưa có)

Ưu tiên theo mức chặn việc viết:

1. **Kết quả trên tập test** — chưa chạy lần nào (detection và OCR). Kế hoạch tuần 12 yêu cầu chạy test cho cả baseline và phương pháp đề xuất đã khóa cấu hình.
2. **Tách kết quả theo một hàng / hai hàng** — câu hỏi nghiên cứu xoay quanh điểm này, nhưng OCR validation đang có `layout unknown 646`, subgroup support 0. Cần gán nhãn layout cho 646 ảnh validation (và test).
3. **Ablation gom cụm công bằng** — đã có B0 514/646 (CER 6,53%) và M2 526/646 (CER 6,57%), nhưng cần một bảng so sánh rõ cùng điều kiện: không gom cụm vs DBSCAN. K-Means không bắt buộc (chỉ là đối chứng tùy chọn). Hiện CER M2 không tốt hơn B0; cần phân tích trung thực.
4. **End-to-end** (ảnh toàn cảnh → biển → chuỗi) — chưa đo; `thiet-ke-baseline-ocr-yolo-dbscan-2026-11-01.md` (dòng 328) ghi rõ cần bộ ảnh có cả bbox và transcript.
5. **Thời gian xử lý (latency)** của từng khối — chưa có bảng đo chuẩn.
6. ~~Demo Vào/Ra + SQLite~~ — không bắt buộc (xác nhận 06/11).
7. **Nhãn chưa xác nhận hết**: 26 ảnh biển ở mép (bản gộp), 3.808 ảnh archive9 để ngoài, nhãn train chưa kiểm thủ công toàn bộ — ghi vào phần hạn chế.

## 6. Việc đề xuất tiếp theo (chưa thực hiện)

1. ~~Xác nhận phạm vi bắt buộc~~ — đã xác nhận 06/11: K-Means, PaddleOCR, demo Vào/Ra không bắt buộc.
2. Gán nhãn layout một/hai hàng cho OCR validation → chạy lại đánh giá B0 và M2 theo subgroup (không cần train lại).
3. Khóa cấu hình, chạy test một lần cho detection và OCR.
4. Dựng bộ ảnh end-to-end nhỏ có GT và đo latency.
5. Song song: viết trước chương 1–4 từ tư liệu đã có.
