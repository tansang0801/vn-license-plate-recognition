# Thiết kế bước fine-tune OCR với dữ liệu bổ sung (nhánh T3) — 2026-11-15

Trạng thái: **thiết kế + code đã sẵn, CHƯA chạy Colab.** Mọi con số "kỳ vọng" bên dưới là đề xuất/suy luận, không phải kết quả đo.

## 1. Câu hỏi
Thêm 207 ảnh crop biển số thu thập ngoài (nhãn do công cụ gán, 76 ảnh người đã xác nhận) vào tập train có làm F/T1 đọc tốt hơn trên ảnh thật không?

## 2. Dữ liệu bổ sung (đã đóng gói, bản sao, nguồn gốc không bị sửa)
- `artifacts/extra-train-20261115/` (`images/` + `labels.tsv` cột `path, text, label_status`; `manifest.json`, `excluded.csv`, `labels_meta.csv`). Tạo bằng `scripts/package_extra_train_set.py` từ `artifacts/ai-collected-filtered-20261115/labels_checked.csv`.
- 207 ảnh = 213 ảnh đã lọc trừ 6 ảnh có ký tự `?` (không train được ký tự chưa đọc). Trạng thái nhãn: 76 `nguoi_xac_nhan_dung`, 131 `chua_kiem_thu_cong`. Ký tự nhãn: chỉ `0-9` và `A-Z` (không có Đ).
- Giới hạn đã biết: trong 207 ảnh có 94 ảnh từ bộ Kaggle `maitam/vietnamese-traffic-signs` (giấy phép/nguồn chưa xác minh); 20 ảnh GitHub (14 từ VIETNAMESE_LICENSE_PLATE) chưa so trùng VNLP toàn bộ; 79 Wikimedia, 14 Kaggle bộ khác; so trùng dHash chỉ thô. **Chưa đủ để đưa vào kết quả cuối của luận văn nếu giấy phép không rõ** — xem mục 7.

## 3. Các nhánh
| Nhánh | Dữ liệu train | Augmentation | Vai trò |
|---|---|---|---|
| T1 | train hiện tại (5.211 ảnh, số từ phiên trước) | 3D warp | **đối chứng** |
| T3 | train hiện tại + 207 ảnh bổ sung | 3D warp (giống T1) | nhánh thử nghiệm |

Mọi thứ khác giữ nguyên với T1: init từ F, 8 epoch, batch 32, LR 2e-5, weight decay 0.01, AdamW + cosine, `NUM_WORKERS=0`. Khác biệt duy nhất là dữ liệu. Cùng seed cho hai nhánh; **tối thiểu 3 seed mỗi nhánh** (T1 đã có 2 seed cũ 528–535/edit 316–320; chạy thêm T1 ở seed mới cùng phiên với T3 để đối chứng cùng điều kiện). `EXTRA_REPEAT=1` mặc định (ảnh bổ sung chỉ xuất hiện 1 lần/epoch).

Thực hiện: mục 1 của notebook `notebooks/colab_ocr_tilt3d_finetune.ipynb` đặt `EXTRA_TRAIN_DIR` (thư mục đã upload lên Drive), `RUN_ARMS=("T1","T3")`, `EXTRA_SEEDS=(...)`, `RUN_ID` mới cho mỗi phiên (tránh nhặt lại checkpoint cũ).

## 4. Đánh giá
- **Cổng chọn `best.pt` (giữ nguyên)**: `val_real` exact ≥ 523 và edit ≤ 333, `val_tilt` edit < F. Test không dùng để chọn.
- Báo cáo thêm (đo sẵn trong notebook): kết quả theo nhóm độ rộng crop, McNemar ghép cặp T3 vs F và T3 vs T1 trên `val_real`.
- `val_street` (40/113 nhãn AI, chưa người xác nhận) và `val_hard` (nhãn VNLP, quá dễ): chỉ tham khảo định tính, **không dùng để chọn hay so sánh chính thức**.
- Không có tập đánh giá nào do người xác nhận cho ảnh nhỏ/nghiêng ngoài `val_real`; vì vậy lợi ích (nếu có) trên miền ảnh ngoài phân phối train hiện tại **không đo được ở bước này**.

## 5. Kỳ vọng (suy luận, chưa đo) và tiêu chí kết luận
- 207 ảnh ≈ 4% số mẫu mỗi epoch và đến từ phân phối khác val_real; thay đổi trên 646 ảnh val nhiều khả năng nằm trong nhiễu seed của T1 (±~3 ảnh exact, ±~2 edit trên 2 seed đã có).
- Kết luận đề xuất sau khi có ≥3 seed mỗi nhánh:
  - T3 ≥ T1 cả mean exact lẫn mean edit và khoảng seed không chồng lấn → ghi "có dấu hiệu cải thiện", vẫn nêu cỡ mẫu seed nhỏ.
  - Còn lại (chênh lệch trong nhiễu) → ghi "không phân biệt được với T1"; không đưa vào báo cáo như một cải thiện.
  - T3 thấp hơn T1 rõ rệt → xem lại nhãn `chua_kiem_thu_cong`; không tự loại ảnh theo kết quả val.
- Rủi ro: nhãn sai trong 131 ảnh chưa kiểm (mẫu `high` ngẫu nhiên 0/50 sai cho thấy tỉ lệ sai thấp nhưng chưa loại trừ; ước lượng thô ≤~6% cho nhóm `high`).

## 6. Ghi chép bắt buộc sau mỗi lần chạy
Mỗi phiên ghi vào `docs/nhat-ky-thuc-nghiem-colab.md`: RUN_ID, seed, nhánh, số ảnh train (5.211 + 207), `label_status` (76/131), hash `labels.tsv` (`manifest.json`), kết quả từng seed, quyết định cổng.

## 7. Việc người dùng cần quyết trước khi chạy
1. Đồng ý chạy Colab (không chạy khi chưa được đồng ý).
2. Upload `artifacts/extra-train-20261115/` lên Drive và đặt đường dẫn vào `EXTRA_TRAIN_DIR`.
3. Chấp nhận dùng ảnh có giấy phép chưa xác minh cho thử nghiệm nội bộ; trước khi đưa mô hình/ dữ liệu vào báo cáo cần xác minh giấy phép Kaggle `vietnamese-traffic-signs` (hoặc loại 94 ảnh đó và chạy lại với 113 ảnh còn lại).
4. (Tùy chọn) kiểm tay thêm 131 ảnh chưa kiểm, ưu tiên `low`/`medium`.
