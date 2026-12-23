# Kết quả baseline OCR PARSeq-Ti — bằng chứng nhận ngày 08/10/2026

Baseline OCR real-only đã huấn luyện và đánh giá validation trên Google Colab với GPU NVIDIA A100-SXM4-40GB. Model dừng theo early stopping sau 18 epoch; checkpoint được chọn theo exact plate accuracy, cùng accuracy thì chọn CER thấp hơn. Theo lịch sử và quy tắc chọn này, best ở epoch 10. Checkpoint best đã được nạp lại và đánh giá trên toàn bộ 646 ảnh validation, cho kết quả khớp lịch sử train.

## Dữ liệu và cấu hình

| Mục | Cấu hình thực nghiệm |
|---|---|
| Dataset | OCR derived `20261005-v001-rd`, giữ split/group/transcript |
| Train | 5.211 ảnh thực; không dùng 4.252 ảnh generated trong run này |
| Validation | 646 ảnh thực; không loại prediction lỗi hoặc ảnh có Đ |
| Alphabet | `0123456789ABCDEFGHJKLMNPQRSTUVXYZĐ`, Đ khác D |
| Model | PARSeq-Ti pretrained, chuyển recognition head/text embedding theo ký tự, thích nghi positional embedding |
| Input | RGB fit-pad bilinear 64×192, padding114, /255 một lần rồi 2*x−1 |
| Train | Whole-string; identity augmentation; batch32, workers2, seed20261006, AMP |
| Optimizer | AdamW, peak LR1e-4, OneCycle theo số optimizer step; không scale LR thêm lần nữa |
| Budget | Tối đa20epoch, patience8; user chạy cell chừa thêm1giờ sau preflight |
| Stack | Python3.12.13, Torch2.2.1+cu121/TorchVision0.17.1+cu121, Lightning2.2.0.post0, timm0.9.16, NumPy1.26.4, Pillow10.2.0 |
| Source/bundle | PARSeq commit1902db043c029a7e03a3818c616c06600af574be; OCR isolation/2026.10.07.3 |

## Kết quả validation của checkpoint best

| Chỉ số | Giá trị |
|---|---:|
| Exact plate accuracy | **79,57%** (514/646 biển đúng toàn chuỗi) |
| CER | **6,53%** |
| Validation loss | 0,4097368782 |
| Epoch được chọn từ log | 10 |
| Epoch đã hoàn thành | 18 |
| Optimizer updates cuối | 2.934 |
| AMP skipped updates trong train | 0 |

Exact accuracy yêu cầu toàn bộ chuỗi dự đoán trùng nhãn; 132/646 biển còn sai ít nhất một ký tự. CER bằng tổng edit distance chia tổng số ký tự ground truth, không phải NED hoặc phần trăm biển sai. Validation được dùng chọn checkpoint nên đây chưa phải kết quả trên test cuối.

Trong output, 13 biển validation có Đ, 4 biển trong nhóm đó sai toàn chuỗi. Tên trường `D_stroke_errors` của helper đếm biển có Đ và prediction không exact; chưa chứng minh chính ký tự Đ sai ở cả bốn trường hợp. Có28 prediction ngắn hơn GT và10 prediction dài hơn GT; các mẫu này vẫn được tính trong metric. Toàn validation có layout `unknown` vì chưa xác nhận layout từng ảnh; không diễn giải subgroup một/hai hàng với support0 hoặc suy layout từ transcript/folder.

## Diễn biến train và hình minh họa

Train loss giảm từ1,3786 ở epoch1 xuống0,0301 ở epoch18. Validation loss thấp nhất theo log ở epoch5 (0,3957), rồi có xu hướng tăng; exact accuracy/CER sau epoch10 không cải thiện đủ quy tắc chọn checkpoint. Đây là dấu hiệu khớp train ngày càng chặt trong khi validation không cải thiện, hỗ trợ dừng và dùng best; chưa đủ để kết luận nguyên nhân nằm ở nhãn hoặc dữ liệu. Epoch5 và10 cùng accuracy79,57%, nhưng CER epoch10 thấp hơn (6,53% so7,16%), nên best theo protocol là epoch10 thay vì chọn theo minimum val loss.

![Train và validation loss](../artifacts/colab-experiments/OCR-TRAIN-20261008-001/loss.png)

![Validation exact plate accuracy](../artifacts/colab-experiments/OCR-TRAIN-20261008-001/accuracy.png)

![Validation CER](../artifacts/colab-experiments/OCR-TRAIN-20261008-001/cer.png)

[Ảnh ground truth và prediction validation](../artifacts/colab-experiments/OCR-TRAIN-20261008-001/validation_examples.png) gồm cả trường hợp sai và đúng. Đây là ảnh được helper lựa chọn minh họa, không phải phân bố ngẫu nhiên đại diện cho toàn validation.

## Tài nguyên và checkpoint

Tổng train compute từ log304,55s; validation trong18epoch30,81s; cộng335,36s, khoảng5,59phút. Chưa gồm setup/preflight, checkpoint, vẽ hình, Drive I/O và chờ người dùng; không gọi đây là walltime toàn thí nghiệm. Peak VRAM allocated trong train1,24GiB, reserved1,38GiB. Dataset được đọc từ local disk của Colab; artifact được đồng bộ Drive.

Run ID `ocr-baseline-20261007-v1`, identity `05886e8f91bd883aaa3d09a7379b82af243d97d22200b6e112eea62a3ed1c47a`. `last.pt` trên Drive đã load full-state/identity PASS sau train; epoch lưu nội bộ17 tương ứng epoch hiển thị18, global_step2934. `best.pt` có mặt ở Drive theo điều kiện cell validation, được phase nạp (ưu tiên bản local nếu có) và đánh giá thành công. Export summary/results, predictions và figures đã hoàn tất theo code phase/outputs; chưa nhận riêng các file summary.json/predictions_validation.csv hoặc full checkpoint SHA từ Drive để kiểm độc lập ngoài notebook.

Đây là model OCR đã fine-tune cho baseline, khác weights mini-run/pilot tạm. Checkpoint là full-state của helper dự án, cần nạp qua model factory/evaluation helper đúng phiên bản; không coi như checkpoint upstream chỉ có weights.

## Bằng chứng và giới hạn

[Notebook có output](../artifacts/colab-experiments/OCR-TRAIN-20261008-001/colab_ocr_parseq_tiny1.ipynb), SHA256 `3d2f7161000fbfbd91675e48499b92c649fd1ce6c43eafc1b9b234e67c01c165`. [Log18epoch CSV trích từ notebook](../artifacts/colab-experiments/OCR-TRAIN-20261008-001/metrics-from-notebook.csv), [metrics best validation](../artifacts/colab-experiments/OCR-TRAIN-20261008-001/validation-metrics.json), [tóm tắt và hash bằng chứng](../artifacts/colab-experiments/OCR-TRAIN-20261008-001/training-summary-from-notebook.json). PNG được trích từ outputs thực tế, không dựng số giả. Source/bundle trùng byte bản đã bàn giao; kiểm nbformat/AST và bản sao PASS, không train lại local.

Test được giữ tắt ở cell trước train; chưa có evaluation test trong bằng chứng. Chưa chạy so sánh generated hoặc tính accuracy toàn pipeline Detection→OCR. Không nhân metric hai bộ dataset để suy accuracy hệ thống. Cần giữ nguyên baseline và artifact, xem các lỗi validation để thiết kế thí nghiệm cải tiến riêng; không kéo dài run chỉ để đủ20epoch hoặc tự mở test để tune.
