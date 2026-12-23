# Tổng hợp các lượt train baseline và cải tiến

Ngày tổng hợp: 08/11/2026 (Asia/Saigon). Nội dung được đối chiếu từ nhật ký Colab, notebook lưu output và các báo cáo từng run. Chỉ gọi là train khi vòng optimizer thực sự chạy; preflight, smoke, pilot và đánh giá inference được tách riêng.

## Detection

| # | Run / mục tiêu | Dữ liệu và thay đổi | Cách train / thông số chính | Kết quả và ghi chú |
|---|---|---|---|---|
| D1 | `detection-baseline-20261006-v1` — baseline YOLO11s, 07/10 | 29.784 train + 3.723 validation; dữ liệu phát hiện ban đầu, chưa có bộ bổ sung hard-case/background. | Khởi tạo YOLO11s COCO, một lớp plate; ảnh 640; batch 32, workers 2; AdamW, peak LR 0,001; AMP; tối đa 100 epoch, patience 15; seed 20261006. | Dừng sớm ở epoch 27, best epoch 12. Validation: P 0,997586; R 0,999194; mAP50 0,995000; mAP50–95 0,847446. Chưa có test cuối. |
| D2 | `merged-yolo11n-s20261007-20261008-v001` — chuyển sang cohort gộp, 09/10 | 29.942 train + 3.723 validation (tăng ròng 158 ảnh train so với D1); gói VNLP + archive9. Audit kỹ thuật đạt; chất lượng ngữ nghĩa vẫn QA_PENDING. | Đổi YOLO11s → YOLO11n; khởi tạo pretrained COCO; 640; batch 8; SGD LR 0,01, momentum 0,937; FP32/AMP off; tối đa 50 epoch, patience 10; seed 20261007. Run ban đầu bị ngắt và sau đó resume từ epoch 27; không đổi recipe khi resume. | Resume thêm 11 epoch, tổng log đến epoch 37 rồi early stopping. Đánh giá lại best: P 0,999390; R 0,999463; mAP50 0,994978; mAP50–95 0,848282. Epoch tạo best không xác minh được do trạng thái early-stopping được khởi tạo lại khi resume. Prediction lỗi hậu kỳ, không phải lỗi train. Không so trực tiếp với D1 để quy công cho riêng dataset vì model, optimizer, batch, AMP, seed và recipe đều đổi. |
| D3 | `merged-yolo11n-augB-s20261007-20261011-v001` — thử augmentation hình học B, 12/10 | Giữ đúng 29.942 train + 3.723 validation như D2; không thêm ảnh. Giữ brightness gain V 0,8–1,2; mỗi ảnh train có 50% cơ hội scale 0,7–1,3, xoay ±5°, dịch ±5°. Biến đổi bbox cùng ảnh; nếu cắt quá 10%/cạnh dưới 2 px thì thử lại tối đa 8 lần, nếu vẫn không đạt thì fallback preprocessing baseline. | YOLO11n pretrained COCO mới, không khởi tạo từ checkpoint D2; 640; batch 8, workers 2; SGD LR 0,01, FP32; tối đa 50 epoch, patience 10; seed 20261007. Geometry custom trong loader, các augmentation Ultralytics khác không chồng thêm. | Best epoch 36, dừng epoch 46; 5,607 giờ. Validation: P 0,998439; R 1,000000; mAP50 0,994766; mAP50–95 0,854010. Không có nhánh A đối chứng cùng budget/điều kiện nên chưa thể khẳng định B gây ra mức thay đổi so với D2. Checkpoint và artifacts đã được checksum đối chiếu Drive theo completion report. |
| D4 | `merged-yolo11n-hardcases209-s20261007-20261016-v002` — fine-tune ảnh bổ sung đã duyệt/định vị, 17/10 | 29.942 train cũ + 209 ảnh bổ sung = 30.151 train; giữ 3.723 validation cũ. ZIP bổ sung gồm 74 ảnh cũ + 135 ảnh mới, 639 bbox; không cộng lại ZIP 74 riêng. Có 50 nhãn draft, 5 mẫu từng bị loại được đưa lại, 14 cờ liên quan overlap; không có negative background. | Fine-tune từ best D3; reset optimizer/scheduler, không resume run D3. YOLO11n, 640; batch 8 FP32; SGD LR 0,001, lrf 0,1, warmup 1; tối đa 20 epoch, patience 5; seed 20261007; augmentation B; mỗi ảnh bổ sung xuất hiện đúng 1 lần/epoch, không oversample. | Train 11 epoch, best epoch 6; early stopping; 1,527 giờ. So sánh validation cùng 3.723 ảnh: mAP50–95 từ 0,854010 xuống 0,851524 (giảm khoảng 0,2486 điểm phần trăm); precision/recall thay đổi rất ít. Chưa chứng minh cải thiện tổng thể; checkpoint đã được user notebook so hash Drive và eval. Lượt train ban đầu có lỗi vẽ biểu đồ Polars sau vòng train; train đã chạy nhưng trạng thái kết thúc chuẩn cần phân biệt với lỗi hậu xử lý. |
| D5 | `yolo11n-bg544-s20261007-20261023-v001` — fine-tune thêm nền khó, 21–23/10 | 30.585 train = 30.150 positive + 435 ảnh nền BDD; 109 ảnh nền giữ riêng làm development holdout; 3.723 validation positive giữ nguyên. Tập nền do AI review, chưa được người xác nhận. | Fine-tune từ best D3, YOLO11n; 640, batch 8 FP32, SGD LR 0,001, momentum 0,937, lrf 0,1, warmup 1; 20 epoch; augmentation B; các augmentation mặc định Ultralytics như mosaic/flip/HSV tắt để dùng loader riêng. | Trên 109 nền ở conf 0,25: FP boxes 78→3, ảnh có FP 61→2. Trên positive validation: mAP50–95 0,854010→0,852689; recall 1,000000→0,999731. Cải thiện rõ trên holdout nền này, nhưng có giảm nhẹ metric positive và chưa chứng minh trên test độc lập/toàn cảnh đường phố. |
| D6 | `yolo11n-street-x3-m1-s20261007-20261107-v001` — thêm ảnh đường phố dạng tile, 07/11 | 32.038 train duy nhất = 30.585 dữ liệu trước + 1.453 tile; 817 tile có biển/1.095 bbox và 636 tile nền. 3.723 validation cùng 109 holdout nền được giữ riêng. Các tile được lặp ×3 trong sampler (mỗi epoch 34.944 lượt), không nhân bản file ZIP. | Fine-tune từ M0 = best D5; YOLO11n, 640, batch 8 FP32, SGD LR 0,001; tối đa 20 epoch/patience 5; seed 20261007; augmentation B; mosaic/flip/HSV tắt. Bị ngắt sau epoch 8 rồi resume từ `resume-last.pt`, kết thúc epoch 10. | Best epoch 5; validation cũ mAP50–95 khoảng 0,850, so M0 khoảng 0,853 (không tệ đi nhiều nhưng giảm nhẹ). Street-eval 162 ảnh/18 video ở 1280: M0 P/R 0,405/0,718, 381 FP; M1 0,698/0,709, 111 FP. FP giảm 71%, recall tổng gần giữ; recall biển <20 px giảm 0,627→0,530. Ở 640, recall không cải thiện. Đây là run cải thiện FP ngoài miền, không giải quyết hết biển nhỏ. |

## OCR (để bao quát các lượt train của đề tài)

| Run | Dữ liệu / thay đổi | Cách train | Kết quả |
|---|---|---|---|
| `ocr-baseline-20261007-v1` — 08/10 | 5.211 ảnh thực train, 646 ảnh thực validation; không dùng 4.252 ảnh generated. | PARSeq-Ti; ảnh 64×192, whole-string; batch 32; AdamW peak LR 1e-4/OneCycle; AMP; tối đa 20 epoch/patience 8; seed 20261006. | Dừng epoch 18, best epoch 10. 514/646 chuỗi đúng (79,57%), CER 6,5284%. Test không chạy. |
| `OCR-CER-IMPROVE-20261102-002` — ba nhánh A/B/C | Cùng 5.211 real train + 646 real validation; ZIP cùng danh tính dataset được notebook kiểm lại. | Thử A: augmentation nhẹ + lấy mẫu đều; B: augmentation + tăng lấy mẫu fallback; C: như B + label smoothing 0,1. Đây là thay đổi phương pháp/regularization/sampling, không thêm ảnh. | A tốt nhất CER 6,3190% (523/646 đúng, 332 edit); B 6,3951% (523 đúng, 336 edit); C 6,3951% (518 đúng, 336 edit). Cả ba không đạt gate exact≥526 và edit≤343; `selected=null`, checkpoint không được lưu theo logic cũ. |
| `OCR-FOCUSED-20261103-001` | Cùng 5.211 real train + 646 validation; bỏ generated. | Train nhánh A trong 8 epoch; sau đó so M2/A và tổ hợp trọng số 50/50 với refinement 1/2. | Theo tiêu chí CER đã chốt, A thuần + refinement 1 được chọn: 523 biển đúng, 333 edit, CER 6,3380%; giảm 12 edit so với M2, nhưng đúng ít hơn 3 biển. Chỉ là chọn trên validation, không phải kết luận test. |

## Những lượt không tính là train hoàn chỉnh

- Detection preflight, smoke, mini-run 8 update, resume probe và pilot ngày 06/10: kiểm môi trường/tích hợp/tốc độ; không phải baseline chất lượng.
- Detection run archive9 resume ngày 09/10 là đoạn tiếp tục D2, không phải một thí nghiệm độc lập. Một lần trước đó bị gate `Run đã có checkpoint` chặn trước `trainer.train()`.
- OCR staging notebook các ngày 07–08/10 dừng vì thiếu archive/path hoặc môi trường; không có metric train. OCR preflight/pilot cũng không phải train chất lượng.
- Các lượt đo inference/configuration trên model đã lưu không thay đổi trọng số, không xếp thành train.

## Kết luận rút ra từ chuỗi thử nghiệm

1. Baseline đầu tiên là YOLO11s/A640; sau đó đồng thời đổi dataset cohort và recipe sang YOLO11n. Vì có nhiều thay đổi cùng lúc, không dùng hai baseline để kết luận riêng hiệu ứng dữ liệu.
2. Augmentation B giữ dữ liệu cũ và thêm geometry có điều kiện, nhưng không có nhánh A cùng điều kiện làm đối chứng. Điểm validation cao hơn một chút không chứng minh augmentation là nguyên nhân.
3. Fine-tune 209 ảnh trên validation cũ không làm mAP50–95 tốt hơn; dấu hiệu thực nghiệm không ủng hộ chỉ thêm hard-cases nhỏ rồi fine-tune theo recipe hiện tại.
4. Thêm background negatives giúp giảm FP rõ trên đúng 109 ảnh nền holdout, nhưng vẫn đánh đổi một lượng nhỏ recall/mAP trên validation positive. Nhãn background hiện AI-reviewed, cần lưu ý.
5. Thêm street tiles ×3 giúp giảm FP đáng kể trên street-eval khi chạy 1280, trong khi recall tổng gần giữ; recall biển cực nhỏ giảm và kết quả 640 không khá hơn. Hướng triển khai nếu cần là ưu tiên inference độ phân giải cao, đồng thời mở rộng/duyệt dữ liệu biển <20 px; chưa thay model app chỉ dựa vào validation.

## Nguồn chi tiết

- [Nhật ký thực nghiệm Colab](nhat-ky-thuc-nghiem-colab.md)
- [Kết quả Detection baseline YOLO11s](nhat-ky-thuc-nghiem-colab.md#det-train-20261007-001)
- [Kết quả merged YOLO11n/archive9](ket-qua-detection-vnlp-archive9-2026-10-09.md)
- [Thiết kế và kết quả augmentation B](../notebooks/README-augmentation-b.md), [completion report](../artifacts/colab-experiments/DET-AUG-WATCH-20261012-001/completion-report.md)
- [Thiết kế fine-tune 209 ảnh](../notebooks/README-hardcases-finetune.md), [log Colab](../artifacts/hardcase-train-log-20261017-v001/README.md), [đánh giá](../artifacts/hardcase-colab-evaluation-20261017-v001/README.md)
- [Đánh giá fine-tune nền](ket-qua-background-finetune-2026-10-23.md)
- [Nhật ký street fine-tune/evaluation](nhat-ky-thuc-nghiem-colab.md#2026-11-07--fine-tune-m1-street-3-tren-colab-a100-ket-qua-train)
- [Kết quả OCR baseline](ket-qua-baseline-ocr-2026-10-08.md), [nhật ký OCR cải tiến](nhat-ky-thuc-nghiem-colab.md#2026-11-03--ghi-bo-sung-luot-colab-ocr-cer-improve-20261102-002)

**Lưu ý đối chiếu:** các metric validation đến từ các cohort/checkpoint khác nhau; các số street-eval là đánh giá riêng trên ảnh ngoài miền. Không gộp thành một thứ hạng chung và không gọi validation mAP là accuracy toàn ứng dụng.

## Phân loại cách cải thiện (bổ sung)

| Loại | Đã làm | Kết quả đo được |
|---|---|---|
| Thêm dữ liệu | 209 ảnh khó (16/10); 435 ảnh nền BDD (23/10); 1.453 ô đường phố ×3 (07/11) | Ảnh nền và ô đường phố giảm mạnh nhận nhầm (street-eval 1280: precision 0,40 → 0,70, FP −71%). 209 ảnh khó không cải thiện (chỉ 0,7% mỗi epoch, có nhãn nháp) |
| Đổi cách train | Augmentation B (11/10); cắt ô 640 và lấy mẫu ×3 (07/11); OCR: tách hàng biển hai dòng (02/11); OCR: trộn trọng số và tinh chỉnh khi giải mã (03/11) | Cải thiện nhỏ: Augmentation B +0,6 điểm mAP50–95; OCR giảm CER khoảng 0,2 điểm |
| Đổi thông số | Đổi YOLO11s → YOLO11n; lr 0,01 khi train, 0,001 khi fine-tune; patience 5 | Chưa so sánh riêng từng thông số; lần đổi model bị lẫn với việc đổi dataset |
| Đổi cách chạy (không train) | imgsz 640 → 960 → 1280; chế độ chia ảnh trong app | Recall street-eval 0,31 → 0,72 (M0); đây là cải thiện lớn nhất cho bỏ sót |

Chưa thử: YOLO11s trên dữ liệu đường phố; ảnh đường phố ban đêm và trời mưa; OCR dùng 4.252 ảnh sinh cùng ảnh thật.

## Danh mục checkpoint (file model ↔ lần train)

Ngày lập: 08/11/2026. Nguồn: thư mục `C:\Users\PC\Downloads\model detection best` (tên file đã được người dùng đổi một phần).
Cách xác định lần train: đọc `train_args.name`, `date`, `epoch` lưu trong chính file; riêng hai file định dạng `plate-training-state/1`
(`task` = detection hoặc ocr) không có tên run nên đối chiếu theo `epoch`, kích thước và nhật ký. Mã băm là SHA256 đầy đủ, tính ngày 08/11/2026.

### Detection (YOLO)

| Tên chuẩn | Lần train | Căn cứ nhận diện | SHA256 | Kích thước |
|---|---|---|---|---:|
| det-01-yolo11s-baseline-20261007 | YOLO11s baseline (DET-TRAIN-20261007-001), mAP50–95 84,74% | `task: detection`, epoch 11 (từ 0) khớp best epoch 12; **không có tên run** nên là suy luận | `80a2313f85677eb877fc2b644f21b9f40ad9c204073ef54818629d6903f8d6cf` | 163.926.001 |
| det-02-yolo11n-archive9-20261008 | `merged-yolo11n-s20261007-20261008-v001` | `train_args.name`, date 2026-10-08 | `dad0c2b7ab12f01f7f46f6cecadf65ce952baeb5c24b2598c83ef4b23cbda235` | 5.465.498 |
| det-03-augB-20261011 | `merged-yolo11n-augB-s20261007-20261011-v001` (augmentation B) | `train_args.name`, date 2026-10-11; SHA khớp nhật ký | `0ddd9fb2d951204ba73bc02fea7c754c7815e82a2db6c89dc93b42c295f5acc3` | 5.466.714 |
| det-M0-bg544-20261023 | `yolo11n-bg544-s20261007-20261023-v001` (M0, fine-tune ảnh nền BDD) | `train_args.name`, date 2026-10-23; SHA khớp nhật ký | `7e861ab33804f2c588a08e915dfc61a479be730f0c89b482f20bcc00aa67a00f` | 5.463.322 |
| det-M1-street-20261107 | `yolo11n-street-x3-m1-s20261007-20261107-v001` (M1, fine-tune đường phố) | `train_args.name`, date 2026-11-07 | `cdc80f9f0bfe47990b3b17d6bfb75478ee444142e3dfa9ec957b9bc8ab124e1e` | 5.462.042 |
| **KHÔNG PHẢI MODEL** | `resume-probe-55c02d5f8f` (thử resume 2 epoch, 17/10) | `train_args.name` | `003db171af340c8aa574faba028948fec10de7f63ade44e4e84cad910a98df30` | 5.460.378 |

Không có trong thư mục: model fine-tune 209 ảnh khó (17/10, không cải thiện). Bản gốc ở Drive:
`MyDrive/TLCN/runs/merged-yolo11n-hardcases209-s20261007-20261016-v002/weights/best.pt`.

### OCR (PARSeq-Ti)

| Tên chuẩn | Lần train | Căn cứ nhận diện | SHA256 | Kích thước |
|---|---|---|---|---:|
| ocr-01-baseline-20261008 | OCR-TRAIN-20261008-001, 514/646 (79,57%), CER 6,53% | `task: ocr`, epoch 9 (từ 0) khớp best epoch 10; bản đầy đủ có optimizer, **không có tên run** | `e17b251683af3cd853e15b5f2542a95e94936d79030812152348095307ac068a` | 74.446.192 |
| ocr-02-m2-dbscan-20261102 | OCR-DBSCAN-REPACK-20261102-001 (M2), 526/646, CER 6,57% | Khớp SHA ghi trong nhật ký; epoch 7 | `4a0126a333ffeb4d11f590fb94f48ee5a59af107851504d25b78833cd1a134e5` | 24.253.575 |
| ocr-03-focused-20261103 | OCR-FOCUSED-20261103-001 (`best.pt`), 523/646, CER 6,34% | Khớp SHA ghi trong nhật ký; epoch 8; **đang dùng trong app** | `6ac518eca24c7dad62579bf0d40451f779648b0611e15d9f286d273e870fd6ea` | 24.237.314 |

### Đang dùng trong app (`D:\app\models`)

- Detection: `detection/best.pt` = M1 (SHA bắt đầu `cdc80f9f`), kiểm ngày 08/11/2026.
- OCR: `ocr/best.pt` = Focused (theo nhật ký 03/11).
- Để quay lại M0: `det-M0-bg544-20261023`.
