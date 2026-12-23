# Fine-tune YOLO11n640 — gói bổ sung209, v002

[Notebook đã cập nhật](D:/TLCN/notebook/train_yolo11n_hardcases_finetune.ipynb). Gói đúng do người dùng đính chính là **detection_supplement_209_20261016_v002.zip**. Gói này đã gồm **74 ảnh cũ +135 ảnh mới,639bbox**. Nạp một lần:29.942train gốc+209=**30.151train**, giữ **3.723validation**. Không cộng thêm ZIP74. Gói bổ sung không có validation, không train riêng.

## Upload đúng ba tệp vào Drive mới

| Tệp local | Nơi trong MyDrive |
|---|---|
| [Parent ZIP](D:/ChatGPT/TLCN-KLTN/artifacts/colab-detection-20261008/vnlp_archive9_20261007-v001_colab.zip) | TLCN/datasets/vnlp_archive9_20261007-v001_colab.zip |
| [ZIP209](D:/TLCN/hard-cases/combined-supplement-20261016-v002-all135/detection_supplement_209_20261016_v002.zip) | TLCN/datasets/detection_supplement_209_20261016_v002.zip |
| [best.pt hiện tại](D:/app/models/detection/best.pt) | TLCN/models/detection/best.pt |

SHA256:

```text
parent: d755dfce3aaa03745a8ae633fb268d7195356379083f5d412471f1fbdd7259fa
ZIP209: 3e4973991e1913a0d720552913221bc32e2b7cd6d802ea4027113652e72e8ca2
best:   0ddd9fb2d951204ba73bc02fea7c754c7815e82a2db6c89dc93b42c295f5acc3
```

Mount tài khoản chứa ba tệp. Đổi đường dẫn qua ZIP_DATA_PATH, SUPPLEMENT_ZIP_PATH, INITIAL_WEIGHTS ở cấu hình; Files→Copy path là đường dẫn file mount, link folder web không thay thế được. Không bỏ SHA để dùng ZIP đã chỉnh sửa. Helper nhúng sẵn.

## Trạng thái nguồn giữ nguyên

74ảnh cũ có quyết định duyệt. 135ảnh mới có nhãn định vị AI; chấp nhận đưa ảnh vào không có nghĩa đã kiểm từngbbox. Metadata giữ **50ảnh nhãn nháp,5ảnh từngloại được đưa lại,14cờ pHash gần validation/test hoặc cùng nhóm**. Nạp đủ209 theo ZIP, không tự lọc hoặc đổi cờ thành nhãn sạch. pHash là sàng lọc, chưa phải kết luận trùng; chưa được khẳng định validation độc lập hoàn toàn. Không mở test để rà bằng mắt. Các trạng thái được lưu source-review-flags.json và hiển thị trước train.

Cảnh báo từ74 cũ: tim-ten-chu-xe-qua-bien-so.jpg / img_ace47905dc39f4de45f9364849fd6d25 khoanh bảng tên mẫu xe COOLRAY thành plate. Giữ nhãn nguồn, đưa vào preview/label-content-review.json; cần rà/chốt quy tắc trước train. Nếu sửa/loại phải tạo package/manifest/hash/count mới. Không coi nhãn nháp là background; gói hiện0negative.

## Thứ tự chạy

1. Mở Colab, chọn một GPU A100. Lần đầu RESUME_PATH=None, train/pilot/probe/evaluation/test đềuFalse. RunID mới: merged-yolo11n-hardcases209-s20261007-20261016-v002. Khởi tạo từ best augmentationB hiện tại, reset optimizer/scheduler, không resume run lịch sử.
2. Cấu hình→setup→helper. Pin Ultralytics8.3.241/NumPy2.2.6/OpenCVheadless4.12.0.88/Pillow11.0.0 và PINS phụ. Giữ Torch/vision runtime; EXPECTED_CORE tham chiếu runB2.11.0+cu130/0.26.0+cu130. Nếu khác, chốt cặp tương thích cho run mới và kiểm smoke, không bỏ fingerprint khi resume. Setup báo module cũ thì Restart session, RUN_SETUP=False, chạy lại từ cấu hình.
3. Mount/stage→merge→fullaudit: copy ZIP và giải nén trên /content, allowlist đúng schema v2. Thiếu marker do ngắt thì dùng stage mới, không giải nén đè. Phải thấy30.151train/3.723val,209bổ sung/639bbox; audit33.874cặp/34.439bbox. Sai một hash/format/dimension/bbox thì dừng, không tự bỏ mẫu.
4. Rà cờ nguồn và preview ảnh cũ/mới. Chỉ sau khi xem/chốt các cảnh báo mới đặt PREVIEW_REVIEWED=True trong cell xác nhận sẵn có. Không biến xác nhận xem preview thành tuyên bố tất cả nhãn hoàn hảo.
5. SmokeGPU: đúng YOLO11n1class, weights khớp, tensor/normalization một lần, forward/NMS/loss/backward hữu hạn,0optimizerupdate. Model tạm không làm initialization chính.
6. Pilot tùy chọn: cell mới ngay trên pilot đặt RUN_PILOT=True; chạy pilot sẵn có.5warmup+20batch loss/backward,0optimizerupdate; chưa gồm validation/optimizer/Drive, không cam kết thời gian epoch.
7. Mini-run/resume: cell mới ngay trên probe đặt RUN_RESUME_PROBE=True, chạy cell sẵn có.4train/2val/2epoch/4updates ở run riêng, có ảnh trong135 mới. Dừng có chủ đích sau epoch1, đọc generation Drive, so trainingweights/EMA/optimizer/scheduler/scaler/RNG/sampler/earlystop/globalstep rồi chạy epoch2. Phải PASS; không dùng weights/metric probe làm baseline.
8. Tạo cell ngay trước train chính:

```python
RUN_TRAINING = True
```

Rồi chạy cell train có sẵn. Không chạy lại cấu hình ở giữa vì nó đặt cờFalse. Recipe khởi điểm20epoch/patience5,batch8FP32,SGDlr0.001/lrf0.1/warmup1,nbs8/accumulate1. Mỗi epoch đủ30.151ảnh đúngmộtlần,209bổ sung≈0,693%, không oversample ngầm. Đủ20epoch tối đa603.020lượt ảnh/4.180lượt bổ sung/75.380updates; earlystop ghi ngân sách thực. Không gọi đây là đối chứng chỉ thay dataset với run lịch sử khác recipe.

## Checkpoint, báo cáo và resume

TLCN/runs/RUN_ID giữ results.csv/train.log/augmentation-epochs.json (ảnh cũ/bổ sung đã thấy,actualupdates/LR), inputs/config/env/membership/source/preview. Preflight có timestamp ở TLCN/preflight/RUN_ID; probe ở TLCN/resume-probes. Giữ run folder và tải notebook có output sau mỗi phiên.

Best theo mAP50–95validation; hoàn tất xuất EMA weights/best.pt gọn để inference. weights/last.pt có thể strip. weights/resume-last.pt giữ trainingweightsFP32/EMAFP32/optimizer momentumFP32/scheduler/scaler/epoch/globalstep/RNG/sampler/earlystop/fingerprint. Mỗi epoch publish resume-generations/hash có receiptSHA đọc lại rồi đổi latest-resume.json; root sync ngắt vẫn dùng generation commit trước. Model inference nhỏ hơn checkpoint resume là bình thường.

Mất phiên: cùng notebookv002/RUN_ID/config/initial/dataset/helper/stack, chạy lại setup/stage/merge/audit/preview/smoke/probe. Trong cell Chọn resume sau khi mất phiên đặt RESUME_EXISTING_RUN=True để lấy generation verified; sau đó bật RUN_TRAINING=True và chạy train. Không resume run74 hoặc runB cũ; không trỏ best hoặc chạy lại cấu hình đặt RESUME_PATH=None ở giữa. Resume tại cuối epoch, mất phần dở dang sau mốc. Run completed không resume kéo dài; thay dữ liệu/config/stack phải run mới. Chưa cam kết bitwiseGPU hoặc resume qua runtime mới trước kiểm thực.

## Validation và giới hạn

Đặt RUN_EVALUATION=True ngay trên cell đánh giá; so initialization/best trên toàn3.723val cùng640/FP32/identity/NMS0.7/confidence floor0.001 cho PR. LưuP/R/mAP50/mAP50–95/plots/predictions/hash. **14cờ eval/related vẫn giữ, không gọi điểm validation là độc lập đã sạch leakage.**209ảnhtrain không làmtest. ParentQA cònpending/26ứngviên partialplate. Một ảnh test cũ từng được nhìn khi debug trước khi biết membership; không gọi toàntest là chưa từng nhìn.

RUN_TEST=True bị chặn; test cuối cần protocol riêng sau khi chốt model/ngưỡng và xử lý giới hạn nhãn/độc lập. Không tự thay model app. Setup/CUDA/probe/pilot/train/fullvalidation Colab cần người dùng chủ động chạy; syntax/CPUfixtures không chứng minh trainA100 thành công.

[Báo cáo v002](D:/ChatGPT/TLCN-KLTN/docs/ban-giao-notebook-hardcases209-finetune-2026-10-16.md) · [Kiểm chứng](D:/ChatGPT/TLCN-KLTN/artifacts/hardcase-finetune-20261016-v002/verification.json).


## Cập nhật setup 17/10/2026 — lỗi Polars sau train

Run Colab người dùng gửi đã train11epoch/earlystop,bestepoch6; lỗi cuối ở vẽCSV do Polarsbackend. Bản notebook hiện pin thêm polars-runtime-32==1.36.1 và kiểm Series/DataFrame/CSVtrong subprocess trướctrain. Chưa chạy setupfix này trênColab;52CPUfixtures/nbformat/ASTPASS. Không chạy lại train đãearlystop để sửaplot. Giữ phiên hiện tại, tạo cell mới dưới cell lỗi và dán toàn bộ nội dung verify_hardcase_after_plot_error_colab.py (cùng thưmục). Cell chỉsync/soSHAcheckpoint vàlog, khôngtrain/cài/đổi trạngthái lỗi. Xem artifacts/hardcase-train-log-20261017-v001/README.md trongdựán đểxem log vàgiớihạn.
