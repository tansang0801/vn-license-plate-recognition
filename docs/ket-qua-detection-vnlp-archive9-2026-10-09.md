# Kết quả Detection VNLP + archive9 — 09/10/2026

Run `merged-yolo11n-s20261007-20261008-v001` đã resume từ epoch 27, chạy thêm 11 epoch và dừng tại epoch 37 do early stopping. Đánh giá lại `best.pt` trên toàn bộ validation thành công. Lỗi sau đó chỉ xảy ra khi tạo ảnh prediction.

## Cấu hình và dữ liệu thực chạy

YOLO11n pretrained, một lớp biển số, input 640×640, cohort `merged`: 29.942 ảnh train và 3.723 ảnh validation. Seed 20261007, batch 8, workers 2, tối đa 50 epoch, patience 10. SGD LR khởi điểm 0,01, momentum 0,937, weight decay 0,0005; FP32, AMP tắt.

Môi trường trong output: Python 3.13.15, Torch 2.11.0+cu130, TorchVision 0.26.0+cu130, Ultralytics 8.3.241, NumPy 2.2.6, OpenCV 4.12.0, Pillow 11.0.0, A100-SXM4-40GB. CUDA build của Torch là 13.0. Đây là run khác baseline YOLO11s trước đó.

Colab đã kiểm hash và decode toàn bộ 33.665 cặp ảnh/nhãn train + validation, 33.800 bbox; không đọc payload test. QA semantic vẫn `QA_PENDING`, human_verified=False; có 26 ứng viên ảnh biển số không đầy đủ cần review. Kiểm kỹ thuật không xác nhận mọi nhãn đều đúng.

## Validation của best.pt

| Chỉ số | Giá trị |
|---|---:|
| Precision | 99,9390% |
| Recall | 99,9463% |
| mAP50 | 99,4978% |
| mAP50–95 | 84,8282% |
| Ảnh / instances validation | 3.723 / 3.723 |

[Giá trị đầy đủ](../artifacts/colab-experiments/DET-ARCHIVE9-TRAIN-20261009-001/validation-metrics.json). Đây là kết quả Detection riêng trên validation, không phải accuracy toàn pipeline. Chưa đánh giá test.

Đoạn resume mất 1,319 giờ, khoảng 79,14 phút; chưa biết tổng thời gian từ epoch 1. Epoch 37 có mAP50–95 = 0,83908 trong bảng hiển thị; báo cáo dùng kết quả đánh giá lại best.pt = 0,8482818656827347.

**Chưa xác minh epoch gốc của best.pt.** EarlyStopping in “best epoch 27”, nhưng epoch 27 trong log resume chỉ có mAP50–95 khoảng 0,842. Bản 8.3.241 khôi phục `trainer.best_fitness` từ checkpoint, còn đối tượng EarlyStopping được khởi tạo mới và không được khôi phục bộ đếm trong `_load_checkpoint_state`. Hai trạng thái này khác nhau; số 27 trong thông báo sau resume không chứng minh best.pt toàn run được tạo ở epoch 27. Đã đối chiếu [trainer bản 8.3.241](https://github.com/ultralytics/ultralytics/blob/v8.3.241/ultralytics/engine/trainer.py) và [EarlyStopping cùng phiên bản](https://github.com/ultralytics/ultralytics/blob/v8.3.241/ultralytics/utils/torch_utils.py). Cần checkpoint metadata hoặc results.csv đầy đủ để xác nhận, không suy epoch chính xác từ biểu đồ.

## Ảnh thực tế từ notebook

Loss train tiếp tục giảm, mAP50–95 validation tăng ban đầu rồi giảm nhẹ; validation box loss tăng ở phần sau. Chưa quy nguyên nhân cho nhãn hoặc dữ liệu ghép từ diễn biến này.

![Lịch sử loss và validation](../artifacts/colab-experiments/DET-ARCHIVE9-TRAIN-20261009-001/figures/cell-21-output-02.png)

Ảnh kiểm đầu vào/bbox trước training; đây là overlay nhãn, chưa phải prediction:

![Ảnh kiểm đầu vào và nhãn](../artifacts/colab-experiments/DET-ARCHIVE9-TRAIN-20261009-001/figures/cell-14-output-00.png)

## Lỗi minh họa và bản sửa

Mục 11 tạo tensor kết quả trong `torch.inference_mode()` rồi chạy NMS ngoài khối này. NMS sửa tọa độ tại chỗ, gây `Inplace update to inference tensor outside InferenceMode`. Đã đưa forward và NMS vào cùng context, giữ nguyên preprocessing, weights và ngưỡng minh họa confidence 0,25 / NMS IoU 0,7. Đối chiếu [tài liệu PyTorch](https://docs.pytorch.org/docs/2.9/generated/torch.autograd.grad_mode.inference_mode.html).

Đã sửa builder/template và tạo bản riêng `D:\TLCN\notebook\train_vnlp_archive9_colab2_fixed.ipynb`, tắt RUN_TRAINING ở cả cấu hình và cell resume bổ sung. Helper giữ nguyên SHA256 `f54f9d0028eef8ffabe31662eb78d49c50fdffd6f1508a569875ab5fb4d0594e` để không thay fingerprint. Không sửa dữ liệu, nhãn hoặc checkpoint.

Nbformat và cú pháp cell/builder PASS. Fixture tensor CPU tái hiện đúng lỗi cũ; NMS sửa PASS, loại bbox trùng và trả tọa độ đúng. Không khởi tạo/load model, train, cài package hoặc tải model/dataset local. Chưa chạy lại cell sửa trên GPU Colab. [Kiểm chứng](../artifacts/colab-experiments/DET-ARCHIVE9-TRAIN-20261009-001/fix-verification.json).

## Bằng chứng và bước tiếp theo

[Notebook gốc](../artifacts/colab-experiments/DET-ARCHIVE9-TRAIN-20261009-001/train_vnlp_archive9_colab2.ipynb) được sao chép và kiểm hash khớp file Downloads: SHA256 `fca8d4145030e0b610f078c9189676be33a27e19fc5c1000b537477ed8928e67`, 4.180.509 bytes. Giữ [output](../artifacts/colab-experiments/DET-ARCHIVE9-TRAIN-20261009-001/outputs.txt), [summary](../artifacts/colab-experiments/DET-ARCHIVE9-TRAIN-20261009-001/training-summary-from-notebook.json), sáu PNG và [năm hàng CSV cuối](../artifacts/colab-experiments/DET-ARCHIVE9-TRAIN-20261009-001/results-tail-from-display.csv). Không tái tạo CSV 37 epoch từ biểu đồ/log làm tròn. Chưa nhận bytes/hash checkpoint từ Drive.

Trong phiên hiện tại, sửa khối forward/NMS và chỉ chạy lại **mục 11** để tạo prediction. Không cần train tiếp cho đủ 50 epoch. Giữ weights, results.csv, fingerprint tại `MyDrive/TLCN/runs/merged-yolo11n-s20261007-20261008-v001`.

Chưa có run `vnlp_only` cùng initialization/môi trường/budget để đối chứng. Không kết luận archive9 cải thiện bằng cách so trực tiếp với YOLO11s cũ. Test tiếp tục khóa.
