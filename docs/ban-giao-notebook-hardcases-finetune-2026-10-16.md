> ĐÍNH CHÍNH: báo cáo74ảnh này là snapshot bị chọn nhầm cho yêu cầu hiện hành. Dùng báo cáo209 v002 và notebook đã cập nhật; giữ trang này làm lịch sử.

# Bàn giao notebook fine-tune với ảnh khó — 16/10/2026

Đã tạo [notebook Colab](D:/TLCN/notebook/train_yolo11n_hardcases_finetune.ipynb) và [hướng dẫn chạy](D:/TLCN/notebook/README-hardcases-finetune.md). Notebook34cell, nhúng4helper, khởi tạo từ best.pt augmentationB hiện tại; train/pilot/probe/evaluation mặc địnhFalse. Đây là run fine-tune mới; chưa chạy train local hoặc Colab.

## Dữ liệu được tích hợp

Train30.016 =29.942sealed cũ +74ảnh/304bbox đã duyệt. Validation giữ đúng3.723ảnh. Derivative local mới: `D:/TLCN/derived/vnlp-hardcases-yolo/20261016-v001`; manifest SHA `511f1c608407e55a55e72e547b62615d22610e49ace5e1790501a15b79ce9b6d`. Ảnh/nhãn dùng hardlink/bảncopy chỉ đọc, không sửa nguồn; không edit file hardlink. Notebook dựng lại derivative từ hai ZIP trên /content nên không cần ZIP gộp thứba. Test chỉ có metadata, không có ảnh/nhãn test trong derivative.

Giữ16ảnh thiếu nhãn,17userexcluded và1testduplicate ngoài bổ sung. Full pixel/hash33.665train/val cũ không trùng pixel với74ảnh. Screen source-byte/pHash cached gồm metadata37.387ảnh đã loại một testduplicate trước khi đóng gói74. Giữgroup/membership cũ vàgroup người dùng xác nhận; không chứng minh scene independence tuyệt đối bằng hash/pHash.

Một ảnh test cũ đã từng được nhìn trong app trước khi phát hiện membership; loại khỏitrain không xóa exposure. Không coi toàntest là chưa từng được nhìn. Không mở test để kiểm tích hợp.

## Đã kiểm thực tế

| Kiểm | Kết quả |
|---|---|
| nbformat/AST34cell,4helper, nguồn nhúng/hash, cờ mặc định, bản copy bàn giao | PASS; kiểm mới sau lần sửa cuối |
| Hai ZIP và initial best.pt đọc hash lại | PASS, `upload-inputs.json` |
| Full SHA/decode/kích thước/labelclass0/geometry trên derivative | **33.739cặp/34.104bbox PASS** |
| Sample input pipeline | 4traincũ +toàn74bổsung +4validation; tensor CHWfloat32/255 đúngmộtlần; giữbbox;48lượt geometric áp dụng |
| Validation sample so với adapter parent | Tensor/nhãn khớp chính xác trên4mẫu; không tự đổi ảnh/nhãn |
| Loader2worker/epoch2,3 | 4batch khớp kết quả xác định theo epoch |
| Model native YOLO11n hiện tại/head1class | Initialization state khớp; CPUloss/backward hữu hạn, loss diagnostic 13.930180; parameters không đổi |
| Fixtures checkpoint/resume, RNG/sampler, testgate, checksum, split, không ghi đè, Drive generation | **48test PASS**, `pytest-04.xml`; không gọi optimizer.step/trainer.train |
| Nguồn parent/supplement và best.pt app | Hash giữ nguyên |

Có cảnh báo libpng `iCCP: known incorrect sRGB profile` trên một số PNG; decode/dimensions/hash vẫn đạt. Không sửa ảnh hoặc profile nguồn. Hai lượt testfixture đầu thiếu field config/model nên lỗi; đã sửa fixture và lưu cả XMLfail/PASS. Sau khi fullaudit hoàn tất, thêm pinchecksums bổ sung và hướng dẫn/cảnh báo trong notebook; đã chạy lại kiểm static và fullcheck74ảnh với source cuối. Không chạy lại kiểmGPU giả để thay bằng chứng Colab.

## Cảnh báo nội dung cần rà trước train

Đã xem hai overlay và ảnh gốc `tim-ten-chu-xe-qua-bien-so.jpg` (`img_ace47905dc39f4de45f9364849fd6d25`). Bbox người dùng đã duyệt đang bao bảng tên mẫu xe **COOLRAY**, không phải biển đăng ký Việt Nam nhìn thấy. Đây là nguy cơ dạy thêm nhậnnhầm. **Giữ nguyên74ảnh/nhãn nguồn theo snapshot, không tự sửa/loại**; ghi `label-content-review.json`, cảnh báo và đưa ảnh vào preview bắtbuộc. Cần rà/chốt targetpolicy trước bậttrain. Nếu sửa/loại phải tạo snapshot/archive/manifest/hash/count mới; không bỏ checksum để dùng gói đã sửa. PASS kỹthuật không phải nhãn sạch.

![Ảnh gốc và biến đổi](D:/ChatGPT/TLCN-KLTN/artifacts/hardcase-finetune-20261016-v001/supplement-preview-02.png)

74ảnh hiện đềupositive,0negativebackground. Nhãn cũ vẫnQA_PENDING/26ứngviên partialplate. Không có tập hardcase độc lập để khẳngđịnh giảmFP/miss ngoài miền. 74ảnh đã dùng để sửa model không làtestcuối. Giữsampling uniform1lượt/ảnh/epoch, không oversample ngầm; ghi exposure/LR/actualupdates. LR/nbs/budget fine-tune mới khác runlịch sử nên không gọi đối chứng chỉ thay dữliệu.

## Còn phải chạy trên Colab

Upload đúng3tệp vào Drive mới theo README; setup/inventory → stage/merge/audit → ràcảnhbáo/preview → smokeCUDA/NMS → pilot tùychọn → mini-run/resumeprobe riêng → bậttrain → validation checkpointcũ/mới toàn3.723ảnh → export/readback. Setup pip/CUDA A100/mini-run4updates/pilot/train/fullvalidation/resumequa runtime mới **chưa chạy**. CPUsyntax/fixtures không chứngminh trainA100 thànhcông. Notebook có đầyđủ cell để người dùng chủđộng chạy; không dùng weights probe làm initialization chính.

Checkpoint giữ trainingweights/EMA/optimizerFP32/scheduler/scaler/epoch/globalstep/RNG/sampler/earlystop. nbs=batch/accumulate1 tránh gradient dởdang ở mốc epoch. Publish generation bấtbiến có SHA đọc lại trước pointer latest; root sync lỗi có thể dùng generation commit trước. Khi completed không resume kéo dài; runmới khi đổi dữliệu/config/stack. GPU bitwise chưa camkết. Testkhóa trong notebook; protocol cuối riêng sau khi chốt model/ngưỡng, ghi exposuređã biết.

Bằngchứng máy đọc: [final-verification.json](D:/ChatGPT/TLCN-KLTN/artifacts/hardcase-finetune-20261016-v001/final-verification.json), `verification.json`, `integration-audit.json`, `upload-inputs.json`, `sample-audit.json`, `visual-review.json`, các XMLtest. Notebook SHA `761cd2ed95264d1b046d48dca0d88cb2bad4affc2df0de0eb3b3072b61e4b88a`.
