# Đánh giá fine-tune nền — 23/10/2026

Run: `yolo11n-bg544-s20261007-20261023-v001`. Train20epoch đã hoàn tất; mục10[34] và mục11[35] chạy xong, không erroroutput.

| Chỉ số | Khởi tạo | Fine-tune |
|---|---:|---:|
| Số khung nhận nhầm /109ảnh nền, conf0.25 |78|3|
| Số ảnh nền có nhận nhầm /109, conf0.25 |61|2|
| FPboxes, conf0.4 |53|2|
| FPboxes, conf0.5 |40|2|
| Precision /3723ảnh validation |0.998439|0.998776|
| Recall /3723ảnh validation |1.000000|0.999731|
| mAP50 |0.994766|0.995000|
| mAP50–95 |0.854010|0.852689|

FPboxes ởconf0.25 giảm 96.15%. Recall giảm 0.02686 điểm phần trăm; mAP50–95 giảm 0.13212 điểm phần trăm. Chỉ số absolute lấy từ DataFrame6chữsố, delta lấy output độ chính xác đầy đủ. Không quy đổi recall thành số ảnh bỏ sót tuyệt đối vì các phép tính có interpolation/ngưỡng chọn.

109ảnh là crop nền BDD AIduyệt sau mining, giữ riêng khỏitrain; đây là developmentholdout, không là testđộclập cuối. Kết quả cho thấy giảmFP trên đúng nhóm này, chưa chứng minh ảnh thực/fullframe/biển nhỏ tối tại ViệtNam cũng đạt. Giữ hạn chếQA/source của validation cũ. Chưa thay model app. Bước tiếp: thử cả2model cùng640/conf0.25/IoU0.7 trên ảnh/video thật từng bịsai, kiểm cảFP vàbiển bịbỏsót.

Model mới: `/content/drive/MyDrive/TLCN/runs/yolo11n-bg544-s20261007-20261023-v001/weights/best.pt`

SHA256: `7e861ab33804f2c588a08e915dfc61a479be730f0c89b482f20bcc00aa67a00f`

Output export xác nhận positive_validation_available vàbackground_comparison_available=true, test_evaluated=false,app_model_replaced=false. Chỉ đọc bản notebook tải về, không truy cậpDriveđộclập.

Notebook nguồn: `C:\Users\PC\Downloads\train_yolo11n_background_finetune (2).ipynb`; SHA256 `dd7f92ba4bcd6ba85f2f14ee1703fc97a3855fb7c73d4e1f7e6e8ca1907012c1`. Bản lưu và JSON trong `D:\ChatGPT\TLCN-KLTN\artifacts\background-finetune-20261023-v001\colab-evaluation-complete`.
