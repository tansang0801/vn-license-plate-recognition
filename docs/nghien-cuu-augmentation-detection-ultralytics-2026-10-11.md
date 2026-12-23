# Chọn augmentation cho Detection biển số — 11/10/2026

## Kết luận cho đề tài

Ưu tiên thử **biến thiên kích thước trong khung, xoay nhẹ và dịch nhẹ**, giữ brightness hiện có làm mốc. Blur/JPEG nhẹ là nhóm thử tiếp theo; Mosaic là nhánh riêng. Đây là cấu hình đề xuất để kiểm, chưa phải cấu hình đã train hoặc chứng minh cải thiện.

Lỗi quan sát trong app gồm bỏ sót biển nhỏ, nhận nhầm nhà/bánh xe và khung chưa sát. Augmentation hình học có thể mở rộng tình huống train nhưng không bảo đảm giải quyết nhận nhầm; cần dữ liệu nền khó và nhãn chính xác song song. Bằng chứng inference trước nằm trong [báo cáo chẩn đoán](D:/ChatGPT/TLCN-KLTN/docs/cai-thien-detection-trong-app-2026-10-11.md).

## Tài liệu và phạm vi áp dụng

Đã đọc [Train YOLOv5 on Custom Data](https://docs.ultralytics.com/yolov5/tutorials/train-custom-data) theo yêu cầu. Trang này tập trung quy trình thu thập, gán nhãn, train, quan sát kết quả và bổ sung edge cases; không đưa một bộ augmentation tối ưu riêng cho biển số. Đề tài đang dùng YOLO11n nên không sao chép lệnh YOLOv5 hoặc chuyển model chỉ vì tên tutorial.

Tra thêm [hướng dẫn augmentation](https://docs.ultralytics.com/guides/yolo-data-augmentation/) để xác nhận nhóm ánh sáng/hình học/Mosaic/MixUp, và [tips training](https://docs.ultralytics.com/yolov5/tutorials/tips-for-best-training-results) để đối chiếu yêu cầu ảnh sát môi trường triển khai, bbox sát vật thể, gán đủ mọi đối tượng, kiểm batch và background images. Tips đề xuất khoảng0–10% ảnh nền cho YOLOv5; đây là tham khảo, không mặc định tỷ lệ tối ưu cho YOLO11n của đề tài.

[Mã tác giả tại tag8.3.241](https://raw.githubusercontent.com/ultralytics/ultralytics/v8.3.241/ultralytics/data/augment.py) cũng được kiểm. Phiên bản này có RandomPerspective, Mosaic, Albumentations và lọc bbox sau biến đổi. Trong cấu hình Albumentations mặc định, Blur/MedianBlur có xác suất nhỏ, ImageCompression có p=0; không suy rằng JPEG compression đã chạy. Tài liệu web hiện hành có thể khác bản pin, nên triển khai phải giữ tag hiện tại và kiểm hành vi thực tế.

## Hiện trạng dự án

[Loader train](D:/ChatGPT/TLCN-KLTN/notebooks/colab_plate_runtime.py) gọi `load_sample` với profile detector_s8. [Adapter](D:/ChatGPT/TLCN-KLTN/scripts/plate_input_pipeline.py) thực hiện letterbox640 và HSV-V brightness với gain0,8–1,2 trên train, rồi CHW float32/255. Validation giữ identity.

Chưa có scale/translate/rotation/perspective/Mosaic trong đường đọc này. Trainer dùng dataset riêng và không gọi chuỗi augmentation stock. **Đổi các tham số stock trong training_args không tự tạo được augmentation** khi adapter không thực hiện chúng. Adapter hiện còn yêu cầu label có ít nhất một bbox: để bổ sung ảnh nền phải bổ sung hỗ trợ empty-target trong derivative/manifest/loader và kiểm loss/evaluator; không xóa guard tùy tiện hoặc bỏ nhãn của ảnh có biển.

## Mức khởi điểm tôi đề xuất

Các số dưới đây do tôi đề xuất từ lỗi app và pipeline hiện tại, không phải mức tối ưu được Ultralytics chứng minh cho dữ liệu này. Xem batch trước khi chốt; phép biến đổi nào làm biển không còn phù hợp nhãn phải được xử lý theo quy tắc ghi rõ.

| Nhóm | Mức thử đầu | Ý nghĩa và giới hạn |
|---|---|---|
| Brightness | Giữ gain0,8–1,2 như baseline | Tránh thay ánh sáng đồng thời với mọi nhóm khác; thử gain0,7–1,3 sau nếu còn lỗi tối/sáng. |
| Scale trong khung | scale0,3, tương ứng gain0,7–1,3 | Biển thay đổi tỷ lệ trong khung640. Không chỉ thu nhỏ cả file rồi phóng lại640; cách đó chủ yếu giảm chất lượng ảnh. |
| Rotation | degrees5, góc−5° đến+5° | Tạo biển nghiêng nhẹ; tăng lên±10° chỉ sau review ảnh/bbox. |
| Translation | translate0,05, dịch đến±5% mỗi chiều | Biển có vị trí đa dạng. Kiểm đối tượng chạm biên và phần còn nhìn thấy. |
| Blur nhẹ | Gaussian kernel3×3, p0,10; sigma phải được chốt trong config triển khai | Thử riêng, tránh làm mọi biển nhỏ mất nét. Đây là đề xuất bổ sung, không phải chỉ bật một hyperparameter YOLO có sẵn. |
| JPEG compression | quality75–95, p0,10 | Mô phỏng nén nhẹ; cập nhật cấu hình/version transform thực tế nếu dùng thư viện. |
| Mosaic | Nhánh riêng, xác suất0,10–0,20 | Ghép ảnh và toàn bộ bbox train; dễ tạo biển quá nhỏ/đứt ở mép, nên không bật ngay cùng tất cả nhóm. |

Với adapter riêng, có thể thử áp dụng nhóm hình học trên50% lượt lấy mẫu, giữ50% không biến đổi hình học; đây là lựa chọn thiết kế cần triển khai/log riêng, **không phải hyperparameter probability stock của RandomPerspective**. Giữ phối hợp brightness mốc như hiện tại. Không bắt buộc ghép tối+xoay+blur+thu nhỏ mạnh trên cùng ảnh.

Shear/perspective để nhánh sau nếu ảnh góc xiên còn khó; bắt đầu nhẹ và xem bbox, không sao chép mức mạnh. Tắt flip ngang/dọc trong thử nghiệm đầu để tránh biển/chữ đảo; đây là lựa chọn cho miền dữ liệu, không phải khẳng định flip luôn vô ích cho Detection. Chưa ưu tiên MixUp/CutMix/erasing vì chồng hoặc che biển làm việc kiểm nhãn khó hơn. Copy-paste stock không phải bước chỉ bật được từ bbox hiện có; chưa triển khai nhánh này. Không dùng hoán đổiRGB/BGR trong augmentation vì dự án đã chốt đầu vàoRGB.

## Điều kiện tích hợp đúng

1. Chỉ train; validation giữ preprocessing/nhãn identity. Giữ group/split và source; không tạo biến thể train từ validation/test.
2. Decode gốc một lần. Gộp hình học cần thiết vào phép ánh xạ rõ ràng từ ảnh gốc tới canvas640, tránh resize nối tiếp không kiểm soát. Biến đổi bốn góc bbox bằng cùng ma trận với ảnh, lấy bao axis-aligned, clip đúng; các phép ánh sáng/blur/JPEG không đổi tọa độ.
3. Quy tắc bbox sau crop/warp phải ghi trước. Không để một biển vẫn hiện rõ nhưng nhãn bị loại chỉ vì bbox nhỏ; có thể resample biến đổi hoặc giữ target theo quy tắc đã kiểm. Log bbox trước/sau, tỷ lệ bị clip/loại và nguyên nhân. Không thay ngưỡng loại bbox để làm metric đẹp.
4. Pad114, RGB, CHW/[0,1] giữ đúng một lần. Train có matrix augmentation riêng; không dùng metadata inverse đơn giản của letterbox để giả vờ đảo được rotation. Validation/inference tiếp tục inverse letterbox đã kiểm.
5. Xem overlay trước/sau: biển nhỏ/lớn, một/hai hàng, nhiều biển, chạm biên. Kiểm đồng bộ ảnh/bbox, class/count, dtype, finite loss/gradient. Nếu thêm ảnh âm, kiểm batch rỗng/không rỗng đều có loss hợp lệ.
6. Seed theo image_id/epoch/draw như hiện tại, log profile/version/matrix và hash helper. Mosaic phải log cả donor image_ids train, không suy membership từ folder. Callback close_mosaic cần được tích hợp vào dataset riêng; không mặc định stock callback chạy được. Nếu bật, chốt lịch tắt từ đầu và ghi giai đoạn thực tế đã chạy, vì early stopping có thể xảy ra trước mốc tắt theo max_epoch.

## Cách kiểm để biết có ích

- **G0:** baseline brightness hiện tại.
- **G1:** G0 + scale/rotation/translation nhẹ.
- **G2:** G1 + blur/JPEG nhẹ, nếu G1 đạt kiểm batch và pilot.
- **G3 tùy chọn:** Mosaic bổ sung sau; không cần chạy tất cả trước khi biết G1/G2 có lợi.

So mỗi nhóm với đối chứng cùng initialization/hash, dataset membership, model11n/input640, optimizer/LR/batch/seed và ngân sách optimizer steps đã chốt trước. Chọn checkpoint theo cùng validation metric/cadence, ghi số bước thực tế nếu early stop. So sánh cho biết hiệu quả nhóm, không tách đóng góp riêng scale/rotate nếu bật chúng cùng nhau. Với Mosaic, cùng số bước không đồng nghĩa cùng số ảnh nguồn đã thấy; cần log lượt ảnh/đối tượng và donor samples.

Báo mAP50–95 cho độ sát bbox, recall/precision tại ngưỡng app đã chốt và matching IoU đã khai báo, FP/ảnh, cùng nhóm biển nhỏ ở độ phân giải đầu vào. Cần định nghĩa nhóm nhỏ trước khi xem kết quả. Dùng thêm tập kiểm ngoài miền có GT mới, tách khỏi train theo group; sáu ảnh đã chẩn đoán chỉ là ví dụ lỗi. Không dùng test cũ để chỉnh mức augmentation; chưa có GT thì chỉ nhận xét hình, không báo accuracy.

Thay augmentation là **run mới**. Nếu fine-tune từ best hiện tại, đối chứng và candidate đều phải khởi tạo từ cùng best với cùng optimizer mới; đó là fine-tune, không phải resume. Nếu tái train từ COCO, các arm đều dùng cùng COCO. Không so candidate bắt đầu best với baseline bắt đầuCOCO rồi quy chênh lệch chỉ do augmentation. GiữS8 preprocessing campaign riêng, không đổi protocol/finalEMA/budget củaS8 bằng đề xuất này.

## Trạng thái bàn giao

Đã nghiên cứu nguồn và đối chiếu code; chưa sửa adapter/notebook, tạo ảnh augment, cài package, download, train hoặc đọc payload test trong lượt này. Chưa có chứng cứ định lượng augmentation cải thiện model. Hướng ưu tiên cụ thể là triển khaiG1 có overlay/fixtures rồi smoke/pilot trên Colab; dữ liệu nền và QA nhãn vẫn cần để giải quyết nhận nhầm.
