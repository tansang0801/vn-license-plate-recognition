# Đánh giá thực tế model detection augmentation B — 12/10/2026

Model mới phù hợp làm baseline/demo và sửa được một số lỗi bản cũ. Chưa đạt mức ổn định cho cảnh nhiều xe/biển nhỏ; vẫn có nhận nhầm vật thể và bảng quảng cáo. Không thay model hoặc cấu hình app trong lượt kiểm này.

## Bằng chứng train và tính hợp lệ

Checkpoint mới SHA2560ddd9fb2d951204ba73bc02fea7c754c7815e82a2db6c89dc93b42c295f5acc3, oldSHA256dad0c2b7ab12f01f7f46f6cecadf65ce952baeb5c24b2598c83ef4b23cbda235. NativeYOLO11n một lớpplate, input640. Cả hai worker load ready; guardarchitecture/task/version/tensorfinite của app đã chạy. Bản mới khớp checkpointDrive. Colab run merged-yolo11n-augB-s20261007-20261011-v001: bestepoch36, earlystop46, validation3723ảnh: Precision0,9984394256/Recall1,0/mAP50 0,9947655117/mAP50–95 0,8540102728. Đây là kết quả trên nhãn hiện hành QA_PENDING, không phải accuracy85,4% của toàn app; test chưa chạy. Earlystopkhông tự chứng minh hết overfit/generalization. Chưa có profileA cùng optimizerstepbudget để quy kết thay đổi chỉ do augmentation.

## So sánh thực chạy

Chọn trước10ảnh người dùng đã chạy app:6ảnh chẩn đoán11/10 và4ảnh bổ sung12/10. Dùng ảnhRGBgốc lưu trong appoutput, không đọc dataset test/train. 20forward thực qua workerapp, hai checkpoint cùng input640/confidence0,25/NMSIoU0,7/CPUFP32. Giữ nguyên ảnh/hashcheckpoint/configapp/nhãn. Không train/download/cài package. Tạo10figure OLDtrái/NEWphải kèm cropbbox; đã xem cả10. Predictioncounts cũ10/mới15; số bbox không phải số biển đúng.

| Ảnh | Bbox cũ | Bbox mới | Quan sát bằng mắt |
|---|---:|---:|---|
| images (4).jpg | 1 | 1 | Cả hai bắt biển xanh, khung bao vùng biển; chưa đo IoU GT. |
| xehay_bien so gia_080726-2.jpg | 2 | 2 | Cũ bỏ biển xe đen và nhầm ngôi nhà; mới bắt cả hai biển, bỏ khung nhà. |
| Dieu_0061.png | 2 | 2 | Cả hai bắt hai biển xe máy gần; vẫn bỏ biển vàng xe tải trái và biển nhỏ xa. |
| 1735740950-Vinfast-VF9-Plus-Mau-Den-Gia-Lan-Banh-Th.jpg | 1 | 1 | Cả hai khoanh bảng VF9 quảng cáo; không coi là biển đăng ký đúng phạm vi đề tài. |
| range-rover.jpg | 2 | 1 | Mới giữ biển trước và bỏ khung bánh xe cũ; ảnh biển ngoại quốc chỉ kiểm detector. |
| Clip32_new_15.jpg | 1 | 1 | Cả hai bắt biển xe lớn; khung mới chứa đủ dòng/chữ bên phải hơn trong crop quan sát. |
| mua-oto-cu-can-luu-y-gi-1.jpg | 0 | 2 | Mới thêm khung đèn0,343 và bảng quảng cáo0,451; cũ không dự đoán. Không gọi thêm bbox là cải thiện. |
| home-page-hero-banner-4.jpg | 0 | 1 | Mới khoanh chữ Attrage0,717, cũ không dự đoán; đây là bảng tên xe quảng cáo. |
| Dieu_0096.png | 1 | 2 | Mới thêm một biển xe máy ở giữa, giữ biển gần; vẫn bỏ một số biển xe máy/xe buýt nhìn thấy. |
| dsc9543-copy-1627265310554.webp | 0 | 2 | Mới bắt biển xe máy gần bên trái0,543 nhưng nhầm vùng mặt đường0,480; nhiều biển xe máy khác bị bỏ sót. |

Thời gianmedianforward+NMScũ83.8ms/mới77.8ms trên10ảnh; mỗiảnh mộtlượt, khôngwarmup/đobenchmarkthônglượng. Không dùng chênhlệchnhỏ làm tuyên bốmodelnhanhhơn. Cả haiYOLO11n nên kíchthướcgần5,5MB là bình thường; không lấyMB đánhgiáchất lượng.

## Khung lệch và bỏ sót

Khung trên một số biển gần trông hợp lý và crop mới trên Clip32 giữ đủ bênphải hơn. Chưa có bboxGT được người dùng xác nhận để tínhIoU. Vẫn có lỗi bản chất detection: biển nhỏ trong cảnhđôngxe bịmiss; đèn/mặtđường bịFP. Không thấy bằng chứng dịch tọađộ đồngloạt trong overlays; không khẳng định mọi hình học đều đúng từ10ảnh.

Lọc lại predictions đã có tại confidence0,5 (khôngforwardmới/khôngđổiapp) bỏ khungđèn0,343, bảngused-car0,451, mặtđường0,480 ở nhómnày; vẫn giữ bảngAttrage0,717 vàVF90,780. Chưa chốtngưỡng tối ưu hoặc khẳngđịnh không tăngmiss ngoài10ảnh. Threshold không sửa lỗi khung, không thay dữ liệu.

## Giới hạn và bước cần ưu tiên

Nhóm10ảnh là chẩn đoán đã dùng trong quá trình cải thiện, không phải testđộc lập. BboxGT/nhãnrealplate_vs_ads chưa đượcngười dùngadjudicate nên không tínhprecision/recall/mAP hoặcaccuracy cho nhómnày; không gánảnhmọi biển khó vào train rồi báo trên cùng ảnh. Mẫuquảngcáo/ngoạiquốc táchghi rõphạmvi.

Bướcưu tiên: tạo bộ đánh giá ảnh thực có nhãn đượcduyệt, bao gồm cảnhnhiềuxe/biểnnhỏ/thiếusáng/nghiêng và ảnh nền/vậtthể giốngbiển; chốt mẫunào làvalidationtune/mẫunào làtestcuối. Sau đó đo recall theo nhóm và IoUbbox, rà nhãn/26ứng viênQA_PENDING trướcquynguyên nhân. Chỉtrainthêmsaukhixácđịnh nhómthiếu; không đơnthuần kéo dài epoch đãearlystop. Lượt này chưa sửadata/label hoặctrain.

## Hình minh họa

![Hai xe: sửa bỏ sót và khung nhà](../artifacts/app-detection-quality-20261012-v001/two-cars.png)
![Cảnh đông xe: còn bỏ sót và khung mặt đường](../artifacts/app-detection-quality-20261012-v001/DSC9543.png)
![Đèn xe và bảng quảng cáo bị nhận nhầm](../artifacts/app-detection-quality-20261012-v001/used-car.png)

verification.json giữ predictiontừngảnh/coord/confidence/timing/hash/môi trường; visual-review.json giữnhận xét; script scripts/check_augB_app_quality.py dùngrunfoldermớiđểkhôngghidebằngchứng. FilePNGlàoverlaychẩnđoán, khôngGT.
