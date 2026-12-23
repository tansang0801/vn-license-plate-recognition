# Đối chiếu ảnh và nhãn bản gộp VNLP + archive9

Ngày kiểm tra: 08/10/2026. Bản dữ liệu: `D:\TLCN\derived\vnlp-archive9-yolo\20261007-v001`.

**Kết luận: ghép cặp tệp và hình học bbox đạt kiểm tra; chưa thể xác nhận toàn bộ nội dung nhãn đúng và đầy đủ.** Đối chiếu với bản nguồn đã xử lý chứng minh quá trình gộp giữ đúng cặp ảnh–nhãn, nhưng không chứng minh bản nguồn không có lỗi gán nhãn.

## Kiểm tra toàn bộ train và validation

- Kiểm tra lại **33.665 cặp ảnh–nhãn**, gồm **33.800 bbox**: tên cặp khớp; hash ảnh và nhãn khớp manifest và bản nguồn đã xử lý; nhãn một lớp `plate`, giá trị hợp lệ, bbox nằm trong ảnh.
- Không phát hiện sai ghép cặp hoặc thay đổi nội dung tệp trong phạm vi trên.
- Không đọc nội dung ảnh hoặc nhãn của tập test. Kết luận này chỉ bao phủ train và validation.
- Hash `master_split.csv`, `checksums.json` và `data.yaml` vẫn khớp hồ sơ bàn giao. Đợt kiểm tra này không sửa dữ liệu.

## Đối chiếu trực quan

Đã xem 16 trang overlay, bao phủ **toàn bộ 158 ảnh archive9 vừa bổ sung** và **24 ảnh VNLP được chọn bằng seed** từ train/validation. Đã xem thêm tám ảnh phóng to để phân biệt biển bị che khuất, biển ở mép ảnh và bbox chặt.

Các bbox hiện có trong mẫu xem dường như trỏ đúng biển số; không thấy trường hợp rõ ràng đặt bbox lên đối tượng khác. Tuy nhiên, có **26 ảnh archive9 được đánh dấu cần rà quy tắc biển số chỉ hiện một phần ở mép ảnh**: có phần biển nhìn thấy nhưng chưa có bbox. Đây là danh sách ứng viên rà soát bằng AI, **không phải 26 lỗi đã được người xác nhận**, và không dùng để suy ra tỷ lệ lỗi của toàn bộ dữ liệu.

Ba ví dụ phóng to:

| Mẫu | Tên ảnh nguồn | Quan sát |
|---|---|---|
| N039 | `train/images/clip18_new_13.jpg` | Biển xe máy ở mép phải nhìn thấy rõ nhưng bị cắt bên phải, chưa có bbox. |
| N062 | `train/images/Clip30_new_0.jpg` | Biển phía trên bên phải chưa có bbox; phần trên bị cắt bởi mép ảnh. |
| N072 | `train/images/Clip31_new_13.jpg` | Biển bên phải chưa có bbox; phần phải bị cắt bởi mép ảnh. |

![N039: biển ở mép phải chưa có bbox](D:/ChatGPT/TLCN-KLTN/artifacts/merged-label-check-20261008-v001/N039-detail.png)

![N062: biển ở góc trên phải chưa có bbox](D:/ChatGPT/TLCN-KLTN/artifacts/merged-label-check-20261008-v001/N062-detail.png)

![N072: biển ở mép phải chưa có bbox](D:/ChatGPT/TLCN-KLTN/artifacts/merged-label-check-20261008-v001/N072-detail.png)

Một số nghi vấn ban đầu đã được loại sau khi phóng to: vùng biển xe phía sau ở N085/N094/N097 bị xe trước che khuất; không kết luận thiếu nhãn cho các vùng đó. Bbox số 6 ở N085 đúng là biển xe máy trong cửa. V024 có bbox chặt quanh ký tự nhưng chưa thấy cắt mất ký tự rõ ràng.

## Giới hạn và việc còn lại

Kiểm tra trực quan do AI thực hiện, chưa có xác nhận của người. 24 ảnh VNLP không đại diện cho việc đã xem toàn bộ 33.507 ảnh VNLP train/validation. Kiểm tra hình học cũng không chứng minh bbox ôm đúng từng biển số.

Cần thống nhất quy tắc có gán nhãn biển bị cắt, biển nền nhỏ hoặc bị che một phần hay không, sau đó rà và sửa nhất quán. Bản gộp hiện tại tiếp tục mang trạng thái **chờ QA nội dung nhãn**, không được coi là ground truth đã xác nhận toàn bộ.

Hồ sơ kiểm tra: [tóm tắt](D:/ChatGPT/TLCN-KLTN/artifacts/merged-label-check-20261008-v001/summary.json), [đối chiếu từng cặp](D:/ChatGPT/TLCN-KLTN/artifacts/merged-label-check-20261008-v001/pairing-census.csv), [quan sát trực quan](D:/ChatGPT/TLCN-KLTN/artifacts/merged-label-check-20261008-v001/visual-review.json), [danh sách 26 ảnh cần rà](D:/ChatGPT/TLCN-KLTN/artifacts/merged-label-check-20261008-v001/partial-plate-review-queue.csv).
