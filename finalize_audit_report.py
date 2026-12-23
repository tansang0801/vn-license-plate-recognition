from pathlib import Path


OUT = Path(r"D:\Plate-Data\audit_report")

summary_path = OUT / "audit_summary.md"
text = summary_path.read_text(encoding="utf-8")

source_table = """### Chẩn đoán theo nguồn

| Nguồn | Ảnh | Label | Nhãn detection dùng được | Chẩn đoán |
|---|---:|---:|---:|---|
| data1 | 1.005 | 1.005 | 1.006 object | YOLO detection 5 trường, class 0; cấu trúc nhãn tốt nhưng YAML sai đường dẫn. |
| data2 | 976 | 976 | 1.385 object | YOLO detection 5 trường, class 0; cấu trúc nhãn tốt nhưng YAML sai đường dẫn. |
| data3 | 4.578 | 4.578 | 0 | 5.200 dòng polygon/segmentation (9–13 trường), 2 class `BSD/BSV`, thiếu test; không dùng trực tiếp cho detection 5 trường. |
| data4 | 1.966 | 0 | 0 | Export folder-classification `Bien_So_Xe_May`, thiếu toàn bộ bbox YOLO và YAML. |
| data5 | 1.510 | 1.510 | 1 object | 1.477 dòng polygon/segmentation (11–111 trường), chỉ 1 dòng detection 5 trường, 49 label rỗng, thiếu test. |

Vì vậy tổng 7.779 ảnh train không đồng nghĩa với 7.779 ảnh detection-ready. Phần có cấu trúc detection nhất quán hiện tại là **1.358 ảnh train của data1 + data2** (1.659 object); con số này đủ để fine-tune một baseline một lớp, nhưng chưa đủ cơ sở để đánh giá tin cậy khi leakage chưa xử lý.

"""

anchor = "### Kiểm tra data.yaml / dataset.yaml\n"
if source_table not in text:
    text = text.replace(anchor, source_table + anchor)

text = text.replace(
    "- Sai số trường/numeric/toạ độ/bbox: **6677**.\n- Bbox dùng class khác 0: **3559**.",
    "- Có **6.677** dòng sai số trường; toàn bộ là dòng có số token lẻ từ 9 đến 111, phù hợp định dạng polygon/segmentation chứ không phải detection 5 trường.\n- Có **3.559** dòng annotation dùng class `1` (đều ở `data3`), không hợp lệ cho bài toán một lớp yêu cầu `class_id=0`.\n- Trong các dòng detection đúng 5 trường, không phát hiện giá trị không phải số, toạ độ ngoài `[0,1]`, width/height bằng 0 hay bbox vượt biên.",
)

text = text.replace(
    "- Cặp gần trùng chéo split (pHash Hamming `<= 6/64`, crop heuristic `<= 4/64`): **1724**.\n- Ảnh có tên nguồn chuẩn hoá xuất hiện ở nhiều split: **879**.",
    "- Cặp gần trùng chéo split (pHash Hamming `<= 6/64`, crop heuristic `<= 4/64`): **1.724**; gồm train–valid **1.125**, train–test **478**, valid–test **121**.\n- Ảnh có tên nguồn chuẩn hoá xuất hiện ở nhiều split: **879**; đây là tín hiệu leakage mạnh hơn so với pHash đơn lẻ.\n- Có **31 ảnh** thuộc 15 nhóm trùng byte xuyên split (16 train, 15 valid, 0 test).",
)

old_eval = (
    "Về số lượng thuần túy, **7779 ảnh train là đủ để fine-tune một mô hình YOLO một lớp**. "
    "Tuy nhiên, số lượng không bù được lỗi định dạng dataset: nguồn không có nhãn detection, class schema không thống nhất, YAML không chạy được và leakage làm sai lệch validation/test. "
    "Đa dạng nguồn và độ phân giải là điểm có lợi, nhưng cần review thủ công các cụm gần trùng và tín hiệu blur/ảnh quá nhỏ để xác nhận đa dạng thực sự."
)
new_eval = (
    "Nếu chỉ nhìn tổng số, **7.779 ảnh train** có vẻ dư sức fine-tune YOLO một lớp. Nhưng chỉ **1.358 ảnh train của data1 + data2** hiện có nhãn detection 5 trường nhất quán; "
    "phần còn lại chủ yếu là segmentation polygon hoặc classification không bbox. 1.358 ảnh có thể đủ cho một baseline/fine-tune, chưa đủ để coi dataset tổng thể là train-ready vì YAML hỏng, schema class không thống nhất và leakage làm sai lệch validation/test. "
    "Nguồn ảnh có nhiều độ phân giải và bối cảnh, nhưng các chuỗi ảnh rất giống nhau và 879 tên nguồn xuyên split cho thấy tính đa dạng hiệu dụng thấp hơn số file thô."
)
text = text.replace(old_eval, new_eval)

text = text.replace("- 6677 lỗi cú pháp/toạ độ bbox", "- 6.677 dòng polygon/segmentation không phải nhãn detection 5 trường")
text = text.replace("- 3559 bbox dùng class_id khác 0", "- 3.559 dòng annotation dùng class_id=1, trái yêu cầu một lớp class_id=0")
summary_path.write_text(text, encoding="utf-8")

decision_path = OUT / "final_decision.md"
decision = decision_path.read_text(encoding="utf-8")
decision = decision.replace("- [ ] 6677 lỗi cú pháp/toạ độ bbox", "- [ ] Chuyển đổi hoặc loại 6.677 dòng polygon/segmentation không đúng format detection 5 trường")
decision = decision.replace("- [ ] 3559 bbox dùng class_id khác 0", "- [ ] Gộp đúng ngữ nghĩa 3.559 annotation class_id=1 về class_id=0, hoặc loại theo quyết định đã kiểm chứng")
baseline_note = "Dataset có 1.358 ảnh train detection hợp lệ trong data1 + data2, đủ để thử baseline sau khi làm sạch; toàn bộ tập gộp hiện tại vẫn bị chặn."
while f"{baseline_note}\n\n{baseline_note}" in decision:
    decision = decision.replace(f"{baseline_note}\n\n{baseline_note}", baseline_note)
if baseline_note not in decision:
    decision = decision.replace(
        "## Checklist bắt buộc trước khi train\n",
        f"{baseline_note}\n\n## Checklist bắt buộc trước khi train\n",
    )
decision = decision.replace(
    "\n## Điều kiện để đổi trạng thái\n\n- `READY WITH FIXES`: chỉ còn cảnh báo chất lượng cần review, không còn lỗi cấu trúc/nhãn/class/YAML và không còn leakage chắc chắn.\n- `READY`: mọi kiểm tra máy đều đạt, các near-duplicate đã được review, split độc lập và sampling trực quan bbox đạt yêu cầu.\n",
    "",
)
decision_path.write_text(decision, encoding="utf-8")

print("Finalized audit_summary.md and final_decision.md")
