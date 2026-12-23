from pathlib import Path
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn


OUT = Path(r"D:\ChatGPT\TLCN-KLTN\reports\Bao-cao-tien-do-ALPR-cap-nhat.docx")
DATE = "14 tháng 09 năm 2026"


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_cell_border(cell, color="D9D9D9"):
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = tc_pr.first_child_found_in("w:tcBorders")
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    for edge in ("top", "left", "bottom", "right"):
        tag = "w:" + edge
        element = borders.find(qn(tag))
        if element is None:
            element = OxmlElement(tag)
            borders.append(element)
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), "6")
        element.set(qn("w:color"), color)


def set_cell_margin(cell, top=100, start=110, bottom=100, end=110):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for side, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn("w:" + side))
        if node is None:
            node = OxmlElement("w:" + side)
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_col_width(cell, width_cm):
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_w = tc_pr.find(qn("w:tcW"))
    if tc_w is None:
        tc_w = OxmlElement("w:tcW")
        tc_pr.append(tc_w)
    tc_w.set(qn("w:w"), str(int(width_cm * 567)))
    tc_w.set(qn("w:type"), "dxa")


def set_font(run, size=12, bold=False, italic=False, color="000000"):
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:ascii"), "Times New Roman")
    run._element.rPr.rFonts.set(qn("w:hAnsi"), "Times New Roman")
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = RGBColor.from_string(color)


def paragraph(doc, text="", bold_lead=None, style=None, align=None, before=0, after=5, first_indent=0):
    p = doc.add_paragraph(style=style)
    if align is not None:
        p.alignment = align
    pf = p.paragraph_format
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing = 1.18
    if first_indent:
        pf.first_line_indent = Cm(first_indent)
    if bold_lead and text.startswith(bold_lead):
        r = p.add_run(bold_lead)
        set_font(r, 12, bold=True)
        r = p.add_run(text[len(bold_lead):])
        set_font(r, 12)
    else:
        r = p.add_run(text)
        set_font(r, 12)
    return p


def add_heading(doc, text, level=1):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(10 if level == 1 else 7)
    pf.space_after = Pt(4)
    pf.keep_with_next = True
    r = p.add_run(text)
    set_font(r, 15 if level == 1 else 13, bold=True)
    return p


def add_bullets(doc, items):
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(1)
        p.paragraph_format.line_spacing = 1.12
        r = p.add_run(item)
        set_font(r, 12)


def add_table(doc, headers, rows, widths):
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    table.style = "Table Grid"
    for i, header in enumerate(headers):
        cell = table.rows[0].cells[i]
        set_col_width(cell, widths[i])
        set_cell_shading(cell, "1F4E78")
        set_cell_border(cell)
        set_cell_margin(cell)
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(header)
        set_font(r, 11, bold=True, color="FFFFFF")
    for idx, row in enumerate(rows):
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cell = cells[i]
            set_col_width(cell, widths[i])
            set_cell_border(cell)
            set_cell_margin(cell)
            if idx % 2 == 1:
                set_cell_shading(cell, "F2F6FA")
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.08
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if i == 0 and len(headers) <= 3 else WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run(str(value))
            set_font(r, 10.5)
    for row in table.rows:
        tr_pr = row._tr.get_or_add_trPr()
        cant_split = OxmlElement("w:cantSplit")
        tr_pr.append(cant_split)
    doc.add_paragraph().paragraph_format.space_after = Pt(1)
    return table


def add_footer(section):
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run("Báo cáo tiến độ tìm hiểu đề tài  |  14/09/2026")
    set_font(r, 9, color="666666")


def build_report():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = Cm(1.85)
    sec.bottom_margin = Cm(1.7)
    sec.left_margin = Cm(2.05)
    sec.right_margin = Cm(2.05)
    add_footer(sec)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:ascii"), "Times New Roman")
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), "Times New Roman")
    normal.font.size = Pt(12)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(16)
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run("Báo cáo tiến độ tìm hiểu đề tài")
    set_font(r, 20, bold=True)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(5)
    r = p.add_run("Tối ưu hóa quy trình nhận dạng biển số xe Việt Nam một hàng và hai hàng")
    set_font(r, 16, bold=True)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(14)
    r = p.add_run("ứng dụng YOLO và thuật toán gom cụm")
    set_font(r, 16, bold=True)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(16)
    r = p.add_run(f"Ngày báo cáo {DATE}")
    set_font(r, 12, italic=True, color="666666")

    summary = (
        "Tóm tắt tiến độ. Đề tài đã chốt lại kiến trúc theo hai tầng độc lập: YOLO phát hiện biển số "
        "trên ảnh xe toàn cảnh và OCR nhận dạng ký tự trên vùng biển đã crop. Phương án hiện tại dùng "
        "một bộ dữ liệu detection duy nhất để đảm bảo protocol đánh giá rõ ràng; OCR được xây dựng riêng "
        "bằng YOLO phát hiện ký tự kết hợp DBSCAN để xác định bố cục một hoặc hai hàng. Chưa có kết quả "
        "huấn luyện; công việc kế tiếp là tải, kiểm tra dữ liệu, xác nhận schema nhãn OCR và dựng baseline."
    )
    paragraph(doc, summary, bold_lead="Tóm tắt tiến độ.", after=9)

    add_heading(doc, "1 Mục tiêu và phạm vi nghiên cứu")
    paragraph(
        doc,
        "Tên đề tài. Tối ưu hóa quy trình nhận dạng biển số xe tại Việt Nam cả một hàng và hai hàng ứng dụng YOLO và thuật toán gom cụm.",
        bold_lead="Tên đề tài."
    )
    paragraph(
        doc,
        "Mục tiêu. Xây dựng pipeline ALPR cho ảnh tĩnh: phát hiện vùng biển, nhận dạng ký tự và khôi phục đúng thứ tự đọc đối với biển một hàng và hai hàng. Đóng góp trọng tâm là mô-đun gom cụm theo tọa độ dọc của ký tự để xử lý bố cục hai hàng, thay vì chỉ đọc theo thứ tự box mặc định.",
        bold_lead="Mục tiêu."
    )
    add_bullets(doc, [
        "Đầu vào là ảnh tĩnh JPG hoặc PNG; một ảnh có thể có một hoặc nhiều biển số.",
        "Đầu ra là vị trí biển số và chuỗi ký tự đã chuẩn hóa theo thứ tự đọc.",
        "Nhóm đánh giá chính gồm biển một hàng và biển hai hàng; ô tô và xe máy được ghi nhận như metadata phân tích.",
        "Ngoài phạm vi: video, webcam, tracking, truy vấn chủ xe và các chức năng giám sát thời gian thực."
    ])

    add_heading(doc, "2 Thiết kế dữ liệu và hiện trạng")
    paragraph(doc, "Dữ liệu được tách theo nhiệm vụ, không gộp ảnh toàn cảnh với ảnh biển số crop. Điều này giúp quy trình huấn luyện và đánh giá của từng tầng được kiểm soát.")
    add_table(doc,
        ["Nội dung", "Trạng thái hiện tại"],
        [
            ("Dữ liệu detection", "Đã chọn Roboflow Vietnamese License Plate v1: 8.357 ảnh, một lớp license plate; split công bố 5.845 train, 1.680 validation và 832 test."),
            ("Dữ liệu OCR", "Đã chọn một bộ OCR riêng làm ứng viên. Cần kiểm tra nhãn có bounding box từng ký tự hay chỉ có chuỗi text trước khi sử dụng."),
            ("Augmentation", "Chỉ áp dụng online trên train của từng tầng. Validation và test giữ nguyên ảnh gốc, không dùng ảnh generated để đánh giá."),
            ("Kết luận", "Đã chốt phương án dữ liệu theo hai tầng; chưa tải, audit nhãn hoặc huấn luyện mô hình nên chưa có kết quả thực nghiệm.")
        ], [4.25, 11.15])
    paragraph(doc, "Nguyên tắc dữ liệu. Ảnh chỉ được augmentation sau khi đã khóa split. Không dùng ảnh augmentation hoặc synthetic vào validation/test. Trước khi huấn luyện, cần kiểm tra file hỏng, ảnh trùng byte, ảnh gần trùng và tính đầy đủ của nhãn.", bold_lead="Nguyên tắc dữ liệu.")

    add_heading(doc, "3 Pipeline đề xuất")
    paragraph(doc, "Hệ thống không đọc ký tự trực tiếp trên ảnh xe toàn cảnh. YOLO detector trước tiên xác định biển số; vùng crop có thêm padding nhỏ được đưa sang tầng nhận dạng ký tự để giảm nhiễu từ xe, đường và nền ảnh.")
    add_table(doc,
        ["Bước", "Xử lý", "Đầu ra"],
        [
            ("1", "YOLO detector phát hiện lớp license plate trên ảnh xe", "Bounding box biển số và confidence"),
            ("2", "Crop vùng biển, giữ padding cấu hình được", "Ảnh biển số dùng cho OCR"),
            ("3", "YOLO character detector phát hiện ký tự 0-9 và A-Z", "Nhãn ký tự, bounding box và confidence"),
            ("4", "DBSCAN gom tâm dọc của các ký tự", "Một hoặc hai cụm hàng"),
            ("5", "Sort theo trục x trong từng cụm; ghép trên xuống dưới", "Chuỗi ký tự thô"),
            ("6", "Chuẩn hóa và đối chiếu quy tắc định dạng", "Chuỗi biển số cuối cùng")
        ], [1.25, 10.5, 3.65])

    add_heading(doc, "4 Thuật toán gom cụm DBSCAN")
    paragraph(doc, "Mỗi ký tự do YOLO trả về có tâm box (cx, cy). Trên crop biển số cao H, hệ thống dùng đặc trưng z = cy/H và chạy DBSCAN theo một chiều dọc. DBSCAN được chọn vì không cần ép trước mọi biển thành hai hàng: một cụm tương ứng biển một hàng, hai cụm tương ứng biển hai hàng. Tham số epsilon và ngưỡng confidence được chọn trên validation rồi khóa trước khi chạy test.")
    add_bullets(doc, [
        "Sắp xếp các cụm theo tâm y tăng dần để xác định hàng trên và hàng dưới.",
        "Sắp xếp ký tự trong từng hàng theo tâm x từ trái sang phải.",
        "Box confidence thấp hoặc hình học bất thường được lưu cờ để phân tích, không sửa ngầm kết quả.",
        "Nếu bộ OCR chỉ có nhãn chuỗi mà không có box ký tự, nhóm sẽ tự gán nhãn một tập biển số crop để train YOLO character detector."
    ])

    add_heading(doc, "5 Thiết kế đánh giá")
    add_table(doc,
        ["Tầng", "Chỉ số", "Ý nghĩa"],
        [
            ("Detection", "Precision, Recall, mAP50, mAP50-95", "Đánh giá khả năng định vị biển số"),
            ("OCR crop", "CER, Full Plate Accuracy", "Đánh giá nhận dạng ký tự khi crop biển chuẩn"),
            ("Gom cụm", "Row-count accuracy, order accuracy", "Đánh giá xác định đúng một/hai hàng và thứ tự đọc"),
            ("End-to-end", "CER, Full Plate Accuracy", "Đánh giá toàn pipeline từ ảnh xe đến chuỗi biển số")
        ], [2.25, 5.1, 8.05])
    paragraph(doc, "Các kết quả sẽ được báo riêng theo biển một hàng và hai hàng. Validation chỉ được dùng để chọn checkpoint, ngưỡng confidence và tham số DBSCAN; test chỉ chạy sau khi cấu hình đã khóa.")

    add_heading(doc, "6 Công việc đã hoàn thành và kế hoạch tiếp theo")
    add_table(doc,
        ["Đã hoàn thành", "Công việc tiếp theo"],
        [
            ("Chốt tên đề tài, phạm vi ảnh tĩnh và hai bố cục biển số.", "Tải bộ Roboflow ở định dạng YOLOv11 và kiểm tra đủ 8.357 ảnh, nhãn cùng split."),
            ("Chọn mô hình hai tầng: detector biển số và OCR ký tự riêng.", "Tải/kiểm tra bộ OCR: xác định nhãn text hay bounding box ký tự."),
            ("Chọn DBSCAN làm thuật toán gom cụm phục vụ biển một/hai hàng.", "Tạo schema nhãn OCR, bổ sung gán nhãn ký tự nếu dữ liệu chưa có box ký tự."),
            ("Chốt nguyên tắc augmentation chỉ ở train và không dùng ảnh synthetic cho test.", "Dựng baseline YOLO detector, sau đó huấn luyện character detector và đo pipeline end-to-end.")
        ], [7.7, 7.7])

    add_heading(doc, "7 Rủi ro và cách kiểm soát")
    add_bullets(doc, [
        "Nhãn OCR không ở cấp ký tự: lập tập tự gán nhãn, kiểm tra chéo chuỗi biển số và box ký tự trước khi huấn luyện.",
        "Biển mờ, nghiêng hoặc bị che: augmentation chỉ ở train; báo riêng lỗi theo chất lượng ảnh thay vì che giấu bằng hậu xử lý.",
        "Sai thứ tự trên biển hai hàng: so sánh baseline sort đơn giản với DBSCAN trên cùng prediction ký tự.",
        "Rò rỉ dữ liệu: khóa split trước augmentation, giữ ảnh cùng nguồn/gần trùng trong cùng một split và không dùng ảnh generated để chấm test."
    ])

    add_heading(doc, "8 Kết luận")
    paragraph(doc, "Đề tài đã chuyển sang một thiết kế nhất quán hơn: một nguồn dữ liệu detection duy nhất để huấn luyện YOLO phát hiện biển số, một nguồn OCR tách biệt cho nhận dạng ký tự, và DBSCAN làm bước gom cụm xử lý bố cục một hàng/hai hàng. Ưu tiên tiếp theo là xác minh dữ liệu OCR và bắt đầu baseline, sau đó mới đánh giá đóng góp của thuật toán gom cụm.")

    add_heading(doc, "Tài liệu tham khảo")
    refs = [
        "[1] Roboflow Universe. Vietnamese License Plate Dataset v1. https://universe.roboflow.com/school-fuhih/vietnamese-license-plate-tptd0/dataset/1",
        "[2] Kaggle. Vietnamese License Plate OCR. https://www.kaggle.com/datasets/topkek69/vietnamese-license-plate-ocr",
        "[3] Ultralytics. Object Detection Metrics Documentation. https://docs.ultralytics.com/",
        "[4] Silva, S. M. and Jung, C. R. License Plate Detection and Recognition in Unconstrained Scenarios. ECCV, 2018.",
        "[5] Ester, M. et al. A Density-Based Algorithm for Discovering Clusters in Large Spatial Databases with Noise. KDD, 1996."
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.line_spacing = 1.08
        r = p.add_run(ref)
        set_font(r, 10.5)

    doc.core_properties.title = "Báo cáo tiến độ tìm hiểu đề tài ALPR"
    doc.core_properties.subject = "Báo cáo tiến độ đề tài nhận dạng biển số xe Việt Nam"
    doc.core_properties.author = ""
    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    build_report()
