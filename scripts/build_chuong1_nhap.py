"""Bản nháp Chương 1 (xem thử định dạng Mẫu 5). Chạy: python -I scripts/build_chuong1_nhap.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from thesis_docx import build  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "docs", "tieu-luan", "hinh", "hinh-1-1-pipeline.png")
OUT = os.path.join(ROOT, "docs", "tieu-luan", "chuong-1-nhap-v1.docx")

B = [
    ("chapter", "CHƯƠNG 1: TỔNG QUAN VỀ BÀI TOÁN NHẬN DẠNG BIỂN SỐ XE"),

    ("h1", "1.1. BÀI TOÁN NHẬN DẠNG BIỂN SỐ XE TỰ ĐỘNG"),
    ("h2", "1.1.1. Khái niệm và ứng dụng"),
    ("p", "Nhận dạng biển số xe tự động (*Automatic License Plate Recognition* – ALPR) là bài toán "
          "xác định vị trí biển số trong ảnh và đọc chuỗi ký tự trên biển. Kết quả đầu ra là một "
          "chuỗi văn bản, ví dụ 51H28711, có thể lưu trữ, tra cứu và đối chiếu tự động."),
    ("p", "ALPR được ứng dụng trong nhiều hệ thống thực tế:"),
    ("bullet", "Quản lý bãi giữ xe: ghi nhận xe vào/ra, đối chiếu biển số khi lấy xe."),
    ("bullet", "Thu phí giao thông không dừng và kiểm soát ra vào khu vực."),
    ("bullet", "Giám sát giao thông, hỗ trợ phát hiện vi phạm và truy vết phương tiện."),

    ("h2", "1.1.2. Quy trình tổng quát"),
    ("p", "Các hệ thống ALPR hiện đại thường chia bài toán thành hai giai đoạn chính [6], [9]: "
          "(1) **phát hiện biển số** trong ảnh toàn cảnh; (2) **nhận dạng ký tự** trên vùng biển đã cắt. "
          "Đề tài áp dụng quy trình này trên ảnh tĩnh, bổ sung một bước tách và ghép hàng ký tự "
          "dành cho biển số hai hàng. Quy trình tổng quát được minh họa ở Hình 1.1."),
    ("figure", {"path": FIG, "caption": "Quy trình nhận dạng biển số của đề tài", "width_cm": 16}),

    ("h1", "1.2. ĐẶC THÙ BIỂN SỐ XE VIỆT NAM"),
    ("h2", "1.2.1. Bố cục một hàng và hai hàng"),
    ("p", "Biển số xe tại Việt Nam có hai dạng bố cục chính: biển chữ nhật dài với các ký tự xếp trên "
          "**một hàng**, và biển gần vuông với các ký tự xếp trên **hai hàng**. Bộ dữ liệu VNLP cũng "
          "phân biệt hai dạng hình học này [4]. Với biển hai hàng, chuỗi kết quả phải được đọc theo thứ tự "
          "hàng trên trước, hàng dưới sau; nếu mô hình đọc sai thứ tự thì toàn bộ chuỗi bị tính là sai."),
    ("p", "Kích thước biển số theo quy định hiện hành được tóm tắt trong Bảng 1.1."),
    ("table", {
        "caption": "Kích thước biển số xe theo quy định",
        "header": ["Loại biển", "Kích thước (mm)", "Bố cục thường gặp"],
        "rows": [
            ["Ô tô – biển dài", "520 × 110", "Một hàng"],
            ["Ô tô – biển ngắn", "330 × 165", "Hai hàng"],
            ["Mô tô, xe máy", "190 × 140", "Hai hàng"],
        ],
        "widths_cm": [5.0, 4.5, 5.0],
        "note": "Nguồn: Văn bản hợp nhất Thông tư quy định về đăng ký xe, Điều 37 [2]",
    }),
    ("h2", "1.2.2. Bộ ký tự"),
    ("p", "Đề tài sử dụng bộ 34 ký tự gồm 10 chữ số và 24 chữ cái in hoa: "
          "0123456789ABCDEFGHJKLMNPQRSTUVXYZĐ. Chữ **Đ** được xem là một ký tự riêng, khác với chữ **D**, "
          "vì hai ký tự này chỉ khác nhau ở nét gạch ngang và dễ bị nhầm khi ảnh mờ."),

    ("h1", "1.3. CÁC KHÓ KHĂN CỦA BÀI TOÁN"),
    ("p", "Ảnh chụp trong điều kiện thực tế gây ra nhiều khó khăn cho cả hai giai đoạn phát hiện và "
          "nhận dạng [6], [9]. Các nhóm khó khăn chính được tổng hợp trong Bảng 1.2."),
    ("table", {
        "caption": "Các khó khăn thường gặp trong nhận dạng biển số",
        "header": ["Khó khăn", "Biểu hiện", "Ảnh hưởng"],
        "rows": [
            ["Biển nhỏ, ở xa", "Vùng biển chỉ vài chục điểm ảnh", "Bỏ sót biển; ký tự mất nét"],
            ["Điều kiện ánh sáng", "Tối, ngược sáng, phản quang", "Giảm độ tương phản ký tự"],
            ["Góc chụp", "Biển nghiêng, méo phối cảnh", "Khung lệch; sai thứ tự đọc"],
            ["Chữ trong cảnh", "Biển quảng cáo, tên xe", "Phát hiện nhầm thành biển số"],
            ["Biển hai hàng", "Ký tự xếp trên hai dòng", "Ghép sai thứ tự hàng"],
            ["Ảnh trùng lặp", "Cùng xe ở cả tập huấn luyện và kiểm tra", "Kết quả đánh giá bị thổi phồng"],
        ],
        "widths_cm": [3.8, 5.6, 5.6],
        "align": ["left", "left", "left"],
        "note": "Tổng hợp từ [6], [8], [9] và quá trình khảo sát dữ liệu của đề tài",
    }),

    ("h1", "1.4. CÁC NGHIÊN CỨU LIÊN QUAN"),
    ("h2", "1.4.1. Phát hiện biển số"),
    ("p", "Silva và Jung [9] đề xuất phát hiện và chỉnh biển số trong điều kiện không kiểm soát, "
          "cho thấy góc chụp xiên là nguyên nhân lớn gây lỗi. Laroca và cộng sự [6] xây dựng hệ thống ALPR "
          "dựa trên bộ phát hiện YOLO, xử lý được nhiều bố cục biển khác nhau. Đề tài sử dụng YOLO11 của "
          "Ultralytics [5], phiên bản mới của họ mô hình YOLO."),
    ("h2", "1.4.2. Nhận dạng ký tự"),
    ("p", "PARSeq [1] là mô hình nhận dạng chữ trong ảnh dựa trên Transformer, huấn luyện với nhiều thứ tự "
          "giải mã khác nhau, cho phép đọc toàn bộ chuỗi mà không cần tách từng ký tự. Để xử lý biển hai hàng, "
          "đề tài kết hợp PARSeq với thuật toán gom cụm DBSCAN [3] nhằm xác định các hàng ký tự trước khi nhận dạng."),
    ("h2", "1.4.3. Chất lượng dữ liệu và đánh giá"),
    ("p", "Laroca và cộng sự [7] chỉ ra rằng kết quả thường giảm rõ khi đánh giá mô hình trên bộ dữ liệu chưa "
          "từng thấy. Nghiên cứu tiếp theo [8] cho thấy ảnh trùng hoặc gần trùng giữa tập huấn luyện và tập kiểm tra "
          "có thể làm thay đổi thứ hạng các mô hình. Vì vậy, đề tài chú trọng kiểm tra trùng lặp và chia dữ liệu "
          "theo nhóm trước khi huấn luyện."),

    ("h1", "1.5. TÓM TẮT CHƯƠNG"),
    ("p", "Chương này giới thiệu bài toán ALPR, đặc thù biển số Việt Nam một hàng và hai hàng, các khó khăn "
          "thường gặp và các nghiên cứu liên quan. Chương 2 trình bày cơ sở lý thuyết của các mô hình và "
          "chỉ số đánh giá được sử dụng."),

    ("refs_title", "TÀI LIỆU THAM KHẢO (CHƯƠNG 1 – BẢN NHÁP)"),
    ("ref", "[1] D. Bautista, R. Atienza, Scene Text Recognition with Permuted Autoregressive Sequence Models, "
            "Proceedings of the European Conference on Computer Vision (ECCV), Tel Aviv, Israel, 2022."),
    ("ref", "[2] Bộ Công an, Văn bản hợp nhất Thông tư quy định về cấp, thu hồi chứng nhận đăng ký xe, biển số xe "
            "cơ giới, xe máy chuyên dùng, Điều 37. [cần bổ sung số hiệu, năm ban hành]"),
    ("ref", "[3] M. Ester, H.-P. Kriegel, J. Sander, X. Xu, A Density-Based Algorithm for Discovering Clusters in "
            "Large Spatial Databases with Noise, Proceedings of the Second International Conference on Knowledge "
            "Discovery and Data Mining (KDD-96), Portland, Oregon, USA, 1996, pp. 226–231."),
    ("ref", "[4] FICT Labs, VNLP – Vietnamese License Plate dataset, https://github.com/fict-labs/VNLP."),
    ("ref", "[5] G. Jocher, J. Qiu, Ultralytics YOLO11, 2024, https://github.com/ultralytics/ultralytics."),
    ("ref", "[6] R. Laroca, L. A. Zanlorensi, G. R. Gonçalves, E. Todt, W. R. Schwartz, D. Menotti, An Efficient and "
            "Layout-Independent Automatic License Plate Recognition System Based on the YOLO Detector, "
            "IET Intelligent Transport Systems (15), 2021, pp. 483–503."),
    ("ref", "[7] R. Laroca và cộng sự, On the Cross-dataset Generalization in License Plate Recognition, "
            "2022, arXiv:2201.00267. [cần bổ sung đủ tác giả và hội nghị]"),
    ("ref", "[8] R. Laroca, V. Estevam, A. S. Britto Jr., R. Minetto, D. Menotti, Do We Train on Test Data? The Impact "
            "of Near-Duplicates on License Plate Recognition, International Joint Conference on Neural Networks "
            "(IJCNN), 2023."),
    ("ref", "[9] S. M. Silva, C. R. Jung, License Plate Detection and Recognition in Unconstrained Scenarios, "
            "Proceedings of the European Conference on Computer Vision (ECCV), Munich, Germany, 2018, pp. 580–596."),
]

build(B, OUT, title="Chương 1 – bản nháp", chapter_no=1)
print("saved", OUT)
