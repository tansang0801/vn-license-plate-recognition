# Báo cáo chất lượng ảnh nguồn VNLP

Ngày 03/10/2026. Đối tượng báo cáo là ảnh nguồn VNLP tại D:\TLCN\detection, loại toàn bộ subtree audit khỏi phạm vi. Baseline có 37.301 file nguồn, gồm 37.297 ảnh; snapshot S1 được định danh đầy đủ ở phụ lục. Đánh giá nhằm giúp thầy hướng dẫn phân biệt tính đọc được của file, chất lượng thị giác, độ phủ dữ liệu và rủi ro nhãn khi phát hiện biển số hoặc nhận dạng ký tự.

Phương pháp là tổng hợp audit lịch sử ngày 23/09/2026, đối chiếu inventory và metrics bằng relative path cùng SHA-256 với S1, rồi tính thống kê từ CSV. Không chạy lại preprocessing, sửa ảnh/nhãn hoặc train. Báo cáo ngày 03/10/2026 đã xem lại 6 mẫu có chủ đích; lượt soạn tài liệu này xem thêm mẫu để chọn 5 hình minh họa. Các hoạt động này không phải kiểm lại toàn bộ nguồn hiện tại. Kết quả kỹ thuật tốt ở baseline chưa đủ chứng minh khả năng khái quát hoặc độ chính xác OCR.

Trong bảng, các dãy năm số theo thứ tự Min / P5 / median / P95 / Max. Percentile dùng nội suy tuyến tính tại vị trí (n−1)p trên dãy tăng dần; mọi thống kê của bảng tính trên giá trị CSV chưa làm tròn. Dấu phẩy là dấu thập phân, dấu chấm phân cách hàng nghìn. Cờ tự động là tín hiệu review và có thể chồng lấp; “chưa đo/chưa xác minh” biểu thị thiếu bằng chứng, không phải giá trị bằng 0. ROI là vùng biển; native là pixel ảnh gốc; slice là nhóm đánh giá riêng; detection là phát hiện và định vị biển; OCR là nhận dạng ký tự; semantic là đúng về nội dung nhãn.

## Bảng báo cáo chính

| Nhóm / chỉ tiêu | Phạm vi và mẫu số | Kết quả thực tế | Diễn giải chất lượng và giới hạn | Ảnh hưởng đối với mô hình / xử lý đề xuất | Nguồn bằng chứng |
|---|---|---|---|---|---|
| A1 Tổng nguồn và thành phần | Toàn baseline; 37.301 file, ngoài audit | 37.301 file = 37.297 JPG + 4 non-image; 3 TXT và 1 file không phần mở rộng. | 4 non-image là danh sách và README. Số file không đồng nghĩa số ảnh; không thay bằng tập YOLO accepted. | Giữ danh sách và README để truy vết; chỉ dùng ảnh thuộc baseline khi đánh giá chất lượng pixel. | [E01] [E03] [E08] [E10] [E15] |
| A2 Decode và tính đọc được | 37.297 ảnh baseline; audit lịch sử | Thành công 37.297/37.297 (100,00%); thất bại 0/37.297 (0,00%). | Decode kiểm tính đọc được của file tại audit; không chứng minh biển rõ hoặc mọi nguồn hiện tại còn nguyên. | Có thể đọc pixel tại baseline; review ROI riêng cho detection/OCR trước quyết định sử dụng. | [E03] [E08] [E09] [E15] |
| A3 Định dạng và giới hạn xác minh | 37.297 dòng ảnh; inventory và metrics | Phần mở rộng .jpg: 37.297 ảnh; trường định dạng ghi JPEG: 37.297 ảnh. | Code audit gán JPEG sau decode, không có kiểm định độc lập magic bytes cho từng file. Thống kê phản ánh artifact, không thêm khẳng định nhận diện định dạng độc lập. | Nếu cần kiểm định định dạng thực, bổ sung kiểm tra header trong tác vụ riêng; không đồng nhất JPEG với chất lượng thị giác. | [E08] [E11] [E15] [E17] |
| A4 Độ phân giải và kích thước ảnh | 37.297 ảnh native | 640×480 px: 31.676 ảnh; 480×640 px: 25 ảnh; 5152×3864 px: 1 ảnh; 622×437 px: 1 ảnh; 611×437 px: 1 ảnh; 640×352 px: 3.715 ảnh; 640×360 px: 1.878 ảnh. Cạnh ngắn: 352 / 352 / 480 / 480 / 3.864 px; cạnh dài: 611 / 640 / 640 / 640 / 5.152 px. | 640×480 chiếm 31.676/37.297 (84,93%). Không có cạnh ngắn <128 px theo ngưỡng audit. Các phân bố cạnh là độc lập. | Ảnh lớn không bảo đảm biển có nhiều chi tiết; kiểm kích thước bbox và các phép resize trong cấu hình thực tế. | [E03] [E08] [E11] [E15] |
| A5 Kích thước hiếm và orientation | 37.297 ảnh; riêng rotation chỉ có mẫu 320 | 3 ảnh có độ phân giải hiếm: 611×437, 622×437, 5.152×3.864 px, mỗi cỡ 1 ảnh; 25 ảnh 480×640 px. Mẫu audit ghi 1/320 xoay khoảng 90°. | “Hiếm” theo tần suất ≤5, không phải ảnh hỏng. Khung dọc không tự xác nhận xoay sai; EXIF/orientation toàn tập chưa xác minh. | Review riêng nguồn hiếm và ca xoay; kiểm hệ tọa độ bbox nếu sau này chuẩn hóa orientation trong bản dẫn xuất. | [E03] [E05] [E08] [E11] [E12] |
| B1 BlurScore đo gì | Toàn ảnh grayscale tại độ phân giải audit | Phương sai Laplacian: Var(Laplacian(I)); ảnh xám thang 0–255, Laplacian số thực 64 bit. | Điểm không có đơn vị vật lý; phụ thuộc biên, texture, kích thước và cách tính. Không phải xác suất ảnh mờ hoặc điểm chất lượng ký tự. | Dùng để xếp mẫu review; bổ sung đo/quan sát vùng biển trong tác vụ riêng, không đặt cutoff loại ảnh. | [E02] [E11] [E17] |
| B2 BlurScore toàn tập | 37.297 ảnh; Min / P5 / median / P95 / Max | 23,462 / 444,849 / 787,957 / 2.970,756 / 9.882,713 | Miền thực tế rộng; median không xác nhận mọi ảnh rõ. Nền nhiều texture có thể nâng điểm dù biển nhỏ hoặc mờ. | Tách slice biển nhỏ và mờ; kiểm recall detection và độ đọc ký tự độc lập khi có đánh giá mô hình. | [E04] [E11] [E15] |
| B3 BlurScore one_row | 19.086 ảnh; dãy năm số | 23,462 / 424,520 / 664,654 / 1.115,796 / 2.978,575 | So sánh nội bộ nguồn; khác biệt framing/texture có thể gây chênh lệch, không đủ xếp hạng độ rõ ROI giữa thư mục. | Giữ nguồn làm slice; hiệu chỉnh cách review theo nguồn và ROI nếu cần, không tự loại các score thấp. | [E04] [E11] [E15] |
| B3 BlurScore two_rows | 12.618 ảnh; dãy năm số | 39,352 / 580,859 / 979,392 / 1.727,839 / 2.768,316 | So sánh nội bộ nguồn; khác biệt framing/texture có thể gây chênh lệch, không đủ xếp hạng độ rõ ROI giữa thư mục. | Giữ nguồn làm slice; hiệu chỉnh cách review theo nguồn và ROI nếu cần, không tự loại các score thấp. | [E04] [E11] [E15] |
| B3 BlurScore two_rows_label_xe_may | 5.593 ảnh; dãy năm số | 79,445 / 432,583 / 1.798,417 / 5.596,999 / 9.882,713 | So sánh nội bộ nguồn; khác biệt framing/texture có thể gây chênh lệch, không đủ xếp hạng độ rõ ROI giữa thư mục. | Giữ nguồn làm slice; hiệu chỉnh cách review theo nguồn và ROI nếu cần, không tự loại các score thấp. | [E04] [E11] [E15] |
| B4 Cờ blur và cutoff robust | 37.297 ảnh; ngưỡng lịch sử z < −3,5 | 0 cờ blur; median 787,957; MAD 210,409; cutoff thấp −303,864. | z = 0,6745(x−median)/MAD. Var ≥0 nên cutoff âm không bắt được ảnh mờ. 0 cờ không chứng minh 0 ảnh mờ. | Không dùng cờ này để blacklist hoặc kết luận toàn nguồn rõ; ưu tiên kiểm ROI và trường hợp khó. | [E02] [E04] [E11] [E13] [E17] |
| B5 Nghi mờ trong mẫu audit | 320 mẫu chủ đích; tầng blur thấp có 99 mẫu | 25/320 (7,81%) ghi nghi mờ nhẹ; cả 25 thuộc tầng blur thấp, tức 25/99 (25,25%) của tầng mẫu này. | Mẫu không ngẫu nhiên đơn. Code gán “nghi mờ nhẹ” khi lý do chọn chứa tầng blur thấp; CSV không chứng minh đánh giá thị giác độc lập mọi ca. | Review lại các mẫu nghi mờ ở ảnh gốc/crop; giữ làm slice khó nếu bbox hợp lệ. Không suy tỷ lệ mờ toàn dataset. | [E04] [E05] [E12] [E15] [E17] |
| C1 Mean luminance | 37.297 ảnh; toàn ảnh xám 0–255 | 9,413 / 46,979 / 99,866 / 130,252 / 177,941 | Trung bình độ sáng grayscale, không phải độ chói vật lý. Mean toàn ảnh có thể bị nền chi phối. | Review biển trong cảnh tối/ngược sáng; detector và OCR có thể chịu ảnh hưởng khác nhau. | [E02] [E04] [E11] [E15] [E17] |
| C2 Median luminance | 37.297 ảnh; toàn ảnh xám 0–255 | 3,000 / 31,000 / 87,000 / 132,000 / 199,000 | Mức sáng trung vị pixel; chưa đo vùng biển riêng. Median bình thường không loại trừ vùng sáng/tối cục bộ. | Bổ sung phân tích ROI trong tác vụ riêng nếu cần đánh giá khả năng đọc ký tự. | [E04] [E11] [E15] |
| C3 Luminance std | 37.297 ảnh; toàn ảnh xám 0–255 | 13,272 / 41,291 / 58,649 / 75,153 / 93,445 | Độ lệch chuẩn pixel, dùng làm proxy tương phản toàn ảnh. Không đo tương phản nét ký tự với nền biển. | Review ROI của cờ tương phản thấp; giữ slice để kiểm detection/OCR theo điều kiện. | [E02] [E04] [E11] [E15] |
| C4 Tỷ lệ pixel tối | 37.297 ảnh; mỗi tỷ lệ chia cho số pixel ảnh | Ngưỡng grayscale ≤30; dãy năm số: 0,000 / 0,357 / 9,757 / 48,744 / 93,441%. | Mô tả phần tối của khung hình; không đồng nghĩa tỷ lệ biển tối hoặc cảnh đêm. | Quan sát nền và ROI riêng; không tự loại ảnh có nền tối. | [E02] [E11] [E13] [E15] |
| C5 Tỷ lệ pixel sáng | 37.297 ảnh; mỗi tỷ lệ chia cho số pixel ảnh | Ngưỡng grayscale ≥225; dãy năm số: 0,000 / 0,097 / 3,275 / 13,150 / 40,465%. | Pixel sáng có thể là nền, vật trắng hoặc vùng quá sáng. Chưa xác minh glare hoặc mất chi tiết trên biển. | Review vùng sáng và khả năng thấy biên/ký tự; không gọi bright ratio là glare đã xác nhận. | [E02] [E11] [E13] [E15] |
| C6 Cờ sáng tối và tương phản | 37.297 ảnh; ngưỡng robust lịch sử | Quá tối: 15/37.297 (0,040%); quá sáng: 1/37.297 (0,003%); tương phản thấp: 8/37.297 (0,021%). Mean cutoff thấp/cao: 21,922 / 177,810; std cutoff thấp: 20,722. | Cờ dựa mean/std và z ngoài ±3,5, không phải kết luận lỗi thị giác. Cờ chồng lấp nên không cộng thành tổng ảnh lỗi. | Review từng ROI; giữ ảnh khó có nhãn đúng; chỉ quyết định xử lý sau có bằng chứng đọc/định vị. | [E04] [E11] [E13] [E15] |
| C7 Ánh sáng theo thư mục | Toàn bộ từng nguồn; mean trung bình của các ảnh | Mean luminance trung bình: one_row 99,640; two_rows 96,520; two_rows_label_xe_may 87,674. Cờ tối/sáng/tương phản: 7/1/5; 0/0/1; 8/0/2, theo cùng thứ tự. | Trung bình các mean không phải median toàn tập. Mức sáng khác nhau có thể do nền/framing; không khẳng định biển xe máy kém hơn. | Tách nguồn và điều kiện sáng thành slice; bổ sung độ sáng/tương phản ROI thay vì tự tăng sáng ảnh nguồn. | [E04] [E11] [E15] |
| D1 Bbox width native | 37.297 bbox hình học hợp lệ; dãy năm số | 28 / 43 / 178 / 513 / 3.621 px | w = x2−x1 trên ảnh native. Min width và min height là hai extrema độc lập. | Theo dõi biển hẹp; không ghép 28×23 px thành bbox thật nếu chưa nối đúng dòng. | [E11] [E15] [E17] |
| D2 Bbox height native | 37.297 bbox hình học hợp lệ; dãy năm số | 23 / 44 / 71 / 128 / 836 px | h = y2−y1; chưa phải kích thước sau letterbox. Chiều cao ký tự thực chưa được đo. | Detection có thể định vị khi OCR thiếu nét; đánh giá riêng khả năng đọc từ crop. | [E11] [E15] [E17] |
| D3 Diện tích bbox native | 37.297 bbox; dãy năm số | 696 / 1.968 / 18.500 / 48.140 / 3.027.156 px² | A = w×h của từng dòng. Diện tích không được tính từ hai percentile hoặc extrema độc lập. | Dùng phân bố diện tích làm slice đánh giá; không coi diện tích lớn tự chứng minh nét rõ. | [E11] [E15] [E17] |
| D4 Tỷ lệ diện tích biển trên ảnh | 37.297 bbox; A/(W×H); dãy năm số | 0,002266 / 0,006406 / 0,070247 / 0,156689 / 0,685000; tương đương 0,227 / 0,641 / 7,025 / 15,669 / 68,500%. | Tỷ lệ chuẩn hóa mô tả biển chiếm bao nhiêu khung hình, không xác nhận khả năng đọc. Chưa chọn kích thước YOLO đích. | Theo dõi recall biển nhỏ khi đánh giá thực; tính kích thước sau letterbox chỉ với cấu hình runtime đã chốt. | [E04] [E11] [E15] |
| D5 Bbox theo one_row | 19.086 bbox; width/height là phân bố riêng | Width: 51 / 94 / 405 / 544 / 3.621 px; height: 23 / 50 / 71 / 104 / 836 px. Area median: 28.537,5 px²; area/image P5 / median / P95: 0,017590 / 0,092896 / 0,174349. | Native, không sau letterbox. Phân bố width/height không được ghép thành bbox đại diện giả. | Giữ slice theo nguồn và cỡ biển; review ROI nhỏ để phân biệt đủ định vị với đủ chi tiết OCR. | [E04] [E11] [E15] |
| D5 Bbox theo two_rows | 12.618 bbox; width/height là phân bố riêng | Width: 28 / 38 / 59 / 241 / 587 px; height: 23 / 39 / 64 / 129 / 384 px. Area median: 3.776,0 px²; area/image P5 / median / P95: 0,004948 / 0,012292 / 0,102017. | Native, không sau letterbox. Median diện tích tương đối khoảng 1,229%; biển nhỏ trong toàn cảnh là đặc điểm cần đánh giá riêng. | Giữ slice theo nguồn và cỡ biển; review ROI nhỏ để phân biệt đủ định vị với đủ chi tiết OCR. | [E04] [E11] [E15] |
| D5 Bbox theo two_rows_label_xe_may | 5.593 bbox; width/height là phân bố riêng | Width: 74 / 108 / 136 / 163 / 208 px; height: 48 / 91 / 116 / 139 / 183 px. Area median: 15.776,0 px²; area/image P5 / median / P95: 0,045698 / 0,069593 / 0,095012. | Native, không sau letterbox. Phân bố width/height không được ghép thành bbox đại diện giả. | Giữ slice theo nguồn và cỡ biển; review ROI nhỏ để phân biệt đủ định vị với đủ chi tiết OCR. | [E04] [E11] [E15] |
| D6 Biển rất lớn và biển nhỏ theo cờ | 37.297 bbox; ngưỡng đã có trong audit | 6 bbox area/image >0,50 (0,016%); tất cả ở two_rows; max 0,685. 0 bbox <0,001. | 6 ca được mô tả là crop gần trong audit. Ngưỡng “tiny” không bắt ca dưới ngưỡng không có nghĩa nguồn không có biển nhỏ. | Review geometry và semantic các ca lớn; giữ slice biển nhỏ dù không có cờ tiny. Không tự loại bbox. | [E04] [E11] [E13] [E15] [E18] |
| E1 Thiết kế mẫu và cơ sở đánh giá | Audit lịch sử; 320 mẫu và 20 contact sheet | Seed 20260923; ưu tiên duplicate, nhãn nghi ngờ, aspect/prefix hiếm, nguồn, sáng, blur, cỡ bbox; điền ngẫu nhiên có seed. Mẫu theo nguồn 127 / 115 / 78. | Assessment basis ghi quan sát toàn cảnh và crop, metric hỗ trợ phân tầng; reviewer không được ghi tên/định danh. Chưa có human signoff độc lập có thể kiểm chứng. | Giữ mẫu làm hàng đợi review; bổ sung reviewer, tiêu chí đọc và adjudication độc lập trong lượt đánh giá sau. | [E02] [E05] [E12] [E13] [E17] |
| E2 Nội dung và khả năng định vị | 320 mẫu audit; đánh giá ở contact sheet | CSV ghi có biển VN 320/320; bbox đúng 320/320; xe bốn bánh 242/320, xe máy 78/320. | Contact sheet giảm kích thước. Code dùng quy tắc thư mục cho loại xe và gán các trường có biển/bbox đúng; không chứng minh semantic toàn tập hoặc xác nhận độc lập mọi dòng. | Xác nhận ở ảnh gốc/crop khi cần; không gọi hình học hợp lệ là nhãn semantic đúng toàn tập. | [E05] [E12] [E17] |
| E3 Sáng tối và ngược sáng trong mẫu | 320 mẫu audit; chỉ kết quả ghi nhận | CSV ghi 101 tối, 219 sáng vừa; 9/320 có backlit; 311/320 ghi không rõ hoặc không. | Lighting gán theo tầng brightness trong code, nên 101 không phải số cảnh tối xác nhận độc lập. 311 không chứng minh không ngược sáng. | Review riêng backlit và ROI biển; giữ làm slice khó, không suy tần suất toàn tập. | [E12] [E15] [E17] |
| E4 Nghiêng xoay và che khuất | 320 mẫu audit; quan sát ở contact sheet | 1/320 ghi xoay khoảng 90°; 319 ghi không đáng kể; 320 ghi không che khuất. | Chưa đo góc nghiêng liên tục, perspective hoặc mức che khuất toàn tập. Code chỉ chỉ định một ca xoay và gán không che khuất; không đủ chứng minh mọi biển đều không bị che. | Review ca xoay trên ảnh gốc; bổ sung mẫu nghiêng/che nặng ngoài bối cảnh đăng kiểm. | [E05] [E12] [E17] |
| E5 Sáu mẫu xem lại ngày 03/10/2026 | 6 mẫu chủ đích Q01–Q06; riêng báo cáo bổ sung | Chọn min blur, min mean, max mean và mẫu gần median blur của ba nguồn. Bbox thực từng mẫu: 463×64; 151×115; 106×79; 419×71; 46×44; 105×81 px. | Reviewer thực tế ở lượt này là Codex AI-assisted. Nhận xét sơ bộ: nét mềm/nghiêng, cảnh tối, nền sáng/ngược sáng, biển rõ hơn, biển nhỏ và biển xe máy định vị được. Không ký xác nhận OCR. | Dùng minh họa sự khác nhau giữa toàn ảnh và ROI; không thêm sáu mẫu vào mẫu số 320 hoặc suy tỷ lệ nguồn. | [E07] [E11] [E16] |
| E6 Hình minh họa của tài liệu này | 5 hình H01–H05 có chủ đích; quan sát bổ sung | Minh họa rõ, mềm/mờ, tối, sáng/ngược sáng và biển nhỏ. 4 ảnh toàn khung, 1 crop xác định; giữ màu tự nhiên. | Reviewer: Codex AI-assisted. Không phải test set. Mẫu mới chọn để hạn chế người trong khung; số đo vẫn lấy ở ảnh gốc trong CSV. Không chỉnh sắc nét hay độ sáng. | Dùng giải thích đặc điểm cần review; chữ thấy được không thay ground truth OCR và hình minh họa không ước lượng lỗi. | [E11] [E16] |
| F1 Quy mô từng thư mục | 37.297 ảnh; mẫu số toàn baseline | one_row: 19.086/37.297 (51,17%); two_rows: 12.618/37.297 (33,83%); two_rows_label_xe_may: 5.593/37.297 (15,00%). Tổng 37.297. | Đếm nguồn, không đếm layout ground truth. Hai thư mục có tên hai hàng không chứng minh mọi biển là hai hàng. | Giữ mã nguồn thành slice; xác minh layout độc lập khi dùng cho OCR hoặc phân tích theo bố cục. | [E03] [E08] [E11] [E15] |
| F2 Layout ghi trong mẫu và mâu thuẫn | 320 mẫu; one_row 127, two_rows 115, xe máy 78 | CSV: một hàng 126, hai hàng 194. Theo nguồn: one_row 120/7; two_rows 6/109; xe máy 0/78 (một/hai hàng). Báo cáo tổng hợp lại nói one_row 127/127 một hàng. | Chênh 7 mẫu ở one_row; code gán layout theo tỷ lệ bbox ≥1,8, xe máy theo thư mục. Chọn CSV cho số đếm trường ghi nhận, chưa coi đó là layout thị giác đã phân xử. | Không hòa giải bằng phỏng đoán; mở lại 7 mẫu và xác nhận layout bởi reviewer trước khi dùng như ground truth. | [E05] [E06] [E12] [E15] [E17] |
| F3 Bối cảnh và điều kiện khó | Bằng chứng mẫu 320 và các mẫu minh họa | Audit mô tả phần lớn trạm đăng kiểm/điểm chụp cố định; 0/320 cảnh đêm rõ ràng được báo cáo. Chưa có census bối cảnh toàn tập. | Không thấy đêm trong mẫu không chứng minh nguồn không có ảnh đêm. Thiếu bằng chứng đủ về mưa, đường phố, camera xa và che khuất nặng. | Bổ sung tập đánh giá độc lập có đêm/đường phố/điều kiện khó; kiểm theo nguồn, không khẳng định khái quát. | [E05] [E06] [E07] [E16] |
| F4 Phân bố prefix và tính đại diện | 37.256 chuỗi phù hợp regex cấu trúc rộng | 69 prefix; prefix 36: 27.659/37.256 (74,24%). | Thiên lệch phân bố chuỗi, không phải lỗi pixel. Prefix từ filename chưa xác nhận địa điểm chụp hoặc tính đúng semantic của mọi chuỗi. | Theo dõi slice prefix và bối cảnh; bổ sung nguồn độc lập đa dạng, tránh dùng số lượng để suy đại diện thực tế. | [E05] [E11] [E15] [E18] |
| G1 Hình học bbox và semantic nhãn | 37.297 bbox; mẫu semantic hạn chế | 37.297/37.297 hợp lệ xyxy; overlay 24 ảnh hỗ trợ cách hiểu tọa độ; 320/320 trường bbox đúng trong mẫu contact sheet. | Geometry chỉ kiểm tọa độ/biên/diện tích, chưa xác nhận bao đúng biển trên mọi ảnh. Trường semantic trong CSV có giới hạn ghi kết quả bằng quy tắc. | Review crop/overlay ở nguồn rủi ro và người xác nhận độc lập; tách độ đúng bbox khỏi độ đúng chuỗi OCR. | [E01] [E11] [E12] [E17] [E18] |
| G2 Rủi ro chuỗi nhãn nguồn | 37.297 chuỗi; riêng mismatch ở 320 mẫu | 41 chuỗi không phù hợp regex rộng. 5/320 mismatch (1,56%); 315/320 trường khớp. Audit nói 5 ca đã mở lại gốc. | Regex hợp lệ không chứng minh đọc đúng chữ. Đây là rủi ro nhãn OCR, không phải ảnh hỏng; 5/320 không phải tỷ lệ lỗi toàn nguồn. | Đối chiếu ảnh/crop và adjudication nhãn; không dùng filename như ground truth OCR chưa kiểm chứng. | [E01] [E07] [E11] [E12] [E18] |
| G3 Duplicate và leakage | Nguồn baseline lịch sử; nhóm và chuỗi là mẫu số khác nhau | Exact: 31 nhóm/62 file, cả 31 nhóm xung đột metadata; near: 343 nhóm/745 nội dung byte, ứng viên đã hiệu chỉnh; chuỗi hợp lệ lặp: 12.896/20.905 (61,69%). | Duplicate là rủi ro nhãn/chia tập, không phải lỗi pixel. Near yêu cầu khác SHA, pHash Hamming ≤12 và cùng chuỗi; không bảo đảm cùng xe khi chuỗi sai. | Kiểm grouping và nhãn đã phân xử trước chia tập; đánh giá ngoài nguồn để hạn chế kết quả lạc quan. | [E01] [E13] [E15] [E19] |
| G4 Audit gốc và artifact dẫn xuất | Audit 23/09; S1 khóa nguồn; không kiểm lại dataset cuối | Audit gốc kết luận READY WITH CLEANUP và nêu tiềm năng pilot. Báo cáo bổ sung nói phát hiện nguồn đã làm đầu vào adjudication S3/S4. | Đây là quyết định/ghi nhận lịch sử, không phải chứng minh đủ train hoặc lỗi còn tồn tại ở dataset cuối. S1 xác minh nguồn, không xác nhận kết quả xử lý nhãn sau đó. | Muốn kết luận trạng thái cuối phải đọc artifact adjudication và validation tương ứng trong tác vụ riêng. Không suy mAP, accuracy hoặc CER. | [E06] [E07] [E10] |
| G5 Chỉ tiêu còn thiếu | Chưa đo/chưa xác minh theo bằng chứng hiện có | Chưa có blur/contrast/glare tại ROI toàn tập; độ cao ký tự, độ đọc từng ký tự; góc nghiêng/che khuất định lượng; census đêm/đường phố; human signoff độc lập; kết quả mô hình. | Các metric toàn ảnh và mẫu hữu hạn không thay những chỉ tiêu này. Không điền số 0 hoặc ngưỡng tự đặt để bù thiếu dữ liệu. | Đề xuất review crop có tiêu chí và reviewer; bổ sung tập độc lập và đo hiệu năng theo slice trong tác vụ đánh giá sau. | [E02] [E05] [E07] [E11] [E12] [E17] |

## Kết luận

Nguồn VNLP có tính hợp lệ kỹ thuật tốt ở baseline đã khóa: 37.297 ảnh được audit decode thành công, và metadata chất lượng khớp S1 theo đường dẫn tương đối cùng SHA-256. Kết quả này hỗ trợ tính truy vết của báo cáo, nhưng chưa chứng minh toàn bộ nguồn hiện tại đã được kiểm lại hoặc mọi biển đều rõ.

Chất lượng thị giác không đồng đều. Cutoff blur âm khiến 0 cờ tự động không có giá trị xác nhận hết ảnh mờ. Biển trong two_rows thường nhỏ hơn tương đối; nền nhiều texture có thể nâng BlurScore dù vùng biển thiếu chi tiết. Cờ tối, sáng và tương phản thấp cần review tại vùng biển. Ảnh khó vẫn có thể hữu ích cho detection nếu nhãn đúng; khả năng định vị không bảo đảm đọc đủ ký tự.

Bằng chứng mẫu cần được sử dụng thận trọng. Mẫu audit 320 ảnh có chủ đích, và một số trường ghi nhận phụ thuộc quy tắc trong code; CSV còn mâu thuẫn với bản tổng hợp về layout one_row. Sáu mẫu xem lại và năm hình minh họa chỉ giải thích trường hợp cụ thể. Thiên lệch bối cảnh, prefix và dữ liệu lặp cần được xử lý trong thiết kế đánh giá. Ưu tiên tiếp theo là review ROI, xác nhận nhãn độc lập và bổ sung tập đánh giá ngoài trạm đăng kiểm. Chưa có bằng chứng để khẳng định đủ train, chất lượng OCR hoặc khả năng khái quát của mô hình.

## Ảnh minh họa nguồn

Các hình là ví dụ có chủ đích, giữ màu tự nhiên. Bốn hình dùng toàn frame; Hình 3 chỉ crop xác định. Kích thước hiển thị thay đổi theo trang, không tạo thêm chi tiết ảnh. Không suy tỷ lệ lỗi toàn tập từ hình minh họa.

![H01](C:/Users/PC/OneDrive/Documents/ChatGPT/TLCN-KLTN/docs/vnlp_original_image_quality_figures/H01.jpg)

Hình 1. Ảnh rõ hơn tương đối ở vùng biển, nguồn H01 (Q04 của [E07]). Bbox thực 419×71 px; BlurScore toàn ảnh 664,655. Quan sát biên và nét ký tự còn tương đối rõ; không ký xác nhận chuỗi OCR. [E11] [E16]

![H02](C:/Users/PC/OneDrive/Documents/ChatGPT/TLCN-KLTN/docs/vnlp_original_image_quality_figures/H02.jpg)

Hình 2. Ảnh có nét mềm/mờ và perspective nghiêng, nguồn H02 (Q01). BlurScore nhỏ nhất baseline 23,462; bbox 463×64 px. Biển vẫn định vị được, nhưng nét ký tự giảm rõ so với Hình 1. [E07] [E11] [E16]

![H03](C:/Users/PC/OneDrive/Documents/ChatGPT/TLCN-KLTN/docs/vnlp_original_image_quality_figures/H03.png)

Hình 3. Crop không tăng sáng từ ảnh tối nhất, nguồn H03 (Q02). Mean toàn ảnh gốc 9,413; bbox gốc 151×115 px. Crop giữ vùng biển và nền tối lân cận, bỏ phần có người; số đo không phải đo lại trên crop. [E07] [E11] [E16]

![H04](C:/Users/PC/OneDrive/Documents/ChatGPT/TLCN-KLTN/docs/vnlp_original_image_quality_figures/H04.jpg)

Hình 4. Nền rất sáng/ngược sáng trong toàn cảnh, nguồn H04, mean toàn ảnh 173,530; bbox 98×58 px. Phần nền phía phải mất chi tiết, biển vẫn thấy. Đây không phải mẫu có cờ mean quá sáng và không xác nhận glare tại biển. [E11] [E16]

![H05](C:/Users/PC/OneDrive/Documents/ChatGPT/TLCN-KLTN/docs/vnlp_original_image_quality_figures/H05.jpg)

Hình 5. Biển nhỏ trong toàn cảnh xe và trạm, nguồn H05. Bbox thực 47×44 px, chiếm 0,673% diện tích ảnh; BlurScore toàn ảnh 979,360. Nền có nhiều texture, trong khi chi tiết biển ít pixel; số sơn trên thân xe không thay vùng biển thật. [E11] [E16]

## Phụ lục bằng chứng và giới hạn kiểm tra

Các file audit có tên ngắn dưới đây nằm tại D:\TLCN\detection\audit\_raw_report. Root nguồn là D:\TLCN\detection và chỉ ảnh ngoài subtree audit thuộc phạm vi. Root S1 là D:\TLCN\derived\vnlp-yolo\ba4aff09677284e7da8725a40fec95570bc63d72a600c598865c285a59ccda43.

Snapshot ID S1: ba4aff09677284e7da8725a40fec95570bc63d72a600c598865c285a59ccda43. Digest audit legacy: 0a57be01b19bfccafb41389465cc755bda8a693031043e9155e1e6951070875d. Hai digest khác nhau do tuần tự hóa: audit-tab-lines-utf8/1 so với canonical-json-utf8-nfc/1, không phải bằng chứng nguồn thay đổi.

Lượt tổng hợp này nối 37.301/37.301 dòng inventory với S1 và 37.297/37.297 dòng metrics với S1/inventory bằng relative_path + sha256: 0 thiếu path, 0 hash lệch, không path trùng; tập path metrics bằng tập ảnh inventory. SHA của inventory.csv và source_files.csv khớp giá trị khóa trong source_snapshot.json; canonical manifest hash khớp snapshot ID và toàn bộ record khớp CSV theo kiểu dữ liệu. Đây là xác minh metadata/artifact, không phải đọc lại mọi byte ảnh nguồn hiện tại.

[E01] Tóm tắt audit. 00_audit_summary.md: phạm vi, tổng nguồn, parse, geometry và phát hiện chính.

[E02] Phương pháp. 01_methodology.md: grayscale, robust z, ngưỡng, thiết kế mẫu, seed; kiểm code chỉ đọc ở [E17].

[E03] Inventory và integrity. 02_inventory_and_integrity.md: non-image, decode, độ phân giải và danh sách.

[E04] Chất lượng ảnh. 05_image_quality.md: thống kê toàn tập/theo nguồn và cờ; đối chiếu với CSV [E11].

[E05] Đa dạng và quan sát mẫu. 06_diversity_and_manual_review.md: 320 mẫu, contact sheet, bối cảnh; diễn giải cùng giới hạn code [E17].

[E06] Quyết định lịch sử. 07_final_decision.md: READY WITH CLEANUP và đề xuất lịch sử; không tái khẳng định readiness của mô hình.

[E07] Xem lại ngày 03/10/2026. C:\Users\PC\OneDrive\Documents\ChatGPT\TLCN-KLTN\docs\vnlp_original_quality_review_2026-10-03.md: 6 mẫu Q01–Q06, Codex AI-assisted, không human signoff.

[E08] Inventory CSV. inventory.csv: relative_path, top_folder, extension, is_image_extension, decode_ok, detected_format, width, height, short_side, long_side, sha256.

[E09] Delivery gate lịch sử. delivery_gate_results.json: passed; ran_at; source_unchanged; image_count_consistent và các check báo cáo. PASS lúc audit không phải lượt kiểm hiện tại.

[E10] Snapshot S1. source_files.csv: relative_path, sha256, size_bytes, mtime_ns, role. source_snapshot.json: canonical_manifest, snapshot_id, audit_csv_sha256, source_files_csv_sha256. checks.json: gates G01–G03 PASS; sha256_passes=2; source_bytes=3.736.151.581, mỗi pass đọc cùng số byte. Đây là kết quả lịch sử S1.

[E11] Metrics CSV. image_quality_metrics.csv: relative_path, sha256; blur_score, mean_luminance, median_luminance, luminance_std, dark_pixel_ratio, bright_pixel_ratio; bbox_width_px_xyxy, bbox_height_px_xyxy, bbox_area_px_xyxy, bbox_area_ratio_xyxy; quality_flags, resolution_frequency, xyxy_valid, plate_pattern_ok, province_prefix, plate_normalized. Không xuất chuỗi cá nhân vào tài liệu.

[E12] Mẫu audit CSV. manual_review_results.csv: review_id, folder, selection_reasons, brightness_stratum, blur_stratum, bbox_stratum; plate_layout, lighting, backlit, tilted, blurred, occluded, bbox_correct, filename_plate_matches_if_readable, review_status, assessment_basis. Không có trường reviewer. 320 path nối được về metrics; CSV mẫu không có SHA riêng nên truy vết qua metrics/inventory.

[E13] Metadata audit. audit_metadata.json: scan_started/finished ngày 23/09/2026; root, source_file_count, decoded_image_count, source_manifest_sha256, thresholds, robust_statistics, manual_sampling_quantiles, counts. Tất cả scale robust dùng MAD.

[E14] Cách đọc số liệu. Thống kê CSV stdlib: với dãy tăng a, h=(n−1)p, j=floor(h), t=h−j, Q(p)=a[j]+t(a[ceil(h)]−a[j]). P5/P95 lấy p=0,05/0,95; median p=0,5. NumPy/Pandas audit dùng percentile/quantile tuyến tính tương ứng. Ratio lưu dạng 0–1; nhân 100 khi ghi %. Width và height luôn là phân bố riêng.

[E15] Đối chiếu metadata của báo cáo. C:\Users\PC\OneDrive\Documents\ChatGPT\TLCN-KLTN\docs\_vnlp_quality_work\collect_evidence.py và C:\Users\PC\OneDrive\Documents\ChatGPT\TLCN-KLTN\docs\_vnlp_quality_work\finalize_evidence.py; kết quả tại C:\Users\PC\OneDrive\Documents\ChatGPT\TLCN-KLTN\docs\_vnlp_quality_work\evidence.json. Chỉ đọc CSV/JSON và tổng hợp, không import pipeline. Đếm cờ bằng quality_flags; số 0 là đếm không có cờ đó, không chứng minh không có hiện tượng.

[E16] Mẫu và hình nguồn. Báo cáo bổ sung [E07] truy vết Q01–Q06 bằng SHA. Lượt tài liệu này xem 6 mẫu đó và 8 frame ứng viên (1 trùng Q05), tổng 13 frame nguồn duy nhất. H01–H05 chọn có chủ đích; H04/H05 thay mẫu cũ có người. 8 nguồn duy nhất được SHA kiểm trước đưa ví dụ; không rehash/decode toàn dataset. Các SHA hình bên dưới truy ngược inventory/S1, không công bố filename chứa biển số.

[E17] Kiểm phương pháp bằng source code. audit_vnlp.py: vòng scan tính grayscale/metrics; record_manual_review gán layout từ bbox aspect, vehicle theo folder, lighting/distance theo tầng, blur từ selection_reasons; chỉ định ID backlit, mismatch, ca xoay; các trường có biển/bbox/occlusion được gán. generate_reports.py tính quantile và diễn giải mẫu. Chỉ đọc source, không chạy các script này.

[E18] Bằng chứng nhãn. 03_annotation_quality.md và annotation_issues.csv: geometry, overlay 24 mẫu, các issue_type unusual_plate_pattern=41, huge_bbox_area_ratio=6, filename_plate_mismatch_visual=5. Counts là phát hiện nguồn lịch sử, không phải trạng thái lỗi dataset cuối.

[E19] Bằng chứng duplicate. 04_duplicates_and_leakage.md; exact_duplicate_groups.csv: group_id, label_conflict_within_group; near_duplicate_groups.csv: group_id và thành viên; repeated_plate_groups.csv. [E15] đếm exact 31/62 và near 343/745 từ CSV; chuỗi lặp từ plate_pattern_ok và plate_normalized trong metrics. Không xuất chuỗi biển số.

### Truy vết hình minh họa

H01: SHA-256 nguồn 9aa4938f7bec8f530eb88d846ddd2c7a0c6d87f37f1412542735e77136a01af6; file báo cáo vnlp_original_image_quality_figures/H01.jpg. Bản sao JPG nguyên byte ảnh nguồn; không chỉnh sửa.

H02: SHA-256 nguồn 93e7f7882c361e4d939b98a5b80d0c41b651eb0e9bb0d99b37496db9c430cc0f; file báo cáo vnlp_original_image_quality_figures/H02.jpg. Bản sao JPG nguyên byte ảnh nguồn; không chỉnh sửa.

H03: SHA-256 nguồn cb455f7c0285cf0fba5cc08fd56134685d2de842f4de15eb9fe93a695b1bfe53; file báo cáo vnlp_original_image_quality_figures/H03.png. Crop xyxy (215, 0, 390, 190), tọa độ phải/dưới exclusive; đầu ra 175×190 px; không đổi màu/độ sáng/độ nét.

H04: SHA-256 nguồn 83e97f8263b8d34f6647af9502aaacfb894d57d0efbd1b92bc42765b213e7de5; file báo cáo vnlp_original_image_quality_figures/H04.jpg. Bản sao JPG nguyên byte ảnh nguồn; không chỉnh sửa.

H05: SHA-256 nguồn 80698c1890e3c40fed56d497e1ea18edd6e82142e586c25c80ca65ca8ccc00c2; file báo cáo vnlp_original_image_quality_figures/H05.jpg. Bản sao JPG nguyên byte ảnh nguồn; không chỉnh sửa.

### Hash artifact và cách lựa chọn bằng chứng

inventory.csv SHA-256: aedcbb09e8c280cc834be2e9a75ff47ac47ff96b9d5030565b0f9c5aa1ae26ec.

S1/source_files.csv SHA-256: b2bcd353d37d79eab9b14b3a56a49bfa832fe41a4eeae3460785a09e32a3982b.

image_quality_metrics.csv SHA-256 tại lượt tổng hợp: 2de3f94abfd3d043abf3b7438a253c6ccc40a1920f0758263845f60aaf67146e.

manual_review_results.csv SHA-256 tại lượt tổng hợp: 79a2e02d7c91aa6573f1e4fab06c610b4259f229a55dfffbc6ed8c8fdbea88ad.

Các checkpoint số file/ảnh, tổng từng nguồn, decode, cờ tối/sáng/tương phản, rare resolution, bbox lớn và 25 mẫu nghi mờ đều khớp CSV. Các dãy percentile toàn tập khớp bảng audit khi làm tròn ở cùng độ chính xác; số liệu native bbox bổ sung được tính trực tiếp từ CSV.

Mâu thuẫn layout: [E05]/[E06] ghi one_row 127/127 một hàng, còn [E12] ghi 120 một hàng và 7 hai hàng. Số tổng CSV là 126 một hàng và 194 hai hàng; code [E17] gán layout từ aspect và folder. Báo cáo chọn số đếm CSV làm bằng chứng trường ghi nhận, giữ nhận xét tổng hợp như nguồn mâu thuẫn; chưa phán quyết layout của 7 mẫu.

Mâu thuẫn/giới hạn cơ sở quan sát: assessment_basis trong CSV nói quan sát toàn cảnh/crop, nhưng code gán nhiều trường bằng quy tắc; “nghi mờ nhẹ” phụ thuộc lý do lấy mẫu và lighting phụ thuộc tầng mean. Báo cáo không diễn giải những trường này thành đo thị giác độc lập. Reviewer lịch sử không được định danh; báo cáo bổ sung định danh Codex AI-assisted. Chưa có human signoff độc lập. Không có số liệu mAP, accuracy, CER hay kết quả train/test.

Giới hạn trạng thái hiện tại: audit và S1 có các check lịch sử riêng. Lượt này chỉ SHA kiểm các mẫu minh họa và đối chiếu metadata. Chưa xác minh toàn bộ nguồn hiện tại, toàn bộ semantic nhãn, crop readability hay trạng thái xử lý của dataset dẫn xuất cuối; ảnh khó và cờ chất lượng không được dùng làm tiêu chí loại tự động.
