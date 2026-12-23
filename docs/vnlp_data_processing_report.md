# Báo cáo quy trình xử lý bộ dữ liệu biển số VNLP cho bài toán phát hiện biển số

**Kính gửi thầy hướng dẫn**  
**Thời điểm tổng hợp:** 30/09/2026  
**Phạm vi:** kiểm định dữ liệu, tạo tập YOLO một lớp và chia tập; chưa huấn luyện hoặc đánh giá mô hình.

## 1. Mục tiêu và dữ liệu đầu vào

Quy trình tạo bộ dữ liệu cho bài toán **phát hiện vị trí biển số**, với duy nhất lớp `plate` mang mã `0`. Nhãn cần cho giai đoạn này là khung bao biển số; chuỗi ký tự trên biển được giữ làm metadata để rà soát và chống rò rỉ giữa các tập, chưa được xem là nhãn OCR đã xác minh toàn bộ. Toàn bộ xử lý diễn ra trong thư mục dẫn xuất; nguồn `D:\TLCN\detection` được giữ chỉ đọc.

Audit ban đầu kiểm kê **37.301 tệp**, gồm **37.297 ảnh JPG** và 4 tệp không phải ảnh. Mọi ảnh đều giải mã được. Tên ảnh có tám trường và bốn tọa độ cuối được xác định là `x1,y1,x2,y2`: cách hiểu này hợp lệ cho 37.297/37.297 ảnh, đồng thời được kiểm tra bằng ảnh phủ khung. Ba nhóm nguồn có lần lượt 19.086 ảnh `one_row`, 12.618 ảnh `two_rows` và 5.593 ảnh `two_rows_label_xe_may`. Đây là tên thư mục nguồn, không mặc nhiên là nhãn bố cục đã được xác minh cho từng ảnh. [A0]

Audit tự động phát hiện **31 nhóm/62 tệp trùng byte**, **343 nhóm ứng viên gần trùng** theo tiêu chí kết hợp pHash và chuỗi biển số, cùng hiện tượng chuỗi biển số lặp nhiều lần. Cả 31 nhóm trùng byte có metadata biển số hoặc bbox không thống nhất, nên không thể chọn nhãn bằng tên tệp một cách máy móc. Trong **mẫu xem trực tiếp 320 ảnh**, có 5 tên ảnh không khớp chuỗi đọc được; đây là kết quả trên mẫu phân tầng ưu tiên rủi ro, **không phải tỷ lệ lỗi của toàn bộ 37.297 ảnh**. [A0, A1]

## 2. Quy trình và kết quả theo giai đoạn

```text
Nguồn VNLP chỉ đọc → S1 khóa snapshot → S2 lập manifest → S3 phân xử
                    → S4 chuẩn hóa → S5 lập nhóm chống leakage
                    → S6 xuất ảnh và nhãn YOLO → S7 kiểm định độc lập
                    → S8 khóa protocol và phê duyệt → chia train/validation/test
```

| Giai đoạn | Đầu vào, xử lý và đầu ra | Kiểm tra và kết quả thực tế |
|---|---|---|
| **S1** | Kiểm kê lại tệp nguồn, băm SHA-256, tạo snapshot và danh sách tệp. | 37.301 tệp, 37.297 ảnh; hai lượt đọc băm; G01–G03 **PASS**. [S1] |
| **S2** | Nối snapshot với audit để tạo manifest ảnh và sổ chênh lệch. | 37.297 `image_id` duy nhất; 36.385 ảnh tạm đủ điều kiện, 912 ảnh chờ review; G04–G05 **PASS**. Đây là trạng thái sơ bộ. [S2] |
| **S3** | Lập hàng đợi, áp dụng quyết định người rà soát và quy tắc văn bản trong metadata dẫn xuất. | 979 ảnh trong hàng đợi; 206 ảnh có quyết định riêng, 773 ảnh được chủ dữ liệu xác nhận đã xem theo nhóm. Bản áp dụng cho 37.258 ảnh đi tiếp, loại 39 ảnh khỏi detection. Bản closure ghi **140 ngoại lệ** bỏ yêu cầu người rà soát độc lập thứ hai theo chấp thuận của chủ dữ liệu; không ghi nhận như thể đã có lượt review độc lập. [S3] |
| **S4** | Chuẩn hóa metadata, xét cấu trúc chuỗi biển số, bbox và hướng ảnh; tạo manifest chuẩn hóa. | Từ 37.258 ảnh S3, giữ **37.229**, cách ly **29** để rà biển số; 39 ảnh bị loại từ S3. Không tạo ảnh xoay dẫn xuất; G09–G10 **PASS**. [S4] |
| **S5** | Lập đồ thị liên kết ảnh theo byte giống nhau, biển số giống nhau và biến thể gần trùng đã rà; xuất `group_id`. | 37.297 nút gồm cả ảnh bị loại/cách ly, **20.923 nhóm**; không có cạnh được giữ nào bị tách nhóm; G11–G12 **PASS**. [S5] |
| **S6** | Sao chép byte ảnh được chấp nhận, chuyển bbox sang nhãn YOLO và xuất manifest cặp ảnh/nhãn. | **37.229 ảnh và 37.229 nhãn**, class 0; không có bbox bị cách ly thêm hoặc tọa độ bị clip âm thầm. Sai số round-trip lớn nhất `2,004×10⁻⁷` pixel; G13–G16 **PASS**. Trạng thái ký duyệt overlay tại thời điểm S6 còn chờ. [S6] |
| **S7** | Validator độc lập băm lại, giải mã ảnh, đọc nhãn, kiểm lineage, bbox, nhóm và overlay. | **0 lỗi cứng**; kiểm đủ 37.229 ảnh/nhãn và 37.301 tệp nguồn; overlay được xác nhận; G17–G18 **PASS**. [S7] |
| **S8** | Đăng ký trước thiết kế benchmark, các lát cắt và điều kiện chọn phương án; ghi phê duyệt chia tập. | G19 phần kế hoạch hoàn tất, G20 **PASS**; chưa tạo split trong chính artifact S8 và **0 lượt train**. Tại thời điểm này runtime thực thi benchmark vẫn `NOT_READY`. [S8] |
| **Chia tập sau S8** | Gán **nguyên nhóm S5** vào train, validation, test theo seed đã khóa; niêm phong test và đóng gói train/validation. | **29.784 / 3.723 / 3.722 ảnh**; validator split **PASS**; không có `image_id`, nhóm hay nội dung byte trùng qua ranh giới tập. [SP] |

### Truy vết và quyết định nhãn

`image_id` là SHA-256 của chuỗi gồm dấu phân biệt `VNLP`, đường dẫn tương đối đã chuẩn hóa và SHA-256 byte ảnh, phân cách bằng byte NUL. Do đó hai tệp cùng byte nhưng ở hai đường dẫn vẫn có ID riêng; `content_id` giúp nhận ra nội dung trùng. Snapshot S1 băm manifest chuẩn hóa để cố định danh mục và trạng thái tệp nguồn. Mỗi giai đoạn lưu `checks.json`, manifest và mã băm đầu vào/đầu ra; phiên bản mới được tạo khi quyết định hoặc policy thay đổi, thay vì sửa âm thầm bản đã chốt. [S1, S2, S4, S5]

S3 phân biệt rõ tín hiệu tự động, quyết định review riêng và xác nhận theo nhóm của chủ dữ liệu. S4 chỉ chuẩn hóa ký tự theo quy tắc ghi trong provenance và bằng chứng review; chuỗi chỉ hợp lệ về **cấu trúc** không được gọi là đã xác minh bằng mắt. Ca không đủ chắc chắn được đưa vào quarantine kèm mã lý do, không xuất thành nhãn train. **29 ảnh quarantine và 39 ảnh reviewer loại** giải thích trọn **68 ảnh không xuất**: `37.297 − 68 = 37.229`. Các cờ chất lượng ảnh đơn lẻ không phải lệnh xóa tự động. [S3, S4, S6, S7]

## 3. Chuyển bbox sang định dạng YOLO và kiểm tra

Với ảnh rộng `W`, cao `H`, bbox nguồn `x1,y1,x2,y2` được kiểm tra thứ tự và giới hạn `0 ≤ x1 < x2 ≤ W`, `0 ≤ y1 < y2 ≤ H`. Một dòng nhãn YOLO có dạng `0 xc yc bw bh`, trong đó:

```text
xc = (x1 + x2) / (2W)       yc = (y1 + y2) / (2H)
bw = (x2 - x1) / W         bh = (y2 - y1) / H
```

Nhãn có 10 chữ số thập phân. Validator đổi ngược sang pixel và kiểm sai số **≤ 0,5 pixel**; kết quả thực đo thấp hơn nhiều. Với **21 nhãn chạm biên**, cách biểu diễn thập phân được làm tròn hướng vào trong để giữ `[0,1]`, không đổi bbox nguồn. Ảnh sao chép byte và kiểm SHA-256. [S6, S7]

## 4. Chia tập và kiểm soát rò rỉ

Chia ngẫu nhiên từng ảnh có thể đặt cùng byte, cùng biển số hoặc ảnh biến thể của cùng cảnh vào cả train và validation/test. S5 vì thế tạo liên kết `same_bytes` (bằng chứng nội dung), `same_plate` (chính sách gộp bảo thủ) và `near_variant` (cặp đã rà lại, khác byte, pHash gần và metadata phù hợp). Những cạnh được giữ được hợp thành **thành phần liên thông**: nếu A nối B và B nối C thì cả ba ở một nhóm dù A và C không nhất thiết giống nhau. Chuỗi biển số giống nhau **không chứng minh chắc chắn cùng xe**; đây là quy tắc phòng leakage, có thể gộp rộng. [S5]

Bản split sử dụng **20.893 nhóm có ít nhất một ảnh accepted**, nhưng giữ nguyên `group_id` của đồ thị S5 đầy đủ, kể cả cầu nối qua ảnh bị loại/cách ly. Mục tiêu 80/10/10 được thực hiện thành 29.784 ảnh train, 3.723 validation và 3.722 test. Validator ghi **0** giao cắt nhóm, `image_id` và nội dung ảnh exact; toàn bộ 436 cạnh `near_variant`, 31 cạnh `same_bytes` và 16.359 cạnh `same_plate` được giữ trong ranh giới nhóm. Mã băm payload của 37.229 ảnh và nhãn khớp S6. [SP]

Test được giữ trong holdout cục bộ có bản ghi niêm phong và nhật ký truy cập. Gói `benchmark_trainval.zip` cùng `data.yaml` chỉ chứa train/validation; kiểm tra gói ghi `test_ids_in_zip = 0`. Đây là kiểm soát quy trình, không phải tuyên bố dữ liệu test được mã hóa hay chủ dữ liệu không thể truy cập nguồn. Chỉ train/validation được dùng để chọn cấu hình benchmark; test dành cho đánh giá cuối. [SP]

## 5. Trạng thái sử dụng và bước tiếp theo

Bộ dữ liệu đã có nhãn detection và split được kiểm tra, phù hợp làm **pilot hoặc fine-tune bước đầu**. Chưa có kết quả huấn luyện, mAP, recall hay đánh giá test. S8 đã khóa cách so sánh resize/letterbox và các lát cắt, nhưng adapter loader/evaluator, fixture hình học và xác nhận runtime cần hoàn tất trước benchmark. Việc chia tập và niêm phong test đã hoàn thành ở bước sau S8; điều đó không đồng nghĩa benchmark đã chạy. [S8, SP]

Giới hạn chính là nguồn ảnh thiên về bối cảnh đăng kiểm. Trong **37.256 chuỗi hợp lệ theo kiểm tra cấu trúc của audit**, tiền tố `36` có **27.659 chuỗi (74,24%)**; tỷ trọng này phản ánh sự lệch phân bố trong dữ liệu, không tự nó xác minh nơi chụp hoặc đăng ký từng xe. Mẫu quan sát không cung cấp bằng chứng đủ về cảnh đêm, đường phố hay thời tiết khó. Phần lớn metadata biển số sau S4 là `structure_valid_unverified`, tức hợp lệ về dạng nhưng chưa được đối chiếu ký tự trên từng ảnh; S3 còn có ngoại lệ quy trình review đã được chủ dữ liệu chấp thuận. Vì vậy, split sạch giúp đánh giá nội bộ đáng tin hơn nhưng **chưa chứng minh khả năng khái quát hóa cho mọi bối cảnh biển số Việt Nam**. [A0, A1, S3, S4]

Công việc tiếp theo là hoàn tất adapter và các bài kiểm tra hình học/màu trên runtime, đo khả thi trong ngân sách đã duyệt, rồi benchmark theo protocol đã đăng ký trên **train/validation**. Sau khi chọn cấu hình bằng validation, mới sử dụng test niêm phong cho lần đánh giá cuối; mọi thay đổi membership hoặc policy cần phiên bản protocol mới và ghi rõ lý do. [S8, SP]

## Phụ lục A. Nguồn bằng chứng và cách đối chiếu

Các ký hiệu sau trỏ tới artifact bất biến. Gốc dẫn xuất là `D:\TLCN\derived\vnlp-yolo\`; đặt `ID = ba4aff09677284e7da8725a40fec95570bc63d72a600c598865c285a59ccda43`. Mọi đường dẫn `ID-s...` bên dưới nằm dưới gốc này. Đây là đường dẫn lưu trữ nội bộ, không cần đưa vào phần trình bày chính.

| Ký hiệu | Artifact và trường/check xác nhận |
|---|---|
| **A0** | `D:\TLCN\detection\audit\_raw_report\00_audit_summary.md`: phạm vi 37.301/37.297, ba nhóm nguồn, bbox `xyxy`, exact/near, mẫu 320, prefix 36; `07_final_decision.md` và `08_thesis_ready_section.md`: giới hạn ngoại suy và kết luận pilot. |
| **A1** | Cùng thư mục audit: `04_duplicates_and_leakage.md`, `06_diversity_and_manual_review.md` và CSV review; phân biệt cờ tự động với ảnh được xem trực tiếp. |
| **S1** | `ID/checks.json`: `file_count`, `image_count`, `sha256_passes`, `canonical_manifest_sha256`, `gates`; `source_snapshot.json` và `source_files.csv`: danh mục được khóa. |
| **S2** | `ID-s2-v2/checks.json`: `image_rows`, `unique_image_ids`, `status_counts`, G04–G05; `images_manifest.csv`; công thức ID trong `scripts/vnlp_build_manifest.py`, hàm `image_id`. |
| **S3** | `ID-s3-applied-v3/checks.json`: `queue_images`, `decision_rows`, `bulk_retained_queue_images`, `include_status_counts`; `ID-s3-closure-v1/checks.json`: `pending`, `second_review_rule_exceptions`, `closure_status`; `review_policy_exception.json`. |
| **S4** | `ID-s4-v4/checks.json`: `include_status_counts`, `plate_validation_status_counts`, `rotated_derivatives`, G09–G10; `normalized_metadata.csv`, `provenance.json`. |
| **S5** | `ID-s5-v3/checks.json`: `nodes`, `groups`, `edge_counts`, `retained_edges_split`, G11–G12; `graph_policy.json` mô tả các loại cạnh; `image_group_map.csv`, `leakage_edges.csv`. |
| **S6** | `ID-s6-v1/validation.json`: `exported_images`, `exported_labels`, `max_round_trip_error_pixels`, `precision_decimals`, `silent_clips`, `manual_overlay_signoff`; `checks.json`: G13–G16; `export_manifest.csv`, `provenance.json`. |
| **S7** | `ID-s7-v1/validation.json`: `hard_errors`, `counts`, `max_round_trip_error_pixels`, `overlay_attestation_status`, G17–G18; `checksum_manifest.csv`, `lineage.json`, `provenance.json`. |
| **S8** | `ID-s8-v7/checks.json`: `g19_plan`, `g19_execution_readiness`, G20, `split_created`, `training_runs`; `approval_record.json`, `benchmark/protocol.json`, `provenance.json`. |
| **SP** | `ID-split-v1/validation.json`: `images`, `groups`, `accepted_groups`, ba trường `cross_partition_*`, `retained_full_graph_edges_checked`, `test_ids_in_zip`, `test_sealed`, `training_runs`; `checks.json`, `master_split.csv`, `execution_protocol.json`, `holdout/seal.json`. |

**Đối chiếu phiên bản:** kế hoạch `10_preprocessing_plan.md` nêu gate và ngưỡng dự kiến; bảng trên dùng số **đã đo** trong `checks.json`/`validation.json`. `S6.manual_overlay_signoff = pending_manual_review` và `S7.overlay_attestation_status = approved` là hai thời điểm khác nhau. `S8.split_created = false` thuộc artifact khóa protocol, còn `SP.test_sealed = true` thuộc artifact chia tập sau đó. Audit nêu 343 **nhóm ứng viên** near duplicate, trong khi S5/SP đếm 436 **cạnh được giữ**; hai số khác đơn vị, không cộng hoặc thay thế nhau.

**Tái kiểm tra tối thiểu (PowerShell):** thay `$root` theo máy lưu artifact, sau đó đọc đúng phiên bản thay vì chạy lại preprocessing.

```powershell
$root = 'D:\TLCN\derived\vnlp-yolo'
$id = 'ba4aff09677284e7da8725a40fec95570bc63d72a600c598865c285a59ccda43'
Get-Content (Join-Path $root ($id + '-s7-v1\validation.json')) -Raw | ConvertFrom-Json
Get-Content (Join-Path $root ($id + '-split-v1\validation.json')) -Raw | ConvertFrom-Json
```
