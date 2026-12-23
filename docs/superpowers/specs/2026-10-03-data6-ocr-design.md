# Thiết kế xử lý data6 cho nhận dạng ký tự biển số

Ngày: 03/10/2026. Hướng A được người dùng duyệt trong cuộc trò chuyện: phát hiện từng ký tự, sau đó ghép thành chuỗi biển số. Tài liệu này đặc tả xử lý dataset; không cho phép chạy train hoặc sửa nguồn.

## 1. Mục tiêu và phạm vi

Tạo dataset dẫn xuất cho phát hiện ký tự từ crop biển số, kèm chuỗi ground truth và thứ tự đọc có bằng chứng. Đầu ra có thể nối sau detector vùng biển VNLP. Dataset được nghiệm thu theo nhãn, provenance và grouping, không được gọi là có chất lượng OCR tốt khi chưa đánh giá mô hình.

Nguồn chỉ đọc: `D:\Plate-Data\data6`. Audit chỉ đọc: `D:\Plate-Data\audit\_raw\_report`. Dự án code: `C:\Users\PC\OneDrive\Documents\ChatGPT\TLCN-KLTN`. Output đề xuất: `D:\Plate-Data-derived\data6-ocr`; phải xác nhận đường dẫn trước lượt xử lý đầy đủ. Mỗi giai đoạn ghi version mới; không sửa artifact giai đoạn trước.

Không gộp data1–data5 vào tập OCR; dùng bằng chứng liên nguồn khi nó liên quan grouping. Không remap toàn bộ ký tự về lớp `plate`. Không tạo train/val/test hoặc chạy model trong tác vụ lập kế hoạch này.

## 2. Baseline và giới hạn bằng chứng

Các số dưới đây được kiểm từ CSV audit ngày lập thiết kế; đây là baseline cần xác minh lại ở P1, không phải kết quả preprocessing OCR.

| Nội dung | Giá trị | Bằng chứng |
|---|---:|---|
| Ảnh data6 | 2.282 | `inventory.csv`: source=data6, decode_status=valid_image |
| File nhãn | 2.282 | `existing_label_source_summary.csv`: source=data6, label_files |
| Annotation bbox ký tự | 19.485 | Cùng bảng: annotations/detection_lines |
| ID lớp quan sát được | 32 | Cùng bảng: class_ids |
| Split cũ train/val/test | 1.598 / 456 / 228 | `inventory.csv`: old_split |
| 760×560 / 780×165 | 1.778 / 504 ảnh | `inventory.csv`: width,height |
| Exact member data6 trong audit | 0 | `exact_duplicate_groups.csv`: source=data6 |
| Near edge đã giữ liên quan data6 | 0 | `near_duplicate_edges.csv`: lọc hai đầu data6 |
| pHash candidate liên quan data6 | 11.573 cặp | `phash_candidate_pairs.csv`: source_a/source_b=data6 |
| Class ID 18 | 2 annotation | `existing_label_source_summary.csv`: class_counts |
| ID không quan sát trong khoảng 0–35 | 19,24,26,32 | Cùng bảng |

Audit toàn Plate-Data có số lượng duplicate lớn hơn; không gán các số toàn nguồn đó cho data6. Không có near edge được giữ không chứng minh không có biến thể. 24 mẫu data6 trong audit được AI xem là crop; chưa có human signoff và không đại diện cho 2.282 ảnh. Không suy loại xe từ tên file hay layout.

Không có YAML xác nhận class ID→ký tự và chưa có tài liệu provenance/license tương đương các nguồn khác. Các điều kiện đó được ghi trong ledger, không tự bịa mapping hoặc quyền sử dụng.

## 3. Lựa chọn kiến trúc

Hướng chính: giữ bbox ký tự, xác minh class mapping, xuất detector ký tự và nhãn thứ tự đọc. Bộ ghép chuỗi sau này dùng row_index và reading_index đã review, không lấy thứ tự dòng TXT làm thứ tự đọc.

Hướng OCR đọc cả chuỗi không nằm trong triển khai này. Tuy vậy transcript được xác minh khi review sẽ được lưu để đánh giá chuỗi và có thể chuyển định dạng ở tác vụ sau. Không chọn kiến trúc/weights OCR hoặc ngưỡng chất lượng mô hình tại bước xử lý dữ liệu.

## 4. Contract định danh và serialization

- Relative path: POSIX, Unicode NFC, tương đối với root data6; từ chối absolute path, drive, `..`, NUL, escape, NFC/casefold collision và reparse/link ở mọi thành phần path.
- `crop_id = SHA256(UTF8("DATA6-OCR\0" + relative_image_path_NFC + "\0" + image_sha256))`, đủ 64 hex. Cùng byte nhưng khác path vẫn là crop khác. Không suy ID từ tên biển số.
- Source annotation ID: SHA256 canonical JSON của `["data6-source-annotation/1",crop_id,label_sha256,line_number]`, line_number bắt đầu 1 theo nguồn bất biến. Sửa giữ source_annotation_id; annotation bổ sung có ID từ `["data6-added-annotation/1",crop_id,decision_id,annotation_key]`, annotation_key duy nhất trong quyết định đã ký.
- Canonical JSON: UTF-8, ensure_ascii=False, sort_keys=True, separators=(",",":"), allow_nan=False; digest không gồm newline. Artifact JSON có thể thêm đúng một LF và lưu hash byte của file riêng.
- CSV: UTF-8 không BOM khi xuất, LF, header cố định, QUOTE_MINIMAL. Đọc audit cho phép BOM; boolean chỉ nhận tập giá trị khai báo, không dùng bool("False"). Records source sort theo relative_path; crop sort theo crop_id; annotation theo crop_id, annotation_id; edge chuẩn hóa endpoint min/max rồi sort theo type,endpoints,evidence digest.
- `snapshot_id` là digest canonical JSON của schema và sorted source records. Records gồm relative_path, role=image/label, size_bytes,mtime_ns,sha256. Baseline audit hash lưu riêng, không yêu cầu digest mới bằng digest audit.
- Group ID: SHA256 canonical JSON `["data6-group/1",graph_policy_version,sorted(crop_ids)]`. Hash đầy đủ; biến đổi policy thay đổi ID group.

## 5. Schema tối thiểu

Các list/object trong CSV được ghi canonical JSON, không ghép bằng dấu phân cách có thể xuất hiện trong dữ liệu.

| Artifact | Trường bắt buộc |
|---|---|
| source_files.csv | relative_path,role,size_bytes,mtime_ns,sha256 |
| crops_manifest.csv | crop_id,image_relative_path,label_relative_path,image_sha256,label_sha256,width,height,old_split,snapshot_id,review_status |
| source_annotations.csv | annotation_id,crop_id,line_number,raw_class_id,raw_line,raw_yolo_xywh,raw_bbox_xyxy,parse_status,reason_codes |
| character_schema.json | schema_version,status,class_map (ID,character,supported),evidence_refs,reviewer,timestamp_utc,decision_id |
| review_queue.csv | crop_id,reason_codes,evidence_refs,priority |
| review_decisions.csv | decision_id,crop_id,status,approved_annotations,transcript,layout,reading_order,reason_codes,evidence_refs,reviewer,timestamp_utc,second_review_ref |
| adjudicated_crops.csv | crop_id,include_status,decision_id,transcript,layout,quality_status,quality_reason_codes,reason_codes |
| approved_annotations.csv | annotation_id,source_annotation_id,crop_id,class_id,character,bbox_xyxy,row_index,reading_index,decision_id |
| leakage_edges.csv | crop_id_a,crop_id_b,type,status,union,confidence,reason,evidence_refs,graph_policy_version |
| image_group_map.csv | crop_id,group_id,include_status |
| export_manifest.csv | crop_id,group_id,image,label,image_sha256,label_sha256,width,height,decision_id,transcript_ref |
| quarantine_manifest.csv | crop_id,include_status,reason_codes,decision_id,evidence_refs |
| split_manifest.csv | crop_id,group_id,split,image_sha256,label_sha256,split_policy_version |

`include_status`: accepted,quarantined,rejected. Review status: pending,approved,corrected_in_derived,uncertain,rejected. Không coi approved class mapping là approved mọi ảnh. Mọi stage có checks.json, provenance.json và run.jsonl; provenance lưu schema/policy/code/input/output hashes, lệnh, runtime và số lượt đọc byte.

## 6. Review và geometry

### Quality profiling bắt buộc trước acceptance

Quality profiling và visual review ở P2/P3 áp dụng trực tiếp lên ảnh nguồn data6 đã khóa SHA, trước khi export P5. Validator ảnh dẫn xuất P7 là kiểm bổ sung. Kiểm nguồn ngày 03/10/2026 và giới hạn quan sát được lưu tại `docs/data6_original_quality_review_2026-10-03.md`; không dùng báo cáo mẫu này để tự approved toàn bộ crop.

P2 tạo quality_profile.json, quality_review_queue.csv và bảng coverage bằng metadata đã khóa. Lọc image_quality_metrics.csv đúng data6; bảng này không chứa SHA nên nối qua file_id/path của inventory audit rồi đối chiếu SHA inventory với P1. Không dùng metrics cũ nếu snapshot không khớp. Không chạy lại audit toàn Plate-Data.

Profile phải hạch toán đủ crop, report min/P5/median/P95/max và missingness cho blur_score_normalized640, brightness_mean/brightness_std, dark_pixel_ratio/bright_pixel_ratio và kích thước ảnh. Với bbox ký tự hợp lệ, report kích thước pixel width/height/area ở frame hiện tại theo lớp; nhãn invalid vẫn vào ledger. Report class imbalance, lớp absent/hiếm và layout đã review; phân biệt annotation count với số crop chứa lớp. Không coi ảnh 760×560 là có đủ chi tiết gốc chỉ từ độ phân giải.

Cờ audit chỉ tạo reason cho queue: blur, tối/sáng, tương phản, glare/occlusion nghi ngờ; glare/occlusion thực tế cần xem ảnh. Metric cả crop không xác nhận từng ký tự đọc được. Không chọn ngưỡng mới để tự loại crop, không gán đủ chất lượng từ median blur và không ngoại suy tỷ lệ lỗi từ sample audit. Target size model chưa chốt thì không báo kích thước ký tự ở input model như kết quả thực tế.

P3 đánh giá trực quan độ rõ từng ký tự, mờ/phóng to, glare, che khuất, nghiêng và frame bị cắt cho mọi crop accepted. quality_status là readable,difficult_but_readable,unreadable hoặc uncertain; lý do phải có evidence và decision. Crop difficult_but_readable có nhãn xác minh có thể accepted và giữ làm quality slice; crop unreadable/uncertain quarantine theo quyết định. Không enhancement, sharpen hoặc loại ảnh chỉ vì một score. Profile tổng hợp trước/sau review và theo split ở P6.

O16 PASS khi quality profile đủ dữ liệu hoặc hạch toán rõ missingness, mọi crop accepted có quality decision/evidence phù hợp và số liệu quality/class/layout được report. O16 không chứng minh model generalization hoặc thay thế kết quả pilot/benchmark.

P2 xác minh mapping bằng tài liệu nguồn nếu có và crop/overlay đại diện mỗi ID quan sát được. Giả thuyết digits 0–9, letters 10–35 không phải mapping đã duyệt. Lớp không xuất hiện được ghi unsupported/absent, không tự thêm annotation hoặc coi là đã học.

P3 tạo overlay cho từng crop: annotation ID, class ID, nhãn theo mapping đã duyệt; transcript đề xuất và row/reading order chưa được ký ghi pending. Review toàn bộ crop muốn accepted; kiểm tất cả ký tự nhìn thấy, nhãn thiếu/thừa, dấu phân cách, layout và khả năng đọc. Một ký tự chưa rõ làm cả crop quarantine, tránh biến ký tự bị bỏ nhãn thành background.

Conflict 0/O,1/I hoặc bất đồng đọc/order cần reviewer thứ hai. Không có đồng thuận thì quarantine. Không áp regex để sửa ký tự; regex chỉ gắn cờ. AI có thể đề xuất nhưng không ghi reviewer là người hoặc giả chữ ký. Không blanket-approve ảnh chưa được xem.

Nguồn là YOLO bbox ký tự dạng số thực chuẩn hóa, không giả định bbox nguồn là tọa độ nguyên. Parse Decimal hữu hạn, đúng 5 trường mỗi dòng, class integer; yêu cầu 0<bw,bh≤1, 0≤xc,yc≤1 và mọi biên trong [0,1]. Bbox xyxy = ((xc-bw/2)W,(yc-bh/2)H,(xc+bw/2)W,(yc+bh/2)H). W,H nguyên dương. Nhãn vi phạm gate strict dù audit từng dùng tolerance 1e-5 vẫn phải ledger/review, không clip.

Giữ pixel frame nguồn. Không resize/upscale/stretch/rotate/EXIF transpose mặc định. Sửa bbox chỉ trên derived annotation có quyết định và overlay. Export thử precision=10; tăng nếu independent round-trip của bbox đã duyệt vượt 0,5 pixel. Chuỗi được ghép từ reading_order đã review; dấu phân cách không trở thành class mới khi chưa có policy.

P1 giữ cả raw_line không parse được với parse_status=invalid và reason; trường không đọc được để null có schema rõ. Lỗi nội dung annotation đưa crop vào review/quarantine, không xóa bằng chứng và không làm sai snapshot byte. O01/O02 chỉ nghiệm thu integrity/pairing; nhãn không hợp lệ chưa được accepted ở O04/O08.

## 7. Leakage và split

Mọi crop kể cả quarantine/rejected là node. Same_bytes luôn union. Cùng transcript đã xác minh có thể union bảo thủ khi graph policy được owner duyệt; trùng chuỗi không chứng minh cùng xe. Near/variant chỉ confirmed khi có review, hoặc union candidate theo điều kiện bảo thủ rõ trong policy; pHash đơn lẻ và token filename không chứng minh quan hệ. Rejected edge không union.

Tái sử dụng pHash candidates audit bằng path+SHA hai đầu; với endpoint thuộc data1–data5 giữ external ref riêng, không tạo crop OCR mới cho nguồn ngoài data6. Nếu external node nối nhiều crop data6 qua cạnh được giữ, phải bảo toàn tính bắc cầu bằng evidence-node nội bộ graph; external node không vào export. Không âm thầm bỏ endpoint để tạo false separation. Không tự đặt threshold pHash≤12 là near confirmed; audit giữ H<1 và các cặp khác là candidate.

Hai trường endpoint crop_id_a/crop_id_b cho phép `external:<evidence_id>` khi node nằm ngoài data6; evidence_id là hash canonical ref path+source SHA. Schema đánh dấu loại node và giới hạn rõ; image_group_map chỉ chứa crop_id data6.

Report component size, largest groups và bridge edges; không cắt group lớn. Candidate quan hệ chưa giải quyết phải được review hoặc dùng chính sách grouping bảo thủ được duyệt; chưa đủ evidence đánh giá thì BLOCKED, không ghi leakage-free tuyệt đối.

Split chỉ accepted crops nhưng dùng group trên toàn node. Split cũ chỉ provenance. Seed đề xuất 20260923 theo quy ước VNLP; ratio và tolerance phải owner duyệt trước chia. Thuật toán deterministic, assignment theo group; không bẻ group để đạt tỷ lệ hoặc phủ class. Báo số crop/class/layout từng tập và các lớp không thể đánh giá, không bịa ngưỡng số mẫu tối thiểu.

Kiểm exact content, crop_id và group_id không giao nhau giữa train/val/test; mọi edge retained cùng group. Nếu có bằng chứng cùng ảnh/cảnh với VNLP, nối quan hệ để tránh dùng train ở một nguồn và test ở nguồn khác trong đánh giá end-to-end. Nếu lineage crop↔VNLP không biết, ghi chưa kiểm chứng độc lập liên nguồn và chưa cho phép tuyên bố end-to-end generalization. Không quét toàn bộ VNLP chỉ để lập kế hoạch.

## 8. P1–P7 và gate

| Stage | Deliverable | Gate |
|---|---|---|
| P1 snapshot | source_files.csv,source_snapshot.json,crops_manifest.csv,source_annotations.csv | O01 nguồn khớp baseline; O02 pairing và path an toàn |
| P2 mapping/quality profile | character_schema.json,class_coverage.csv,mapping evidence,quality_profile.json,quality_review_queue.csv | O03 mọi ID được dùng có mapping được ký |
| P3 adjudicate | review package,decisions,approved_annotations,adjudicated_crops,quarantine,quality summary | O04 crop accepted có nhãn/order/transcript hợp lệ; O05 ambiguity/conflict được xử lý hoặc quarantine; O16 quality coverage và quyết định ảnh accepted có evidence |
| P4 graph | edges,groups,map,policy,component report | O06 mọi node đúng một group và retained edges không tách; O07 evidence/status/policy đầy đủ |
| P5 export | images,labels,manifests,overlay evidence | O08 geometry/class/round-trip; O09 copy SHA/pairing/accounting |
| P6 split | split_manifest,train/val/test manifests,seal | O10 owner approved split policy; O11 zero cross-split ID/group/exact content |
| P7 validate/protocol | independent validation,checks,protocol,approval_record | O12 rehash/decode mọi export; O13 nhãn/order/transcript consistent; O14 protocol/test seal; O15 manual approval đúng phạm vi |

PASS chỉ khi gate có evidence thực sự. FAIL là hard error đã phát hiện; BLOCKED là thiếu phê duyệt/evidence bắt buộc; NOT_RUN là chưa chạy. Quarantine hợp lệ là kết quả hạch toán, không đồng nghĩa fail mọi dataset.

## 9. Output safety và verification

Trước staging: output resolve ngoài nguồn/audit, kiểm reparse từng ancestor, target chưa tồn tại, disk space đủ cho byte copy và overlay dự tính. Dùng exclusive create; không overwrite/rmtree. Publish bằng rename cùng filesystem sau checks PASS, giữ báo cáo lỗi nếu fail. Không copy nhãn nguồn thành nhãn approved khi P3 chưa qua.

P1 stream SHA ảnh+nhãn đối chiếu inventory và kiểm stat trước/sau; cuối P1 đối chiếu listing và hash nguồn lần hai để gate source integrity có bằng chứng. Báo số passes và byte thực tế; không chạy lại audit ảnh. P3 chỉ mở crop để review với SHA khớp snapshot. P5 copy hash nguồn/bản sao. P7 chỉ decode/rehash output và lineage metadata; không quét toàn bộ nguồn ngoài scope.

Validator độc lập không gọi parser/chuyển bbox của exporter. Parse Decimal từ label output, reconstruct tọa độ và so approved bbox; class map và reading_order tạo transcript đúng decision. Định nghĩa rounding và cách không bỏ dấu phân cách bằng policy đã duyệt.

## 10. Quyết định và điều kiện chưa giải quyết

| ID | Trạng thái | Cách giải quyết và tác vụ bị chặn |
|---|---|---|
| D01 hướng ký tự+ghép chuỗi | approved | Người dùng đã duyệt hướng A |
| D02 ID→ký tự/loại dấu phân cách | pending_evidence_and_reviewer | P2 package theo class, xác nhận mapping trước P3 acceptance |
| D03 người review và xử lý bất đồng | pending_owner_decision | Package P2/P3 hoàn chỉnh trước hỏi reviewer; không giả signoff |
| D04 output root | proposed | Xác nhận trước full snapshot/copy; code/fixture có thể làm trước |
| D05 split ratio,tolerance,seed | pending_owner_decision | Trình phân bố group/class trước xin duyệt policy P6 |
| D06 provenance/license | pending_source_evidence | Truy tài liệu nguồn; ghi rõ phạm vi sử dụng được xác nhận |
| D07 runtime/budget/quality threshold | pending_future_experiment_decision | P7 lập draft, không train hoặc điền kết quả giả |
| D08 độc lập với VNLP | pending_lineage_verification | Kiểm evidence liên nguồn trước đánh giá end-to-end |

## 11. Giới hạn nghiệm thu

2.282 crop không tự chứng minh đủ dữ liệu cho OCR tổng quát. Lớp hiếm/absent, blur/phóng to, thiếu camera/source metadata và liên nguồn chưa rõ phải được báo cáo. mAP ký tự cao không thay thế tỷ lệ đúng toàn biển. Dataset ready không đồng nghĩa model ready; pilot/train là tác vụ riêng sau phê duyệt.
