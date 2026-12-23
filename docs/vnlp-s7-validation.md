# S7 — validate-derived-dataset

Validator: `scripts/vnlp_validate_derived_dataset.py`. Tests: `tests/test_vnlp_validate_derived_dataset.py`.

Phạm vi cố định: snapshot `ba4aff09677284e7da8725a40fec95570bc63d72a600c598865c285a59ccda43`, S4 v4, S5 v3 và S6 v1 đã publish. S7 không sửa nguồn hoặc S1–S6, không split, augment, preregister benchmark hay train.

## Contract và kiểm chứng độc lập

- Rehash canonical snapshot S1, config, code và toàn bộ 37.301 file nguồn (37.297 ảnh); so inventory file set, source SHA, kích thước byte và image ID tính lại từ path/SHA.
- Rehash metadata, decision/evidence/attestation S3–S4, group map, graph policy, code và mọi input/output được tham chiếu trong chuỗi chính. S6 không có `config.json` riêng: effective config được tái dựng từ provenance và validation đã xác minh hash; S7 lưu digest của bộ tham số đó.
- Tính lại group ID và connected components từ retained edges; kiểm exact duplicate và eligible near pair không tách group. Decision của các duplicate được đối chiếu reviewer, thời điểm, bbox, trạng thái và waiver second-review đã được người dùng cho phép.
- Rehash từng ảnh và nhãn S6; kiểm file thiếu/thừa, path escape, collision, symlink/reparse/hardlink; join image ID, group ID, SHA nguồn, frame, bbox và decision ID. Mọi excluded ID phải chỉ nằm trong quarantine accounting và có reason.
- Pillow `Image.load()` decode toàn bộ ảnh, không EXIF transpose. Parser độc lập dùng Decimal, một dòng/năm trường/class 0, finite, positive size và cả bốn biên trong `[0,1]`; inverse bbox so S4 với sai số tối đa 0,5 pixel.
- Kiểm serialization chặt hơn round-trip: tâm phải nằm trong sai số làm tròn nửa đơn vị tại precision 10. Giảm size một đơn vị chỉ hợp lệ tại biên frame thật, khi đơn vị trước đó vượt biên và đơn vị hiện tại là mức giảm tối thiểu. Vì vậy dịch tâm hoặc clip nhỏ hơn 0,5 pixel vẫn bị chặn.
- Xác minh 39 file overlay, hash evidence/checks trong attestation, snapshot/version, reviewer statement, timestamp, scope; tự dựng lại 21 strata theo folder/status/review và danh sách mọi bbox/orientation correction từ S4. Attestation approved mới có thể hoàn tất signoff pending cũ; không sửa record cũ.

Không import bất kỳ module S1–S6 nào. Chỉ đọc code của các bước đó để đối chiếu SHA. Core runtime: Python 3.11.9, stdlib, Pillow sẵn có.

## Fixture

40 checks đã chạy với pytest, gồm đổi byte ảnh/nhãn, mất nhãn, file lạ, class sai, NaN/infinity, số mũ cực lớn, ngoài biên, round-trip lệch, thay đổi hình học dưới ngưỡng pixel, snapshot/policy/group sai, path escape, hardlink, duplicate chưa xử lý, thiếu overlay correction và attestation sai hash/scope/reviewer. Nhãn fixture được viết tay, không gọi converter.

Các reason tiêu biểu: `IMAGE_HASH_MISMATCH`, `LABEL_HASH_MISMATCH`, `MISSING_FILE`, `EXTRA_FILE`, `LABEL_CLASS`, `LABEL_NONFINITE`, `LABEL_RANGE`, `BBOX_ROUND_TRIP`, `EDGE_SERIALIZATION_MISMATCH`, `SNAPSHOT_MISMATCH`, `GRAPH_POLICY_MISMATCH`, `PATH_ESCAPE`, `DUPLICATE_UNRESOLVED`, `RETAINED_EDGE_SPLIT`, `OVERLAY_MANDATORY_MISSING`.

```powershell
$testDir = 'D:\TLCN\derived\vnlp-yolo\.s7-tests-' + [guid]::NewGuid().ToString('N')
py -3.11 -m pytest tests/test_vnlp_validate_derived_dataset.py -q -p no:cacheprovider --basetemp=$testDir
```

`--basetemp` dùng thư mục mới vì pytest temp mặc định trên máy này bị từ chối quyền truy cập. Không tái dùng thư mục artifact làm basetemp.

## Chạy lại

Chạy từ project hoặc dùng đường dẫn script đầy đủ dưới đây. Mỗi lần phải chọn version S7 chưa tồn tại; validator từ chối overwrite.

```powershell
py -3.11 'C:\Users\PC\OneDrive\Documents\ChatGPT\TLCN-KLTN\scripts\vnlp_validate_derived_dataset.py' --s6 'D:\TLCN\derived\vnlp-yolo\ba4aff09677284e7da8725a40fec95570bc63d72a600c598865c285a59ccda43-s6-v1' --output 'D:\TLCN\derived\vnlp-yolo\ba4aff09677284e7da8725a40fec95570bc63d72a600c598865c285a59ccda43-s7-v2'
```

Exit code 0 khi PASS, 1 khi kiểm định FAIL. Lỗi preflight như output đã tồn tại cũng trả nonzero, không chạm version cũ.

## Artifact và publish

S7 ghi `validation.json`, `checks.json`, `checksum_manifest.csv`, `lineage.json`, `overlay_review_summary.json`, `config.json`, `provenance.json`, `run.jsonl` và bản lưu code `validator_source.py` dùng cho kiểm toán. Lệnh chạy lại dùng script trong project vì lineage code của S1–S6 nằm cạnh script đó.

`candidate.json` chỉ xuất hiện khi zero hard error và G17–G18 đều PASS. Đây là **candidate tham chiếu S6 bất biến**, chứa dataset root và digest của export manifest, checksum manifest và validation; không tạo thêm bản copy ảnh. Checksum manifest ghi byte hash thực đo, expected hash, role, path và kích thước của nguồn, ảnh/nhãn dẫn xuất và lineage. Một file có thể có nhiều role do được nhiều provenance tham chiếu.

Staging được rename nguyên tử thành version mới khi báo cáo hoàn tất. Run FAIL vẫn giữ báo cáo nhưng không có candidate. Một lượt phát triển bị dừng để sửa fixture số mũ cực lớn đã được giữ trong staging riêng với `interruption.json`; đó không phải candidate.

Rollback bằng chọn candidate/version cũ. S7 PASS chưa phải phê duyệt split/train; S8 là tác vụ riêng.

## Review

Áp dụng ponytail full, python-patterns, python-testing và phần data contract/reproducibility của mle-workflow. Ponytail-review: **Lean already. Ship.** Không thêm dependency, service, framework hay parser dùng chung với exporter.

## Kết quả full run

Đã publish `D:\TLCN\derived\vnlp-yolo\ba4aff09677284e7da8725a40fec95570bc63d72a600c598865c285a59ccda43-s7-v1` ngày 2026-09-27, kết thúc lúc 15:24:31 UTC (22:24:31 giờ Việt Nam).

| Kiểm tra | Kết quả |
|---|---:|
| G17 / G18 | PASS / PASS |
| Hard errors; errors by reason | 0; `{}` |
| Ảnh S6 decode / rehash | 37.229 / 37.229 |
| Nhãn S6 rehash / validate | 37.229 / 37.229 |
| File nguồn rehash | 37.301, gồm 37.297 ảnh |
| Hạch toán | 37.229 exported + 29 quarantine + 39 rejected = 37.297 |
| Max round-trip error | 0,00000020040 pixel |
| Nhãn có làm tròn size tại biên đúng policy | 21 |
| Overlay | 39/39 approved; 21 strata; đủ 1 ca sửa bbox; không có ca xoay dẫn xuất |
| Exact groups / retained near edges | 31 / 436; không tách group |
| Group count | 20.923 |
| Checksum records | 112.519 |

Quarantine/rejection reason assignments: `S3_REVIEWER_REJECTED=39`, `PLATE_STRUCTURE_INVALID=24`, `UNKNOWN_PREFIX_WITHOUT_INDIVIDUAL_DECISION=6`, `OCR_OI_AMBIGUOUS=1`. Một ảnh có thể có nhiều reason, nên không cộng các assignment này để đếm ảnh.

Lineage SHA-256: `e16b62e4097b98e668effa6e8c2b51ac31d79219316798bcc659f83e3f77e358`.

Checksum manifest SHA-256: `12a3820f25b38720a16f0d28a3656f4ec6ad735ceb7625baa627edead1b9bf34`.

Khi bàn giao, đã rehash lại toàn bộ 9 artifact được liệt kê trong `checks.json`, xác nhận code hiện tại khớp code đã lưu và không thay đổi package đã publish. Full run khoảng 16 phút 27 giây trên máy này; đây là thời gian kiểm định thực tế, không phải benchmark training.
