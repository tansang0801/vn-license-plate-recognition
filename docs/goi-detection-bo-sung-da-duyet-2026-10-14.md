# Gói Detection bổ sung đã duyệt — 14/10/2026

Theo yêu cầu người dùng đã kiểm xong: lưu1draft có4bbox sangapproved/train, giữtọađộ; sau lựa chọn “Tạm để riêng, dùng phần đã duyệt”, giữ16ảnh khôngbbox ngoài gói này.17ảnh người dùng đã loại vẫn giữ quyết định. Mọi ảnh nguồn/bbox cũ vẫn có trong corpus vàhistory để truyvết, không xóa hoặc biến ảnh thiếu bbox thànhbackground.

Kiểm metadata phát hiện ảnhxe tải `1b24544f79fc3f7b292a74a21a3cd0483c233287ea5d9f4298e17a0ba832b0a3.jpg` trùngbyte vớitestVNLPcũ. Đã giữbboxhumanđãduyệt, đặt ngoài trainbổsung vàkhôngsửatestsealed. Gói75ảnhtrướcscreen đượcgiữlàm hồsơcó cảnhbáoNOT_FOR_TRAINING; chỉ dùng gói74ảnhlọc sau dướiđây.

| Nội dung | Số lượng |
|---|---:|
| Ảnh bổ sung đã duyệt, train |74|
| Bbox plate đã duyệt |304|
| Ảnh nền labelrỗng |0|
| Người dùng không sử dụng |17|
| Tạm giữ ngoài do chưa bbox |16|
| Trùngtestcũ, giữ ngoài train |1|

[Gói ZIP74ảnh](D:/TLCN/hard-cases/20261014-v001/exports/supplement-20261014-224825-e23a4c2b.zip) · [SHA256](D:/TLCN/hard-cases/20261014-v001/exports/supplement-20261014-224825-e23a4c2b.zip.sha256) · [Manifest](D:/TLCN/hard-cases/20261014-v001/exports/supplement-20261014-224825-e23a4c2b/manifest.json).

SHA256 ZIP: `7c4f21e6460d217c00a7d76142d639c2b5afc9de0674d3aa49f82060e4f6b183`.

Đã kiểm mọi fileexport/checksum, decodekíchthước, normalizedYOLO/roundtrip(maxerror0.00000026px), ZIPđọc lại vàkhôngcóIDtrùngtesttronggói74. Chỉcóclass0plate, giữtọađộđượcduyệt; không tựsửabbox hoặcnhãnđãloại. Hai modelgiữhash.

## Kiểm trùng và giới hạn

Sànglọc75ảnhvới37.387metadataảnh oldmerged(train/validation/test), dùngsource-byteSHA vàpHashkếthừa cv2AREA32/DCT8/medianexcludeDC, 4hướngảnhmới; replay3trainfixturesPASS.74ảnh candidate_new_train,1ảnhtrùngtestchắcchắn. NgưỡngpHash≤12vớieval và≤6vớitrain chỉlàcờreview, khôngchứngminhđộc lập cùngcảnh. Indexraw/cachedphash đượcràngbuộcSHA; testchỉđọcmetadata, khôngđọcfileảnh/nhãntesttronglượtaudit. Chưa fullpixel-index33.665train/val vàchưa chứngminh mọiảnh gầntrùng/cùngnguồnđượcgom đúng.

Mẫutestxe tải này trướcđó đãđược dùngthử trongapp vàgánnhãn bởi người dùngtrướckhipháthiệnmembership; khôngđượcgọi toàntestcũ làchưa từngđượcxem. Việcloạikhỏitrainkhôngxóalịch sửexposure; ghiđiểmtestcuối phảinêu giới hạnnày.

## Tiếp theo

1. Khóa snapshot74ảnh này. Gói chỉ là **train bổ sung**, không cóvalidation mới; khôngtrainriêng ZIPnày.
2. Đối chiếu decodedpixels/cácảnhcùngnguồn vớiolddata, kiểmthamkhảonhãn/cảnh rồi tạo derivative gộp **29.942traincũ + phần74ảnhđủđiềukiện**, giữ3.723validationcũ vàmọisplitcũ. Khôngchuyểnvalidation/test sangtrain, khôngghiđèdatasetsealed.
3. Tạo notebookColabA100 cho **run fine-tune mới**, khởi tạo từcheckpointaugmentationB `best.pt`, khôngresume runcũ. Giữinput640/augmentationđãkiểm; smoke/pilot trướcđể chọnbatch/LR/budget. Đây không phải trainchạytronglượt này.
4. So vớicheckpointcũ trêncùngvalidation, precision/recall/mAP50/mAP50–95 vàảnhthật độc lập cóGT. Nhóm74ảnhtrainnày không dùngđểkết luậnaccuracyngoài mẫu. Chọnconfidence trênvalidation, không theoảnhđãtrain.

74ảnhpositive cóbackgroundngoàibbox, nhưng0ảnhnegativeđượcduyệt: chưa cóthửnghiệm hard-negative-only. Cóthểbổsungcropnền khóđượcxácminh riêng trongvòngsau; khôngcoi16ảnhthiếu nhãn lànegative.

Hồsơ `artifacts/hard-case-finalize-20261014-v001/`: statebefore/after, từng thayđổi, overlap-screen/summary, exportreceipts vàdelivery. Nhật kýđượcappend; khôngcài/tải/train hoặcchạyforwardmodel tronglượt này.
