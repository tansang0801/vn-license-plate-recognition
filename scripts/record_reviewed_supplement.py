"""Verify the filtered review export and record actual readiness and next steps."""
from pathlib import Path
from datetime import datetime
from collections import Counter
import hashlib, json, math, zipfile
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
ART=ROOT/'artifacts/hard-case-finalize-20261014-v001'
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

export=read(ART/'supplement-export-filtered.json');package=Path(export['directory'])
manifest=read(package/'manifest.json')['rows'];checks=read(package/'checksums.json')
assert len(manifest)==74 and export['partitions']=={'train':74,'validation':0,'holdout':0}
for relative,expected in checks.items():assert sha(package/relative)==expected
bbox_count=0;max_error=0.
for row in manifest:
    decision=row['decision'];assert decision['status']=='approved' and decision['partition']=='train'
    with Image.open(package/row['export_image']) as image:assert image.size==(row['width'],row['height'])
    lines=(package/row['export_label']).read_text().splitlines()
    assert len(lines)==len(decision['boxes'])
    for line,gt in zip(lines,decision['boxes']):
        items=line.split();assert len(items)==5 and items[0]=='0'
        x,y,w,h=map(float,items[1:]);assert all(math.isfinite(v) for v in (x,y,w,h)) and 0<w<=1 and 0<h<=1
        pixels=[(x-w/2)*row['width'],(y-h/2)*row['height'],(x+w/2)*row['width'],(y+h/2)*row['height']]
        max_error=max(max_error,max(abs(a-b) for a,b in zip(pixels,gt)));bbox_count+=1
assert max_error<1e-5
archive=Path(export['zip']);archive_sha=sha(archive)
assert archive.with_suffix('.zip.sha256').read_text().split()[0]==archive_sha
with zipfile.ZipFile(archive) as zipped:
    assert zipped.testzip() is None
    for relative,expected in checks.items():assert hashlib.sha256(zipped.read(relative)).hexdigest()==expected
screen=read(ART/'overlap-screen.json');withheld=read(ART/'eval-duplicates-withheld.json')
excluded_ids={r['id'] for r in withheld};assert not excluded_ids & {r['image_id'] for r in manifest}
snapshot=read(ART/'state-final.json');assert snapshot['counts']['approved']==74 and snapshot['counts']['excluded']==34
box_models={task:sha(Path('D:/app/models')/task/'best.pt') for task in ('detection','ocr')}
assert box_models['detection']=='0ddd9fb2d951204ba73bc02fea7c754c7815e82a2db6c89dc93b42c295f5acc3'
receipt={'at':datetime.now().astimezone().isoformat(),'images':74,'bbox_count':bbox_count,'train_additions':74,
         'background_images':0,'existing_user_excluded':17,'temporarily_missing_bbox':16,'exact_old_test_duplicates_withheld':1,
         'review_counts':snapshot['counts'],'package':str(package),'zip':str(archive),'zip_sha256':archive_sha,
         'full_export_file_hash_check':'PASS','zip_readback':'PASS','yolo_round_trip_max_error_px':max_error,
         'overlap_screen':read(ART/'overlap-summary.json'),'current_model_hashes':box_models,
         'old_dataset_membership_modified':False,'training_run_started':False,'training_ready':False,
         'next':'Merged derivative with old train/validation, full pixel and scene grouping check, Colab fine-tune notebook from current best.pt; no train from supplement alone.',
         'test_exposure_note':'One old sealed test image had already been used in app diagnostics and human labeling before membership was discovered. It is excluded from new train. No sealed test image/label file was opened in this audit; metadata only. Do not claim entire old test is pristine from visual exposure.'}
(ART/'delivery.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
doc=f'''# Gói Detection bổ sung đã duyệt — 14/10/2026

Theo yêu cầu người dùng đã kiểm xong: lưu1draft có4bbox sangapproved/train, giữtọađộ; sau lựa chọn “Tạm để riêng, dùng phần đã duyệt”, giữ16ảnh khôngbbox ngoài gói này.17ảnh người dùng đã loại vẫn giữ quyết định. Mọi ảnh nguồn/bbox cũ vẫn có trong corpus vàhistory để truyvết, không xóa hoặc biến ảnh thiếu bbox thànhbackground.

Kiểm metadata phát hiện ảnhxe tải `1b24544f79fc3f7b292a74a21a3cd0483c233287ea5d9f4298e17a0ba832b0a3.jpg` trùngbyte vớitestVNLPcũ. Đã giữbboxhumanđãduyệt, đặt ngoài trainbổsung vàkhôngsửatestsealed. Gói75ảnhtrướcscreen đượcgiữlàm hồsơcó cảnhbáoNOT_FOR_TRAINING; chỉ dùng gói74ảnhlọc sau dướiđây.

| Nội dung | Số lượng |
|---|---:|
| Ảnh bổ sung đã duyệt, train |74|
| Bbox plate đã duyệt |{bbox_count}|
| Ảnh nền labelrỗng |0|
| Người dùng không sử dụng |17|
| Tạm giữ ngoài do chưa bbox |16|
| Trùngtestcũ, giữ ngoài train |1|

[Gói ZIP74ảnh]({archive.as_posix()}) · [SHA256]({archive.with_suffix('.zip.sha256').as_posix()}) · [Manifest]({(package/'manifest.json').as_posix()}).

SHA256 ZIP: `{archive_sha}`.

Đã kiểm mọi fileexport/checksum, decodekíchthước, normalizedYOLO/roundtrip(maxerror{max_error:.8f}px), ZIPđọc lại vàkhôngcóIDtrùngtesttronggói74. Chỉcóclass0plate, giữtọađộđượcduyệt; không tựsửabbox hoặcnhãnđãloại. Hai modelgiữhash.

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
'''
(ROOT/'docs/goi-detection-bo-sung-da-duyet-2026-10-14.md').write_text(doc,encoding='utf-8')
entry=f"\n## {receipt['at']} — HARD-CASE-FINALIZE-20261014-001\n\nTheo userauthđãcheck vàtạmđểriêng: save1draft4bbox train; giữ16thiếubbox ngoài; giữ17excluded. Screenhashbound37.387oldmetadata/3trainfixture,75reviewed; phát hiện1exactoldtestduplicate,khôngtrainảnhnày. Kếtquả74ảnh/{bbox_count}bbox/0negative; app74approved34excluded. Exportfullhash/YOLOroundtrip/ZIPreadbackPASS,sha{archive_sha}. Gói75prereviewmarkedNOT_FOR_TRAINING; gói74={archive}. Chưa fullpixel/sceneaudit/mergeddataset/notebookfine-tune/train. Testimage nàyđãdùngapptrướckhibiếtmembership,ghi exposureledger; lượtaudit0readsealedtestpayload/0forward/0train. Báocáo docs/goi-detection-bo-sung-da-duyet-2026-10-14.md; receipt {ART/'delivery.json'}.\n"
for journal in (ROOT/'docs/nhat-ky-thuc-nghiem-colab.md',Path('D:/app/docs/nhat-ky-chay-app.md')):
    with journal.open('a',encoding='utf-8') as stream:stream.write(entry)
print(json.dumps({'images':74,'boxes':bbox_count,'zip':str(archive),'round_trip_error_px':max_error,'training_ready':False},ensure_ascii=False))
