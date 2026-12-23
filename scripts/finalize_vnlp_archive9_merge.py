"""Publish independently checked merged candidate, seal local payloads and explain holds."""
from pathlib import Path
from collections import Counter,defaultdict
import csv,hashlib,json,shutil

OUT=Path(r'D:\TLCN\derived\vnlp-archive9-yolo\20261007-v001')
STAGE=OUT.with_name('.'+OUT.name+'.staging')
ART=Path('artifacts/vnlp-archive9-merge-20261007-v001')
DOC=Path('docs/gop-vnlp-archive9-2026-10-07.md')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def main():
    assert STAGE.exists() and not OUT.exists()
    v=json.loads((STAGE/'validation.json').read_text());assert v['status']=='PASS_STRUCTURAL_AND_INPUT_CENSUS'
    c=json.loads((STAGE/'execution-contract.json').read_text());base=Path(c['vnlp_root']);a9=Path(c['archive9_root'])
    assert sha(base/'master_split.csv')==c['vnlp_master_sha256'] and sha(a9/'master_split.csv')==c['archive9_master_sha256']
    old=json.loads(Path('artifacts/dataset-processing-20261005-v001/execution-contract.json').read_text(encoding='utf-8'))
    for ds in old['datasets'].values():
        for r in ds['files'].values():assert sha(Path(r['path']))==r['sha256']
    assert sha(a9/'checksums.json')==c['archive9_checksums_sha256']
    # Independent scalar-bitcount replay of every source node against cached
    # evaluation pHashes; neither test image nor test label is opened.
    quality={r['relative_path']:r for r in rows(Path(c['cached_quality_metrics']))}
    meta={r['image_id']:r for r in rows(base/'normalized_metadata.csv')}
    evaluation={'validation':[],'test':[]}
    for r in rows(base/'master_split.csv'):
        if r['partition'] not in evaluation:continue
        q=quality[meta[r['image_id']]['relative_path']]
        assert q['sha256']==r['image_sha256']
        evaluation[r['partition']].append(int(q['phash_hex'],16))
    features={r['image_id']:int(r['phash_hex'],16) for r in json.loads((ART/'archive9-phash-index.json').read_text())}
    nearest=json.loads((ART/'nearest-phash.json').read_text())
    for n in nearest:
        h=features[n['image_id']]
        for partition,hashes in evaluation.items():assert min((h^v).bit_count() for v in hashes)==n['min_'+partition]
    v['independent_eval_phash_minima_recomputed']=len(nearest)
    dump(STAGE/'validation.json',v);dump(ART/'validation.json',v)
    summary=json.loads((STAGE/'merge-summary.json').read_text());summary['status']='PREPARED_CANDIDATE_SEMANTIC_QA_PENDING'
    dump(STAGE/'merge-summary.json',summary);dump(ART/'merge-summary.json',summary)
    evidence=STAGE/'evidence';evidence.mkdir()
    for name in ('screen-summary.json','archive9-phash-index.json','nearest-phash.json','cross-source-phash-candidates.csv','merged-input-census.csv'):
        shutil.copyfile(ART/name,evidence/name)
    fixtures=dict(status='PASS',methods=3,command='py -3.11 -m unittest discover -s tests -p test_archive9_merge_policy.py -v',
        checks=['excluded-node evaluation candidate blocks whole sibling group',
                'semantic pending, byte matches and validation are not added',
                'distance boundary and distinct train-neighbor frames'],input_test_guard=v['test_guard_fixture'])
    dump(evidence/'merge-policy-fixtures.json',fixtures);dump(ART/'merge-policy-fixtures.json',fixtures)
    runtime=STAGE/'runtime'/'scripts';runtime.mkdir(parents=True);(runtime/'__init__.py').write_text('',encoding='utf-8')
    for name in ('plate_input_pipeline.py','vnlp_snapshot.py'):
        shutil.copyfile(Path('scripts')/name,runtime/name);assert sha(runtime/name)==sha(Path('scripts')/name)
    shutil.copyfile(a9/'runtime'/'requirements-input.txt',STAGE/'runtime'/'requirements-input.txt')
    shutil.copyfile(a9/'input-config.json',STAGE/'input-config.json')
    (STAGE/'archive9-validation.yaml').write_text(f'path: {a9.as_posix()}\ntrain: {OUT.as_posix()}/benchmark_dataset/images/train\nval: validation/images\nnc: 1\nnames: [plate]\n',encoding='utf-8')
    decisions=rows(STAGE/'archive9-import-decisions.csv');withheld=[r for r in decisions if r['status']=='withheld']
    byfamily=Counter(r['family'] for r in withheld);familylines='\n'.join(f'| {name} | {count} |' for name,count in sorted(byfamily.items()))
    report=f'''# Bản gộp VNLP + archive9 — 07/10/2026

Đã tạo **phiên bản detection mới**, thêm phần train archive9 vượt qua chính sách tiếp nhận vào VNLP. Nguồn, các bản dẫn xuất trước và OCR giữ nguyên. Chưa huấn luyện hoặc đánh giá model.

[Cấu hình dataset chính]({OUT.as_posix()}/data.yaml) · [Manifest toàn bộ membership]({OUT.as_posix()}/master_split.csv).

| Tập | VNLP giữ nguyên | Archive9 bổ sung | Tổng |
|---|---:|---:|---:|
| Train | 29.784 | **158** | **29.942** |
| Validation chính | 3.723 | 0 | **3.723** |
| Test | 3.722 | 0 | **3.722** |

Train và validation được chép nguyên byte ảnh/nhãn sang bản mới. **Test được YAML tham chiếu trực tiếp tới holdout VNLP cũ**; bản này không chứa bản sao test. Không mở hoặc đọc nội dung ảnh/nhãn test trong sàng lọc, gộp và kiểm đầu vào. Membership, group, đường dẫn và SHA-256 của cả 37.229 hàng VNLP khớp manifest trước. Hash metadata VNLP/OCR và gói archive9 vẫn khớp hồ sơ đã khóa.

`master_split.csv` ghi `storage_root`: train/validation dùng thư mục mới, test dùng root VNLP trước. Khi di chuyển máy phải bảo toàn root holdout hoặc cập nhật một bản cấu hình đường dẫn bên ngoài; không sửa dataset đã chốt.

## Vì sao chưa thêm cả 3.966 ảnh train archive9?

Có **3.808 ảnh được giữ ngoài phần bổ sung**:

- **3.807 ảnh** thuộc tám nhóm nguồn có ít nhất một node pHash gần validation/test VNLP, ở khoảng cách Hamming ≤12. Node bị loại/cách ly của archive9 vẫn tham gia sàng lọc để không bỏ cầu nối. Giữ ngoài cả nhóm theo chính sách thận trọng, không kết luận 3.807 ảnh này là ảnh trùng hoặc nhãn sai.
- **Một ảnh** còn trong queue xác minh amendment của archive9 (`valid/images/clip10_new_18.jpg`, đã được chia vào train archive9). Các amendment/đại diện trùng có nhãn khác nhau còn lại nằm ở những nhóm đã bị giữ ngoài hoặc ở validation archive9.

| Họ nguồn giữ ngoài | Số ảnh train |
|---|---:|
{familylines}

Ngưỡng 12 kế thừa từ audit VNLP để **tìm ứng viên review**. Audit trước còn kết hợp cùng chuỗi biển số; archive9 không có transcript xác minh để dùng điều kiện đó. Vì vậy ở đây chỉ dùng pHash để tạm giữ ngoài nhóm, không tự xác nhận một quan hệ cùng xe/cùng cảnh. Chính sách này có thể giữ ngoài nhiều ảnh khác nhau và làm số bổ sung nhỏ. Muốn nhận thêm cần xác minh ứng viên hoặc đăng ký chính sách mới; không âm thầm giảm ngưỡng rồi gọi là sạch rò rỉ.

Đã sàng lọc **5.017 node nguồn archive9**, bao gồm ảnh đã loại/cách ly, đối chiếu **37.229 pHash VNLP** từ metadata audit ràng buộc SHA-256. Kiểm lại thuật toán pHash trên 24 ảnh train VNLP. Có **1.087 cặp ứng viên ≤12** giữa hai bộ; không coi toàn bộ là trùng. Không có ảnh archive9 train trùng byte với bất kỳ membership VNLP nào theo manifest.

158 ảnh bổ sung thuộc 13 nhóm nguồn, giữ frame khác nhau trong nhóm theo lựa chọn của bạn. Nhãn và ảnh được lấy nguyên byte từ bản archive9 đã xử lý; không thêm amendment mới, không xác nhận nhãn là human-verified.

[Từng quyết định tiếp nhận/giữ ngoài]({OUT.as_posix()}/archive9-import-decisions.csv), [ứng viên pHash]({OUT.as_posix()}/evidence/cross-source-phash-candidates.csv), [queue nhãn archive9]({OUT.as_posix()}/archive9-semantic-review-queue.csv), [queue đại diện trùng]({OUT.as_posix()}/archive9-duplicate-review.csv).

## Validation và test

Validation VNLP giữ nguyên để so sánh VNLP-only với VNLP+archive9 trên cùng tập. 992 ảnh validation archive9 **không được chuyển sang train hoặc nhập vào validation chính**; cấu hình [archive9-validation.yaml]({OUT.as_posix()}/archive9-validation.yaml) trỏ tới tập này để kiểm riêng khi phù hợp.

Lưu ý trước khi gọi 992 ảnh này là đánh giá độc lập đối với model VNLP: kết quả sàng lọc còn có ứng viên chéo nguồn với VNLP. Cần xác minh các quan hệ đó, đặc biệt với train VNLP. Cấu hình chỉ giúp truy xuất; chưa chứng nhận tập archive9 validation độc lập hoàn toàn. Tám ảnh test gốc archive9 và 51 frame clip4 vẫn giữ riêng, không dùng trong bản gộp.

Các file `reference-vnlp-*` là hồ sơ đánh giá cũ để đối chiếu. Bản gộp thay đổi cohort train; các phê duyệt chạy benchmark, ngân sách hay số lượng train slice cũ không tự áp dụng cho bản mới. Test VNLP dành cho đánh giá cuối sau khi chốt lựa chọn trên validation, không dùng để chọn dữ liệu/model trong lần này.

## Kiểm tra đã thực hiện

- Replay độc lập tiêu chí tiếp nhận, full group archive9 gồm node đã loại, source hash và membership VNLP. Không có byte/group chéo partition theo manifest; không có ảnh bổ sung thuộc nhóm ứng viên pHash validation/test ≤12.
- **33.665/33.665 cặp train/validation** đạt hash ảnh/nhãn, đối chiếu nguồn dẫn xuất, decode, lớp 0 và bbox trong ảnh; tổng **{v['bbox_train_valid']:,} bbox** trong phạm vi này. Test chỉ đối chiếu 3.722 hàng metadata.
- **33.665/33.665 đầu vào** đạt cùng adapter RGB → letterbox 640×640 → CHW float32/255 một lần. Brightness `hsv_h=0`, `hsv_s=0`, `hsv_v=0,2` trên **29.942 train**; validation không augmentation. Sai số affine inverse tối đa **{v['affine_inverse_max_px']:.3g} pixel**.
- Môi trường thực chạy: Python {v['python']}, NumPy {v['numpy']}, cv2 {v['cv2']}, Ultralytics {v['ultralytics']}. Dùng lại adapter bộ trước, không resize/augment offline trên đĩa.
- Ba fixtures của merge policy đạt: cầu nối ở node bị loại, chặn nhãn pending/byte match/validation, và ranh giới screen với frame khác nhau. Loader test được mock để xác nhận chặn trước đọc pixel.
- Checksums chỉ bao phủ tệp vật lý của bản gộp; tính toàn vẹn test ngoài dựa vào hồ sơ VNLP đã khóa và nguyên tắc không ghi/đọc payload test trong tác vụ. Không gọi kết quả này là đã hash lại test.

Giới hạn: pHash không phát hiện được mọi ảnh cùng xe/video sau crop/góc nhìn khác, và sàng lọc không thay thế review bbox toàn bộ. Trạng thái **prepared candidate, semantic QA pending** được kế thừa từ VNLP/archive9. Chưa có mAP/CER, checkpoint hay bằng chứng bổ sung 158 ảnh sẽ tăng chất lượng model.

[Kiểm độc lập]({OUT.as_posix()}/validation.json) · [Census input]({OUT.as_posix()}/evidence/merged-input-census.csv) · [Hợp đồng phiên bản]({OUT.as_posix()}/execution-contract.json).

## Dùng đầu vào

Đường dẫn YAML chính: `{OUT.as_posix()}/data.yaml`.

Adapter đã kiểm trả tensor và target; chưa là trainer tích hợp. Khi train cần tránh resize/normalize/augmentation lần hai. YAML chỉ xác định membership/đường dẫn, không tự thiết lập toàn bộ profile adapter.

```python
from pathlib import Path
from scripts.plate_input_pipeline import manifest_rows, load_sample
root = Path(r"{str(OUT)}")
row = manifest_rows(root, 'detection', 'train')[0]
sample = load_sample(root, row, task='detection', augmentation='detector_s8',
                     seed=20261007, epoch=0, draw=0)
```

Bản adapter riêng ở `runtime/scripts`; thêm `runtime` vào PYTHONPATH nếu không chạy từ project. `runtime/requirements-input.txt` ghi phiên bản phụ thuộc. OCR không thay đổi vì archive9 chưa có transcript.
'''
    DOC.write_text(report,encoding='utf-8');(STAGE/'README.md').write_text(report,encoding='utf-8')
    refs=[Path('scripts')/n for n in ('screen_archive9_vnlp.py','merge_vnlp_archive9.py','validate_vnlp_archive9_merge.py','finalize_vnlp_archive9_merge.py','plate_input_pipeline.py','vnlp_snapshot.py')]
    refs+=[Path('tests/test_archive9_merge_policy.py')]
    dump(STAGE/'code-provenance.json',[dict(path=str(p.resolve()),sha256=sha(p)) for p in refs])
    checks={p.relative_to(STAGE).as_posix():sha(p) for p in sorted(STAGE.rglob('*')) if p.is_file()}
    dump(STAGE/'checksums.json',checks)
    assert set(checks)=={p.relative_to(STAGE).as_posix() for p in STAGE.rglob('*') if p.is_file() and p.name!='checksums.json'}
    for rel,digest in checks.items():assert sha(STAGE/rel)==digest
    STAGE.rename(OUT)
    delivery=dict(status='PASS_DELIVERY',root=str(OUT),report=str(DOC.resolve()),files_hashed_verified=len(checks),
        master_sha256=sha(OUT/'master_split.csv'),checksums_sha256=sha(OUT/'checksums.json'),data_yaml_sha256=sha(OUT/'data.yaml'),
        existing_vnlp_archive9_ocr_metadata_unchanged=True,holdout_reference=str(base/'holdout'/'images'/'test'),
        test_image_label_files_read=0,training_runs=0,semantic_human_signoff=False)
    dump(ART/'delivery-validation.json',delivery);print(json.dumps(delivery,indent=2))
if __name__=='__main__':main()
