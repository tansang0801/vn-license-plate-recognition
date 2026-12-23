"""Fresh final checks/docs; relies explicitly on prior full data and CPU model audit."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import contextlib
import io
import json
import shutil
import sys
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from verify_hardcase_finetune_notebook import static_check
sys.path.insert(0,str(ROOT/'notebooks'))
import colab_hardcase_finetune as pr

ART=ROOT/'artifacts/hardcase-finetune-20261016-v001'
SUP=Path('D:/TLCN/hard-cases/20261014-v001/exports/supplement-20261014-224825-e23a4c2b')
MERGED=Path('D:/TLCN/derived/vnlp-hardcases-yolo/20261016-v001')
NB=ROOT/'notebooks/train_yolo11n_hardcases_finetune.ipynb'
DEST=Path('D:/TLCN/notebook')


def main():
    with contextlib.redirect_stdout(io.StringIO()): nb,ns=static_check()
    rows,checks=pr.validate_supplement(SUP)  # Fresh extra checksum-file pin + all 74 payload hashes.
    assert len(rows)==74 and sum(len(r['decision']['boxes']) for r in rows)==304
    full=json.loads((ART/'verification.json').read_text(encoding='utf-8'))
    assert full['status']=='PASS' and full['input_audit']['pairs']==33739 and full['optimizer_steps']==0
    master=pr.base.read_rows(MERGED)
    assert len([r for r in master if r['partition']=='train'])==30016
    assert len([r for r in master if r['partition']=='validation'])==3723
    assert pr.sha256(MERGED/'master_split.csv')==full['merged_manifest_sha256']
    addition=[r for r in master if r['dataset']=='reviewed_hardcases']
    assert sorted(r['origin_image_id'] for r in addition)==sorted(r['image_id'] for r in rows)
    assert len(addition)==74 and all(r['partition']=='train' for r in addition)
    xml=ET.parse(ART/'pytest-04.xml').getroot()
    tests=sum(int(e.get('tests','0')) for e in xml.iter('testsuite'))
    failures=sum(int(e.get('failures','0'))+int(e.get('errors','0')) for e in xml.iter('testsuite'))
    assert tests==48 and failures==0
    flags=[dict(image_id='img_ace47905dc39f4de45f9364849fd6d25',name='tim-ten-chu-xe-qua-bien-so.jpg',
            observation='Reviewed GT box covers COOLRAY model-name panel; no Vietnamese registration plate is visible in that box.',
            source_decision_unchanged=True,action='Target-policy/label review before training; no automatic relabel/exclusion',
            original_sha256='0c9f6179ba0d5944f6d64752c134f63faa933ddf58cab3a7988a4659bc213e5d')]
    pr.json_write(ART/'label-content-review.json',flags)
    assert 'COOLRAY' in '\n'.join(c.source for c in nb.cells)
    pr.json_write(ART/'visual-review.json',dict(previews_viewed=['supplement-preview-00.png','supplement-preview-02.png'],
        original_viewed='img_ace47905dc39f4de45f9364849fd6d25',
        geometry_observation='Boxes follow the same image geometry; no source decision edited.',
        semantic_flags=flags,full_semantic_review=False))
    stamp=datetime.now(ZoneInfo('Asia/Ho_Chi_Minh')).isoformat()
    result=dict(status='PASS_FOR_NOTEBOOK_DELIVERY',at=stamp,notebook=str(NB),delivery=str(DEST/NB.name),
        notebook_sha256=pr.sha256(NB),notebook_cells=len(nb.cells),nbformat_ast_and_delivery_parity=True,
        final_helper_hashes=pr.source_hashes(),fresh_frozen_supplement_full_checksum=True,
        full_data_cpu_audit_report_sha256=pr.sha256(ART/'verification.json'),full_data_cpu_audit=full,
        final_refresh_note='Full data/CPU audit completed during authoring. Final edits added an extra checksum-file pin and notebook setup/content-review instructions; final static checks and complete supplement validation rerun here. No transform/model/label changes.',
        tests=tests,test_failures=failures,test_report='pytest-04.xml',
        test_iteration_notes=['pytest-01/02 failed due to incomplete fixture config/model field; fixed fixture. pytest-03:44 PASS; added extra guards/fixtures, pytest-04:48 PASS.'],
        train=30016,validation=3723,supplement_images=74,supplement_boxes=304,
        uniform_sampling=True,supplement_repeat=1,known_semantic_flags=flags,
        notebook_ready_for_preflight=True,requires_label_policy_review_before_train=True,
        A100_setup_smoke_pilot_probe_train_full_validation='NOT_RUN',
        local_train_calls=0,local_optimizer_steps=0,local_package_installs=0,local_downloads=0,test_payload_reads=0,
        parent_data_labels_splits_unchanged=True,supplement_source_decisions_unchanged=True,app_model_unchanged=True)
    pr.json_write(ART/'final-verification.json',result)
    # Copy docs without replacing the existing general README from prior deliveries.
    DEST.mkdir(exist_ok=True,parents=True)
    shutil.copy2(ROOT/'notebooks/README-hardcases-finetune.md',DEST/'README-hardcases-finetune.md')
    assert pr.sha256(ROOT/'notebooks/README-hardcases-finetune.md')==pr.sha256(DEST/'README-hardcases-finetune.md')
    report=f'''# Bàn giao notebook fine-tune với ảnh khó — 16/10/2026

Đã tạo [notebook Colab](D:/TLCN/notebook/train_yolo11n_hardcases_finetune.ipynb) và [hướng dẫn chạy](D:/TLCN/notebook/README-hardcases-finetune.md). Notebook34cell, nhúng4helper, khởi tạo từ best.pt augmentationB hiện tại; train/pilot/probe/evaluation mặc địnhFalse. Đây là run fine-tune mới; chưa chạy train local hoặc Colab.

## Dữ liệu được tích hợp

Train30.016 =29.942sealed cũ +74ảnh/304bbox đã duyệt. Validation giữ đúng3.723ảnh. Derivative local mới: `D:/TLCN/derived/vnlp-hardcases-yolo/20261016-v001`; manifest SHA `{full['merged_manifest_sha256']}`. Ảnh/nhãn dùng hardlink/bảncopy chỉ đọc, không sửa nguồn; không edit file hardlink. Notebook dựng lại derivative từ hai ZIP trên /content nên không cần ZIP gộp thứba. Test chỉ có metadata, không có ảnh/nhãn test trong derivative.

Giữ16ảnh thiếu nhãn,17userexcluded và1testduplicate ngoài bổ sung. Full pixel/hash33.665train/val cũ không trùng pixel với74ảnh. Screen source-byte/pHash cached gồm metadata37.387ảnh đã loại một testduplicate trước khi đóng gói74. Giữgroup/membership cũ vàgroup người dùng xác nhận; không chứng minh scene independence tuyệt đối bằng hash/pHash.

Một ảnh test cũ đã từng được nhìn trong app trước khi phát hiện membership; loại khỏitrain không xóa exposure. Không coi toàntest là chưa từng được nhìn. Không mở test để kiểm tích hợp.

## Đã kiểm thực tế

| Kiểm | Kết quả |
|---|---|
| nbformat/AST34cell,4helper, nguồn nhúng/hash, cờ mặc định, bản copy bàn giao | PASS; kiểm mới sau lần sửa cuối |
| Hai ZIP và initial best.pt đọc hash lại | PASS, `upload-inputs.json` |
| Full SHA/decode/kích thước/labelclass0/geometry trên derivative | **33.739cặp/34.104bbox PASS** |
| Sample input pipeline | 4traincũ +toàn74bổsung +4validation; tensor CHWfloat32/255 đúngmộtlần; giữbbox;48lượt geometric áp dụng |
| Validation sample so với adapter parent | Tensor/nhãn khớp chính xác trên4mẫu; không tự đổi ảnh/nhãn |
| Loader2worker/epoch2,3 | 4batch khớp kết quả xác định theo epoch |
| Model native YOLO11n hiện tại/head1class | Initialization state khớp; CPUloss/backward hữu hạn, loss diagnostic {full['native_yolo11n_cpu_loss_backward']['loss']:.6f}; parameters không đổi |
| Fixtures checkpoint/resume, RNG/sampler, testgate, checksum, split, không ghi đè, Drive generation | **48test PASS**, `pytest-04.xml`; không gọi optimizer.step/trainer.train |
| Nguồn parent/supplement và best.pt app | Hash giữ nguyên |

Có cảnh báo libpng `iCCP: known incorrect sRGB profile` trên một số PNG; decode/dimensions/hash vẫn đạt. Không sửa ảnh hoặc profile nguồn. Hai lượt testfixture đầu thiếu field config/model nên lỗi; đã sửa fixture và lưu cả XMLfail/PASS. Sau khi fullaudit hoàn tất, thêm pinchecksums bổ sung và hướng dẫn/cảnh báo trong notebook; đã chạy lại kiểm static và fullcheck74ảnh với source cuối. Không chạy lại kiểmGPU giả để thay bằng chứng Colab.

## Cảnh báo nội dung cần rà trước train

Đã xem hai overlay và ảnh gốc `tim-ten-chu-xe-qua-bien-so.jpg` (`img_ace47905dc39f4de45f9364849fd6d25`). Bbox người dùng đã duyệt đang bao bảng tên mẫu xe **COOLRAY**, không phải biển đăng ký Việt Nam nhìn thấy. Đây là nguy cơ dạy thêm nhậnnhầm. **Giữ nguyên74ảnh/nhãn nguồn theo snapshot, không tự sửa/loại**; ghi `label-content-review.json`, cảnh báo và đưa ảnh vào preview bắtbuộc. Cần rà/chốt targetpolicy trước bậttrain. Nếu sửa/loại phải tạo snapshot/archive/manifest/hash/count mới; không bỏ checksum để dùng gói đã sửa. PASS kỹthuật không phải nhãn sạch.

![Ảnh gốc và biến đổi](D:/ChatGPT/TLCN-KLTN/artifacts/hardcase-finetune-20261016-v001/supplement-preview-02.png)

74ảnh hiện đềupositive,0negativebackground. Nhãn cũ vẫnQA_PENDING/26ứngviên partialplate. Không có tập hardcase độc lập để khẳngđịnh giảmFP/miss ngoài miền. 74ảnh đã dùng để sửa model không làtestcuối. Giữsampling uniform1lượt/ảnh/epoch, không oversample ngầm; ghi exposure/LR/actualupdates. LR/nbs/budget fine-tune mới khác runlịch sử nên không gọi đối chứng chỉ thay dữliệu.

## Còn phải chạy trên Colab

Upload đúng3tệp vào Drive mới theo README; setup/inventory → stage/merge/audit → ràcảnhbáo/preview → smokeCUDA/NMS → pilot tùychọn → mini-run/resumeprobe riêng → bậttrain → validation checkpointcũ/mới toàn3.723ảnh → export/readback. Setup pip/CUDA A100/mini-run4updates/pilot/train/fullvalidation/resumequa runtime mới **chưa chạy**. CPUsyntax/fixtures không chứngminh trainA100 thànhcông. Notebook có đầyđủ cell để người dùng chủđộng chạy; không dùng weights probe làm initialization chính.

Checkpoint giữ trainingweights/EMA/optimizerFP32/scheduler/scaler/epoch/globalstep/RNG/sampler/earlystop. nbs=batch/accumulate1 tránh gradient dởdang ở mốc epoch. Publish generation bấtbiến có SHA đọc lại trước pointer latest; root sync lỗi có thể dùng generation commit trước. Khi completed không resume kéo dài; runmới khi đổi dữliệu/config/stack. GPU bitwise chưa camkết. Testkhóa trong notebook; protocol cuối riêng sau khi chốt model/ngưỡng, ghi exposuređã biết.

Bằngchứng máy đọc: [final-verification.json](D:/ChatGPT/TLCN-KLTN/artifacts/hardcase-finetune-20261016-v001/final-verification.json), `verification.json`, `integration-audit.json`, `upload-inputs.json`, `sample-audit.json`, `visual-review.json`, các XMLtest. Notebook SHA `{result['notebook_sha256']}`.
'''
    report_path=ROOT/'docs/ban-giao-notebook-hardcases-finetune-2026-10-16.md'
    report_path.write_text(report,encoding='utf-8')
    shutil.copy2(report_path,DEST/'VERIFICATION-hardcases-finetune.md')
    # Append real observations once; no fabricated Colab training metrics.
    marker='HARDCASE-FINETUNE-NOTEBOOK-20261016-001'
    entry=f'''\n\n## {stamp} — {marker}

Tạo notebook34cell/helper nhúng cho run mới YOLO11n640 từbest augmentationB SHA{pr.INITIAL_SHA}; gộp29.942traincũ+74ảnh/304bbox=30.016train, giữ3.723val. Fulloldpixel33.665ảnh khôngtrùng74; fullmergedhash/decode/labels33.739cặp34.104bboxPASS. 4oldtrain+74supp+4val preprocessing, validation4mẫu exact, workers2/epoch2,3/4batchPASS. Nativeinitial nc1/stateexact, CPUloss/backward={full['native_yolo11n_cpu_loss_backward']['loss']:.6f}finite,0optimizerupdates/0trainer.train/0GPU/cài/tải/testpayload.48testfixtures cuốiPASS, giữXMLfailbanđầu dofixturethiếufield. Source/dataset/split/nhãn/modelapp giữhash; derivative mới riêng.

Xemoverlay00/02 vàảnhgốc: nhãn img_ace47905dc39f4de45f9364849fd6d25 đangbao panelCOOLRAY tênmẫuxe; ghi cảnhbáo targetpolicy/labelreview trước train, giữnguyên74quyếtđịnh nguồn.0backgroundnegative; oldsemanticQA vẫnpending; cùngcảnhchưa chứngminh tuyệtđối/testexposurecũ giữledger. Notebook train/pilot/probe/eval defaultFalse; cầnsetupCUDAA100/mini-resume/train/fullvalColabthật. Khôngtựthaymodelapp hoặcchạytrain. Bàn giao D:/TLCN/notebook/train_yolo11n_hardcases_finetune.ipynb, README/VERIFICATION riêng. Report docs/ban-giao-notebook-hardcases-finetune-2026-10-16.md; artifacts/hardcase-finetune-20261016-v001/final-verification.json.
'''
    for journal in (ROOT/'docs/nhat-ky-thuc-nghiem-colab.md',Path('D:/app/docs/nhat-ky-chay-app.md')):
        if marker not in journal.read_text(encoding='utf-8'):
            with journal.open('a',encoding='utf-8') as f:f.write(entry)
    print(json.dumps(dict(status=result['status'],notebook=str(DEST/NB.name),sha256=result['notebook_sha256'],
        tests=tests,full_pairs=33739,bbox=34104,semantic_flags=len(flags),report=str(report_path)),ensure_ascii=False,indent=2))

if __name__=='__main__': main()
