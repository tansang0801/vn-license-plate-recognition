"""Publish corrected209 notebook, report and append-only experimental record."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import contextlib,io,json,shutil,sys,xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from verify_hardcase209_notebook import static_check
sys.path.insert(0,str(ROOT/'notebooks'))
import colab_hardcase_finetune as p
ART=ROOT/'artifacts/hardcase-finetune-20261016-v002'
DEST=Path('D:/TLCN/notebook')
SUP=Path('D:/TLCN/hard-cases/combined-supplement-20261016-v002-all135/package')

def main():
    with contextlib.redirect_stdout(io.StringIO()): nb,ns=static_check()
    rows,_=p.validate_supplement(SUP)
    full=json.loads((ART/'verification.json').read_text(encoding='utf-8'))
    assert full['status']=='PASS' and full['selected_counts']=={'train':30151,'validation':3723}
    assert full['input_audit']['pairs']==33874 and full['input_audit']['bbox_count']==34439
    assert full['helper_hashes']==p.source_hashes() and full['test_payload_reads']==0
    assert len(rows)==209 and sum(len(r['decision']['boxes']) for r in rows)==639
    assert ns['SUPPLEMENT_ZIP_PATH'].name=='detection_supplement_209_20261016_v002.zip'
    assert 'hardcases209' in ns['RUN_ID'] and ns['RUN_TRAINING'] is False
    suite=ET.parse(ART/'pytest-02.xml').getroot()
    tests=sum(int(e.get('tests','0')) for e in suite.iter('testsuite'))
    assert tests==48 and all(int(e.get('errors','0'))+int(e.get('failures','0'))==0 for e in suite.iter('testsuite'))
    stamp=datetime.now(ZoneInfo('Asia/Ho_Chi_Minh')).isoformat()
    nbpath=ROOT/'notebooks/train_yolo11n_hardcases_finetune.ipynb'
    result=dict(status='PASS_FOR_CORRECTED_NOTEBOOK_DELIVERY',at=stamp,notebook=str(nbpath),
        delivery=str(DEST/nbpath.name),sha256=p.sha256(nbpath),source_zip_sha256=p.SUPPLEMENT_ZIP_SHA,
        train=30151,validation=3723,supplement_images=209,supplement_boxes=639,
        human_reviewed=74,AI_localized=135,draft_labels_retained=50,previously_excluded_reincluded=5,
        overlap_or_related_flags_retained=14,automatic_filter=False,all_labels_human_certified=False,
        validation_independence_proved=False,test_payload_reads=0,tests=tests,
        source_package_unchanged=True,local_train_calls=0,local_optimizer_steps=0,installs=0,downloads=0,
        A100_setup_probe_train_full_validation='NOT_RUN',full_verification_sha256=p.sha256(ART/'verification.json'))
    p.json_write(ART/'delivery.json',result)
    own_receipt=Path(full['merged_root'])/'integration-receipt.json'
    own=json.loads(own_receipt.read_text());own['version']='20261016-v002';p.json_write(own_receipt,own)
    shutil.copy2(ROOT/'notebooks/README-hardcases-finetune.md',DEST/'README-hardcases-finetune.md')
    report=f'''# Đính chính notebook fine-tune — đúng ZIP209 v002

Người dùng chỉ định `D:/TLCN/hard-cases/combined-supplement-20261016-v002-all135/detection_supplement_209_20261016_v002.zip`. Bản bàn giao dùng riêng74ảnh trước đó là nhầm snapshot. Đã sửa cùng tên notebook ởproject và D:/TLCN/notebook; bản74 giữ trong artifacts v001 và supersededbackup của v002, không được dùng làm hướng dẫn hiện hành. Không có train nào được chạy từ bản nhầm.

## Cấu hình mới

- **29.942parenttrain+209=30.151train**, giữ **3.723validation**; **209=74cũ+135mới,639bbox**, không cộng209+74.
- ZIP209SHA `{p.SUPPLEMENT_ZIP_SHA}`; manifestSHA `{p.SUPPLEMENT_MANIFEST_SHA}`. Giữ parentZIP và initialbest.pt augmentationB như trước. Run mới `merged-yolo11n-hardcases209-s20261007-20261016-v002`; source/namespace/schemafingerprint v2 chặn resume run74.
- Parse đúng `combined-plate-train-supplement/2`, giữ JPEG/PNG/WebPđuôi nguồn,209image-labelpairs, toànmetadata/audit trong ZIP theoallowlist/checksums. Parent/supplement/split/nhãn/modelapp không sửa. Notebook tựghép trên /content từ2ZIP; không dùng YAMLstandalone của supplement.
- Uniform1lượt/ảnh/epoch, không oversample ngầm.20epoch tốiđa603.020lượt ảnh/4.180lượt supplement/75.380updates ởbatch8/nbs8. Actualexposure/LR/updates/checkpoints/fullstate/resumegenerations như notebook trước.

## Kiểm đã chạy

ZIP209SHA/CRC/fullchecksums/roundtrip/decode209ảnh PASS. Pixel209so cache33.665parenttrain/val không cóexactmatch; cachehash ràngbuộc, không mởtestpayload. Đã tạo và kiểm derivative mới `{full['merged_root']}`: **33.874cặp/34.439bbox fullSHA/decode/labels/geometry PASS**, valmembership cũ giữ nguyên.

Đã kiểm4oldtrain+toàn209supplement+4val input; normalizationfloat32/255mộtlần vàvalidation4mẫu tensor/nhãn khớpadapterparent. Loader2worker/epoch2,3/4batchPASS. NativeYOLO11n/head1class initializationstateexact; CPUloss/backward={full['native_yolo11n_cpu_loss_backward']['loss']:.6f}finite, parametersunchanged.0optimizerupdates/0trainer.train/0GPU/0cài/tải/testpayload. nbformat/AST34cell/4helper/bảncopyhash/cờdefaultFalse PASS; **48testCPUfixtures PASS**, gồm chặn schema resumev1.

Kiểm banđầu phát hiện helperCRLF khác hash nguồnnhúngLF; đã chuẩnLF. Kiểm link đồngthời trênWindows bị chặnpathboundary khi ancestor đangđược tạo; đã precreate cây thưmụctĩnh, chạy lại trong derivative mới, giữ nguyên guard vàbảnpartial không dùng. CólibpngICCwarning nhưngdecode/hashđạt, không chỉnh ảnh. Sourcehelper đãkhóa hash trong suốt kiểmfull cuối; không dùng bằngchứng bản74 thay cho209.

## Giới hạn giữ nguyên và cần nhìn trước train

135nhãn mới là AIvisual-localization, **không phải135nhãnđượcngười dùng xácnhận từngbbox**. Giữ50draft/chưachắcđủ biển,5ảnh từngloại dooverlay/redaction/ngoàimiền và14cờeval/cùngnhóm pHash. Không tựloại/sửa, không gọi cờpHash làtrùngđãxácnhận; khôngkhẳngđịnhvalidation độc lập/sạchleakage. Notebookhiểnthị/lưusource-review-flags vàgắn hạnchế này vàoJSONmetrics.

0negativebackground. CảnhbáoCOOLRAY trong74cũvẫncònđúngvìgói209giữnguyênnhãn đó; cầnràtargetpolicy trướctrain. ParentQA vẫnpending/26partialplate; exposure mộtoldtestimageđãdùngapptrướckhibiếtmembership vẫnledger. Các kiểmstructuralPASS không xácnhận nhãn sạch hoặcmodeltốt hơn.

SetupCUDAA100/NMS/smoke/probe4updates/pilot/train/fullvaltrước-sau/resumequaruntimeColabmới **chưa chạy**. MặcđịnhFalse vàkhôngđọctest. Người dùngchủđộngchạythứtự README; khôngtựthaymodelapp.

[Notebook](D:/TLCN/notebook/train_yolo11n_hardcases_finetune.ipynb) · [README](D:/TLCN/notebook/README-hardcases-finetune.md) · [verificationJSON](D:/ChatGPT/TLCN-KLTN/artifacts/hardcase-finetune-20261016-v002/verification.json). NotebookSHA `{result['sha256']}`. Hồsơ v002 cóintegration-audit,source-review-flags,delivery,testXML vàfullverification; nhật kýappend bảnđínhchính để không che lịch sửnhầm dataset.
'''
    out=ROOT/'docs/ban-giao-notebook-hardcases209-finetune-2026-10-16.md'
    out.write_text(report,encoding='utf-8');shutil.copy2(out,DEST/'VERIFICATION-hardcases-finetune.md')
    old=ROOT/'docs/ban-giao-notebook-hardcases-finetune-2026-10-16.md'
    text=old.read_text(encoding='utf-8')
    prefix='> ĐÍNH CHÍNH: báo cáo74ảnh này là snapshot bị chọn nhầm cho yêu cầu hiện hành. Dùng báo cáo209 v002 và notebook đã cập nhật; giữ trang này làm lịch sử.\n\n'
    if not text.startswith('> ĐÍNH CHÍNH'):old.write_text(prefix+text,encoding='utf-8')
    partial=Path('D:/TLCN/derived/vnlp-hardcases-yolo/20261016-v002')
    if partial.is_dir():(partial/'NOT-COMPLETE.txt').write_text('Partial local verification stage; do not train. Verified derivative: '+full['merged_root'],encoding='utf-8')
    marker='HARDCASE-209-CORRECTION-20261016-001'
    entry=f'''\n\n## {stamp} — {marker}

Người dùng đínhchính đúng ZIP209v002 SHA{p.SUPPLEMENT_ZIP_SHA}; bản74trướcnhầm snapshot, chưatrain. Cậpnhật notebook/helper/README/Drivepath/hash/schema/runID:29.942+209(74cũ+135mới/639bbox)=30.151train/3.723val, khôngcộnglại74. Đủ209đúngmộtlượt, giữ50draft/5reincluded/14eval-relatedflags, khôngsuylànhãnhuman-certified/valđộclập. Sourceimmutable, noautofilter. ZIPCRC/checksums209PASS; fullmerged33.874cặp34.439bboxPASS, val4tensor/labelsparity, all209sampleloadPASS, workers2/2epoch4batchPASS. Nativeinitialnc1/stateexact/CPUlossbackward{full['native_yolo11n_cpu_loss_backward']['loss']:.6f}finite/parametersunchanged;48testPASS.0GPU/optimizersteps/trainer.train/cài/tải/testpayload. ChưaColabsetup/probe/train/fullval/resumequaruntime. Báocáo docs/ban-giao-notebook-hardcases209-finetune-2026-10-16.md; artifacts/hardcase-finetune-20261016-v002/delivery.json. GiữảnhCOOLRAYvàcờnguồnđểràtheoquyếtđịnh người dùng; khôngsửa209nhãn.
'''
    for journal in (ROOT/'docs/nhat-ky-thuc-nghiem-colab.md',Path('D:/app/docs/nhat-ky-chay-app.md')):
        if marker not in journal.read_text(encoding='utf-8'):
            with journal.open('a',encoding='utf-8') as f:f.write(entry)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
