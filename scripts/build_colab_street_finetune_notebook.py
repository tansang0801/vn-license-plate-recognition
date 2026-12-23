"""Author the street-tile fine-tune Colab notebook (M0 -> M1); executes no Colab/training cell.

Derived from build_colab_background_finetune_notebook.py. Reuses the setup / training cells of the
hard-case notebook, embeds notebooks/street_finetune/*.py as helpers, and binds the dataset ZIP built by
scripts/build_street_finetune_dataset.py (artifacts/street-finetune-20261107-v001/dataset-build.json).
"""
from pathlib import Path
import ast, json, hashlib
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
HELP = ROOT / 'notebooks/street_finetune'
OUT = ROOT / 'notebooks/train_yolo11n_street_finetune.ipynb'
ART = ROOT / 'artifacts/street-finetune-20261107-v001'
RUN_ID = 'yolo11n-street-x3-m1-s20261007-20261107-v001'
ZIP_NAME = 'vnlp_street_20261107_v001_colab.zip'


def main():
    old = nbf.read(ROOT / 'notebooks/train_yolo11n_hardcases_finetune.ipynb', 4)
    setup = next(c.source for c in old.cells if c.cell_type == 'code' and 'POLARS_PROBE = ' in c.source)
    setup = setup.replace("REFERENCE_CORE_MATCH=all(metadata.version(k)==v for k,v in EXPECTED_CORE.items())",
                          "REFERENCE_CORE_MATCH=(EXPECTED_CORE is None or all(metadata.version(k)==v for k,v in EXPECTED_CORE.items()))")
    train = next(c.source for c in old.cells if c.cell_type == 'code' and 'trainer.train()' in c.source and 'TRAIN_RAN = False' in c.source)
    helpers = {p.name: p.read_text(encoding='utf-8') for p in sorted(HELP.glob('*.py'))}
    hashes = {n: hashlib.sha256(s.encode()).hexdigest() for n, s in helpers.items()}
    build = json.loads((ART / 'dataset-build.json').read_text(encoding='utf-8'))
    assert build['zip'].endswith(ZIP_NAME)
    nb = nbf.v4.new_notebook()
    cells = []

    def md(s):
        cells.append(nbf.v4.new_markdown_cell(s.strip()))

    def code(s):
        cells.append(nbf.v4.new_code_cell(s.strip().replace('@@ZIP@@', ZIP_NAME).replace('@@RUN@@', RUN_ID)))

    md('''# Fine-tune YOLO11n640 từ M0 — thêm ô ảnh đường phố (M1)

Phiên bản 07/11/2026. Run mới, reset optimizer; khởi tạo từ **M0 = `best.pt` đang dùng trong app** (SHA `7e861ab3…`, không phải checkpoint cũ của run 23/10).

**Dữ liệu train = 30.585 ảnh cũ + 1.453 ô đường phố 640×640** (817 ô có biển/1.095 box, 636 ô nền; nhãn do người duyệt). Ô đường phố được **lặp ×3 trong danh sách train** (mỗi bản dùng một `draw` augmentation khác nhau) → mỗi epoch = 34.944 mẫu (30.585 cũ + 3×1.453), ô đường phố ≈ 12,5% epoch. Validation cũ 3.723 giữ nguyên; 109 ảnh nền holdout cũ giữ riêng. **Không có ảnh test** trong ZIP và **bộ `street-eval` không nằm trong train** (đã kiểm hash/nhóm).

Upload **một ZIP gộp mới và `best.pt` (M0)** theo README. Helper nhúng sẵn. Augmentation B giữ như run trước (sáng 0,8–1,2, xác suất hình học 0,5, xoay ±5°, scale 0,7–1,3, dịch ±5%). Không có kết luận chất lượng trước khi đo bằng `evaluate_street_eval_m0.py` (imgsz 1280, so với M0) và validation cũ.

Chạy từng mục 1→8. Mục 9 là train chính, **mặc định tắt (`RUN_TRAINING=False`)**; `RUN_TEST=False` và bị khóa. Mục 10 đánh giá trước/sau trên validation cũ + nền; mục 11 kiểm hash Drive/export. Không tự thay model app.''')
    md('''## 1. Cấu hình và đường dẫn

Mount đúng tài khoản chứa file. Chỉ sửa đường dẫn ở đây. Lần đầu `RESUME_PATH=None`. `street_repeat=3` bị khóa theo hợp đồng dataset (đổi = dataset/run khác). Recipe khởi điểm giữ như run trước: 20 epoch/patience 5, batch 8 FP32/SGD lr 0,001 — đây là thử nghiệm, không cam kết kết quả hay thời gian (epoch dài hơn run cũ ~14%).''')
    code('''from pathlib import Path
import sys,json,hashlib,shutil,os
DRIVE_ROOT=Path('/content/drive/MyDrive/TLCN')
ZIP_DATA_PATH=DRIVE_ROOT/'datasets/@@ZIP@@'
INITIAL_WEIGHTS=DRIVE_ROOT/'models/detection/best.pt'   # M0, SHA 7e861ab3...
DATA_ROOT=Path('/content/datasets/vnlp-bdd-street-20261107-v001')
WORK_ROOT=Path('/content/street_work')
RUN_ROOT=Path('/content/street_runs')
RUN_ID=\'''' + RUN_ID + '''\'
DRIVE_RUN=DRIVE_ROOT/'runs'/RUN_ID
RUN_SETUP=True
RUN_TRAINING=False
RUN_RESUME_PROBE=False
RUN_EVALUATION=False
RUN_TEST=False
RESUME_PATH=None
EXPECTED_CORE=None
FULL_HASH_CHECK=True
GEOMETRY_AUGMENTATION=dict(probability=.5,scale_min=.7,scale_max=1.3,degrees=5.,translate=.05,
    min_visibility=.9,min_side_px=2.,max_attempts=8)
CFG=dict(cohort='merged',model='yolo11n.pt',imgsz=640,epochs=20,batch=8,nbs=8,patience=5,
    seed=20261007,workers=2,device='0',run_root=str(RUN_ROOT),run_id=RUN_ID,lr0=.001,lrf=.1,
    warmup_epochs=1.,supplement_repeat=1,street_repeat=3,augmentation_profile='B',geometry_augmentation=GEOMETRY_AUGMENTATION.copy())
assert not RUN_TEST,'Test bị khóa.'
print(json.dumps(CFG,indent=2));print(ZIP_DATA_PATH,INITIAL_WEIGHTS,DRIVE_RUN,sep='\\n')''')
    md('''## 2. Setup và inventory

Chỉ cài các pin phụ trên Colab, không thay Torch/CUDA. Nếu báo module trong bộ nhớ cũ: Restart session, RUN_SETUP=False rồi chạy lại từ mục 1. Giữ log pip/freeze/driver đầy đủ. Setup không phải train.''')
    code(setup)
    md('''## 3. Helper và khóa phiên bản dữ liệu

Helper riêng `street_*`/`colab_street_finetune` (nền rỗng, ô đường phố lặp ×3 với `draw` khác nhau, SHA dataset, full-state resume, đếm lượt `street_pos_seen`/`street_bg_seen` mỗi epoch). Các helper notebook cũ giữ nguyên.''')
    helpercell = '''WORK_ROOT.mkdir(parents=True,exist_ok=True)
HELPER_SOURCES = ''' + repr(helpers) + '''
HELPER_HASHES = ''' + repr(hashes) + '''
if '_LOADED_STREET_HASHES' in globals() and _LOADED_STREET_HASHES!=HELPER_HASHES:
    raise RuntimeError('Helper đổi trong bộ nhớ; Restart session trước.')
for name,text in HELPER_SOURCES.items():
    path=WORK_ROOT/name;path.write_text(text,encoding='utf-8')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==HELPER_HASHES[name]
sys.path.insert(0,str(WORK_ROOT))
import colab_street_finetune as pr
assert pr.source_hashes()==HELPER_HASHES,'Helper trong bộ nhớ không đúng: restart.'
_LOADED_STREET_HASHES=HELPER_HASHES.copy()
HELPER_FILE=WORK_ROOT/'colab_street_finetune.py'
def save_preflight(phase):
    from datetime import datetime,timezone
    from uuid import uuid4
    assert Path('/content/drive/MyDrive').is_dir(),'Mount Drive trước.'
    dest=DRIVE_ROOT/'preflight'/RUN_ID/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid4().hex[:8]+'-'+phase)
    copied={}
    roots=[WORK_ROOT]+([CTX['work']] if 'CTX' in globals() else [])
    for index,root in enumerate(roots):
        for p in root.glob('*'):
            if p.is_file() and p.suffix in ('.json','.png'):
                rel=Path(str(index))/p.name;pr.atomic_copy(p,dest/rel)
                assert pr.sha256(p)==pr.sha256(dest/rel);copied[rel.as_posix()]=pr.sha256(p)
    pr.json_write(dest/'receipt.json',dict(phase=phase,files=copied,config=CFG,test_payload_reads=0))
    print('Preflight Drive:',dest)
print('Embedded helpers:',HELPER_HASHES)'''
    code(helpercell)
    md('''## 4. Mount Drive, stage một ZIP gộp và best.pt (M0)

Chỉ cần ZIP gộp mới + `best.pt` của M0 (SHA `7e861ab3…`; bản cũ `0ddd9fb2…` sẽ bị từ chối). Copy và giải nén trên /content, không train trên Drive. Nếu stage dở, đổi DATA_ROOT sang thư mục local mới.''')
    code('''from google.colab import drive
assert not RUN_TEST
drive.mount('/content/drive')
for p in (ZIP_DATA_PATH,INITIAL_WEIGHTS):
    print(p,'| exists:',p.is_file())
    if not p.is_file():raise FileNotFoundError(f'Thiếu {p}. Kiểm tài khoản mount và dùng Files > Copy path.')
for p in [DATA_ROOT,WORK_ROOT,RUN_ROOT]:
    assert p.resolve().is_relative_to(Path('/content')) and not p.resolve().is_relative_to(Path('/content/drive'))
pr.stage(ZIP_DATA_PATH,DATA_ROOT,WORK_ROOT/'combined.zip')
assert pr.sha256(INITIAL_WEIGHTS)==pr.INITIAL_SHA,'Sai best.pt: cần M0 (7e861ab3...); không tự thay checkpoint.'
PRETRAINED=WORK_ROOT/'initial-best.pt';pr.atomic_copy(INITIAL_WEIGHTS,PRETRAINED)
assert pr.sha256(PRETRAINED)==pr.INITIAL_SHA
pr.json_write(WORK_ROOT/'initialization.json',dict(source=str(INITIAL_WEIGHTS),sha256=pr.INITIAL_SHA,
    new_optimizer=True,run_type='new fine-tune from M0; not historical resume'))
save_preflight('stage')''')
    md('''## 5. Kiểm đầy đủ dữ liệu và membership

Đúng 32.038 train duy nhất (30.150 dương cũ, trong đó 208 bổ sung + 435 nền BDD + 817 ô đường phố có biển + 636 ô đường phố nền) / 3.723 validation / 109 background holdout; 35.533 bbox. Danh sách train mỗi epoch = 32.038 + 2×1.453 = 34.944 (xem `sampling.json`). Nhãn 19 ô đường phố đã được kẹp vào trong khung ô (lệch làm tròn ≤ 3e-4 px, ghi trong `source-provenance.json`; thư mục ô gốc không bị sửa).''')
    code('''assert not RUN_TEST
CTX=pr.prepare_context(DATA_ROOT,WORK_ROOT/RUN_ID,CFG)
pr.json_write(CTX['work']/'environment.json',ENV)
pr.atomic_copy(WORK_ROOT/'initialization.json',CTX['work']/'initialization.json')
INPUT_AUDIT=pr.audit_inputs(CTX,full_hash=FULL_HASH_CHECK)
print(json.dumps(INPUT_AUDIT,indent=2));print('Sampling:',(CTX['work']/'sampling.json').read_text())
save_preflight('input-audit')''')
    md('''## 6. Xem preview ảnh trước train

Đỏ là GT gốc sau đưa vào canvas 640, xanh là GT sau augmentation B. Ô nền phải không có bbox; ô đường phố có biển phải có box đúng biển. Chỉ xem train/validation; không xem development holdout để chỉnh tay dữ liệu. Sau khi xem, sửa `PREVIEW_REVIEWED=True` ở cell dưới.''')
    code('''from PIL import Image,ImageDraw
preview_rows=(CTX['train_unique'][:2]+CTX['supplement_rows'][:2]+CTX['background_train_rows'][:2]
    +CTX['street_positive_rows'][:6]+CTX['street_background_rows'][:3]+CTX['rows']['validation'][:1])
fig,axes=plt.subplots(len(preview_rows),1,figsize=(10,5*len(preview_rows)),squeeze=False)
for ax,row in zip(axes[:,0],preview_rows):
    original_cfg=dict(CTX['config'],augmentation_profile='A');original_ctx=dict(CTX,config=original_cfg)
    a=pr.sample_row(original_ctx,row);b=pr.sample_row(CTX,row,epoch=1)
    left=Image.fromarray(a['rgb']);right=Image.fromarray(b['rgb'])
    for img,sample,color in [(left,a,'red'),(right,b,'lime')]:
        d=ImageDraw.Draw(img)
        for box in sample['target']['boxes_xyxy']:d.rectangle(list(map(float,box)),outline=color,width=2)
    panel=Image.new('RGB',(1280,640));panel.paste(left,(0,0));panel.paste(right,(640,0))
    ax.imshow(panel);ax.set_title(row['image_id']+' | '+row['dataset']);ax.axis('off')
plt.tight_layout();plt.savefig(CTX['work']/'preview-positive-and-background.png',bbox_inches='tight');plt.show()
save_preflight('preview')''')
    code('''PREVIEW_REVIEWED=False  # Đổi True ở chính dòng này sau khi xem ảnh trên.
print('Đã xác nhận preview:',PREVIEW_REVIEWED)''')
    md('''## 7. Smoke GPU: batch trộn (có ô đường phố) và batch toàn nền, không optimizer update

Kiểm NMS CPU/CUDA, forward, loss/backward hữu hạn và target nền shape (0,4). Chỉ dùng model tạm, không ghi đè checkpoint khởi tạo.''')
    code('''from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from torchvision.ops import nms
assert not RUN_TEST and REFERENCE_CORE_MATCH
assert torch.cuda.is_available() and torch.cuda.device_count()==1,'Chọn một GPU trong Runtime > Change runtime type.'
assert PREVIEW_REVIEWED,'Xem preview rồi đổi PREVIEW_REVIEWED=True.'
device=torch.device('cuda:0')
for d in [torch.device('cpu'),device]:
    assert nms(torch.tensor([[0.,0.,20.,20.],[1.,1.,19.,19.]],device=d),torch.tensor([.9,.8],device=d),.5).numel()==1
SMOKE_REPORT=[]
for name,rows in [('mixed',CTX['train_unique'][:2]+CTX['street_positive_rows'][:2]+CTX['background_train_rows'][:1]+CTX['street_background_rows'][:1]),('all_background',CTX['background_train_rows'][:1]+CTX['street_background_rows'][:1])]:
    small=dict(CTX,rows=dict(CTX['rows'],train=rows))
    batch=next(iter(pr.make_loader(small,'train',len(rows),0)))
    assert batch['bboxes'].ndim==2 and batch['bboxes'].shape[1]==4
    if name=='all_background':assert len(batch['bboxes'])==0 and batch['cls'].shape==(0,1)
    official=YOLO(str(PRETRAINED));model=official.model.to(device).float()
    assert official.task=='detect' and model.model[-1].nc==1 and model.yaml.get('scale')=='n'
    # Checkpoints load inference args as dict; loss needs the full training namespace.
    model.args=get_cfg(overrides=pr.training_args(CTX,PRETRAINED))
    model.criterion=None
    for p in model.parameters():p.requires_grad_(True)
    model.train();batch=pr.normalized_batch(batch,device)
    loss,items=model(batch);assert torch.isfinite(loss).all() and torch.isfinite(items).all()
    loss.sum().backward();grads=[p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads) and any(torch.count_nonzero(g)>0 for g in grads)
    SMOKE_REPORT.append(dict(batch=name,images=len(rows),targets=len(batch['bboxes']),loss=float(loss.sum().detach()),optimizer_updates=0))
    del model,official,batch;torch.cuda.empty_cache()
SMOKE_CFG=json.loads(json.dumps(CFG));SMOKE_EVIDENCE=dict(device=str(device),optimizer_updates=0,batches=SMOKE_REPORT)
pr.json_write(CTX['work']/'smoke-report.json',SMOKE_EVIDENCE)
print(SMOKE_REPORT);save_preflight('smoke')''')
    md('''## 8. Mini-run kiểm lưu/resume, chủ động bật riêng

Đổi RUN_RESUME_PROBE=True bên dưới để chạy 2 epoch trên 6 ảnh train (2 gốc + 2 bổ sung dương + 2 nền), 2 validation; tổng 6 optimizer updates. Run probe riêng, không dùng checkpoint này làm model chính. Phải PASS trước train chính.''')
    code('''RUN_RESUME_PROBE=False
if RUN_RESUME_PROBE:
    assert SMOKE_CFG==CFG
    RESUME_PROBE_REPORT=pr.run_resume_probe(CTX,PRETRAINED,WORK_ROOT/'resume-probes',DRIVE_ROOT/'resume-probes')
    pr.json_write(CTX['work']/'resume-probe-report.json',RESUME_PROBE_REPORT)
    print(json.dumps(RESUME_PROBE_REPORT,indent=2));save_preflight('resume-probe')
else:print('Probe tắt. Đổi RUN_RESUME_PROBE=True rồi chạy lại cell này.')''')
    md('''## 9. Train chính — chỉ bật sau khi smoke và probe PASS

Lần đầu giữ RESUME_EXISTING_RUN=False. Nếu chính run này bị ngắt: cùng notebook/config/runID/stack, chạy lại các bước kiểm rồi bật resume ở cell này. Dùng generation verified, không dùng best.pt để resume.

Đặt `RUN_TRAINING=True` ở đầu cell train bên dưới rồi chạy (mặc định `False`). Không chạy lại cấu hình giữa chừng. Checkpoint/log được sao chép và đọc lại SHA trên Drive mỗi epoch.''')
    code('''RESUME_EXISTING_RUN=False
if RESUME_EXISTING_RUN:
    RESUME_PATH=pr.latest_resume(DRIVE_RUN);print('Verified resume:',RESUME_PATH)
else:print('Run mới, RESUME_PATH=',RESUME_PATH)''')
    code('RUN_TRAINING=False  # Đổi True khi sẵn sàng train chính.\n' + train)
    md('''## 10. Đánh giá trước/sau: validation cũ và nền giữ riêng

Bật RUN_EVALUATION=True ở cell dưới. Chạy cả initial (M0) và best mới, cùng 640 FP32/NMS 0,7. Validation cũ dùng PR confidence floor 0,001. Nền 109 ảnh báo FP/ảnh ở 0,25/0,4/0,5. **Đo đường phố (street-eval, imgsz 1280) làm ngoài Colab** bằng `scripts/evaluate_street_eval_m0.py --model <best.pt> --imgsz 1280 --tag m1` và so với mốc M0-1280 (P 0,405/R 0,718). Chưa kết luận tốt hơn từ train loss hoặc một bộ.''')
    code('''# Compatibility for the frozen helper; preserve its training fingerprint.
from ultralytics.utils.nms import non_max_suppression
import ultralytics.utils.ops as ultra_ops
ultra_ops.non_max_suppression=non_max_suppression
RUN_EVALUATION=False
RUN_DIR=RUN_ROOT/RUN_ID;BEST=RUN_DIR/'weights/best.pt'
if not RUN_EVALUATION:print('Đánh giá tắt; đổi RUN_EVALUATION=True khi chủ động đánh giá.')
else:
    assert not RUN_TEST
    if not BEST.is_file():
        assert (DRIVE_RUN/'weights/best.pt').is_file(),'Chưa có best mới.'
        saved=json.loads((DRIVE_RUN/'run-fingerprint.json').read_text())
        pr.check_resume_fingerprint(saved,pr.fingerprint(CTX,PRETRAINED))
        pr.atomic_copy(DRIVE_RUN/'weights/best.pt',BEST)
    results=[];backgrounds=[]
    for name,checkpoint in [('initial',PRETRAINED),('finetuned_best',BEST)]:
        Validator=pr.make_validator(CTX)
        validator=Validator(args=dict(data=str(CTX['yaml']),split='val',imgsz=640,batch=CFG['batch'],device=CFG['device'],
            workers=CFG['workers'],half=False,augment=False,conf=.001,iou=.7,plots=True,save_json=False,save_txt=False),
            save_dir=RUN_DIR/f'validation_{name}')
        actual=validator(model=str(checkpoint))
        result=dict(model=name,checkpoint_sha256=pr.sha256(checkpoint),images=3723,precision=actual['metrics/precision(B)'],
            recall=actual['metrics/recall(B)'],mAP50=actual['metrics/mAP50(B)'],mAP50_95=actual['metrics/mAP50-95(B)'],
            test_evaluated=False,validation_independence='old QA/source overlap limitations retained')
        results.append(result);pr.json_write(RUN_DIR/f'validation-{name}.json',result)
        bg=pr.evaluate_backgrounds(CTX,checkpoint,RUN_DIR/f'background_{name}',CFG['device'])
        bg['model']=name;backgrounds.append(bg)
        pr.json_write(RUN_DIR/f'background-{name}.json',bg)
        pr.atomic_copy(RUN_DIR/f'background_{name}'/'background-predictions.json',RUN_DIR/f'background-predictions-{name}.json')
        pr.sync_run(RUN_DIR,DRIVE_RUN)
    pr.json_write(RUN_DIR/'validation-comparison.json',results)
    pr.json_write(RUN_DIR/'background-comparison.json',backgrounds)
    display(pd.DataFrame(results))
    display(pd.DataFrame([dict(model=r['model'],confidence=t,**m) for r in backgrounds for t,m in r['thresholds'].items()]))
    delta=dict(recall=results[1]['recall']-results[0]['recall'],mAP50_95=results[1]['mAP50_95']-results[0]['mAP50_95'],
        fp_per_image_at025=backgrounds[1]['thresholds']['0.25']['fp_per_image']-backgrounds[0]['thresholds']['0.25']['fp_per_image'],
        note='Review recall losses and FP changes together; no automatic model promotion.')
    pr.json_write(RUN_DIR/'evaluation-deltas.json',delta);print(delta)
    pr.sync_run(RUN_DIR,DRIVE_RUN)''')
    md('''## 11. Kiểm lưu Drive và model mang vào app

Không chạy lại train chỉ vì lỗi vẽ báo cáo. best.pt phục vụ inference, resume-last.pt để tiếp tục chính run bị ngắt. Giữ model app cũ (M0); xem recall/mAP, FP nền và số đo street-eval 1280 trước khi thay.''')
    code('''if not (DRIVE_RUN/'weights/best.pt').is_file():print('Chưa có best mới trên Drive.')
else:
    if (RUN_ROOT/RUN_ID).exists():pr.sync_run(RUN_ROOT/RUN_ID,DRIVE_RUN)
    receipt=json.loads((DRIVE_RUN/'sync-receipt.json').read_text())
    for rel,digest in receipt['files'].items():assert pr.sha256(DRIVE_RUN/rel)==digest,f'Drive hash mismatch: {rel}'
    assert 'weights/best.pt' in receipt['files'] and 'weights/resume-last.pt' in receipt['files']
    export=dict(run_id=RUN_ID,model=str(DRIVE_RUN/'weights/best.pt'),model_sha256=pr.sha256(DRIVE_RUN/'weights/best.pt'),
        initialization_sha256=pr.INITIAL_SHA,dataset=CTX['contract'],test_evaluated=False,
        positive_validation_available=(DRIVE_RUN/'validation-comparison.json').is_file(),
        background_comparison_available=(DRIVE_RUN/'background-comparison.json').is_file(),app_model_replaced=False)
    pr.json_write(DRIVE_RUN/'export-receipt.json',export);print(json.dumps(export,indent=2))''')
    md('''## Nhật ký và giới hạn

Lưu results.csv/train.log/augmentation-epochs.json; mỗi epoch đếm riêng old_seen/supplement_seen/background_seen/street_pos_seen/street_bg_seen, số optimizer updates và LR. Giữ notebook có output sau phiên để viết báo cáo.

Đã kiểm local bằng fixture CPU (`tests/test_street_finetune_cpu.py`); không cài/download/train. Setup Colab/CUDA/train/resume qua phiên/full validation cần chạy thực; fixture CPU không chứng minh kết quả A100. Bộ ô đường phố nhỏ (1.453 ô từ 167 ảnh Wikimedia), lặp ×3 có thể làm model nhớ các ảnh này; bộ street-eval là video YouTube nguồn khác nên phản ánh khái quát hóa nhưng chỉ 162 ảnh/361 biển. Chưa chứng minh cải thiện; không tự triển khai model mới.''')
    nb.cells = cells
    nb.metadata.update(kernelspec=dict(display_name='Python 3', language='python', name='python3'),
                       colab={'name': OUT.name, 'provenance': []}, street_sources=hashes,
                       dataset_zip_sha256=build['zip_sha256'])
    nbf.validate(nb)
    for c in nb.cells:
        if c.cell_type == 'code':
            ast.parse(c.source)
    nbf.write(nb, OUT)
    dest = Path('D:/TLCN/notebook') / OUT.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        prior = nbf.read(dest, 4)
        assert not any(c.get('outputs') or c.get('execution_count') is not None for c in prior.cells if c.cell_type == 'code'), 'Preserve executed notebook'
    dest.write_bytes(OUT.read_bytes())
    print(json.dumps(dict(notebook=str(OUT), delivery=str(dest), cells=len(cells),
                          code_cells=sum(c.cell_type == 'code' for c in cells)), indent=2))


if __name__ == '__main__':
    main()
