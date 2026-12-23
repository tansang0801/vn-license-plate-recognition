"""Author a self-contained Colab experiment; execute no Colab/training cells."""
from pathlib import Path
import ast,json,hashlib
import nbformat as nbf

ROOT=Path(__file__).resolve().parents[1];HELP=ROOT/'notebooks/background_finetune'
OUT=ROOT/'notebooks/train_yolo11n_background_finetune.ipynb'
ART=ROOT/'artifacts/background-finetune-20261023-v001'

def main():
    old=nbf.read(ROOT/'notebooks/train_yolo11n_hardcases_finetune.ipynb',4)
    setup=next(c.source for c in old.cells if c.cell_type=='code' and 'POLARS_PROBE = ' in c.source)
    setup=setup.replace("REFERENCE_CORE_MATCH=all(metadata.version(k)==v for k,v in EXPECTED_CORE.items())","REFERENCE_CORE_MATCH=(EXPECTED_CORE is None or all(metadata.version(k)==v for k,v in EXPECTED_CORE.items()))")
    train=next(c.source for c in old.cells if c.cell_type=='code' and 'trainer.train()' in c.source and 'TRAIN_RAN = False' in c.source)
    helpers={p.name:p.read_text(encoding='utf-8') for p in sorted(HELP.glob('*.py'))}
    hashes={n:hashlib.sha256(s.encode()).hexdigest() for n,s in helpers.items()}
    nb=nbf.v4.new_notebook();cells=[]
    def md(s):cells.append(nbf.v4.new_markdown_cell(s.strip()))
    def code(s):cells.append(nbf.v4.new_code_cell(s.strip()))
    md('''# Fine-tune YOLO11n640 từ best.pt — bổ sung nền giảm nhận nhầm

Phiên bản 23/10/2026. Run mới, reset optimizer; giữ checkpoint gốc. **30.585 train =30.150 ảnh có nhãn +435 ảnh nền**; validation cũ giữ nguyên3.723. Có109 ảnh nền development holdout riêng để đo FP trước/sau, không dùng train hoặc chọn best. Test cũ không có payload trong ZIP.

Đã tính cả302 mẫu AI cũ +300 mới: giữ544, để riêng58 cờ pHash. Loại1 ảnh train có bbox COOLRAY đã biết sai trong derivative mới. Các cờ nguồn dương còn lại vẫn ghi đủ; không khẳng định dữ liệu đã hoàn hảo hoặc holdout là test độc lập.

Upload **một ZIP gộp mới và best.pt** theo README. Helper nhúng sẵn. Không cộng thêm ZIP209/ZIP300/ZIP cũ vào notebook này vì đã ghép đủ. Augmentation B giữ: sáng0.8–1.2, xác suất hình học0.5, xoay±5°, scale0.7–1.3, dịch±5%; nhãn dương không bị rơi bbox. Nền vẫn có target rỗng sau biến đổi.

Chạy từng mục1→8. Mục9là train chính, mặc định tắt. Mục10 đánh giá trước/sau; mục11so hashDrive/export. Không tự thay model app. Sau mỗi phiên giữ notebook có output và thư mục run để báo cáo.''')
    md('''## 1. Cấu hình và đường dẫn

Mount đúng tài khoản chứa file. Chỉ sửa đường dẫn ở đây. Lần đầu RESUME_PATH=None; không resume run cũ vì dataset đã đổi. EXPECTED_CORE=None giữ Torch/vision Colab đang có; setup và smoke kiểm binary/NMS/CUDA, ghi phiên bản thật vào fingerprint. Có thể pin cặp phiên bản đã kiểm bằng dict; không đổi stack khi resume.

Recipe khởi điểm giữ20epoch/patience5,batch8FP32/SGDlr0.001; mỗi ảnh1lượt/epoch, không oversample ngầm. Đây là thử nghiệm, không cam kết chất lượng hoặc thời gian.''')
    code('''from pathlib import Path
import sys,json,hashlib,shutil,os
DRIVE_ROOT=Path('/content/drive/MyDrive/TLCN')
ZIP_DATA_PATH=DRIVE_ROOT/'datasets/vnlp_bdd_background_20261023_v001_colab.zip'
INITIAL_WEIGHTS=DRIVE_ROOT/'models/detection/best.pt'
DATA_ROOT=Path('/content/datasets/vnlp-bdd-background-20261023-v001')
WORK_ROOT=Path('/content/background_work')
RUN_ROOT=Path('/content/background_runs')
RUN_ID='yolo11n-bg544-s20261007-20261023-v001'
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
    warmup_epochs=1.,supplement_repeat=1,augmentation_profile='B',geometry_augmentation=GEOMETRY_AUGMENTATION.copy())
assert not RUN_TEST,'Test bị khóa.'
print(json.dumps(CFG,indent=2));print(ZIP_DATA_PATH,INITIAL_WEIGHTS,DRIVE_RUN,sep='\\n')''')
    md('''## 2. Setup và inventory

Chỉ cài các pin phụ trên Colab, không thay Torch/CUDA. Nếu báo module trong bộ nhớ cũ: Restart session, RUN_SETUP=False rồi chạy lại từ mục1. Giữ log pip/freeze/driver đầy đủ. Setup không phải train.''')
    code(setup)
    md('''## 3. Helper và khóa phiên bản dữ liệu

Bản helper riêng có hỗ trợ nền rỗng, SHA dataset, full-state resume và đếm số lượt ảnh nền/ảnh dương. Các helper notebook cũ được giữ nguyên.''')
    helpercell='''WORK_ROOT.mkdir(parents=True,exist_ok=True)
HELPER_SOURCES = '''+repr(helpers)+'''
HELPER_HASHES = '''+repr(hashes)+'''
if '_LOADED_BACKGROUND_HASHES' in globals() and _LOADED_BACKGROUND_HASHES!=HELPER_HASHES:
    raise RuntimeError('Helper đổi trong bộ nhớ; Restart session trước.')
for name,text in HELPER_SOURCES.items():
    path=WORK_ROOT/name;path.write_text(text,encoding='utf-8')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==HELPER_HASHES[name]
sys.path.insert(0,str(WORK_ROOT))
import colab_background_finetune as pr
assert pr.source_hashes()==HELPER_HASHES,'Helper trong bộ nhớ không đúng: restart.'
_LOADED_BACKGROUND_HASHES=HELPER_HASHES.copy()
HELPER_FILE=WORK_ROOT/'colab_background_finetune.py'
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
    md('''## 4. Mount Drive, stage một ZIP gộp và best.pt

Chỉ cần ZIPgộp mới, không cần các ZIPnguồn. Copy và giải nén trên/content, không train trênDrive. Nếu mount failed: giải quyết đăng nhập/quyền Drive rồi chạy lại cell này, không chạy train khi file chưa thấy. Nếu stage dở, đổi DATA_ROOT sang thư mục local mới.''')
    code('''from google.colab import drive
assert not RUN_TEST
drive.mount('/content/drive')
for p in (ZIP_DATA_PATH,INITIAL_WEIGHTS):
    print(p,'| exists:',p.is_file())
    if not p.is_file():raise FileNotFoundError(f'Thiếu {p}. Kiểm tài khoản mount và dùng Files > Copy path.')
for p in [DATA_ROOT,WORK_ROOT,RUN_ROOT]:
    assert p.resolve().is_relative_to(Path('/content')) and not p.resolve().is_relative_to(Path('/content/drive'))
pr.stage(ZIP_DATA_PATH,DATA_ROOT,WORK_ROOT/'combined.zip')
assert pr.sha256(INITIAL_WEIGHTS)==pr.INITIAL_SHA,'Sai best.pt gốc; không tự thay checkpoint.'
PRETRAINED=WORK_ROOT/'initial-best.pt';pr.atomic_copy(INITIAL_WEIGHTS,PRETRAINED)
assert pr.sha256(PRETRAINED)==pr.INITIAL_SHA
pr.json_write(WORK_ROOT/'initialization.json',dict(source=str(INITIAL_WEIGHTS),sha256=pr.INITIAL_SHA,
    new_optimizer=True,run_type='new fine-tune; not historical resume'))
save_preflight('stage')''')
    md('''## 5. Kiểm đầy đủ dữ liệu và membership

Đúng30.585train/3.723validation/109background holdout. 58mẫu mang cờ nằm trong hồ sơ để riêng, không có payload trong train. 26cờ QA của bộ gốc và các cờ nhãn dương bổ sung còn lại được giữ trong source-provenance.json. AIduyệt nền không đồng nghĩa xác nhận người dùng từng ảnh.''')
    code('''assert not RUN_TEST
CTX=pr.prepare_context(DATA_ROOT,WORK_ROOT/RUN_ID,CFG)
pr.json_write(CTX['work']/'environment.json',ENV)
pr.atomic_copy(WORK_ROOT/'initialization.json',CTX['work']/'initialization.json')
INPUT_AUDIT=pr.audit_inputs(CTX,full_hash=FULL_HASH_CHECK)
print(json.dumps(INPUT_AUDIT,indent=2));print('Sampling:',(CTX['work']/'sampling.json').read_text())
save_preflight('input-audit')''')
    md('''## 6. Xem preview ảnh dương và nền trước train

Đỏ là GT gốc sau đưa vào canvas640, xanh là GT sau augmentation B. Ảnh nền phải không có bbox. Chỉ xem train/validation ở đây; không xem development holdout để chỉnh tay dữ liệu theo kết quả. Sau khi xem, sửa PREVIEW_REVIEWED=True trong cell xác nhận bên dưới.''')
    code('''from PIL import Image,ImageDraw
preview_rows=CTX['rows']['train'][:3]+CTX['supplement_rows'][:3]+CTX['background_train_rows'][:6]+CTX['rows']['validation'][:1]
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
    md('''## 7. Smoke GPU: batch trộn và batch toàn nền, không optimizer update

Kiểm NMSCPU/CUDA, forward, loss/backward hữu hạn và target nền shape(0,4). Chỉ dùng model tạm, không ghi đè checkpoint khởi tạo.''')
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
for name,rows in [('mixed',CTX['rows']['train'][:2]+CTX['background_train_rows'][:2]),('all_background',CTX['background_train_rows'][:2])]:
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

Đổi RUN_RESUME_PROBE=True bên dưới để chạy2epoch trên6ảnh train(2gốc+2bổ sung dương+2nền),2validation; tổng6optimizer updates. Runprobe riêng, không dùng checkpoint này làm model chính. Phải PASS trước train chính.''')
    code('''RUN_RESUME_PROBE=False
if RUN_RESUME_PROBE:
    assert SMOKE_CFG==CFG
    RESUME_PROBE_REPORT=pr.run_resume_probe(CTX,PRETRAINED,WORK_ROOT/'resume-probes',DRIVE_ROOT/'resume-probes')
    pr.json_write(CTX['work']/'resume-probe-report.json',RESUME_PROBE_REPORT)
    print(json.dumps(RESUME_PROBE_REPORT,indent=2));save_preflight('resume-probe')
else:print('Probe tắt. Đổi RUN_RESUME_PROBE=True rồi chạy lại cell này.')''')
    md('''## 9. Train chính — chỉ bật sau khi smoke và probe PASS

Lần đầu giữ RESUME_EXISTING_RUN=False. Nếu chính run này bị ngắt: cùng notebook/config/runID/stack, chạy lại các bước kiểm rồi bật resume ở cell này. Dùng generation verified, không dùng best.pt để resume.

Đặt RUN_TRAINING=True ở đầu cell train bên dưới rồi chạy. Không chạy lại cấu hình giữa chừng vì có thể đặt cờ vềFalse. Checkpoint/log được sao chép và đọc lại SHA trênDrive mỗi epoch; resume-last giữ training model/EMA/optimizerFP32/scheduler/scaler/RNG/sampler/earlystop.''')
    code('''RESUME_EXISTING_RUN=False
if RESUME_EXISTING_RUN:
    RESUME_PATH=pr.latest_resume(DRIVE_RUN);print('Verified resume:',RESUME_PATH)
else:print('Run mới, RESUME_PATH=',RESUME_PATH)''')
    code('RUN_TRAINING=False  # Đổi True khi sẵn sàng train chính.\n'+train)
    md('''## 10. Đánh giá trước/sau: validation cũ và nền giữ riêng

Bật RUN_EVALUATION=True ở cell dưới. Chạy cả initial và best mới, cùng640FP32/NMS0.7. Validation cũ dùng đường PR confidence floor0.001. Nền109ảnh báo số khung FP/ảnh và tỷ lệ ảnh có FP ở0.25/0.4/0.5; không tính mAP/precision giả trên tập chỉ có âm. Chưa kết luận model tốt hơn từ trainloss hoặc chỉ từ một bộ. Holdout này là development sau mining/AIreview, không phải test cuối độc lập.''')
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
        # Root copies participate in the existing read-back-verified sync allowlist.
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

Không chạy lại train chỉ vì lỗi vẽ báo cáo. best.pt phục vụ inference, resume-last.pt để tiếp tục chính run bị ngắt. Giữ model app cũ; xem cả recall/mAP và FP giữ riêng trước khi thay.''')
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

Lưu results.csv/train.log/augmentation-epochs.json; mỗi epoch đếm riêngold_seen/supplement_seen/background_seen, sốoptimizer updates vàLR. Mỗi mốc cópreflightDrive; mỗi checkpoint cógeneration/hashreceipt. Giữ notebook có output sau phiên để viết báo cáo.

Đã kiểm local theo VERIFICATION-background-finetune.md. Không cài/download/train local. SetupColab/CUDA/train/resume qua phiên/fullvalidation cần chạy thực; CPUfixtures không chứng minh kết quảA100. Nền AIduyệt có thể sai, cảnhBDD khác miềnViệtNam, validation cũ cònQA/cờ liên quan. Bổ sung dữ liệu chưa chứng minh cải thiện, không tự triển khai model mới.''')
    nb.cells=cells;nb.metadata.update(kernelspec=dict(display_name='Python 3',language='python',name='python3'),
        colab={'name':OUT.name,'provenance':[]},background_sources=hashes,dataset_zip_sha256=json.loads((ART/'dataset-build.json').read_text())['zip_sha256'])
    nbf.validate(nb)
    for c in nb.cells:
        if c.cell_type=='code':ast.parse(c.source)
    nbf.write(nb,OUT)
    dest=Path('D:/TLCN/notebook')/OUT.name
    if dest.exists():
        prior=nbf.read(dest,4)
        assert not any(c.get('outputs') or c.get('execution_count') is not None for c in prior.cells if c.cell_type=='code'),'Preserve executed notebook'
    dest.write_bytes(OUT.read_bytes())
    print(json.dumps(dict(notebook=str(OUT),delivery=str(dest),cells=len(cells),code_cells=sum(c.cell_type=='code' for c in cells)),indent=2))

if __name__=='__main__':main()
