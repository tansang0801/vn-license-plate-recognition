"""Generate a separate, fully embedded augmentation A/B notebook; do not run cells."""
from pathlib import Path
import ast
import hashlib
import json
from copy import deepcopy
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
nb = nbf.read(ROOT/'notebooks/train_vnlp_archive9_colab.ipynb', as_version=4)
cells = deepcopy(nb.cells)
OUT = ROOT/'notebooks/train_vnlp_archive9_augmentation_b.ipynb'
helpers = {name: (ROOT/'notebooks'/name).read_text(encoding='utf-8') for name in
           ['colab_plate_runtime.py', 'plate_geometry_augmentation.py', 'colab_plate_aug_runtime.py']}
hashes = {name: hashlib.sha256(source.encode()).hexdigest() for name, source in helpers.items()}
for cell in cells:
    cell.pop('outputs', None)
    if cell.cell_type == 'code':
        cell['outputs'] = []; cell['execution_count'] = None

cells[0].source = '''# Detection biển số — augmentation B (A/B đối chứng)

Google Colab GPU · YOLO11n · 11/10/2026. Dùng cùng gói sealed VNLP+archive9
20261007-v001:29.942train/3.723validation. Test giữ ngoài notebook.

**B mặc định:** brightness baseline + 50% cơ hội hình học scale0,7–1,3,
rotation±5°, dịch±5%. Không ghi đè ảnh hoặc nhãn gốc. Cập nhật toàn bộ bbox trong
bộ nhớ bằng cùng ma trận với ảnh; không bỏ target. Biển bị cắt quá10% diện tích
hoặc cạnh dưới2px khiến phép biến đổi được lấy lại tối đa8lần, rồi fallback baseline.

**A đối chứng:** cùng notebook nhưng giữ đúng tensor/nhãn của adapter cũ.
Model/initialization, membership, optimizer, input640 và seed giữ chung khi so A/B.
Đây là run mới, khácS8 preprocessing campaign. Không thay protocolS8.
Nhãn semantic vẫn QA_PENDING;26 ứng viên partial-plate chưa tự sửa/loại.

Chạy cấu hình → setup → helper → Drive/stage → manifest/audit → overlay → smoke
→ pilot tùy chọn → bật train. RUN_TRAINING=False, RUN_PILOT=False mặc định.
Helper được nhúng đầy đủ. Dùng lại ZIP sealed hiện có, không đóng gói lại dữ liệu.
Chỉ chạy setup/download/train trên Colab; chưa có kết quả chất lượng model mới.'''
cells[1].source = '''## 1. Cấu hình run mới

Chọn AUGMENTATION_PROFILE='B' hoặc 'A'. Giữ cùng SEED/model/batch/epochs và
khởi tạoCOCO khi so sánh; mỗi profile có RUN_ID riêng. RESUME_PATH chỉ dùng khi
tiếp tục chính run mới cùng profile/config/fingerprint, không trỏ checkpoint run cũ.

ZIP_DATA_PATH là đường dẫn Drive bạn được phép điền. DATA_ROOT giải nén đọc local
/content. Training/log/checkpoint đồng bộ vào Drive theo mỗi epoch.
Các mức augmentation là khởi điểm cần kiểm bằng overlay và validation.'''
cells[2].source = cells[2].source.replace("WORK_ROOT = Path('/content/plate_work')", "WORK_ROOT = Path('/content/plate_aug_work')")
cells[2].source = cells[2].source.replace("RUN_ROOT = Path('/content/plate_runs')", "RUN_ROOT = Path('/content/plate_aug_runs')")
cells[2].source = cells[2].source.replace("RUN_ID = f'{COHORT}-{Path(MODEL).stem}-s20261007-20261008-v001'", '''AUGMENTATION_PROFILE = 'B'
SEED = 20261007
RUN_ID = f'{COHORT}-{Path(MODEL).stem}-aug{AUGMENTATION_PROFILE}-s{SEED}-20261011-v001'
RUN_PILOT = False
RUN_TEST = False  # Không có loader/cell đánh giá test trong notebook này.
GEOMETRY_AUGMENTATION = dict(probability=0.5, scale_min=0.7, scale_max=1.3,
                             degrees=5.0, translate=0.05, min_visibility=0.9,
                             min_side_px=2.0, max_attempts=8)''')
cells[2].source = cells[2].source.replace('seed=20261007, workers=2', 'seed=SEED, workers=2')
cells[2].source = cells[2].source.replace("DRIVE_RUN = DRIVE_ROOT/'runs'/RUN_ID", "CFG.update(augmentation_profile=AUGMENTATION_PROFILE, geometry_augmentation=GEOMETRY_AUGMENTATION.copy())\nDRIVE_RUN = DRIVE_ROOT/'runs'/RUN_ID")
cells[2].source = cells[2].source.replace("# Nếu COPY_TO_LOCAL=False:\n# DATA_ROOT = DRIVE_ROOT / 'vnlp_archive9_20261007-v001'", "# DATA_ROOT phải ở local /content; Drive chỉ lưu ZIP và artifacts.")
cells[8].source = cells[8].source.replace("drive.mount('/content/drive')", "drive.mount('/content/drive')\nassert COPY_TO_LOCAL and DATA_ROOT.resolve().is_relative_to(Path('/content')) and not DATA_ROOT.resolve().is_relative_to(Path('/content/drive')), 'Train phải đọc dữ liệu từ local /content.'")
cells[8].source = cells[8].source.replace('Dùng thư mục đã giải nén trên Drive hoặc runtime dung lượng lớn hơn.', 'Chọn runtime local dung lượng lớn hơn.')
# Keep the baseline stack, do not change torch on Colab. Guard against comparing a moving stack.
cells[3].source += '''

Đối chứng tham chiếu run trước: Torch2.11.0+cu130/TorchVision0.26.0+cu130.
Notebook kiểm stack này trước train; setup không tự thay Torch/CUDA.
Nếu Colab đang cung cấp stack khác, dừng để chốt phiên bản thí nghiệm mới.
Không coi hai môi trường khác nhau là cùng thí nghiệm augmentation.'''
cells[4].source += '''
ENV['gpu_driver'] = subprocess.run(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],capture_output=True,text=True).stdout.strip() if shutil.which('nvidia-smi') else None
ENV['full_resolved_versions'] = subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True)
ENV['ultralytics_source_tag'] = 'v8.3.241'
REFERENCE_CORE = {'torch':'2.11.0+cu130','torchvision':'0.26.0+cu130'}
REFERENCE_CORE_MATCH = all(ENV[k] == v for k,v in REFERENCE_CORE.items())
print('Reference training core matches:', REFERENCE_CORE_MATCH)
if not REFERENCE_CORE_MATCH:
    print('Core khác run tham chiếu. Kiểm/preview vẫn được; train bị chặn để tránh đổi stack âm thầm.')'''
cells[5].source = '''## 3. Helper có hash và phiên bản

Ba module được nhúng trong notebook, chạy từWORK_ROOT. Adapter sealed trong
dataset không sửa. Fingerprint lưu cả ba source hashes và config/profile augmentation.
Validation vẫn qua loader identity nguyên bản.'''
cells[6].source = '''WORK_ROOT.mkdir(parents=True, exist_ok=True)
HELPER_SOURCES = '''+repr(helpers)+'''
HELPER_HASHES = '''+repr(hashes)+'''
if '_LOADED_HELPER_HASHES' in globals() and _LOADED_HELPER_HASHES != HELPER_HASHES:
    raise RuntimeError('Helper đổi trong phiên: restart session trước khi tiếp tục.')
for name, text in HELPER_SOURCES.items():
    path = WORK_ROOT/name
    path.write_text(text, encoding='utf-8')
    assert hashlib.sha256(path.read_bytes()).hexdigest() == HELPER_HASHES[name]
sys.path.insert(0,str(WORK_ROOT))
import colab_plate_aug_runtime as pr
HELPER_FILE = WORK_ROOT/'colab_plate_aug_runtime.py'
assert pr.source_hashes() == HELPER_HASHES
_LOADED_HELPER_HASHES = HELPER_HASHES.copy()
print('Helper SHA256:', HELPER_HASHES)'''
cells[6].source += '''

def save_preflight(phase_name):
    from datetime import datetime, timezone
    from uuid import uuid4
    import time
    assert Path('/content/drive/MyDrive').is_dir(), 'Mount Drive trước khi lưu preflight.'
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid4().hex[:8]
    target=DRIVE_ROOT/'preflight'/RUN_ID/(stamp+'-'+phase_name)
    target.mkdir(parents=True,exist_ok=False)
    saved={}
    for pattern in ('*.json','*.png'):
        for source in WORK_ROOT.glob(pattern):
            if source.is_file():
                pr.atomic_copy(source,target/source.name)
                assert pr.sha256(source)==pr.sha256(target/source.name)
                saved[source.name]=pr.sha256(source)
    pr.json_write(target/'event.json',dict(phase=phase_name,timestamp_utc=stamp,config=CFG,
                                         saved_sha256=saved,helper_sha256=HELPER_HASHES,
                                         optimizer_updates=0,test_payload_reads=0))
    print('Preflight đã lưu trên Drive:',target)
    return target'''
cells[12].source += "\nsave_preflight('input-audit')"
cells[13].source = '''## 7. Xem nhãn trước/sau — bắt buộc trước train

Đỏ:GT gốc; xanh:GT đã biến đổi. Preview dùng các lượt train thực theo seed/epoch,
không ép xác suất khác cấu hình. Bảng hiển thị applied/retries/fallback/visibility.
Không inverse AABB xoay bằng affine letterbox. Kiểm nghịch đảo bốn góc trước clip.
Validation giữ byte preprocessing identity; mọi bbox đều được giữ.
Lưu ảnh/matrix vào input của run và Drive khi bắt đầu train.'''
cells[14].source = '''from matplotlib.patches import Rectangle
load_sample, read_verified, inverse_boxes = pr.attach_adapter(DATA_ROOT)
PREVIEW_AUDIT = []
preview_train = sorted(CTX['rows']['train'], key=lambda r: hashlib.sha256((str(CFG['seed'])+r['image_id']).encode()).hexdigest())[:8]
for row in preview_train+[CTX['rows']['validation'][0]]:
    sample = pr.sample_row(CTX,row,epoch=0,draw=0)
    audit = sample['geometry_audit']; PREVIEW_AUDIT.append(audit)
    bgr = cv2.imdecode(np.frombuffer(read_verified(DATA_ROOT,row['image'],row['image_sha256']),np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    original = cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    fig,axes = plt.subplots(1,2,figsize=(14,6))
    for ax,image,boxes,color,title in [(axes[0],original,sample['target']['source_boxes_xyxy'],'red','GT gốc'),
                                     (axes[1],sample['rgb'],sample['target']['boxes_xyxy'],'lime','GT sau adapter')]:
        ax.imshow(image)
        for x1,y1,x2,y2 in boxes: ax.add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,color=color,linewidth=1.5))
        ax.set_title(title);ax.axis('off')
    fig.suptitle(f"{row['image_id']} | applied={audit['applied']} | fallback={audit['fallback']} | attempts={audit['attempts']}")
    fig.savefig(CTX['work']/f"augmentation-preview-{row['image_id'][:24]}.png",bbox_inches='tight');plt.show();plt.close(fig)
    assert len(sample['target']['boxes_xyxy']) == len(sample['target']['source_boxes_xyxy'])
    if audit['applied']:
        import plate_geometry_augmentation as ga
        restored = ga.map_points(np.array(audit['transformed_corners']),np.array(audit['canvas_to_source']))
        assert np.max(np.abs(restored-ga.box_corners(sample['target']['source_boxes_xyxy']))) < 1e-6
    else:
        restored = inverse_boxes(sample['target']['boxes_xyxy'],sample['affine'])
        assert np.max(np.abs(restored-sample['target']['source_boxes_xyxy'])) < 1e-6
pr.json_write(CTX['work']/'augmentation-preview.json',PREVIEW_AUDIT)
display(pd.DataFrame([{k:a.get(k) for k in ('image_id','applied','fallback','attempts','visibility')} for a in PREVIEW_AUDIT]))
PREVIEW_REVIEWED = False  # Xem ảnh trên rồi đổi True và chạy riêng cell xác nhận tiếp theo.'''
cells[14].source += "\nsave_preflight('preview')"
review_md = nbf.v4.new_markdown_cell('''### Xác nhận đã xem ảnh/bbox

Chỉ đặtTrue sau khi đã xem overlay, đặc biệt biển chạm biên/nhiều biển.
Nếu chưa thấy lượt B applied=True, xem thêm ảnh train với cùng helper; đừng thay
xác suất chỉ để làm preview đẹp. Cell train yêu cầu xác nhận này.''')
review_code = nbf.v4.new_code_cell('''PREVIEW_REVIEWED = False  # Bạn đổi True sau khi xem ảnh.
assert PREVIEW_REVIEWED, 'Cần xem và xác nhận ảnh/bbox trước train.' ''')
cells[15].source += '''

Sau forward, smoke FP32 kiểm loss/backward trên model tạm; không optimizer step,
không dùng model smoke/pilot làm initialization baseline. DFL frozen không bị yêu
cầu có gradient; kiểm các gradient tồn tại đều hữu hạn và có gradient khác0.'''
cells[16].source = cells[16].source.replace("assert MODEL in ('yolo11n.pt','yolo11s.pt','yolo11m.pt','yolo11l.pt','yolo11x.pt'), 'Chọn pretrained YOLO11 detection chính thức.'", "assert MODEL == 'yolo11n.pt', 'Notebook này chỉ triển khai baseline YOLO11n.'")
cells[16].source = cells[16].source.replace('del diagnostic,official', '''from torchvision.ops import nms
nms_boxes = torch.tensor([[0.,0.,10.,10.],[1.,1.,9.,9.],[20.,20.,30.,30.]],device=device)
nms_scores = torch.tensor([.9,.8,.7],device=device)
assert nms(nms_boxes,nms_scores,.5).cpu().tolist() == [0,2], 'TorchVision NMS kernel lỗi.'
diagnostic.train()
smoke_batch = pr.normalized_batch(next(iter(pr.make_loader(CTX,'train',batch=2,workers=0))),device)
diagnostic.zero_grad(set_to_none=True)
loss, loss_items = diagnostic(smoke_batch)
assert torch.isfinite(loss).all() and torch.isfinite(loss_items).all()
loss.sum().backward()
grads = [p.grad for p in diagnostic.parameters() if p.requires_grad and p.grad is not None]
assert grads and all(torch.isfinite(g).all() for g in grads) and any(torch.count_nonzero(g).item() for g in grads)
from copy import deepcopy
SMOKE_CFG = deepcopy(CFG)
SMOKE_EVIDENCE = dict(loss=float(loss.sum().detach()), gradient_finite=True, optimizer_steps=0,
                      torchvision_nms=True, device=str(device), dtype='float32', profile=CFG['augmentation_profile'])
pr.json_write(CTX['work']/'smoke-evidence.json',SMOKE_EVIDENCE)
print(SMOKE_EVIDENCE)
del diagnostic,official''')
cells[16].source += "\nsave_preflight('smoke')"
pilot_md = nbf.v4.new_markdown_cell('''## Pilot tùy chọn — model tạm, không cập nhật weights

RUN_PILOT=False mặc định. Khi bật, đo5batch warmup+20batch loss/backward FP32
trên GPU với loader thật. Chưa gồm optimizer/validation/checkpoint/Drive, nên chỉ
dùng ước lượng tài nguyên ban đầu, không cam kết thời gian epoch.
Thư viện Torch/CUDA/model không đổi sau pilot; model tạm bị bỏ.''')
pilot_code = nbf.v4.new_code_cell('''if not RUN_PILOT:
    print('Pilot tắt.')
else:
    import time
    assert torch.cuda.is_available(), 'Pilot này cần GPU Colab.'
    original_model = YOLO(str(PRETRAINED)).model
    probe = DetectionModel(original_model.yaml,nc=1,verbose=False)
    probe.load(original_model,verbose=False);probe.args=get_cfg();probe.names={0:'plate'}
    probe=probe.to(device).train(); del original_model
    loader = pr.make_loader(CTX,'train',CFG['batch'],CFG['workers']); loader.sampler.set_epoch(0)
    it=iter(loader);timings=[];waits=[];seen=0
    torch.cuda.reset_peak_memory_stats()
    for i in range(25):
        t=time.perf_counter();batch=next(it);wait=time.perf_counter()-t
        batch=pr.normalized_batch(batch,device);probe.zero_grad(set_to_none=True)
        torch.cuda.synchronize();t=time.perf_counter()
        loss,items=probe(batch);assert torch.isfinite(loss).all()
        loss.sum().backward();torch.cuda.synchronize();elapsed=time.perf_counter()-t
        assert all(torch.isfinite(p.grad).all() for p in probe.parameters() if p.grad is not None)
        if i>=5:timings.append(elapsed);waits.append(wait);seen+=len(batch['img'])
    PILOT=dict(warmup_batches=5,timed_batches=20,batch=CFG['batch'],seen_images=seen,optimizer_steps=0,
               mean_compute_seconds=float(np.mean(timings)),p95_compute_seconds=float(np.percentile(timings,95)),
               mean_loader_wait_seconds=float(np.mean(waits)),peak_vram_allocated=int(torch.cuda.max_memory_allocated()),
               peak_vram_reserved=int(torch.cuda.max_memory_reserved()),profile=CFG['augmentation_profile'])
    pr.json_write(CTX['work']/'pilot.json',PILOT);print(json.dumps(PILOT,indent=2))
    del probe,loader,it;torch.cuda.empty_cache()
    save_preflight('pilot')''')
cells[17].source = '''## 9. Train hoặc resume run mới — chủ động chạy

Mặc địnhFalse. Chỉ bật sau audit/preview/smoke. SGD/input640/FP32/evaluator như
baseline merged. Augmentation B do custom loader thực hiện; stock augmentation0.
Mỗi epoch lưu stats ảnh/bbox/optimizer updates và8audit mẫu, nguồn/hash/membership,
metrics.csv, best/last/resume-last và log. Checkpoint đồng bộ theo epoch.

Giữ model/profile/knobs/batch/môi trường khi resume; không lấy best cũ làm resume.
Native resume khôi phục optimizer/epoch/scheduler; geometry RNG theo epoch/id
không phụ thuộc worker. Không cam kết bitwise GPU hoặc khôi phục mọi globalRNG
ngoài augmentation. EarlyStopping native có hạn chế tracker qua phiên như baseline.
Không sửa run cũ để né fingerprint. Test không có đường đọc trong notebook.'''
cells[18].source = cells[18].source.replace("    assert CTX['config'] == CFG", "    assert PREVIEW_REVIEWED, 'Chưa xác nhận preview.'\n    assert REFERENCE_CORE_MATCH, 'Torch/vision khác stack tham chiếu; cần chốt stack mới trước train.'\n    assert globals().get('SMOKE_CFG') == CFG and globals().get('SMOKE_EVIDENCE', {}).get('device') == 'cuda:0', 'Chạy smoke GPU cho cấu hình hiện tại trước train.'\n    assert (CTX['work']/'input-audit.json').is_file(), 'Chưa chạy audit.'\n    assert CTX['config'] == CFG")
cells[18].source = cells[18].source.replace("    trainer.add_callback('on_train_end'", "    trainer.add_callback('on_fit_epoch_end',lambda tr: pr.sync_run(tr.save_dir,DRIVE_RUN))\n    trainer.add_callback('on_train_end'")
cells[18].source = cells[18].source.replace('    try:\n        trainer.train()', '''    import logging
    from ultralytics.utils import LOGGER
    file_log = logging.FileHandler(RUN_DIR/'train.log',encoding='utf-8')
    LOGGER.addHandler(file_log)
    try:
        trainer.train()''')
cells[18].source = cells[18].source.replace("    finally:\n", "    finally:\n        LOGGER.removeHandler(file_log);file_log.close()\n")
cells[23].source = '''## 12. Lưu artifacts và so sánh A/B

Không so với run cũ khác stack/initialization như phép thử augmentation có kiểm soát.
Nếu cần đối chứng, chạy chính notebook với profileA và runID mới, cùng config/core.
JSONstats ghi actualseen/applied/fallback/bboxclipped/optimizerupdates theo epoch.
Hai run earlystop khác số bước cần ghi rõ ngân sách thực, không quy mọi khác biệt
cho augmentation. Không đưa ảnh đã tune vào test cuối hoặc tự nhận nhãn sạch.'''
cells[24].source = '''COMPARE_RUNS = []  # [DRIVE_ROOT/'runs'/'id-A', DRIVE_ROOT/'runs'/'id-B']
comparison=[];fps=[]
for path in COMPARE_RUNS:
    path=Path(path);fp=json.loads((path/'run-fingerprint.json').read_text())
    met=json.loads((path/'validation-metrics.json').read_text());fps.append(fp)
    stats=json.loads((path/'augmentation-epochs.json').read_text())
    comparison.append(dict(run=path.name,profile=fp['augmentation_profile'],
                           actual_seen_images=sum(v['seen_images'] for v in stats.values()),
                           optimizer_updates=sum(v['optimizer_updates'] for v in stats.values()),**met))
if len(fps)==2:
    a,b=fps
    for key in ('membership_sha256','pretrained_sha256','critical_config','environment','hyperparameters','extension_sources'):
        assert a[key]==b[key], f'Không cùng điều kiện: {key}'
if comparison: display(pd.DataFrame(comparison))
else: print('Chưa có hai kết quả A/B thực; không tạo metrics giả.')
if (DRIVE_RUN/'augmentation-epochs.json').is_file():
    stats=json.loads((DRIVE_RUN/'augmentation-epochs.json').read_text())
    display(pd.DataFrame(list(stats.values())))'''
cells[25].source += '\n\nAugmentation B chưa được train/đánh giá trênA100 khi tạo notebook. Không chạy test. Các kiểm CPU và giới hạn bàn giao nằm trong README-augmentation-b.md.'
cells = cells[:15]+[review_md,review_code]+cells[15:17]+[pilot_md,pilot_code]+cells[17:]
nb.cells = cells
nb.metadata['colab'] = {'name': OUT.name, 'provenance': []}
nb.metadata['augmentation_sources'] = hashes
nbf.validate(nb)
for cell in nb.cells:
    if cell.cell_type == 'code': ast.parse(cell.source)
nbf.write(nb, OUT)
delivery = Path('D:/TLCN/notebook')
delivery.mkdir(parents=True, exist_ok=True)
destination = delivery/OUT.name
if destination.exists() and destination.read_bytes() != OUT.read_bytes():
    previous = nbf.read(destination, as_version=4)
    if not previous.metadata.get('augmentation_sources') or any(c.get('execution_count') is not None or c.get('outputs') for c in previous.cells if c.cell_type == 'code'):
        raise FileExistsError(f'Preserve user/executed delivery: {destination}')
destination.write_bytes(OUT.read_bytes())
print(json.dumps(dict(notebook=str(OUT), delivery=str(destination), cells=len(cells), sources=hashes), indent=2))
