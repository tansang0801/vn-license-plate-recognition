"""Generate the self-contained Colab notebook from the reviewed runtime module."""
from pathlib import Path
import hashlib
import json
import nbformat as nbf

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT/'notebooks/train_vnlp_archive9_colab.ipynb'
helper = (PROJECT/'notebooks/colab_plate_runtime.py').read_text(encoding='utf-8')
helper_sha = hashlib.sha256(helper.encode()).hexdigest()
receipt = PROJECT/'artifacts/colab-detection-20261008/vnlp_archive9_20261007-v001_colab.receipt.json'
archive_sha = json.loads(receipt.read_text())['sha256'] if receipt.exists() else None
cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s.strip()))
def code(s, tags=None):
    cell = nbf.v4.new_code_cell(s.strip())
    if tags: cell.metadata['tags'] = tags
    cells.append(cell)

md('''# Huấn luyện YOLO biển số Việt Nam — VNLP + archive9

Google Colab GPU · dataset `20261007-v001` · một lớp `plate` · 08/10/2026.

Train **29.942** (29.784 VNLP + 158 archive9), validation chính **3.723** VNLP. Có tùy chọn `vnlp_only` để so sánh trên cùng validation. Test 3.722 ảnh được giữ ngoài notebook: không cần upload, không đọc hoặc đánh giá.

**Đây là thí nghiệm trên dữ liệu chờ QA nội dung nhãn.** Đối chiếu 33.665 cặp/33.800 bbox đã đạt tên, hash và hình học; đã xem trực quan 158 ảnh archive9 và 24 VNLP. Có 26 ứng viên biển bị cắt ở mép ảnh cần rà, không phải 26 lỗi đã xác nhận. Không tự sửa hoặc loại các ảnh này. mAP phản ánh so sánh với nhãn hiện có, không chứng minh nhãn hoàn toàn đúng.

Notebook chưa có kết quả train hoặc mAP. Training mặc định tắt; sau khi kiểm tra, đổi `RUN_TRAINING=True` và chủ động chạy cell training. Các cell kiểm tra chỉ forward, không cập nhật optimizer.

## Chuẩn bị và thứ tự chạy

1. Mở **Runtime → Change runtime type → GPU**.
2. Upload `vnlp_archive9_20261007-v001_colab.zip` vào `MyDrive/TLCN/`. Gói chỉ gồm ảnh/nhãn train–validation, manifest và metadata đã chốt, runtime adapter, báo cáo và queue QA. Không upload thư mục holdout.
3. Chạy cấu hình → cài thư viện → mount Drive → giải nén → kiểm tra → overlay → forward.
4. Chủ động bật training. Kết quả/checkpoint lưu dưới `MyDrive/TLCN/runs/<RUN_ID>`.
5. Sau khi Colab ngắt, giữ cùng `RUN_ID`/cấu hình và đặt `RESUME_PATH` tới `weights/resume-last.pt` trên Drive. Chỉ resume run chưa hoàn tất.

Ảnh JPEG/PNG không resize hoặc augment offline. Notebook dùng trực tiếp adapter đã chốt, không qua dataloader native xử lý ảnh lần hai.''')

md('''## 1. Cấu hình

Mặc định là cấu hình khởi đầu, chưa được chứng minh tối ưu. Thay `COHORT` thành `vnlp_only` và chọn RUN_ID khác để chạy baseline. Giữ model/seed/epochs/batch/optimizer/validation giống nhau khi so sánh. AMP tắt để giữ đầu vào float32 theo hợp đồng.

`COPY_TO_LOCAL=True` giải nén vào `/content` để đọc nhanh. Nếu False, đặt `DATA_ROOT` tới thư mục đã giải nén trên Drive. Cần khoảng 3,5 GB cho dữ liệu; khi giữ ZIP local và dữ liệu giải nén, cần thêm dung lượng cho cả hai và checkpoint.''')
code('''from pathlib import Path
import sys, json, hashlib, shutil, os

DRIVE_ROOT = Path('/content/drive/MyDrive/TLCN')
COPY_TO_LOCAL = True
DATA_ROOT = Path('/content/vnlp_archive9_20261007-v001')
# Nếu COPY_TO_LOCAL=False:
# DATA_ROOT = DRIVE_ROOT / 'vnlp_archive9_20261007-v001'
ZIP_DATA_PATH = DRIVE_ROOT / 'vnlp_archive9_20261007-v001_colab.zip'
WORK_ROOT = Path('/content/plate_work')
RUN_ROOT = Path('/content/plate_runs')
COHORT = 'merged'                 # 'merged' hoặc 'vnlp_only'
MODEL = 'yolo11n.pt'               # các pretrained YOLO11 detection chính thức
RUN_ID = f'{COHORT}-{Path(MODEL).stem}-s20261007-20261008-v001'
RUN_TRAINING = False              # đổi True khi chủ động chạy training
RESUME_PATH = None                # DRIVE_ROOT/'runs'/RUN_ID/'weights/resume-last.pt'
FULL_HASH_CHECK = True            # False: hash/decode mẫu; mọi nhãn vẫn kiểm toàn bộ
SAMPLE_N = 48
CFG = dict(cohort=COHORT, model=MODEL, imgsz=640, epochs=50, batch=8,
           patience=10, seed=20261007, workers=2, device='0',
           run_root=str(RUN_ROOT), run_id=RUN_ID)
DRIVE_RUN = DRIVE_ROOT/'runs'/RUN_ID
EXPECTED_ZIP_SHA256 = ARCHIVE_SHA_PLACEHOLDER
print(json.dumps(CFG, ensure_ascii=False, indent=2))
print('Training:', RUN_TRAINING, '| Resume:', RESUME_PATH)
'''.replace('ARCHIVE_SHA_PLACEHOLDER',repr(archive_sha)))

md('''## 2. Thư viện và môi trường

Giữ nguyên PyTorch/torchvision/CUDA do Colab cung cấp. Cài đúng bộ thư viện đầu vào đã kiểm; không tự nâng Ultralytics. Nếu NumPy/Pillow/OpenCV đang được import ở phiên bản khác, cell yêu cầu restart session rồi chạy lại từ đầu.

Ultralytics cài `--no-deps` để không thay PyTorch. Các phụ thuộc thiếu được cài riêng. Môi trường thực tế được lưu lại; local đã kiểm bằng Python 3.11, GPU Colab vẫn cần xác minh trong phiên chạy của bạn.''')
code('''import importlib.metadata as metadata, importlib.util, subprocess
assert sys.version_info >= (3,10), 'Cần Python >=3.10'
torch_before = {n: metadata.version(n) for n in ('torch','torchvision')}
loaded = {mod: getattr(sys.modules.get(mod), '__version__', None) for mod in ('numpy','cv2','PIL','ultralytics')}
pins = ['numpy==2.2.6','opencv-python-headless==4.12.0.88','Pillow==11.0.0','ultralytics==8.3.241']
subprocess.check_call([sys.executable,'-m','pip','install','--quiet','--no-deps',*pins])
extras = {'ultralytics-thop':'thop','py-cpuinfo':'cpuinfo','psutil':'psutil','PyYAML':'yaml',
          'requests':'requests','tqdm':'tqdm','scipy':'scipy','matplotlib':'matplotlib',
          'pandas':'pandas','seaborn':'seaborn'}
missing = [dist for dist,mod in extras.items() if importlib.util.find_spec(mod) is None]
if missing:
    subprocess.check_call([sys.executable,'-m','pip','install','--quiet','--no-deps',*missing])
assert torch_before == {n:metadata.version(n) for n in ('torch','torchvision')}, 'PyTorch/torchvision đã thay đổi'
expected_loaded = {'numpy':'2.2.6','cv2':'4.12.0','PIL':'11.0.0','ultralytics':'8.3.241'}
stale = {m:v for m,v in loaded.items() if v and v != expected_loaded[m]}
if stale:
    raise RuntimeError(f'Đã cài thư viện nhưng bộ nhớ còn bản cũ {stale}. Restart session và chạy lại từ đầu.')
import torch, numpy as np, cv2, pandas as pd, matplotlib.pyplot as plt, ultralytics
assert ultralytics.__version__ == '8.3.241' and np.__version__ == '2.2.6' and cv2.__version__ == '4.12.0'
ENV = {'python':sys.version, 'torch':torch.__version__, 'torchvision':metadata.version('torchvision'),
       'ultralytics':ultralytics.__version__, 'numpy':np.__version__, 'cv2':cv2.__version__,
       'Pillow':metadata.version('Pillow'), 'cuda_runtime':torch.version.cuda,
       'cuda_available':torch.cuda.is_available()}
if torch.cuda.is_available():
    ENV.update(gpu=torch.cuda.get_device_name(0), gpu_memory_GB=round(torch.cuda.get_device_properties(0).total_memory/1e9,2))
import psutil
ENV['ram_GB'] = round(psutil.virtual_memory().available/1e9,2)
ENV['disk_free_GB'] = round(shutil.disk_usage('/content').free/1e9,2)
print(json.dumps(ENV,indent=2))
if not torch.cuda.is_available():
    print('Chưa có GPU. Có thể kiểm đầu vào/forward CPU; cell training sẽ dừng và hướng dẫn bật GPU.')
''')

md('''## 3. Module notebook

Module sau được nhúng trong notebook, không cần upload file mã phụ. Nó chỉ đọc train/validation qua manifest, gọi adapter gốc và ghi outputs vào thư mục làm việc. Cấu hình runtime riêng không có khóa test. Worker được tạo lại mỗi epoch; seed và epoch được truyền rõ cho brightness.''')
code("WORK_ROOT.mkdir(parents=True, exist_ok=True)\nHELPER_SOURCE = " + repr(helper) + "\nHELPER_FILE = WORK_ROOT/'colab_plate_runtime.py'\nHELPER_FILE.write_text(HELPER_SOURCE, encoding='utf-8')\nassert hashlib.sha256(HELPER_FILE.read_bytes()).hexdigest() == " + repr(helper_sha) + "\nsys.path.insert(0,str(WORK_ROOT))\nimport colab_plate_runtime as pr\nprint('Runtime SHA-256:', pr.sha256(HELPER_FILE))")

md('''## 4. Drive và giải nén

Drive sẽ yêu cầu bạn đăng nhập trong Colab. Notebook không tự upload dữ liệu từ máy Windows. Nếu dùng gói ZIP được cung cấp, kiểm SHA-256 trước khi giải nén và chỉ chấp nhận các entry train/validation có trong manifest cùng metadata được phép. Thư mục giải nén mới không được trộn với dữ liệu cũ.

Nếu giải nén bị ngắt giữa chừng, dùng DATA_ROOT mới rồi giải nén lại; notebook không tự xóa thư mục của bạn.''')
code('''from google.colab import drive
drive.mount('/content/drive')
if COPY_TO_LOCAL and not DATA_ROOT.exists():
    if not ZIP_DATA_PATH.is_file():
        raise FileNotFoundError(f'Thiếu {ZIP_DATA_PATH}. Upload ZIP train/validation vào MyDrive/TLCN, hoặc đổi ZIP_DATA_PATH.')
    local_zip = WORK_ROOT/'dataset-upload.zip'
    needed = ZIP_DATA_PATH.stat().st_size * 2.3
    if shutil.disk_usage(WORK_ROOT).free <= needed:
        raise RuntimeError('Không đủ dung lượng cho ZIP local và giải nén. Dùng thư mục đã giải nén trên Drive hoặc runtime dung lượng lớn hơn.')
    if local_zip.resolve() != ZIP_DATA_PATH.resolve():
        shutil.copy2(ZIP_DATA_PATH,local_zip)
    if EXPECTED_ZIP_SHA256:
        assert pr.sha256(local_zip) == EXPECTED_ZIP_SHA256, 'ZIP hash không khớp gói được bàn giao.'
    pr.extract_bundle(local_zip,DATA_ROOT)
if not DATA_ROOT.is_dir():
    raise FileNotFoundError(f'Thiếu DATA_ROOT: {DATA_ROOT}. Giải nén gói đúng cấu trúc hoặc sửa đường dẫn.')
print('DATA_ROOT:',DATA_ROOT)
''')

md('''## 5. Manifest, split và QA

Kiểm metadata/adapter đúng phiên bản, số lượng và không chéo image/group/hash giữa các partition. Các hàng test chỉ đọc metadata để kiểm split; không tìm đường dẫn hay mở payload test. `storage_root`/`origin_root` Windows giữ làm provenance, không được dùng để nạp ảnh.

Tạo filelist và YAML mới trong WORK_ROOT. Không sửa manifest, YAML, ảnh hoặc nhãn gốc. COHORT chỉ chọn VNLP-only hoặc membership gộp đã chốt, không chia lại.''')
code('''CTX = pr.prepare_context(DATA_ROOT,WORK_ROOT/RUN_ID,CFG)
pr.json_write(CTX['work']/'environment.json',ENV)
print('Số lượng manifest:',CTX['counts'])
print('Số lượng dùng:',{p:len(rr) for p,rr in CTX['rows'].items()})
print(CTX['yaml'].read_text())
display(pd.DataFrame(CTX['queue'])[['sample_id','source_image','review_status','observation']])
print('26 ứng viên review, không tự loại/sửa. Semantic QA pending; chưa có human signoff.')
''')

md('''## 6. Kiểm toàn bộ nhãn và hash ảnh

Mọi nhãn được kiểm hash, lớp 0, định dạng và bbox trong ảnh. FULL_HASH_CHECK=True kiểm hash/decode/kích thước mọi ảnh của cohort. False kiểm mẫu xác định theo seed và ba ví dụ QA; báo cáo ghi rõ phạm vi, không gọi mẫu là full audit. Adapter vẫn xác minh hash từng ảnh/nhãn mỗi lần nạp khi train.

Thiếu tệp, hash drift hoặc sai cấu trúc dừng thực thi. QA nội dung pending được ghi vào kết quả, không biến thành lỗi cấu trúc hay xác nhận nhãn sạch.''')
code('''INPUT_AUDIT = pr.audit_inputs(CTX,full_hash=FULL_HASH_CHECK,sample_n=SAMPLE_N)
print(json.dumps(INPUT_AUDIT,indent=2))
''')

md('''## 7. Overlay trước và sau adapter

Đỏ: bbox ground truth hiện có. Xem N039/N062/N072 từ queue khi có trong cohort. Đây là ví dụ QA ở train, không phải đánh giá chất lượng model. Ảnh validation dùng brightness identity; train dùng detector_s8. Không thay đổi nhãn khi xem.''')
code('''from matplotlib.patches import Rectangle
load_sample, read_verified, inverse_boxes = pr.attach_adapter(DATA_ROOT)
def overlay_row(row):
    bgr = cv2.imdecode(np.frombuffer(read_verified(DATA_ROOT,row['image'],row['image_sha256']),np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    rgb = cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    profile = 'detector_s8' if row['partition']=='train' else 'identity'
    sample = load_sample(DATA_ROOT,row,task='detection',augmentation=profile,seed=CFG['seed'],epoch=0,draw=0)
    fig,axes = plt.subplots(1,2,figsize=(14,6))
    for ax,im,boxes,title in [(axes[0],rgb,sample['target']['source_boxes_xyxy'],'Ảnh gốc + nhãn'),
                              (axes[1],sample['rgb'],sample['target']['boxes_xyxy'],f'RGB letterbox640 + {profile}')]:
        ax.imshow(im)
        for x1,y1,x2,y2 in boxes: ax.add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,color='red',linewidth=1.5))
        ax.set_title(title); ax.axis('off')
    fig.suptitle(row['source_image']); plt.show()
    restored = inverse_boxes(sample['target']['boxes_xyxy'],sample['affine'])
    assert np.max(np.abs(restored-sample['target']['source_boxes_xyxy'])) < 1e-6
selected_by_image = {r['image']:r for rr in CTX['rows'].values() for r in rr}
examples = [CTX['rows']['train'][0],CTX['rows']['validation'][0]]
examples += [selected_by_image[q['image']] for q in CTX['queue'] if q['sample_id'] in ('N039','N062','N072') and q['image'] in selected_by_image]
for row in examples: overlay_row(row)
''')

md('''## 8. Pretrained chính thức và forward không train

Mặc định YOLO11n; có thể đổi một model YOLO11 detection chính thức trong cấu hình. Tải mới từ release assets Ultralytics, lưu URL và hash. Không tự dùng checkpoint có sẵn không rõ lịch sử.

Forward trên một batch train và validation chỉ kiểm định dạng/khả năng chạy. Model chẩn đoán được tạo với một lớp plate và chuyển pretrained weights phù hợp; không optimizer step và không lưu nó thành checkpoint đã train. Cấu trúc head một lớp sẽ dùng lại khi trainer thực chạy.''')
code('''from urllib.request import urlopen
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel
from ultralytics.cfg import get_cfg
from ultralytics.utils import SETTINGS
for key in ('wandb','mlflow','comet','clearml','neptune','tensorboard','dvc','sync','hub'):
    if key in SETTINGS: SETTINGS.update({key:False})
assert MODEL in ('yolo11n.pt','yolo11s.pt','yolo11m.pt','yolo11l.pt','yolo11x.pt'), 'Chọn pretrained YOLO11 detection chính thức.'
ASSET_DIR = WORK_ROOT/'official_assets'; ASSET_DIR.mkdir(exist_ok=True)
PRETRAINED = ASSET_DIR/MODEL
WEIGHT_URL = f'https://github.com/ultralytics/assets/releases/download/v8.3.0/{MODEL}'
PROVENANCE = ASSET_DIR/(MODEL+'.json')
if not PRETRAINED.exists():
    with urlopen(WEIGHT_URL,timeout=120) as src, PRETRAINED.with_suffix('.partial').open('wb') as dst:
        resolved_url = src.geturl(); shutil.copyfileobj(src,dst)
    os.replace(PRETRAINED.with_suffix('.partial'),PRETRAINED)
    pr.json_write(PROVENANCE,{'url':WEIGHT_URL,'resolved_url':resolved_url,'sha256':pr.sha256(PRETRAINED)})
assert PROVENANCE.is_file(), 'Weights hiện có thiếu provenance; dùng ASSET_DIR mới để tải từ nguồn rõ ràng.'
weight_meta = json.loads(PROVENANCE.read_text())
assert weight_meta['url']==WEIGHT_URL and weight_meta['sha256']==pr.sha256(PRETRAINED), 'Weights/provenance bị thay đổi.'
pr.json_write(CTX['work']/'pretrained-provenance.json',weight_meta)
official = YOLO(str(PRETRAINED))
assert official.task == 'detect'
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
diagnostic = DetectionModel(official.model.yaml,nc=1,verbose=False)
diagnostic.load(official.model,verbose=False)
diagnostic = diagnostic.to(device)
diagnostic.args = get_cfg(); diagnostic.names = {0:'plate'}; diagnostic.eval()
FORWARD_EVIDENCE = []
for partition in ('train','validation'):
    batch = next(iter(pr.make_loader(CTX,partition,batch=1,workers=0)))
    reference = batch['img'].clone()
    moved = pr.normalized_batch(batch,device)
    assert torch.equal(moved['img'].cpu(),reference), 'Ảnh bị normalize hoặc xử lý thêm.'
    with torch.inference_mode(): output = diagnostic(moved['img'])
    primary = output[0] if isinstance(output,(tuple,list)) else output
    assert torch.isfinite(primary).all()
    FORWARD_EVIDENCE.append({'partition':partition,'input_shape':list(reference.shape),
                             'output_shape':list(primary.shape),'dtype':str(reference.dtype),
                             'range':[float(reference.min()),float(reference.max())],
                             'extra_normalization':False,'optimizer_steps':0})
del diagnostic,official
if torch.cuda.is_available(): torch.cuda.empty_cache()
pr.json_write(CTX['work']/'forward-evidence.json',FORWARD_EVIDENCE)
print(json.dumps(FORWARD_EVIDENCE,indent=2))
''')

md('''## 9. Huấn luyện hoặc resume — chủ động chạy

Đổi RUN_TRAINING=True ở cell cấu hình rồi chạy lại cấu hình và cell này. Không cần cài/giải nén lại nếu đường dẫn/cohort không đổi. Nếu đổi cohort hoặc RUN_ID, chạy lại từ phần chuẩn bị manifest.

Trainer tùy chỉnh giữ nguyên tensor của adapter; validator cũng không /255 lần hai. SGD lr0=0.01, momentum=0.937, weight_decay=0.0005, nbs=64, warmup=3; đây là tham số khởi đầu. Augmentation hình học và AMP tắt. Checkpoint chọn theo fitness của Ultralytics trên validation chính; giá trị thực tế được ghi trong log.

Resume: đặt RESUME_PATH=`DRIVE_RUN/'weights/resume-last.pt'`, giữ nguyên cấu hình và RUN_ID. Fingerprint kiểm dataset, membership, runtime, pretrained, hyperparameters, QA và phiên bản môi trường. Đường dẫn /content được ánh xạ lại. Resume khôi phục optimizer/epoch nhưng không cam kết GPU bitwise determinism. Run đã hoàn tất không resume; dùng RUN_ID mới cho thí nghiệm mới.

Nếu OOM, cell báo giảm batch và chạy run mới; không tự đổi batch/cấu hình. Colab có thể ngắt trước khi hết một epoch: chỉ khôi phục được epoch đã lưu và đồng bộ xong.''')
code('''TRAIN_RAN = False
if not RUN_TRAINING:
    print('Chưa train. Đổi RUN_TRAINING=True rồi chủ động chạy cell này.')
else:
    assert CTX['config'] == CFG, 'Cấu hình đã đổi: chạy lại phần manifest/kiểm đầu vào.'
    if not torch.cuda.is_available():
        raise RuntimeError('Chưa có GPU. Chọn Runtime → Change runtime type → GPU rồi chạy lại.')
    resume = Path(RESUME_PATH) if RESUME_PATH else None
    if resume and not resume.is_file(): raise FileNotFoundError(f'Thiếu checkpoint: {resume}')
    RUN_DIR = pr.build_run_metadata(CTX,PRETRAINED,HELPER_FILE,DRIVE_RUN,resume_path=resume)
    Trainer = pr.make_trainer(CTX)
    args = pr.training_args(CTX,PRETRAINED)
    if resume: args.update(model=str(resume),resume=str(resume))
    trainer = Trainer(overrides=args)
    assert trainer.args.data == str(CTX['yaml']) and not trainer.args.amp and not trainer.args.multi_scale
    trainer.add_callback('on_model_save',lambda tr: pr.sync_run(tr.save_dir,DRIVE_RUN,preserve_resume=True))
    trainer.add_callback('on_train_end',lambda tr: pr.sync_run(tr.save_dir,DRIVE_RUN))
    try:
        trainer.train()
        TRAIN_RAN = True
    except torch.cuda.OutOfMemoryError as exc:
        raise RuntimeError('GPU thiếu bộ nhớ. Giảm batch trong cấu hình, chọn RUN_ID mới và chạy lại; notebook không tự đổi tham số.') from exc
    finally:
        # Does not overwrite the separate unstripped resume-last.pt with stripped last.pt.
        pr.sync_run(trainer.save_dir,DRIVE_RUN)
    print('Checkpoint:',trainer.best,trainer.last)
    print('Drive:',DRIVE_RUN)
''',tags=['long-training','manual-execution'])

md('''## 10. Validation checkpoint tốt nhất và biểu đồ

Chỉ đánh giá trên validation chính. Khi training chưa chạy hoặc checkpoint chưa có, cell bỏ qua với thông báo, không tạo số liệu giả. Có thể nạp best.pt đã đồng bộ từ Drive của cùng run sau khi kiểm fingerprint.

Precision/recall/mAP@50/mAP@50:95 so với ground truth hiện có. Prediction trên biển chưa gán nhãn có thể bị tính false positive; không tự gọi mọi khác biệt là lỗi model hoặc nhãn. Không gọi validation archive9 là benchmark độc lập đã chứng nhận.''')
code('''RUN_DIR = RUN_ROOT/RUN_ID
BEST = RUN_DIR/'weights/best.pt'
if not BEST.is_file() and (DRIVE_RUN/'weights/best.pt').is_file():
    saved = json.loads((DRIVE_RUN/'run-fingerprint.json').read_text())
    pr.check_resume_fingerprint(saved,pr.fingerprint(CTX,PRETRAINED,HELPER_FILE))
    pr.atomic_copy(DRIVE_RUN/'weights/best.pt',BEST)
if not BEST.is_file():
    print('Chưa có best.pt; chưa có metrics training.')
else:
    saved = json.loads((DRIVE_RUN/'run-fingerprint.json').read_text())
    pr.check_resume_fingerprint(saved,pr.fingerprint(CTX,PRETRAINED,HELPER_FILE))
    Validator = pr.make_validator(CTX)
    validator = Validator(args=dict(data=str(CTX['yaml']),split='val',imgsz=640,batch=CFG['batch'],
                                   device=CFG['device'],workers=CFG['workers'],half=False,augment=False,
                                   plots=True,save_json=False,save_txt=False),save_dir=RUN_DIR/'validation_best')
    actual = validator(model=str(BEST))
    metrics = {'precision':actual['metrics/precision(B)'],'recall':actual['metrics/recall(B)'],
               'mAP50':actual['metrics/mAP50(B)'],'mAP50_95':actual['metrics/mAP50-95(B)'],
               'split':'validation','semantic_status':'QA_PENDING','test_evaluated':False}
    pr.json_write(RUN_DIR/'validation-metrics.json',metrics)
    print(json.dumps(metrics,indent=2))
    result_csv = RUN_DIR/'results.csv'
    if not result_csv.exists() and (DRIVE_RUN/'results.csv').exists(): pr.atomic_copy(DRIVE_RUN/'results.csv',result_csv)
    if result_csv.exists():
        history = pd.read_csv(result_csv); history.columns = history.columns.str.strip()
        display(history.tail())
        cols = [c for c in history.columns if 'loss' in c or c.startswith('metrics/')]
        if cols: history.set_index('epoch')[cols].plot(subplots=True,figsize=(12,3*len(cols)),grid=True); plt.show()
    pr.sync_run(RUN_DIR,DRIVE_RUN)
''')

md('''## 11. Prediction và ground truth trong tọa độ ảnh gốc

Một số ảnh validation, chọn xác định theo seed. Đỏ = nhãn; xanh = prediction vượt ngưỡng minh họa 0,25. Ngưỡng này không được coi là đã tối ưu. Dùng adapter identity và model trực tiếp trên tensor, không gọi một predictor resize/normalize lần nữa. Bbox prediction được đưa về ảnh gốc bằng affine đã lưu.''')
code('''if not BEST.is_file():
    print('Chưa có best.pt để minh họa prediction.')
else:
    from ultralytics.utils.nms import non_max_suppression
    prediction_model = YOLO(str(BEST)).model.to(device).float().eval()
    examples_val = sorted(CTX['rows']['validation'],key=lambda r: hashlib.sha256((str(CFG['seed'])+r['image_id']).encode()).hexdigest())[:4]
    for row in examples_val:
        sample = load_sample(DATA_ROOT,row,task='detection',augmentation='identity',seed=CFG['seed'])
        tensor = torch.from_numpy(sample['image']).unsqueeze(0).to(device)
        with torch.inference_mode():
            raw = prediction_model(tensor)
            detections = non_max_suppression(raw,conf_thres=0.25,iou_thres=0.7,nc=1)[0]
        prediction_boxes = inverse_boxes(detections[:,:4].cpu().numpy(),sample['affine'])
        image_bytes = read_verified(DATA_ROOT,row['image'],row['image_sha256'])
        bgr = cv2.imdecode(np.frombuffer(image_bytes,np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
        fig,ax = plt.subplots(figsize=(12,7)); ax.imshow(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
        for color,boxes in [('red',sample['target']['source_boxes_xyxy']),('lime',prediction_boxes)]:
            for x1,y1,x2,y2 in boxes: ax.add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,color=color,linewidth=1.5))
        ax.set_title('Validation: đỏ GT / xanh prediction — nhãn còn chờ QA'); ax.axis('off')
        fig.savefig(RUN_DIR/f'prediction-{row["image_id"][:16]}.png',bbox_inches='tight'); plt.show()
    del prediction_model
    pr.sync_run(RUN_DIR,DRIVE_RUN)
''')

md('''## 12. Ghi nhận thí nghiệm và so sánh baseline

Mỗi run lưu fingerprint, cấu hình, phiên bản môi trường, nguồn/hash pretrained, membership, audit, mã preprocessing/trainer, checkpoint, log CSV và biểu đồ. Checkpoint `resume-last.pt` được giữ trước bước strip_optimizer của Ultralytics ở cuối run. best.pt/last.pt hoàn tất phục vụ inference; không giả định chúng còn optimizer để resume.

Để so sánh, chạy thêm COHORT=`vnlp_only` với RUN_ID khác và cùng cấu hình, rồi đưa hai validation-metrics.json vào bảng dưới. Không trộn initialization hoặc ngân sách giữa hai run. GPU có thể có sai khác số học; một seed chưa đủ chứng minh cải thiện tổng quát.

Không có metric trước khi chạy. Dataset vẫn chờ QA, notebook không tự triển khai hoặc đánh giá test.''')
code('''# Tùy chọn: điền đường dẫn hai kết quả thực để so sánh.
COMPARE_RUNS = []  # [DRIVE_ROOT/'runs'/'baseline-id', DRIVE_ROOT/'runs'/'merged-id']
comparison = []
fingerprints = []
for run_path in COMPARE_RUNS:
    run_path = Path(run_path)
    fp = json.loads((run_path/'run-fingerprint.json').read_text())
    met = json.loads((run_path/'validation-metrics.json').read_text())
    fingerprints.append(fp)
    comparison.append({'run':run_path.name,'cohort':fp['critical_config']['cohort'],**met})
if len(fingerprints)==2:
    a,b = fingerprints
    assert a['membership_sha256']['validation']==b['membership_sha256']['validation'], 'Validation khác nhau'
    assert a['pretrained_sha256']==b['pretrained_sha256'] and a['hyperparameters']==b['hyperparameters'], 'Initialization/budget khác nhau'
    assert a['environment']==b['environment'] and a['helper_sha256']==b['helper_sha256'], 'Môi trường/runtime khác nhau'
if comparison: display(pd.DataFrame(comparison))
else: print('Chưa nhập hai kết quả thực; không tạo bảng mAP giả.')
''')

md('''## Tài liệu và giới hạn

Hai báo cáo nguồn nằm trong DATA_ROOT/docs, QA trong DATA_ROOT/qa. Không coi kiểm ghép cặp/hình học là xác nhận semantic toàn bộ. Notebook không truy cập test hay thay nhãn/split.

- [Ultralytics: tùy chỉnh trainer](https://docs.ultralytics.com/usage/engine/) — thiết kế subclass; API được đối chiếu trực tiếp với bản 8.3.241 đã pin.
- [Ultralytics: training và resume](https://docs.ultralytics.com/modes/train/) — tài liệu hiện tại có thể khác bản đã pin, không tự sao chép tham số phiên bản mới.
- [Colab FAQ](https://research.google.com/colaboratory/faq.html) — runtime và dữ liệu local có thể mất; checkpoint cần đồng bộ Drive.

GPU Colab, mount Drive, tải thư viện và huấn luyện đủ 50 epoch cần được xác minh trong phiên của bạn. Kiểm tra local được bàn giao riêng, không giả làm kết quả Colab.''')

nb = nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
    'language_info':{'name':'python'},'colab':{'name':OUT.name,'provenance':[]},'accelerator':'GPU'})
nbf.validate(nb)
OUT.parent.mkdir(parents=True,exist_ok=True)
nbf.write(nb,OUT)
for cell in cells:
    if cell.cell_type=='code': compile(cell.source,'notebook-cell','exec')
print(json.dumps({'notebook':str(OUT),'cells':len(cells),'code_cells':sum(c.cell_type=='code' for c in cells),
                  'helper_sha256':helper_sha,'expected_zip_sha256':archive_sha},indent=2))
