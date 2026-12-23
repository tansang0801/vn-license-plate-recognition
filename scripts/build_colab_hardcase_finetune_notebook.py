"""Author the fine-tune notebook; never execute setup/download/train cells here."""
from pathlib import Path
from copy import deepcopy
import ast
import hashlib
import json
import nbformat as nbf

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'notebooks/train_yolo11n_hardcases_finetune.ipynb'
AUDIT=ROOT/'artifacts/hardcase-finetune-20261016-v002/integration-audit.json'
nb=nbf.read(ROOT/'notebooks/train_vnlp_archive9_augmentation_b.ipynb',4)
cells=deepcopy(nb.cells)
helpers={name:(ROOT/'notebooks'/name).read_text(encoding='utf-8') for name in
         ('colab_plate_runtime.py','plate_geometry_augmentation.py','colab_plate_aug_runtime.py','colab_hardcase_finetune.py')}
hashes={name:hashlib.sha256(s.encode()).hexdigest() for name,s in helpers.items()}
integration=json.loads(AUDIT.read_text(encoding='utf-8'))
for cell in cells:
    if cell.cell_type=='code': cell.outputs=[];cell.execution_count=None

cells[0].source='''# Fine-tune YOLO11n640 — dữ liệu bổ sung đã duyệt

Google Colab · một GPU NVIDIA A100 · phiên bản 16/10/2026.

**Train 30.151 ảnh = 29.942 ảnh sealed VNLP+archive9 + 209 ảnh bổ sung/639 bbox.**
Validation giữ đúng **3.723 ảnh cũ**. Khởi tạo từ **best.pt augmentation B hiện tại**,
không tải COCO và không tiếp tục run cũ. Notebook tự chứa bốn helper và hồ sơ kiểm
tích hợp. Cần upload hai ZIP và best.pt vào Drive tài khoản mới.

Gói209 đã gồm74ảnh cũ: chỉ nạp ZIP209mộtlần, không cộng thêm ZIP74.
Giữ membership/group cũ và trạng thái nguồn. Gói74 cũ đã để riêng16ảnh thiếu bbox,
17 ảnh đã loại hoặc 1 ảnh trùng test vào train. Test chỉ có metadata ở parent;
notebook không có test loader và RUN_TEST luôn bị chặn trước đọc ảnh/nhãn test.

Đây là **thử nghiệm fine-tune**, chưa phải kết quả cải thiện đã xác nhận. Gói209 =74 ảnh cũ đã duyệt +135ảnh mới có nhãn định vị AI, không suy thành đã duyệt từngbbox.
Giữ50cờ nhãnnháp,5ảnh từngloại đãđưa lại,14cờ pHash gần validation/test/cùngnhóm.
Không tựlọc hoặc đổi các cờ thành nhãn sạch. Chưa có ảnh nền nhãn rỗng hay tập hard-case độc lập. Nhãn cũ còn
QA_PENDING/26 ứng viên partial plate. Các ảnh bổ sung đã dùng để sửa model
không còn là test độc lập. Có một ảnh test cũ đã được nhìn trong app trước khi
phát hiện membership; ảnh đó đã loại khỏi gói mới, không coi toàn test là chưa từng nhìn.

Thứ tự: cấu hình → setup → helper → mount/stage → ghép/kiểm → preview/xác nhận
→ smoke GPU → pilot tùy chọn → bật train → validation trước/sau → lưu/export.
Mặc định train/pilot/đánh giá cuối đều tắt; không dùng Run all để tự bật train.'''

cells[1].source='''## 1. Cấu hình — sửa đường dẫn tại đây

Trên Drive **tài khoản mới**, tạo TLCN/datasets và TLCN/models/detection rồi
upload đúng ba tệp ở README-hardcases-finetune.md. Mount Drive bằng tài khoản
chứa chúng. Đường dẫn /content/drive/MyDrive không mang số tài khoản authuser.

Lần đầu giữ RESUME_PATH=None và RUN_TRAINING=False. Run ID mới không ghi đè
run cũ. Khi mất phiên giữ nguyên config/run ID; chạy các bước kiểm lại rồi dùng
cell resume riêng ngay trước train. Không đổi batch/LR/epoch giữa chừng.

Cấu hình khởi điểm: 20 epoch/patience5, batch8/FP32, SGD lr0=0,001/lrf=0,1,
warmup1. nbs=batch nên accumulate=1: tránh gradient dở dang ở mốc resume epoch.
Đây là recipe mới, không phải phép đối chứng chỉ thay dữ liệu so run lịch sử.
Mỗi epoch đọc đủ 29.942 cũ +209 bổ sung đúng một lần, không oversample ngầm.
Tối đa 75.380 optimizer updates, 603.020 ảnh/4.180 lượt ảnh bổ sung nếu đủ20epoch;
early stop có thể giảm. augmentation B giữ như trước; LR thực và số lượt thấy được log.'''

cells[2].source='''from pathlib import Path
import sys, json, hashlib, shutil, os

DRIVE_ROOT = Path('/content/drive/MyDrive/TLCN')
ZIP_DATA_PATH = DRIVE_ROOT/'datasets/vnlp_archive9_20261007-v001_colab.zip'
SUPPLEMENT_ZIP_PATH = DRIVE_ROOT/'datasets/detection_supplement_209_20261016_v002.zip'
INITIAL_WEIGHTS = DRIVE_ROOT/'models/detection/best.pt'
DATA_ROOT = Path('/content/datasets/parent-20261007-v001')
SUPPLEMENT_ROOT = Path('/content/datasets/supplement-20261016-v002')
MERGED_ROOT = Path('/content/datasets/merged-hardcases-20261016-v002')
WORK_ROOT = Path('/content/hardcase_work')
RUN_ROOT = Path('/content/hardcase_runs')
MODEL = 'yolo11n.pt'  # Kiến trúc; KHÔNG tải file COCO tên này.
RUN_ID = 'merged-yolo11n-hardcases209-s20261007-20261016-v002'
RUN_SETUP = True
RUN_TRAINING = False
RUN_PILOT = False
RUN_RESUME_PROBE = False
RUN_EVALUATION = False
RUN_TEST = False  # Không có test loader trong notebook này.
RESUME_PATH = None
FULL_HASH_CHECK = True
SAMPLE_N = 48
EXPECTED_CORE = {'torch':'2.11.0+cu130', 'torchvision':'0.26.0+cu130'}
# Stack tham chiếu từ run augmentation B. Nếu Colab khác: xem inventory và
# chủ động chốt EXPECTED_CORE đúng cặp tương thích cho run mới, không sửa khi resume.
GEOMETRY_AUGMENTATION = dict(probability=.5,scale_min=.7,scale_max=1.3,
    degrees=5.,translate=.05,min_visibility=.9,min_side_px=2.,max_attempts=8)
CFG = dict(cohort='merged',model=MODEL,imgsz=640,epochs=20,batch=8,nbs=8,
    patience=5,seed=20261007,workers=2,device='0',run_root=str(RUN_ROOT),run_id=RUN_ID,
    lr0=.001,lrf=.1,warmup_epochs=1.,supplement_repeat=1,
    augmentation_profile='B',geometry_augmentation=GEOMETRY_AUGMENTATION.copy())
DRIVE_RUN = DRIVE_ROOT/'runs'/RUN_ID
assert not RUN_TEST, 'Test bị khóa; cần protocol cuối riêng, không bật tại notebook này.'
print(json.dumps(CFG,indent=2,ensure_ascii=False))
print('Drive inputs:',ZIP_DATA_PATH,SUPPLEMENT_ZIP_PATH,INITIAL_WEIGHTS,sep='\\n')
print('Train:',RUN_TRAINING,'| Resume:',RESUME_PATH,'| Run:',DRIVE_RUN)'''

cells[3].source='''## 2. Setup có pin và inventory môi trường

Chỉ chạy trên Colab. Giữ Torch/TorchVision do runtime cung cấp và kiểm đúng
EXPECTED_CORE đã chốt trong cấu hình. Setup không tự thay CUDA/Torch. Pin các
thư viện đầu vào/trainer dưới đây; lưu pip report, full freeze, pip check và thông
tin driver/GPU/Python/RAM/disk. Pip check toàn Colab có thể báo app nền không
liên quan; lưu output đầy đủ, kiểm nghiêm các package sử dụng và CUDA NMS ở smoke.

Sau khi setup đổi thư viện đã import, cell yêu cầu **Restart session**. Sau restart
đặt RUN_SETUP=False rồi chạy lại từ cấu hình, không cài chồng tiếp vào bộ nhớ cũ.
Nếu Torch/vision khác tham chiếu, inventory vẫn hiển thị; train dừng trước khi chạy.
Chốt stack mới có chủ đích và run ID mới nếu cần, không bỏ kiểm version để resume.'''

cells[4].source='''import subprocess, importlib.metadata as metadata, importlib.util, platform
WORK_ROOT.mkdir(parents=True,exist_ok=True)
assert (3,10) <= sys.version_info[:2] <= (3,13), 'Dùng Python 3.10–3.13 đã có wheel cho stack này.'
PINS = {'numpy':'2.2.6','opencv-python-headless':'4.12.0.88','Pillow':'11.0.0',
        'ultralytics':'8.3.241','ultralytics-thop':'2.0.18','psutil':'7.0.0',
        'PyYAML':'6.0.3','requests':'2.32.3','tqdm':'4.67.1','scipy':'1.15.3',
        'matplotlib':'3.10.3','pandas':'2.2.3','seaborn':'0.13.2','polars':'1.36.1',
        'polars-runtime-32':'1.36.1'}
torch_before={n:metadata.version(n) for n in ('torch','torchvision')}
loaded={m:getattr(sys.modules.get(m),'__version__',None) for m in ('numpy','cv2','PIL','ultralytics')}
if RUN_SETUP:
    subprocess.run([sys.executable,'-m','pip','install','--no-deps','--force-reinstall',
        *[f'{n}=={v}' for n,v in PINS.items()], '--report',str(WORK_ROOT/'pip-install-report.json')],check=True)
assert torch_before=={n:metadata.version(n) for n in ('torch','torchvision')}, 'Torch stack thay đổi.'
for n,v in PINS.items(): assert metadata.version(n)==v, f'{n}: cần {v}; bật RUN_SETUP trên Colab.'
if RUN_SETUP and any(m=='polars' or m.startswith(('polars.','_polars_runtime_')) for m in sys.modules):
    raise RuntimeError('Polars đã được nạp trước khi cài lại binary. Restart session, RUN_SETUP=False rồi kiểm setup; không chạy lại train đã hoàn tất.')
if 'polars' in sys.modules and getattr(sys.modules['polars'],'__version__',None)!=PINS['polars']:
    raise RuntimeError('Polars trong bộ nhớ khác phiên bản đã cài: restart session trước khi tiếp tục.')
# A version string/import alone does not exercise the Rust Series/DataFrame backend.
POLARS_PROBE = r"""import io, json, polars as pl
frame = pl.DataFrame({'epoch':[1,2], 'metric':[0.5,0.6]})
restored = pl.read_csv(io.StringIO(frame.write_csv()))
assert restored.shape == (2,2) and restored['metric'].to_list() == [0.5,0.6]
print(json.dumps({'version':pl.__version__,'series_dataframe_csv':'PASS'}))
"""
polars_probe=subprocess.run([sys.executable,'-I','-c',POLARS_PROBE],capture_output=True,text=True)
(WORK_ROOT/'polars-backend-check.json').write_text(json.dumps(dict(exit_code=polars_probe.returncode,
    stdout=polars_probe.stdout,stderr=polars_probe.stderr),indent=2),encoding='utf-8')
assert polars_probe.returncode==0, 'POLARS_BACKEND_FAILED: '+polars_probe.stderr+'; không train khi backend lỗi.'
expected_loaded={'numpy':'2.2.6','cv2':'4.12.0','PIL':'11.0.0','ultralytics':'8.3.241'}
stale={m:v for m,v in loaded.items() if v and v!=expected_loaded[m]}
if stale: raise RuntimeError(f'Đã cài nhưng module trong bộ nhớ còn bản cũ {stale}. Restart session, RUN_SETUP=False, chạy lại từ cấu hình.')
import torch, torchvision, numpy as np, cv2, pandas as pd, matplotlib.pyplot as plt, ultralytics, psutil
import PIL
actual_loaded={'numpy':np.__version__,'cv2':cv2.__version__,'PIL':PIL.__version__,'ultralytics':ultralytics.__version__}
assert actual_loaded==expected_loaded, f'Binary/import khác pin: {actual_loaded}. Restart và kiểm setup; không tiếp tục với cv2/Pillow trộn phiên bản.'
assert torch.__version__==metadata.version('torch') and torchvision.__version__==metadata.version('torchvision')
REFERENCE_CORE_MATCH=all(metadata.version(k)==v for k,v in EXPECTED_CORE.items())
check=subprocess.run([sys.executable,'-m','pip','check'],capture_output=True,text=True)
freeze=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True)
ENV=dict(python=sys.version,platform=platform.platform(),torch=torch.__version__,torchvision=torchvision.__version__,
    cuda_runtime=torch.version.cuda,cuda_available=torch.cuda.is_available(),cpu_count=os.cpu_count(),
    ram_available_GB=psutil.virtual_memory().available/1e9,disk_free_GB=shutil.disk_usage('/content').free/1e9,
    full_resolved_versions=freeze,pins=PINS,expected_core=EXPECTED_CORE,reference_core_match=REFERENCE_CORE_MATCH,
    pip_check_exit=check.returncode,pip_check_stdout=check.stdout,pip_check_stderr=check.stderr,
    ultralytics_source_tag='v8.3.241',ultralytics_source_commit='bf4668affcacc61f390f0f3fcdb456ae0fcf6875')
if shutil.which('nvidia-smi'):
    ENV['gpu_driver']=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader'],text=True).strip()
if torch.cuda.is_available():
    ENV.update(gpu=torch.cuda.get_device_name(0),gpu_vram_bytes=torch.cuda.get_device_properties(0).total_memory,
               gpu_count=torch.cuda.device_count(),cuda_capability=list(torch.cuda.get_device_capability(0)))
(WORK_ROOT/'environment.json').write_text(json.dumps(ENV,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in ENV.items() if k!='full_resolved_versions'},indent=2))
print('Core đúng cấu hình:',REFERENCE_CORE_MATCH)
if not REFERENCE_CORE_MATCH: print('Dừng trước train. Đọc inventory; chốt EXPECTED_CORE và run mới nếu đổi stack.')'''

cells[5].source='''## 3. Helper và hồ sơ tích hợp được nhúng

Bốn module đầy đủ có SHA256; không cần upload mã phụ. Adapter parent được
kiểm hash và giữ nguyên. Hồ sơ tích hợp đã kiểm pixel/hash toàn train/validation
cũ, pHash/source-byte cached gồm metadata test; không đọc payload test. Không
coi pHash là bằng chứng tuyệt đối về cùng cảnh. Giữ group người dùng xác nhận.'''
cells[6].source='''WORK_ROOT.mkdir(parents=True,exist_ok=True)
HELPER_SOURCES = '''+repr(helpers)+'''
HELPER_HASHES = '''+repr(hashes)+'''
INTEGRATION_AUDIT = '''+repr(integration)+'''
if '_LOADED_HELPER_HASHES' in globals() and _LOADED_HELPER_HASHES!=HELPER_HASHES:
    raise RuntimeError('Helper đổi trong phiên; restart trước khi tiếp tục.')
for name,text in HELPER_SOURCES.items():
    path=WORK_ROOT/name;path.write_text(text,encoding='utf-8')
    assert hashlib.sha256(path.read_bytes()).hexdigest()==HELPER_HASHES[name]
sys.path.insert(0,str(WORK_ROOT))
import colab_hardcase_finetune as pr
assert pr.source_hashes()==HELPER_HASHES, 'Helper trong bộ nhớ không khớp; restart.'
HELPER_FILE=WORK_ROOT/'colab_hardcase_finetune.py'
_LOADED_HELPER_HASHES=HELPER_HASHES.copy()
pr.json_write(WORK_ROOT/'integration-audit.json',INTEGRATION_AUDIT)
print('Helpers:',HELPER_HASHES)

def save_preflight(phase_name):
    from datetime import datetime,timezone
    from uuid import uuid4
    assert Path('/content/drive/MyDrive').is_dir(),'Mount Drive trước.'
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid4().hex[:8]
    target=DRIVE_ROOT/'preflight'/RUN_ID/(stamp+'-'+phase_name)
    target.mkdir(parents=True,exist_ok=False)
    saved={}
    roots=[WORK_ROOT]+([CTX['work']] if 'CTX' in globals() else [])
    for index,root in enumerate(roots):
        for source in root.glob('*'):
            if source.is_file() and source.suffix in ('.json','.png'):
                rel=Path(str(index))/source.name
                pr.atomic_copy(source,target/rel)
                assert pr.sha256(source)==pr.sha256(target/rel)
                saved[rel.as_posix()]=pr.sha256(source)
    updates=RESUME_PROBE_REPORT['optimizer_updates'] if phase_name=='resume-probe' else 0
    pr.json_write(target/'event.json',dict(phase=phase_name,timestamp_utc=stamp,config=CFG,
        saved_sha256=saved,helper_sha256=HELPER_HASHES,optimizer_updates=updates,test_payload_reads=0,
        diagnostic_only=True,main_run_optimizer_updates=0))
    print('Preflight đã lưu và đọc lại:',target)
    return target'''

cells[7].source='''## 4. Mount Drive, copy hai ZIP và checkpoint, giải nén local

Đây là hai gói đã có; không cần tạo lại ZIP 3,5GB. Gói209 không dùng độc lập làm
dataset train/val. Kiểm SHA256 từng archive trước giải nén, giới hạn entry theo
manifest. Thiếu file sẽ in đúng đường dẫn để sửa. Sau đó ghép trên /content;
không train trực tiếp trên Drive. Stage thiếu marker do giải nén ngắt: dùng đường
dẫn stage mới, không tự xóa hoặc giải nén đè. Kiểm lại hash ảnh/nhãn ở audit sau.'''
cells[8].source='''from pathlib import Path
from google.colab import drive
assert not RUN_TEST, 'Không cho phép mở test ở notebook này.'
drive.mount('/content/drive')
for p in (ZIP_DATA_PATH,SUPPLEMENT_ZIP_PATH,INITIAL_WEIGHTS):
    print(p,'| file:',p.is_file())
    if not p.is_file(): raise FileNotFoundError(f'Thiếu {p}; kiểm tài khoản mount Drive và dùng Files > Copy path.')
for p in (DATA_ROOT,SUPPLEMENT_ROOT,MERGED_ROOT,WORK_ROOT,RUN_ROOT):
    assert p.resolve().is_relative_to(Path('/content')) and not p.resolve().is_relative_to(Path('/content/drive')), 'Stage/run phải local /content.'
DATA_ROOT.parent.mkdir(parents=True,exist_ok=True)
pr.stage(ZIP_DATA_PATH,DATA_ROOT,WORK_ROOT/'parent.zip','parent')
pr.stage(SUPPLEMENT_ZIP_PATH,SUPPLEMENT_ROOT,WORK_ROOT/'supplement.zip','supplement')
assert pr.sha256(INITIAL_WEIGHTS)==pr.INITIAL_SHA, 'Sai best.pt khởi tạo; không tự chọn model khác.'
PRETRAINED=WORK_ROOT/'initial-augmentation-B-best.pt'
pr.atomic_copy(INITIAL_WEIGHTS,PRETRAINED)
assert pr.sha256(PRETRAINED)==pr.INITIAL_SHA
pr.json_write(WORK_ROOT/'initialization.json',dict(source=str(INITIAL_WEIGHTS),sha256=pr.INITIAL_SHA,
    parent_run='merged-yolo11n-augB-s20261007-20261011-v001',new_optimizer=True,adaptation='none; native single-class YOLO11n weights',
    pretrained_source='user-trained augmentation-B best; historical COCO initialization inherited'))
save_preflight('stage')'''

cells[9].source='''## 5. Ghép đúng 209 ảnh, giữ nguyên validation và membership cũ

Tạo derivative local bằng hardlink hoặc bản copy; không sửa parent/supplement.
Manifest mới thêm prefix ID có mapping nguồn, không thay group/split parent.
Tên group bổ sung có namespace để tránh trùng ID ngẫu nhiên; vẫn giữ origin_group_id.
Số lượng bắt buộc 30.151 train/3.723 val,209 supplemental/639bbox.
14cờ eval/related vẫn nằm trong train theo ZIP đã chọn; đây chưa phải kết luận trùng,
nhưng không được khẳng định validation độc lập hoàn toàn. Không đọc test để rà bằng mắt. Filelist train/val
và YAML mới không chứa khóa test. Manifest parent chỉ là nguồn provenance.
Giữ các hạn chế QA cũ; không tự sửa 26 ứng viên partial plate.'''
cells[10].source='''assert not RUN_TEST, 'Test bị khóa trước mọi phase dữ liệu.'
CTX=pr.prepare_context(DATA_ROOT,SUPPLEMENT_ROOT,MERGED_ROOT,WORK_ROOT/RUN_ID,CFG,INTEGRATION_AUDIT)
pr.json_write(CTX['work']/'environment.json',ENV)
pr.atomic_copy(WORK_ROOT/'initialization.json',CTX['work']/'initialization.json')
print('Số ảnh dùng:',{p:len(rr) for p,rr in CTX['rows'].items()})
print('Bổ sung:',len(CTX['supplement_rows']),'ảnh /639bbox')
print(CTX['yaml'].read_text())
print('Sampling:',(CTX['work']/'sampling.json').read_text())
print('Không mở test. Parent QA pending; bổ sung giữ50draft/5reincluded/14overlap flags.')
pr.json_write(CTX['work']/'source-review-flags.json',INTEGRATION_AUDIT['source_review_flags'])
display(pd.DataFrame(INTEGRATION_AUDIT['source_review_flags']))'''
cells[11].source='''## 6. Audit đầy đủ hash/nhãn/decode

Kiểm 33.874 cặp/34.439 bbox, mọi SHA ảnh và nhãn, class0, kích thước và bbox trong
ảnh. Sai một cặp là dừng; không tự bỏ mẫu. FULL_HASH_CHECK bắt buộc True ở phiên
tích hợp này. Pixel overlap toàn parent train/val đã kiểm local và binding hồ sơ
nhúng được kiểm lại; test chỉ qua metadata cached. Không khẳng định không cùng
cảnh chỉ từ pixel/pHash. Quyết định group người dùng giữ nguyên.'''

# Audit invocation already uses pr.audit_inputs and the new helper requires full checking.
cells[14].source=cells[14].source.replace("pr.attach_adapter(DATA_ROOT)","pr.attach_adapter(MERGED_ROOT)")
cells[14].source=cells[14].source.replace("preview_train = sorted(CTX['rows']['train'],", "preview_train = sorted(CTX['rows']['train'][:-209],")
cells[14].source=cells[14].source.replace("[:8]\nfor row", "[:4]+CTX['supplement_rows'][:3]+CTX['supplement_rows'][74:80]\nfor row")
cells[14].source=cells[14].source.replace('read_verified(DATA_ROOT,','read_verified(MERGED_ROOT,')
cells[13].source+='\n\nPreview gồm 4 ảnh train cũ +3 ảnh bổ sung cũ +6 ảnh mới +1 validation. Đỏ là GT, xanh GT sau biến đổi. Không lấy prediction làm nhãn.'
cells[13].source+='''

**Cảnh báo nội dung đã nhìn thấy khi bàn giao:** ảnh bổ sung
`tim-ten-chu-xe-qua-bien-so.jpg` / `img_ace47905dc39f4de45f9364849fd6d25`
đang có bbox class plate quanh bảng tên mẫu xe **COOLRAY**. Đây không phải
biển đăng ký Việt Nam nhìn thấy trong ảnh. Giữ nguyên nhãn nguồn theo quyết định
đã lưu; không tự loại/sửa ảnh. Cần rà và chốt quy tắc mục tiêu trước train để
tránh dạy model nhận bảng tên xe là biển. Nếu sửa/loại, phải tạo snapshot/gói mới,
cập nhật manifest/hash/count tương ứng; không bỏ kiểm SHA để chạy gói đã sửa.
Ảnh này nằm trong preview bổ sung bên dưới. Không tự coi bộ209 sạch nhãn
chỉ vì checksum/hình học đã PASS.'''
cells[14].source+='''
CONTENT_REVIEW = [{'image_id':'img_ace47905dc39f4de45f9364849fd6d25',
    'name':'tim-ten-chu-xe-qua-bien-so.jpg','observation':'GT box covers COOLRAY model-name panel, not a visible Vietnamese registration plate',
    'action':'needs target-policy/label review before training; source decision unchanged'}]
pr.json_write(CTX['work']/'label-content-review.json',CONTENT_REVIEW)
display(pd.DataFrame(CONTENT_REVIEW))'''
cells[14].source=cells[14].source.replace("save_preflight('preview')",'')+"\nsave_preflight('preview')"
cells[15].source+='Ảnh mới có50nhãn nháp,5ảnh đưa lại và14cờgần eval; xác nhậnpreview không được ghi thành tất cả nhãn đã được duyệt. \n\nXem cả cảnh báo COOLRAY ở trên trước khi xác nhận. Đặt True chỉ sau khi đã rà và chốt cách xử lý nhãn nghi vấn; checksum PASS không phải xác nhận đúng nội dung.'

cells[17].source='''## 8. Smoke GPU — đúng checkpoint hiện tại, không tải COCO

Kiểm native YOLO11n head1 lớp, không bỏ trọng số head khi khởi tạo. Forward
train/val và CUDA NMS; loss/backward FP32 trên model tạm. Không optimizer update,
không lấy model smoke làm initialization train. Chạy lại nếu config thay đổi.
Smoke thành công mới xác nhận CUDA/model forward trong phiên Colab của bạn.'''
original=cells[18].source
start=original.index("official = YOLO(str(PRETRAINED))")
cells[18].source='''from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel
from ultralytics.cfg import get_cfg
from ultralytics.utils import SETTINGS
for key in ('wandb','mlflow','comet','clearml','neptune','tensorboard','dvc','sync','hub'):
    if key in SETTINGS: SETTINGS.update({key:False})
assert PRETRAINED.is_file() and pr.sha256(PRETRAINED)==pr.INITIAL_SHA
assert torch.cuda.is_available() and torch.cuda.device_count()==1 and 'A100' in torch.cuda.get_device_name(0), 'Chọn một GPU A100.'
assert REFERENCE_CORE_MATCH, 'Core khác cấu hình đã chốt; đọc inventory trước khi tiếp tục.'
'''+original[start:]
cells[18].source=cells[18].source.replace("assert official.task == 'detect'", "assert official.task == 'detect' and official.model.model[-1].nc==1 and official.model.yaml.get('scale')=='n', 'Cần native YOLO11n/plate1 lớp.'")
cells[18].source=cells[18].source.replace('diagnostic = diagnostic.to(device)', '''assert all(torch.equal(v,official.model.state_dict()[k]) for k,v in diagnostic.state_dict().items()), 'Khởi tạo làm mất/đổi weights.'
diagnostic = diagnostic.to(device)''')
cells[18].source=cells[18].source.replace("for partition in ('train','validation'):","for partition in ('train','validation'):")
cells[18].source=cells[18].source.replace("batch = next(iter(pr.make_loader(CTX,partition,batch=1,workers=0)))", "fixture_ctx=dict(CTX,rows={**CTX['rows'],'train':[CTX['supplement_rows'][0],CTX['supplement_rows'][74]]})\n    batch = next(iter(pr.make_loader(fixture_ctx,partition,batch=1,workers=0)))")
cells[18].source=cells[18].source.replace("pr.make_loader(CTX,'train',batch=2,workers=0)", "pr.make_loader(fixture_ctx,'train',batch=2,workers=0)")
cells[18].source=cells[18].source.replace("SMOKE_EVIDENCE = dict(","SMOKE_EVIDENCE = dict(initialization_sha256=pr.INITIAL_SHA,supplement_examples=True,")

cells[21].source='''## 9. Train run fine-tune mới / resume chính run này

RUN_TRAINING=False mặc định. Bật riêng ngay trước cell train sau audit, preview
và smoke GPU PASS. Mọi checkpoint/metrics log vào run ID mới. Best chọn theo
mAP50–95 validation (fitness của Ultralytics8.3.241). Training model và EMA riêng;
không dùng quy tắc S8 final-EMA cho run fine-tune này.

Mỗi epoch giữ training weights FP32, EMA FP32, optimizer momentum FP32,
scheduler/scaler/epoch/globalstep/RNG/sampler/earlystop, hash/config/env/source.
Checkpoint/log đồng bộ Drive có đọc lại SHA. Mỗi mốc epoch có **generation bất
biến**; nếu sync root bị ngắt vẫn dùng generation đã commit trước đó.

Mất phiên: chạy lại setup/stage/audit/preview/smoke cùng config. Chạy cell chọn
resume ngay dưới đây, rồi chạy train; không đổi RUN_ID/batch/LR/epoch. File
best.pt dùng inference, không phải resume. Không ghi đè run đã tồn tại.
Khôi phục tại cuối epoch, mất các bước dở dang sau mốc lưu. Chưa cam kết bitwise
GPU; cần probe Colab thật để xác minh resume qua phiên. Lỗi NaN dừng, không tự
đổi model/LR/batch hay khôi phục EMA âm thầm.'''
resume_md=nbf.v4.new_markdown_cell('''### Chọn resume sau khi mất phiên (bỏ qua nếu chạy lần đầu)

Chỉ chạy cell sau nếu muốn tiếp tục chính run fine-tune bị ngắt. Lần đầu giữ
RESUME_PATH=None trong cấu hình. Run đã completed không resume; chạy cell đánh giá
hoặc chọn run fine-tune mới khi có kế hoạch tiếp theo.''')
resume_code=nbf.v4.new_code_cell('''RESUME_EXISTING_RUN = False  # Đổi True chỉ khi tiếp tục run này bị ngắt.
if RESUME_EXISTING_RUN:
    RESUME_PATH=pr.latest_resume(DRIVE_RUN)
    print('Resume đầy đủ từ generation đã verify:',RESUME_PATH)
else:
    print('Lần đầu: RESUME_PATH =',RESUME_PATH)''')

cells[22].source=cells[22].source.replace("    assert REFERENCE_CORE_MATCH", "    assert not RUN_TEST, 'Test bị khóa.'\n    assert REFERENCE_CORE_MATCH")
cells[22].source=cells[22].source.replace("    import logging", "    pr.json_write(RUN_DIR/'training-status.json',dict(status='running',run_id=RUN_ID))\n    pr.sync_run(RUN_DIR,DRIVE_RUN)\n    import logging")
cells[22].source=cells[22].source.replace('        TRAIN_RAN = True', '''        TRAIN_RAN = True
        pr.json_write(RUN_DIR/'training-status.json',dict(status='completed',run_id=RUN_ID,
            epochs_completed=trainer.epoch+1,global_step=trainer.global_step,test_evaluated=False))''')
cells[22].source=cells[22].source.replace('    finally:\n', '''    except BaseException as exc:
        pr.json_write(RUN_DIR/'training-status.json',dict(status='interrupted_or_failed',run_id=RUN_ID,
            error=repr(exc),global_step=trainer.global_step))
        raise
    finally:
''')
# The OutOfMemory handler remains informative; all statuses fall through finally sync.
cells[22].source=cells[22].source.replace("        raise RuntimeError('GPU thiếu bộ nhớ.", "        pr.json_write(RUN_DIR/'training-status.json',dict(status='interrupted_or_failed',error='CUDA OOM'))\n        raise RuntimeError('GPU thiếu bộ nhớ.")

cells[23].source='''## 10. Đánh giá trước/sau trên toàn validation cũ

Mặc định RUN_EVALUATION=False. Khi muốn đánh giá, bật True rồi chạy cell sau.
Đánh giá **cả checkpoint khởi tạo và best fine-tune** trên cùng3.723 ảnh, cùng
loader identity/FP32/input640, NMS IoU0,7 và confidence floor0,001 cho đường PR.
Không lọc mẫu khó; không dùng209ảnh train bổ sung làm validation/test. Không nhân
điểm detector với OCR. Kết quả chưa chứng minh chất lượng trên cảnh thực ngoài miền.
Các ảnh dùng debug trước đây không phải test cuối độc lập.'''
cells[24].source='''RUN_DIR=RUN_ROOT/RUN_ID
BEST=RUN_DIR/'weights/best.pt'
if not RUN_EVALUATION:
    print('Đánh giá tắt. Đổi RUN_EVALUATION=True khi chủ động đánh giá full validation.')
else:
    assert not RUN_TEST and len(CTX['rows']['validation'])==3723
    if not BEST.is_file():
        assert (DRIVE_RUN/'weights/best.pt').is_file(),'Chưa có best fine-tune; không tạo metrics giả.'
        saved=json.loads((DRIVE_RUN/'run-fingerprint.json').read_text())
        pr.check_resume_fingerprint(saved,pr.fingerprint(CTX,PRETRAINED))
        pr.atomic_copy(DRIVE_RUN/'weights/best.pt',BEST)
    results=[]
    for name,checkpoint in [('initial',PRETRAINED),('finetuned_best',BEST)]:
        Validator=pr.make_validator(CTX)
        validator=Validator(args=dict(data=str(CTX['yaml']),split='val',imgsz=640,batch=CFG['batch'],
            device=CFG['device'],workers=CFG['workers'],half=False,augment=False,conf=.001,iou=.7,
            plots=True,save_json=False,save_txt=False),save_dir=RUN_DIR/f'validation_{name}')
        actual=validator(model=str(checkpoint))
        result=dict(model=name,checkpoint_sha256=pr.sha256(checkpoint),validation_images=3723,
            precision=actual['metrics/precision(B)'],recall=actual['metrics/recall(B)'],
            mAP50=actual['metrics/mAP50(B)'],mAP50_95=actual['metrics/mAP50-95(B)'],
            test_evaluated=False,old_semantic_status='QA_PENDING')
        result.update(supplement_human_reviewed=74,supplement_ai_localized=135,
            draft_labels_retained=50,eval_related_phash_flags_retained=14,
            validation_independence='not established; retained overlap candidates are not confirmed duplicates')
        results.append(result);pr.json_write(RUN_DIR/f'validation-{name}.json',result)
    pr.json_write(RUN_DIR/'validation-comparison.json',results)
    display(pd.DataFrame(results))
    if not (RUN_DIR/'results.csv').is_file() and (DRIVE_RUN/'results.csv').is_file():
        pr.atomic_copy(DRIVE_RUN/'results.csv',RUN_DIR/'results.csv')
    if (RUN_DIR/'results.csv').is_file():
        history=pd.read_csv(RUN_DIR/'results.csv');history.columns=history.columns.str.strip()
        display(history.tail())
        cols=[c for c in history.columns if 'loss' in c or c.startswith(('metrics/','lr/'))]
        if cols:
            history.set_index('epoch')[cols].plot(subplots=True,figsize=(12,3*len(cols)),grid=True)
            plt.savefig(RUN_DIR/'metrics-and-lr.png',bbox_inches='tight');plt.show()
    pr.sync_run(RUN_DIR,DRIVE_RUN)'''
cells[26].source=cells[26].source.replace("if not BEST.is_file():", "if not RUN_EVALUATION or not BEST.is_file():")
cells[26].source=cells[26].source.replace('load_sample(DATA_ROOT,','load_sample(MERGED_ROOT,').replace('read_verified(DATA_ROOT,','read_verified(MERGED_ROOT,')
cells[27].source='''## 12. Kiểm bản lưu Drive và file mang vào app

best.pt là model inference được chọn bằng validation; resume-last.pt ở generation
giữ đủ trạng thái train. Sau train/evaluation, đọc lại bản Drive và so hash, xuất
export-receipt.json. Chưa tự thay model trong app; giữ best cũ để so sánh.
Không kết luận209ảnh đủ hoặc model tốt hơn cho đến khi có kết quả validation và
bộ ảnh thực độc lập đã gán GT. Nếu cần giảm nhận nhầm, bổ sung ảnh nền đúng nhãn
và cảnh mới qua duyệt; không tự đổi nhãn/cắt lớp hay threshold theo test.'''
cells[28].source='''if not (DRIVE_RUN/'weights/best.pt').is_file():
    print('Chưa có checkpoint fine-tune trên Drive; không export model giả.')
else:
    if RUN_DIR.exists(): pr.sync_run(RUN_DIR,DRIVE_RUN)
    receipt=json.loads((DRIVE_RUN/'sync-receipt.json').read_text())
    for rel,digest in receipt['files'].items():
        assert pr.sha256(DRIVE_RUN/rel)==digest, f'Bản Drive thay đổi: {rel}'
    assert 'weights/best.pt' in receipt['files'] and 'weights/resume-last.pt' in receipt['files']
    export=dict(model=str(DRIVE_RUN/'weights/best.pt'),model_sha256=pr.sha256(DRIVE_RUN/'weights/best.pt'),
        initialization_sha256=pr.INITIAL_SHA,counts={'train':30151,'supplement':209,'validation':3723},
        test_evaluated=False,run_id=RUN_ID,validation_metrics_available=(DRIVE_RUN/'validation-comparison.json').is_file(),
        note='Chỉ thay model app sau khi xem validation và lỗi trên ảnh thực độc lập; không tự deploy.')
    pr.json_write(DRIVE_RUN/'export-receipt.json',export)
    print(json.dumps(export,ensure_ascii=False,indent=2))
    if (DRIVE_RUN/'augmentation-epochs.json').is_file():
        stats=json.loads((DRIVE_RUN/'augmentation-epochs.json').read_text())
        display(pd.DataFrame(list(stats.values())))'''
cells[29].source='''## Giới hạn và nhật ký báo cáo

Mỗi mốc stage/audit/preview/smoke/pilot có preflight riêng trên Drive với thời gian,
config/hash và đọc lại bản sao. Mỗi epoch có results.csv/train.log, exposure cũ/bổ
sung, số optimizer updates, LR thực, checkpoint và generation resume. Sau mỗi
phiên nên tải notebook có output và giữ nguyên run folder để viết báo cáo.

Đã kiểm local: xem README-hardcases-finetune.md và báo cáo bàn giao. CUDA A100,
setup pip trên Colab, pilot, train, validation full và resume qua phiên Colab cần
người dùng chạy; syntax pass không đồng nghĩa đã train được. Notebook chưa có
metrics cải thiện. Không tải dataset/model hoặc cài package trên máy local.

Giữ nguyên augmentation B và adapter640, không double resize/normalize. Chưa
chứng minh cùng cảnh tuyệt đối qua audit hash/pHash. 209ảnh ít và không có background
negative; kiểm thử fine-tune trước, tiếp tục gom cảnh thực độc lập nếu còn FP/miss.
Không có bước mở test trong notebook này; đánh giá test cuối cần chốt protocol
và ghi rõ ca test từng bị nhìn khi debug, không dùng test chọn checkpoint/ngưỡng.'''
probe_md=nbf.v4.new_markdown_cell('''## Mini-run và kiểm resume GPU — chủ động bật riêng

Sau smoke, đặt RUN_RESUME_PROBE=True trong cell mới ngay trên cell sau, rồi chạy
cell này. Dùng **4 ảnh train thật (2 cũ +2 bổ sung), 2 validation, 2epoch/4updates**
ở thư mục probe riêng. Trainer dừng có chủ đích sau epoch1, đọc generation Drive,
tạo trainer mới và so chính xác training weights/EMA/optimizer/scheduler/scaler/
RNG/sampler/earlystop/globalstep trước khi chạy epoch2. Không dùng model probe
làm initialization chính và không báo metric subset là chất lượng baseline.
Đây là kiểm resume trong cùng runtime; resume qua runtime mới vẫn cần kiểm thực.
Probe lưu vào TLCN/resume-probes, không ghi vào run fine-tune chính.''')
probe_code=nbf.v4.new_code_cell('''if not RUN_RESUME_PROBE:
    print('Resume probe tắt; bật RUN_RESUME_PROBE=True và chạy cell này trước train chính.')
else:
    assert not RUN_TEST and globals().get('SMOKE_CFG')==CFG, 'Chạy smoke đúng config trước.'
    RESUME_PROBE_REPORT=pr.run_resume_probe(CTX,PRETRAINED,WORK_ROOT/'resume-probes',DRIVE_ROOT/'resume-probes')
    print(json.dumps(RESUME_PROBE_REPORT,indent=2,ensure_ascii=False))
    pr.json_write(CTX['work']/'resume-probe-report.json',RESUME_PROBE_REPORT)
    save_preflight('resume-probe')''')
cells[22].source=cells[22].source.replace("    assert PREVIEW_REVIEWED,", "    assert globals().get('RESUME_PROBE_REPORT',{}).get('status')=='PASS' and RESUME_PROBE_REPORT['main_config']==CFG, 'Chạy mini-run/resume probe GPU PASS trước train chính.'\n    assert PREVIEW_REVIEWED,")
cells=cells[:21]+[probe_md,probe_code]+cells[21:22]+[resume_md,resume_code]+cells[22:]
nb.cells=cells
nb.metadata['colab']={'name':OUT.name,'provenance':[]}
nb.metadata['hardcase_sources']=hashes
nb.metadata['integration_audit_sha256']=hashlib.sha256(AUDIT.read_bytes()).hexdigest()
nb.metadata.pop('augmentation_sources',None)
nbf.validate(nb)
for c in nb.cells:
    if c.cell_type=='code': ast.parse(c.source)
nbf.write(nb,OUT)
dest=Path('D:/TLCN/notebook')/OUT.name
if dest.exists():
    previous=nbf.read(dest,4)
    if any(c.get('outputs') or c.get('execution_count') is not None for c in previous.cells if c.cell_type=='code'):
        raise FileExistsError(f'Preserve executed user notebook: {dest}')
dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(OUT.read_bytes())
print(json.dumps(dict(notebook=str(OUT),delivery=str(dest),cells=len(cells),helpers=hashes),indent=2))

if __name__=='__main__': pass
