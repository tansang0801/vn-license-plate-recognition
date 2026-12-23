"""Build the DEIM plate notebooks (helpers embedded) and copy them to D:/TLCN/notebook.

python scripts/build_colab_deim_notebook.py           # all: Colab + Kaggle + Colab A100
python scripts/build_colab_deim_notebook.py kaggle    # one platform
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'notebooks' / 'deim_plate'
HELPERS = ['deim_plate_helpers.py', 'deim_plate_torch.py', 'yolo_predict.py']
if len(sys.argv) == 1:
    for platform in ('colab', 'kaggle', 'a100'):
        subprocess.run([sys.executable, __file__, platform], check=True)
    sys.exit(0)
P = sys.argv[1]
assert P in ('colab', 'kaggle', 'a100'), P
KAGGLE = P == 'kaggle'
A100 = P == 'a100'   # Colab, tuned for one A100
NAME = 'train_deim_dfine_n_plate' + ('_kaggle' if KAGGLE else '_a100' if A100 else '') + '.ipynb'
OUT = ROOT / 'notebooks' / NAME
UPLOAD = Path('D:/TLCN/notebook') / NAME
PLAT = 'Kaggle' if KAGGLE else 'Colab'
STORE = '/kaggle/working (lưu khi Save Version)' if KAGGLE else 'Drive'

cells = []


def md(text):
    cells.append(dict(cell_type='markdown', metadata={}, source=text.strip('\n')))


def code(text):
    cells.append(dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=text.strip('\n')))


md(r'''
# DEIM-D-FINE-N phát hiện biển số — huấn luyện trên đúng dữ liệu D6, so với YOLO11n D6

Phiên bản 02/12/2026. **Đề xuất, chưa chạy.** Mục đích: tìm detector thay YOLO11 (Ultralytics, AGPL-3.0) bằng model giấy phép Apache-2.0 cho sản phẩm thương mại.

- **Model:** DEIM-D-FINE-N ([Intellindust-AI-Lab/DEIM](https://github.com/Intellindust-AI-Lab/DEIM), Apache-2.0, commit `09d35d53`), khởi tạo từ checkpoint COCO chính thức (README, dòng N). Không dùng checkpoint Objects365.
- **Dữ liệu:** đúng ZIP của D6 `vnlp_street_20261107_v001_colab.zip` (SHA `89a1dadd…`): 32.038 ảnh train duy nhất, ô đường phố lặp ×3 như D6 (34.944 mẫu/epoch), validation 3.723, nền holdout 109. ZIP **không có ảnh test**; notebook không đọc test.
- **Mốc so sánh:** D6 = `best.pt` SHA `cdc80f9f…` (model đang chạy trong app/ParkingSystem). D6 chỉ được *dự đoán* trong một venv riêng để đo cùng một cách; không huấn luyện lại YOLO.
- **Đo:** AP50/AP75/AP50-95 + P/R/F1 ở conf 0,25/0,4/0,5 (IoU 0,5) trên validation, FP/ảnh trên 109 ảnh nền — **cùng một đoạn mã tính** cho cả hai model; McNemar theo ảnh; độ trễ ONNX Runtime trên CPU ''' + PLAT + r''' (**không phải CPU máy làn**).

Chạy lần lượt 1→12. Các bước tốn GPU mặc định tắt: `RUN_PILOT`, `RUN_TRAINING`, `RUN_EVALUATION`, `RUN_ONNX` = `False`. `RUN_TEST=False` và bị khóa.
''' + (r'''
**Bản Kaggle.** Trước khi chạy: Settings → Accelerator **GPU T4 x2** (không chọn P100: PyTorch trên image Kaggle hiện không còn hỗ trợ), **Internet On** (cần để clone DEIM, cài gói, tải checkpoint COCO); Add Input → dataset chứa ZIP D6 (Kaggle tự giải nén) và `best.pt` của D6. Phiên tương tác tự dừng sau 20 phút không thao tác và tối đa 12 giờ/phiên → train chính chạy bằng **Save Version → Save & Run All** (xem `README-deim-dfine-n.md`). Kết quả nằm ở `/kaggle/working/runs/<RUN_ID>` của version đó.
''' if KAGGLE else r'''
**Bản Colab A100.** Chọn Runtime → A100. Mặc định `BATCH=64` (lr nhân đôi theo tỉ lệ, warmup 1000 iter để giữ cùng số epoch warmup) — **khác công thức batch 32** của bản Kaggle/Colab thường, có `RUN_ID` riêng; muốn đúng công thức cũ thì đặt `BATCH=32`. Các cờ chạy đã bật sẵn: bấm *Run all*, notebook dừng ở mục 7 chờ xem preview; đổi `PREVIEW_REVIEWED=True`, chạy ô đó rồi *Run after* từ mục 7.
''' if A100 else ''))

md('## 1. Cấu hình và đường dẫn\n\nChỉ sửa ở cell này. Công thức huấn luyện là **điểm khởi đầu chưa tinh chỉnh**: suy từ cấu hình N chính thức (lr 0,0008 ở batch 128 → chia tỉ lệ cho batch 32), lịch rút ngắn cho fine-tune.')
if KAGGLE:
    paths = r'''
from pathlib import Path
import sys, os, json, subprocess, shutil, time, re, random
NOTEBOOK_T0 = globals().get('NOTEBOOK_T0', time.time())   # giữ mốc giờ đầu phiên khi chạy lại cell
INPUT_ROOT = Path('/kaggle/input')        # dataset ZIP D6 (đã tự giải nén) + best.pt D6 (+ checkpoint COCO nếu tự upload)
RUN_ID = 'deim-dfine-n-plate-d6data-s20261202-v001'
RUN_OUT = Path('/kaggle/working/runs')/RUN_ID   # được lưu thành output khi Save Version
WORK = Path('/tmp/deim_work'); DEIM_DIR = WORK/'DEIM'; COCO_DIR = WORK/'coco'; YOLO_VENV = Path('/tmp/venv-yolo')
# Tìm ở mục 4/5; chạy lại cell này (vd. để bật RUN_PILOT) giữ nguyên giá trị đã tìm
DATA_ROOT = globals().get('DATA_ROOT')     # mục 4: thư mục có master_split.csv + checksums.json
D6_WEIGHTS = globals().get('D6_WEIGHTS')   # mục 4: best.pt có SHA cdc80f9f...
COCO_CKPT = globals().get('COCO_CKPT')     # mục 5: tìm trong INPUT_ROOT, không có thì tải về /kaggle/working/models
# Tiếp tục run bị dừng: Add Input → output của version trước, rồi trỏ tới thư mục deim/ của nó, ví dụ
# Path('/kaggle/input/<ten-notebook>/runs/deim-dfine-n-plate-d6data-s20261202-v001/deim')
RESUME_FROM = None
TIME_BUDGET_HOURS = 11.0                   # dừng train êm trước giới hạn 12 giờ/phiên để version kịp lưu
FULL_HASH_CHECK = True                     # kiểm SHA từng file theo checksums.json (thay cho SHA của ZIP)
'''
else:
    paths = r'''
from pathlib import Path
import sys, os, json, subprocess, shutil, time, re, random
NOTEBOOK_T0 = globals().get('NOTEBOOK_T0', time.time())   # giữ mốc giờ đầu phiên khi chạy lại cell
DRIVE_ROOT = Path('/content/drive/MyDrive/TLCN')
ZIP_DATA_PATH = DRIVE_ROOT/'datasets/vnlp_street_20261107_v001_colab.zip'           # ZIP của D6
D6_WEIGHTS = DRIVE_ROOT/'runs/yolo11n-street-x3-m1-s20261007-20261107-v001/weights/best.pt'  # SHA cdc80f9f...
COCO_CKPT = DRIVE_ROOT/'models/deim/deim_dfine_hgnetv2_n_coco.pth'                 # tải 1 lần ở mục 5
RUN_ID = 'deim-dfine-n-plate-d6data-s20261202-v001'
RUN_OUT = DRIVE_ROOT/'runs'/RUN_ID
DATA_ROOT = Path('/content/datasets/vnlp-bdd-street-20261107-v001')
WORK = Path('/content/deim_work'); DEIM_DIR = WORK/'DEIM'; COCO_DIR = WORK/'coco'; YOLO_VENV = Path('/content/venv-yolo')
RESUME_FROM = None                         # Colab: checkpoint đã nằm sẵn trên Drive (RUN_OUT/deim)
TIME_BUDGET_HOURS = None
'''
if A100:
    paths = paths.replace("RUN_ID = 'deim-dfine-n-plate-d6data-s20261202-v001'",
                          "BATCH = 64                                 # 32 = đúng công thức bản Kaggle; 64 = tận dụng A100\n"
                          "RUN_ID = f'deim-dfine-n-plate-d6data-a100-b{BATCH}-s20261202-v001'")
    assert 'a100-b{BATCH}' in paths
settings = r'''
RUN_SETUP = True
RUN_PILOT = False        # mục 7: 5 epoch trên 512 ảnh, đo s/iter, kiểm nạp checkpoint COCO
RUN_TRAINING = False     # mục 8
RESUME_TRAINING = False  # mục 8: tiếp tục từ last.pth của chính RUN_ID (chỉ có trước epoch aug_stop)
RUN_EVALUATION = False   # mục 9-10
RUN_ONNX = False         # mục 11
RUN_TEST = False
assert not RUN_TEST, 'Test bị khóa.'

SEED = 20261202
SCHED = dict(epochs=48, mosaic_end=24, aug_stop=42)   # mosaic/mixup [2,24), aug tới 42, 6 epoch sạch cuối
TRAIN = dict(batch=32, workers=min(8, os.cpu_count() or 2), lr=2e-4, backbone_lr=1e-4, lr_gamma=0.5, use_amp=True)
EVAL = dict(imgsz=640, conf_floor=0.001, yolo_nms_iou=0.7, confs=(0.25, 0.4, 0.5), hit_conf=0.25)
print(json.dumps(dict(RUN_ID=RUN_ID, SCHED=SCHED, TRAIN=TRAIN, EVAL=EVAL), indent=2))
'''
if A100:
    for flag in ('RUN_PILOT', 'RUN_TRAINING', 'RUN_EVALUATION', 'RUN_ONNX'):
        old = f'{flag} = False' if flag != 'RUN_EVALUATION' else 'RUN_EVALUATION = False'
        assert settings.count('\n' + old) == 1, flag
        settings = settings.replace('\n' + old, f'\n{flag} = True ')
    old = "TRAIN = dict(batch=32, workers=min(8, os.cpu_count() or 2), lr=2e-4, backbone_lr=1e-4, lr_gamma=0.5, use_amp=True)"
    assert old in settings
    settings = settings.replace(old, "TRAIN = dict(batch=BATCH, workers=min(12, os.cpu_count() or 2), lr=2e-4*BATCH/32, backbone_lr=1e-4*BATCH/32,\n"
                                     "             lr_gamma=0.5, use_amp=True, warmup_iter=2000*32//BATCH)")
code(paths + settings)

md('## 2. Cài đặt\n\nClone DEIM đúng commit, cài `requirements.txt` của DEIM (không thay Torch có sẵn của ' + PLAT + ') + `onnx`, `onnxruntime`. Ghi lại phiên bản và GPU. Có 2 GPU (T4 x2) thì train dùng cả hai (`torchrun --nproc_per_node=2`, tổng batch giữ nguyên).')
code(r'''
DEIM_COMMIT = '09d35d53d39ee3145a1e61e3a989b28b9468d1dd'
WORK.mkdir(parents=True, exist_ok=True)
import importlib.metadata as md_
torch_before = {n: md_.version(n) for n in ('torch', 'torchvision')}
if RUN_SETUP:
    if not DEIM_DIR.exists():
        subprocess.run(['git', 'clone', '-q', 'https://github.com/Intellindust-AI-Lab/DEIM.git', str(DEIM_DIR)], check=True)
    subprocess.run(['git', '-C', str(DEIM_DIR), 'checkout', '-q', DEIM_COMMIT], check=True)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', str(DEIM_DIR/'requirements.txt'),
                    'onnx', 'onnxruntime', 'gdown'], check=True)
head = subprocess.run(['git', '-C', str(DEIM_DIR), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
assert head == DEIM_COMMIT, f'DEIM commit {head} != {DEIM_COMMIT}'
assert torch_before == {n: md_.version(n) for n in ('torch', 'torchvision')}, 'pip đã đổi Torch: dừng.'
import torch
NPROC = max(1, min(2, torch.cuda.device_count()))
ENV = dict(python=sys.version, torch=torch.__version__, cuda=torch.version.cuda, platform=''' + repr(P) + r''',
           gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], nproc=NPROC, deim_commit=head,
           packages={n: md_.version(n) for n in ('torchvision', 'faster-coco-eval', 'onnx', 'onnxruntime', 'numpy', 'Pillow')})
(WORK/'pip-freeze.txt').write_text(subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True).stdout)
print(json.dumps(ENV, indent=2))
''' + (r'''assert ENV['gpus'] and 'A100' in ENV['gpus'][0], f"Bản này dành cho A100, runtime đang có: {ENV['gpus']}. Đổi runtime để khỏi tốn units."
''' if A100 else ''))

md('## 3. Helper (nhúng sẵn)\n\nMã nguồn ở `notebooks/deim_plate/` trong thư mục đề tài; đã có test CPU `tests/test_deim_plate_helpers.py`.')
sources = {name: (SRC / name).read_text(encoding='utf-8') for name in HELPERS}
code('HELPER_SOURCES = ' + json.dumps(sources, ensure_ascii=False) + r'''
HELPER_DIR = WORK/'helpers'; HELPER_DIR.mkdir(parents=True, exist_ok=True)
for name, text in HELPER_SOURCES.items():
    (HELPER_DIR/name).write_text(text, encoding='utf-8')
sys.path.insert(0, str(HELPER_DIR))
import importlib, deim_plate_helpers as h
importlib.reload(h)
assert h.DEIM_COMMIT == DEIM_COMMIT
if (DEIM_DIR/'engine').is_dir():   # vá transform của DEIM cho torchvision mới (alias, không đổi phép tính)
    ENV['deim_transforms_patched_sha256'] = h.patch_deim_transforms(DEIM_DIR)
    print('đã vá DEIM transforms:', ENV['deim_transforms_patched_sha256'][:12])
print('helpers:', {n: len(t) for n, t in HELPER_SOURCES.items()})
''')

COMMON_COCO = 'Chuyển nhãn YOLO → COCO (1 lớp `plate`, `category_id=0`, ảnh nền giữ lại không có box). Ô đường phố được liệt kê 3 lần trong `instances_train.json` (id khác nhau, cùng file) — đúng hợp đồng `street_repeat=3` của D6. Kiểm kích thước thật của **mọi** ảnh so với `master_split.csv`.'
if KAGGLE:
    md('## 4. Tìm dữ liệu trong /kaggle/input, kiểm toàn vẹn, chuyển sang COCO\n\nKaggle tự giải nén ZIP khi upload nên không còn SHA của ZIP để so. Thay vào đó: `checksums.json` phải đúng SHA `8bf668d7…` (file nằm trong ZIP D6), rồi kiểm SHA **từng file** trong 71.750 file theo nó (`FULL_HASH_CHECK`). D6 `best.pt` được tìm theo SHA `cdc80f9f…`. Dữ liệu đọc tại chỗ (chỉ đọc), không chép. ' + COMMON_COCO)
    stage_code = r'''
assert INPUT_ROOT.is_dir(), 'Chưa Add Input dataset.'
DATA_ROOT = h.find_dataset_root(INPUT_ROOT)
t = time.time(); STAGE = h.verify_extracted(DATA_ROOT, full=FULL_HASH_CHECK); print(STAGE, round(time.time()-t), 's')
D6_WEIGHTS = h.find_by_sha(INPUT_ROOT, h.D6_SHA, '*.pt')
assert D6_WEIGHTS, 'Không thấy best.pt của D6 (SHA cdc80f9f...) trong /kaggle/input: upload m1-street-best.pt vào dataset.'
print('DATA_ROOT =', DATA_ROOT, '| D6 =', D6_WEIGHTS)
RUN_OUT.mkdir(parents=True, exist_ok=True)
'''
else:
    md('## 4. Mount Drive, stage ZIP, chuyển sang COCO\n\nCopy ZIP về `/content`, kiểm SHA, giải nén. ' + COMMON_COCO)
    stage_code = r'''
from google.colab import drive
drive.mount('/content/drive')
for p in (ZIP_DATA_PATH, D6_WEIGHTS):
    print(p, '| exists:', p.is_file())
    if not p.is_file(): raise FileNotFoundError(f'Thiếu {p}. Kiểm tài khoản Drive / Copy path.')
assert h.sha256(D6_WEIGHTS) == h.D6_SHA, 'D6_WEIGHTS không phải D6 (cdc80f9f...).'
RUN_OUT.mkdir(parents=True, exist_ok=True)
t = time.time(); STAGE = h.stage(ZIP_DATA_PATH, WORK/'data.zip', DATA_ROOT); print(STAGE, round(time.time()-t), 's')
'''
code(stage_code + r'''
COCO_PATHS, COCO_SUMMARY = h.write_coco_sets(DATA_ROOT, COCO_DIR)
SIZE_AUDIT = h.audit_image_sizes(DATA_ROOT, COCO_PATHS.values())
assert not SIZE_AUDIT['mismatches'], SIZE_AUDIT['mismatches'][:10]
h.json_write(RUN_OUT/'inputs/coco-summary.json', COCO_SUMMARY)
h.json_write(RUN_OUT/'inputs/size-audit.json', SIZE_AUDIT)
print(json.dumps({k: v for k, v in COCO_SUMMARY.items() if k != 'files'}, indent=2), '\nảnh đã kiểm kích thước:', SIZE_AUDIT['checked'])
''')

md('### Xem nhãn trước khi train\n\nĐỏ = box COCO đã chuyển. Ô nền/ảnh BDD phải không có box. Xem xong đổi `PREVIEW_REVIEWED=True`.')
code(r'''
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
def show(coco_path, picks, title):
    coco = json.loads(Path(coco_path).read_text(encoding='utf-8'))
    by = {}
    for a in coco['annotations']: by.setdefault(a['image_id'], []).append(a['bbox'])
    fig, axes = plt.subplots(1, len(picks), figsize=(4*len(picks), 4))
    for ax, im in zip(axes, picks):
        img = Image.open(DATA_ROOT/im['file_name']).convert('RGB'); d = ImageDraw.Draw(img)
        for x, y, w, hh in by.get(im['id'], []): d.rectangle([x, y, x+w, y+hh], outline='red', width=3)
        ax.imshow(img); ax.set_title(f"{im['dataset']} | {len(by.get(im['id'], []))} box", fontsize=8); ax.axis('off')
    fig.suptitle(title); plt.tight_layout(); plt.show()
train_coco = json.loads(COCO_PATHS['train'].read_text(encoding='utf-8'))
rng = random.Random(SEED); picks = []
for ds in ('vnlp', 'vnlp', 'street_tile', 'street_tile', 'street_tile_background', 'bdd_ai_background', 'reviewed_hardcases'):
    picks.append(rng.choice([im for im in train_coco['images'] if im['dataset'] == ds]))
show(COCO_PATHS['train'], picks, 'train')
''')
code("PREVIEW_REVIEWED = False  # đổi True sau khi xem ảnh ở trên\nprint('Đã xem preview:', PREVIEW_REVIEWED)")

if KAGGLE:
    md('## 5. Checkpoint COCO chính thức của DEIM-D-FINE-N\n\nTìm file `deim*_n_coco*.pth` trong `/kaggle/input`; không có thì tải từ link Google Drive trong README DEIM vào `/kaggle/working/models/` (cần Internet On). SHA ghi vào `RUN_OUT/inputs/coco-ckpt.json` để báo cáo; lần sau có thể upload file đã tải vào dataset để khỏi tải lại. Nạp bằng `weights_only=True`; nếu lỗi thì **dừng** (không tự bật nạp pickle).')
    ckpt_find = r'''
found = sorted(INPUT_ROOT.rglob('deim*_n_coco*.pth'))
COCO_CKPT = found[0] if found else Path('/kaggle/working/models/deim_dfine_hgnetv2_n_coco.pth')
SHA_RECORD = RUN_OUT/'inputs/coco-ckpt.sha256.json'   # /kaggle/input chỉ đọc
print('COCO_CKPT =', COCO_CKPT)
'''
else:
    md('## 5. Checkpoint COCO chính thức của DEIM-D-FINE-N\n\nTải một lần từ link Google Drive trong README DEIM vào `MyDrive/TLCN/models/deim/`, ghi SHA lần đầu, các lần sau so lại. Nạp bằng `weights_only=True`; nếu lỗi thì **dừng** (không tự bật nạp pickle).')
    ckpt_find = "SHA_RECORD = COCO_CKPT.with_suffix('.sha256.json')\n"
code(ckpt_find + r'''
COCO_CKPT.parent.mkdir(parents=True, exist_ok=True)
if not COCO_CKPT.is_file():
    import gdown
    part = str(COCO_CKPT) + '.part'
    gdown.download(id=h.COCO_CKPT_GDRIVE_ID, output=part, quiet=False)
    os.replace(part, COCO_CKPT)
CKPT_SHA = h.sha256(COCO_CKPT); sha_file = SHA_RECORD
if sha_file.is_file():
    assert json.loads(sha_file.read_text())['sha256'] == CKPT_SHA, 'Checkpoint COCO đã đổi so với SHA ghi lần trước.'
else:
    h.json_write(sha_file, dict(sha256=CKPT_SHA, source=f'gdrive:{h.COCO_CKPT_GDRIVE_ID}', recorded=h.now()))
state = torch.load(COCO_CKPT, map_location='cpu', weights_only=True)
print('SHA', CKPT_SHA, '| keys:', sorted(state)[:12])
src = state['ema']['module'] if 'ema' in state else state['model']
print('tensor:', len(src), '| ví dụ:', [k for k in src if 'class' in k][:4]); del state, src
''')

md('## 6. Ghi cấu hình DEIM\n\nFile `configs/plate/deim_hgnetv2_n_plate.yml` kế thừa `deim_hgnetv2_n_coco.yml`, chỉ ghi đè: 1 lớp, đường dẫn dữ liệu, batch/lr, lịch epoch. Checkpoint và log ghi thẳng vào ' + STORE + ' (`RUN_OUT/deim`).')
code(r'''
SCHEDULE = h.schedule(**SCHED)
def write_cfg(name, ann, out_dir, sched, batch):
    path = DEIM_DIR/'configs/plate'/name; path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(h.deim_config_text(DATA_ROOT, ann, out_dir, sched, batch, TRAIN['workers'],
                                       TRAIN['lr'], TRAIN['backbone_lr'], TRAIN['lr_gamma'], TRAIN.get('warmup_iter')), encoding='utf-8')
    return path
CFG_PATH = write_cfg('deim_hgnetv2_n_plate.yml', COCO_PATHS, RUN_OUT/'deim', SCHEDULE, TRAIN['batch'])
shutil.copy(CFG_PATH, RUN_OUT/'inputs/deim_hgnetv2_n_plate.yml')
iters = COCO_SUMMARY['train_listed'] // TRAIN['batch']
print(CFG_PATH.read_text()[:600], '...\niter/epoch =', iters, '| tổng iter =', iters*SCHEDULE['epochs'])

class TimeBudgetReached(Exception):
    pass

def run_deim(cfg, extra, log_path, env_extra=None, deadline=None):
    # Không GPU thì DEIM vẫn khởi tạo được nhóm tiến trình (gloo) rồi chết ở DDP với lỗi khó hiểu "module parameters {cpu}".
    assert torch.cuda.is_available(), 'Runtime đang KHÔNG có GPU: Runtime → Change runtime type → chọn GPU, rồi chạy lại mục 1→6.'
    cmd = ['torchrun', f'--nproc_per_node={NPROC}', '--master_port=29517', 'train.py', '-c', str(cfg), '--seed', str(SEED)]
    cmd += (['--use-amp'] if TRAIN['use_amp'] else []) + extra
    print(' '.join(cmd)); Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, **(env_extra or {})); speeds = []
    with open(log_path, 'a', encoding='utf-8') as log:
        p = subprocess.Popen(cmd, cwd=DEIM_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, bufsize=1)
        for line in p.stdout:
            log.write(line)
            m = re.search(r'Epoch: \[(\d+)\] Total time: (\S+) \(([\d.]+) s / it\)', line)
            if m: speeds.append(dict(epoch=int(m.group(1)), total=m.group(2), s_per_it=float(m.group(3))))
            if m or 'best_stat' in line or 'Error' in line or 'Traceback' in line or 'Load' in line: print(line, end='')
            if deadline and time.time() > deadline:
                p.terminate()
                try: p.wait(180)
                except subprocess.TimeoutExpired: p.kill(); p.wait()
                raise TimeBudgetReached(f'Hết ngân sách {TIME_BUDGET_HOURS} giờ; đã dừng DEIM, last.pth giữ epoch xong gần nhất.')
        rc = p.wait()
    if rc: raise RuntimeError(f'DEIM exit {rc}; xem {log_path}')
    return speeds
''')

md('## 7. Pilot — bật riêng, phải qua trước train chính\n\n5 epoch trên 512 ảnh train (có ảnh nền + ô đường phố) và 128 ảnh validation. Kiểm: nạp checkpoint COCO với đầu 1 lớp, batch toàn nền không lỗi, mosaic/mixup chạy, lưu checkpoint. Đo `s/iter` để ước thời gian train thật (ước lượng thô).')
code(r'''
if not RUN_PILOT:
    print('Pilot tắt. Đổi RUN_PILOT=True ở mục 1 rồi chạy lại mục 1 và cell này.')
else:
    assert PREVIEW_REVIEWED, 'Xem preview trước.'
    rng = random.Random(SEED)
    def subset(coco_path, n, out):
        coco = json.loads(Path(coco_path).read_text(encoding='utf-8'))
        neg = {i['id'] for i in coco['images']} - {a['image_id'] for a in coco['annotations']}
        street = [i for i in coco['images'] if i['dataset'].startswith('street')]
        pool = rng.sample(coco['images'], n)
        keep = {i['id'] for i in pool} | set(list(neg)[:32]) | {i['id'] for i in street[:32]}
        sub = dict(coco, images=[i for i in coco['images'] if i['id'] in keep],
                   annotations=[a for a in coco['annotations'] if a['image_id'] in keep])
        h.json_write(out, sub); return out, len(sub['images'])
    pilot_ann = dict(train=subset(COCO_PATHS['train'], 512, COCO_DIR/'pilot_train.json')[0],
                     validation=subset(COCO_PATHS['validation'], 128, COCO_DIR/'pilot_val.json')[0])
    pilot_dir = WORK/'pilot'; shutil.rmtree(pilot_dir, ignore_errors=True)
    pilot_cfg = write_cfg('pilot.yml', pilot_ann, pilot_dir, h.schedule(5, 3, 4), TRAIN['batch'])
    t0 = time.time()
    PILOT_SPEED = run_deim(pilot_cfg, ['-t', str(COCO_CKPT)], RUN_OUT/'pilot/stdout.log')
    PILOT = dict(status='PASS', seconds=time.time()-t0, speeds=PILOT_SPEED,
                 checkpoints=sorted(p.name for p in pilot_dir.glob('*.pth')),
                 log=[json.loads(l) for l in (pilot_dir/'log.txt').read_text().splitlines()])
    assert PILOT['checkpoints'], 'Pilot không lưu checkpoint.'
    s_it = max(s['s_per_it'] for s in PILOT_SPEED) if PILOT_SPEED else None
    PILOT['rough_train_hours'] = s_it*iters*SCHEDULE['epochs']/3600 if s_it else None
    mem = re.findall(r'max mem: (\d+)', (RUN_OUT/'pilot/stdout.log').read_text(encoding='utf-8', errors='replace'))
    PILOT['max_mem_mb'] = max(map(int, mem)) if mem else None   # DEIM tự in, MB
    h.json_write(RUN_OUT/'pilot/pilot-report.json', PILOT)
    print(json.dumps({k: v for k, v in PILOT.items() if k != 'log'}, indent=2))
    print('Ước lượng thô thời gian train (chưa tính validation mỗi epoch):', PILOT['rough_train_hours'], 'giờ')
''')

md('## 8. Train chính\n\nChỉ bật sau khi pilot PASS. Lần đầu `RESUME_TRAINING=False` (fine-tune từ checkpoint COCO bằng `-t`). Bị ngắt: bật `RESUME_TRAINING=True` → tiếp từ `last.pth` ' + ('của version trước (đặt `RESUME_FROM`, notebook chép thư mục `deim/` cũ vào run mới). Hết `TIME_BUDGET_HOURS` thì notebook tự dừng train êm, ghi `paused_time_budget` để version kịp lưu' if KAGGLE else 'trên Drive') + '. DEIM chỉ lưu `last.pth` **trước** epoch `aug_stop`; ngắt trong 6 epoch cuối thì giữ `best_stg1.pth` và ghi lại, không chạy lại từ đầu khi chưa hỏi. Chọn checkpoint tốt nhất bằng AP50-95 **validation** (DEIM tự ghi `best_stg1/best_stg2.pth`).')
code(r'''
OUT_DIR = RUN_OUT/'deim'
if not RUN_TRAINING:
    print('Chưa train. Đổi RUN_TRAINING=True ở mục 1.')
else:
    assert PREVIEW_REVIEWED and globals().get('PILOT', {}).get('status') == 'PASS', 'Chạy pilot PASS trước (cùng phiên).'
    if RESUME_TRAINING:
        if RESUME_FROM and not (OUT_DIR/'last.pth').is_file():
            assert (Path(RESUME_FROM)/'last.pth').is_file(), f'Không có last.pth trong {RESUME_FROM}'
            shutil.copytree(RESUME_FROM, OUT_DIR, dirs_exist_ok=True)   # gồm best_stg1.pth, log.txt mà DEIM cần
        last = OUT_DIR/'last.pth'; assert last.is_file(), f'Không có {last}'
        extra = ['-r', str(last)]
    else:
        assert not (OUT_DIR/'log.txt').exists(), f'{OUT_DIR} đã có log: đổi RUN_ID hoặc bật RESUME_TRAINING.'
        extra = ['-t', str(COCO_CKPT)]
    h.json_write(RUN_OUT/'run-config.json', dict(run_id=RUN_ID, sched=SCHEDULE, train=TRAIN, seed=SEED, env=ENV,
        dataset_zip_sha256=h.ZIP_SHA, coco_ckpt_sha256=CKPT_SHA, resume=RESUME_TRAINING, started=h.now(), test_evaluated=False))
    t0 = time.time()
    deadline = NOTEBOOK_T0 + TIME_BUDGET_HOURS*3600 if TIME_BUDGET_HOURS else None
    try:
        SPEEDS = run_deim(CFG_PATH, extra, RUN_OUT/'train-stdout.log', deadline=deadline)
        h.json_write(RUN_OUT/'training-status.json', dict(status='completed', hours=(time.time()-t0)/3600,
            speeds=SPEEDS, checkpoints=sorted(p.name for p in OUT_DIR.glob('*.pth')), finished=h.now()))
    except TimeBudgetReached as exc:
        h.json_write(RUN_OUT/'training-status.json', dict(status='paused_time_budget', note=str(exc),
            hours=(time.time()-t0)/3600, checkpoints=sorted(p.name for p in OUT_DIR.glob('*.pth')), paused=h.now()))
        print(exc, '\nChạy version mới: RESUME_TRAINING=True, RESUME_FROM = thư mục deim/ của version này.')
    except Exception as exc:
        h.json_write(RUN_OUT/'training-status.json', dict(status='interrupted_or_failed', error=repr(exc),
            hours=(time.time()-t0)/3600, checkpoints=sorted(p.name for p in OUT_DIR.glob('*.pth'))))
        raise
    print(json.loads((RUN_OUT/'training-status.json').read_text()))
''')

md('## 9. Dự đoán trên validation + nền: DEIM (GPU) và D6 (venv YOLO riêng)\n\nCả hai ở 640, ngưỡng sàn 0,001. DEIM: resize thẳng 640×640 (đúng phép biến đổi val của DEIM). D6: letterbox của Ultralytics, NMS 0,7, max 300 box (như lúc đánh giá D6). Ultralytics chỉ cài trong venv riêng (`YOLO_VENV`) để không đụng môi trường DEIM.')
code(r'''
EVAL_DIR = RUN_OUT/'eval'
status_files = [RUN_OUT/'training-status.json'] + ([Path(RESUME_FROM).parent/'training-status.json'] if RESUME_FROM else [])
done = [s for s in status_files if s.is_file() and json.loads(s.read_text()).get('status') == 'completed']
EVAL_READY = RUN_EVALUATION and bool(done)
if not RUN_EVALUATION:
    print('Đánh giá tắt. Đổi RUN_EVALUATION=True ở mục 1.')
elif not done:
    print('Train chưa xong (chưa có status completed) → bỏ qua đánh giá, không đánh giá model dở.')
else:
    import deim_plate_torch as ht; importlib.reload(ht)
    final_dir = done[0].parent/'deim'
    best = [final_dir/n for n in ('best_stg2.pth', 'best_stg1.pth') if (final_dir/n).is_file()]
    assert best, f'Chưa có best_stg*.pth trong {final_dir}'
    BEST = WORK/best[0].name; shutil.copy(best[0], BEST); BEST_SHA = h.sha256(BEST)
    device = torch.device('cuda:0')
    DEIM_MODEL = ht.build_deim(DEIM_DIR, CFG_PATH, BEST, device)
    for part in ('validation', 'background_holdout'):
        out = ht.deim_predict(DEIM_MODEL, COCO_PATHS[part], DATA_ROOT, EVAL_DIR/f'pred-deim-{part}.json', device,
                              min_score=EVAL['conf_floor'])
        print('DEIM', part, out['images'], 'ảnh', round(out['seconds'], 1), 's')
    yolo_py = str(YOLO_VENV/'bin/python')
    check_yolo = [yolo_py, '-c', "import ultralytics, onnx; assert ultralytics.__version__ == '8.3.241', ultralytics.__version__"]
    if not (YOLO_VENV/'bin/python').exists() or subprocess.run(check_yolo, capture_output=True).returncode:
        # --without-pip: tạo venv không cần ensurepip (Colab image mới); pip hệ thống cài vào venv bằng --python
        shutil.rmtree(YOLO_VENV, ignore_errors=True)
        for cmd in ([sys.executable, '-m', 'venv', '--system-site-packages', '--without-pip', str(YOLO_VENV)],
                    [sys.executable, '-m', 'pip', '--python', yolo_py, 'install', '-q', 'ultralytics==8.3.241', 'onnx'],
                    check_yolo):
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode:
                raise RuntimeError(f'Lỗi khi chạy {cmd}:\n' + (r.stdout + r.stderr)[-4000:])
    for part in ('validation', 'background_holdout'):
        subprocess.run([str(YOLO_VENV/'bin/python'), str(HELPER_DIR/'yolo_predict.py'), 'predict', '--weights', str(D6_WEIGHTS),
                        '--coco', str(COCO_PATHS[part]), '--img-root', str(DATA_ROOT), '--out', str(EVAL_DIR/f'pred-yolo-{part}.json'),
                        '--imgsz', str(EVAL['imgsz']), '--conf', str(EVAL['conf_floor']), '--iou', str(EVAL['yolo_nms_iou'])], check=True)
''')

md('## 10. So sánh (cùng một đoạn mã tính cho hai model)\n\nAP theo kiểu COCO 101 điểm, khớp tham lam theo điểm. McNemar chính xác trên ảnh validation có biển: một ảnh "đúng" khi mọi biển trong ảnh được bắt ở conf 0,25, IoU 0,5. Số validation **không** thay được số test; test không chạy.')
code(r'''
if EVAL_READY:
    import pandas as pd
    gt_val = h.gt_from_coco(json.loads(COCO_PATHS['validation'].read_text(encoding='utf-8')))
    bg_names = list(h.gt_from_coco(json.loads(COCO_PATHS['background_holdout'].read_text(encoding='utf-8'))))
    P = {m: {part: h.load_predictions(EVAL_DIR/f'pred-{m}-{part}.json') for part in ('validation', 'background_holdout')}
         for m in ('yolo', 'deim')}
    RESULT = {m: dict(validation=h.detection_metrics(P[m]['validation'], gt_val, EVAL['confs']),
                      background=h.background_metrics(P[m]['background_holdout'], bg_names, EVAL['confs'])) for m in P}
    hits = {m: h.per_image_hit(P[m]['validation'], gt_val, EVAL['hit_conf']) for m in P}
    only_yolo = sum(hits['yolo'][n] and not hits['deim'][n] for n in hits['yolo'])
    only_deim = sum(hits['deim'][n] and not hits['yolo'][n] for n in hits['yolo'])
    RESULT['paired'] = dict(images=len(hits['yolo']), conf=EVAL['hit_conf'], yolo_hit=sum(hits['yolo'].values()),
        deim_hit=sum(hits['deim'].values()), only_yolo=only_yolo, only_deim=only_deim,
        mcnemar_p=h.mcnemar_exact(only_yolo, only_deim))
    RESULT['meta'] = dict(run_id=RUN_ID, deim_checkpoint=best[0].name, deim_sha256=BEST_SHA, yolo_sha256=h.D6_SHA,
        imgsz=EVAL['imgsz'], test_evaluated=False, computed=h.now())
    h.json_write(EVAL_DIR/'comparison.json', RESULT)
    rows = []
    for m in ('yolo', 'deim'):
        v = RESULT[m]['validation']; b = RESULT[m]['background']['thresholds']
        for at in v['at_conf']:
            rows.append(dict(model=m, AP50=v['AP50'], AP75=v['AP75'], AP50_95=v['AP50_95'], conf=at['conf'],
                             P=at['precision'], R=at['recall'], F1=at['f1'], FN=at['fn'],
                             bg_fp_per_img=b[str(at['conf'])]['fp_per_image']))
    display(pd.DataFrame(rows).round(4)); print(json.dumps(RESULT['paired'], indent=2))
    # 6 ảnh validation: đỏ = GT, xanh = YOLO D6, vàng = DEIM (conf >= 0.5)
    names = random.Random(SEED).sample([n for n, b in gt_val.items() if b], 6)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, n in zip(axes.ravel(), names):
        img = Image.open(DATA_ROOT/n).convert('RGB'); d = ImageDraw.Draw(img)
        for b in gt_val[n]: d.rectangle(b, outline='red', width=3)
        for m, col in (('yolo', 'lime'), ('deim', 'yellow')):
            for s, b in P[m]['validation'].get(n, []):
                if s >= 0.5: d.rectangle(b, outline=col, width=2)
        ax.imshow(img); ax.axis('off')
    plt.tight_layout(); plt.savefig(EVAL_DIR/'preview-val.png', bbox_inches='tight'); plt.show()
''')

md('## 11. ONNX + độ trễ CPU (' + PLAT + ')\n\nXuất DEIM bằng `torch.onnx.export(dynamo=False)` (không dùng script DEIM vì nó bắt buộc `onnxsim`), D6 bằng Ultralytics trong venv. Kiểm sai khác điểm torch↔ONNX của DEIM. Đo `session.run` (1 ảnh 640, 1 và 4 luồng). **DEIM đã gồm hậu xử lý top-k; YOLO chưa gồm NMS.** CPU ' + PLAT + ' khác máy làn: chỉ để so tương đối; đo lại trên máy làn bằng 2 file ONNX trong `RUN_OUT/onnx`.')
code(r'''
if not RUN_ONNX:
    print('ONNX tắt. Đổi RUN_ONNX=True ở mục 1 (cần đã chạy mục 9).')
elif not EVAL_READY:
    print('Chưa có model đã đánh giá (mục 9-10) → bỏ qua ONNX.')
else:
    import numpy as np
    ONNX_DIR = RUN_OUT/'onnx'; ONNX_DIR.mkdir(parents=True, exist_ok=True)
    deim_onnx = ht.export_deim_onnx(DEIM_MODEL, WORK/'deim-dfine-n-plate-640.onnx')
    shutil.copy(deim_onnx['onnx'], ONNX_DIR/'deim-dfine-n-plate-640.onnx')
    out = subprocess.run([str(YOLO_VENV/'bin/python'), str(HELPER_DIR/'yolo_predict.py'), 'export', '--weights', str(D6_WEIGHTS),
                          '--out-dir', str(WORK)], check=True, capture_output=True, text=True).stdout
    yolo_onnx = json.loads(out.strip().splitlines()[-1]); shutil.copy(yolo_onnx['onnx'], ONNX_DIR/'yolo11n-d6-640.onnx')
    sample = [DATA_ROOT/n for n in random.Random(SEED).sample(list(gt_val), 8)]
    parity = ht.onnx_deim_parity(DEIM_MODEL, deim_onnx['onnx'], sample, device)
    x_deim, size = ht.preprocess_deim(sample[0]); x_yolo = ht.letterbox_yolo(sample[0])
    import platform, multiprocessing
    LAT = dict(cpu=platform.processor() or platform.machine(), cores=multiprocessing.cpu_count(), parity=parity,
               deim=[ht.onnx_latency(deim_onnx['onnx'], [x_deim, size], t) for t in (1, 4)],
               yolo=[ht.onnx_latency(yolo_onnx['onnx'], [x_yolo], t) for t in (1, 4)],
               note='session.run only; DEIM gồm top-k, YOLO chưa gồm NMS; CPU ''' + PLAT + r''', không phải máy làn',
               onnx=dict(deim=deim_onnx, yolo=yolo_onnx))
    h.json_write(RUN_OUT/'onnx/latency-''' + P + r'''-cpu.json', LAT); print(json.dumps(LAT, indent=2))
''')

md('## 12. Bản ghi để báo cáo\n\nGom cấu hình, SHA dữ liệu/checkpoint, kết quả vào `run-record.json` trong ' + STORE + '. Gửi lại notebook có output để ghi vào `docs/nhat-ky-thuc-nghiem-colab.md`.')
code(r'''
record = dict(run_id=RUN_ID, created=h.now(), env=globals().get('ENV'), sched=globals().get('SCHEDULE'), train=TRAIN, seed=SEED,
    dataset=dict(zip_sha256=h.ZIP_SHA, integrity=globals().get('STAGE'), summary={k: v for k, v in COCO_SUMMARY.items() if k != 'files'}),
    coco_ckpt_sha256=globals().get('CKPT_SHA'), pilot={k: v for k, v in globals().get('PILOT', {}).items() if k != 'log'},
    training=json.loads((RUN_OUT/'training-status.json').read_text()) if (RUN_OUT/'training-status.json').is_file() else None,
    comparison=globals().get('RESULT'), latency=globals().get('LAT'), test_evaluated=False, app_model_replaced=False)
h.json_write(RUN_OUT/'run-record.json', record); print(json.dumps(record, indent=1, default=str)[:3000])
''')

md(r'''
## Giới hạn (ghi rõ khi báo cáo)

- Công thức train là điểm khởi đầu, **một seed**, chưa dò siêu tham số; YOLO D6 đã qua nhiều vòng fine-tune nên so sánh nghiêng về D6.
- Validation 3.723 ảnh cùng miền ảnh đăng kiểm với train; **không** phản ánh ảnh camera ở bãi. Bộ `street-eval` 162 ảnh không nằm trong ZIP — đo ngoài ''' + PLAT + r'''.
- Hai model khác cách đưa ảnh vào (DEIM resize thẳng, YOLO letterbox) — đây là cách mỗi model được huấn luyện; app ParkingSystem phải dùng đúng cách của model được chọn.
- Độ trễ đo trên CPU ''' + PLAT + r'''; quyết định phải dựa trên số đo ở máy làn thật.
- Nhãn nền BDD là nhãn đề xuất chưa kiểm thủ công (như D6).
''')

nb = dict(cells=cells, metadata=dict(kernelspec=dict(name='python3', display_name='Python 3', language='python'),
                                     language_info=dict(name='python'), accelerator='GPU',
                                     colab=dict(provenance=[])), nbformat=4, nbformat_minor=5)  # không ghim loại GPU
for c in cells:  # nbformat stores source as list of lines
    c['source'] = c['source'].splitlines(keepends=True)
OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding='utf-8')
print('wrote', OUT, len(cells), 'cells')
if UPLOAD.parent.is_dir():
    shutil.copyfile(OUT, UPLOAD)
    print('copied', UPLOAD)
