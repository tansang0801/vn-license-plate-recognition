"""Explicit Colab GPU phases. Authoring/importing this module never trains.

Ultralytics integration is pinned to 8.3.241. CPU-only dataset and ordering
functions live in separate modules so readiness can be checked without CUDA.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

from .common import ALPHABET, VERSION, require, sha256, write_json

# Jedi is required by Colab's IPython; observed runtime 7.34.0 omitted it.
PINS = {"torch": "2.9.1", "torchvision": "0.24.1", "ultralytics": "8.3.241",
        "numpy": "2.2.6", "opencv-python": "4.10.0.84", "Pillow": "11.0.0",
        "scikit-learn": "1.6.1", "scipy": "1.15.3", "joblib": "1.4.2",
        "threadpoolctl": "3.5.0", "jedi": "0.19.2"}
TRAIN_KEYS = ("imgsz", "batch", "epochs", "patience", "seed", "amp", "workers",
              "lr0", "lrf", "weight_decay", "hsv_v", "allow_partial_alphabet")


def colab_only():
    require(platform.system() == "Linux" and Path("/content").is_dir()
            and ("COLAB_RELEASE_TAG" in os.environ or "COLAB_BACKEND_VERSION" in os.environ
                 or "google.colab" in sys.modules),
            "COLAB_ONLY: run this opt-in phase inside Google Colab, not the authoring machine")


def setup_environment():
    colab_only()
    subprocess.run([sys.executable, "-m", "pip", "install", "torch==2.9.1", "torchvision==0.24.1",
                    "--index-url", "https://download.pytorch.org/whl/cu126"], check=True)
    rest = [f"{name}=={version}" for name, version in PINS.items() if name not in {"torch", "torchvision"}]
    subprocess.run([sys.executable, "-m", "pip", "install", *rest], check=True)
    subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
    print("Setup finished. Restart the Colab session, set RUN_SETUP=False, then rerun config/bundle/inventory.")


def check_environment(output, *, require_cuda=True):
    import torch
    import numpy
    import cv2
    import scipy
    import sklearn
    from torchvision.ops import nms
    versions = {p: importlib.metadata.version(p) for p in PINS}
    for name, expected in PINS.items():
        require(versions[name].split("+")[0] == expected, f"VERSION:{name}:{versions[name]} != {expected}")
    # Colab can include multiple OpenCV wheel metadata entries. They share the
    # cv2 import name, so check the loaded implementation's actual operations
    # and record its version instead of treating metadata overlap as failure.
    opencv_names = ("opencv-python", "opencv-python-headless", "opencv-contrib-python", "opencv-contrib-python-headless")
    installed = {d.metadata.get("Name", "").lower() for d in importlib.metadata.distributions()}
    opencv_distributions = {name: importlib.metadata.version(name) for name in opencv_names
                            if name in installed}
    sample = numpy.zeros((3, 5, 3), dtype=numpy.uint8)
    sample[1, 2] = (255, 0, 0)
    scaled = cv2.resize(sample, (10, 6), interpolation=cv2.INTER_NEAREST)
    require(scaled.shape == (6, 10, 3) and tuple(scaled[2, 4]) == (255, 0, 0), "CV2_RESIZE_BROKEN")
    bgr = cv2.cvtColor(sample, cv2.COLOR_RGB2BGR)
    require(tuple(bgr[1, 2]) == (0, 0, 255), "CV2_COLOR_CONVERSION_BROKEN")
    subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
    if require_cuda:
        colab_only()
        require(torch.cuda.is_available(), "CUDA_REQUIRED")
        require(torch.version.cuda == "12.6", f"EXPECTED_CU126:{torch.version.cuda}")
        device = "cuda"
    else:
        device = "cpu"
    boxes = torch.tensor([[0., 0., 10., 10.], [0., 0., 9., 9.]], device=device)
    require(nms(boxes, torch.tensor([.9, .8], device=device), .5).tolist() == [0], "NMS_EXTENSION")
    from sklearn.cluster import DBSCAN
    require(DBSCAN(eps=.1, min_samples=2).fit_predict([[.1], [.11], [.8], [.81]]).tolist() == [0, 0, 1, 1],
            "DBSCAN_FIXTURE")
    inventory = {"python": sys.version, "platform": platform.platform(), "glibc": platform.libc_ver(),
                 "versions": versions, "torch_cuda": torch.version.cuda, "cpu_count": os.cpu_count(),
                 "cv2_loaded": cv2.__version__, "opencv_distributions": opencv_distributions,
                 "opencv_functional_probe": "PASS", "disk_free": shutil.disk_usage(Path(output).anchor or "/").free,
                 "cuda_available": torch.cuda.is_available()}
    if require_cuda:
        inventory.update(gpu=torch.cuda.get_device_name(0), vram_bytes=torch.cuda.get_device_properties(0).total_memory,
                         driver=subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                                         "--format=csv"], text=True))
    write_json(Path(output) / "environment.json", inventory)
    freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze", "--all"], text=True)
    (Path(output) / "resolved-lock.txt").write_text(freeze, encoding="utf-8")
    return inventory


def seed_all(seed):
    import numpy as np
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state():
    import numpy as np
    import torch
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    import numpy as np
    import torch
    random.setstate(state["python"]); np.random.set_state(state["numpy"]); torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        require(torch.cuda.is_available(), "CUDA_RNG_RESTORE_REQUIRES_CUDA")
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def _cpu_state(value):
    import torch
    if torch.is_tensor(value): return value.detach().cpu().clone()
    if isinstance(value, dict): return {k: _cpu_state(v) for k, v in value.items()}
    if isinstance(value, list): return [_cpu_state(v) for v in value]
    if isinstance(value, tuple): return tuple(_cpu_state(v) for v in value)
    return copy.deepcopy(value)


def save_torch(path, obj):
    import torch
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    torch.save(obj, temp); os.replace(temp, path)


def identity_for(ctx, cfg, initialization_sha256):
    payload = {"version": VERSION, "manifest": ctx["manifest_sha256"], "initialization": initialization_sha256,
               "alphabet": ALPHABET, "config": {k: cfg[k] for k in TRAIN_KEYS}}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def validate_resume(checkpoint, identity, epochs):
    require(checkpoint.get("char_schema") == "ocr-char-resume/1", "NOT_CHARACTER_FULL_RESUME")
    require(checkpoint.get("char_identity") == identity, "RESUME_IDENTITY_CHANGED")
    require(0 <= checkpoint.get("epoch", -1) < epochs - 1, "RUN_FINISHED_OR_INVALID_EPOCH: evaluate or use a new run")
    for field in ("model", "ema", "optimizer", "scheduler", "scaler", "rng", "stopper"):
        require(checkpoint.get(field) is not None, f"RESUME_MISSING:{field}")
    require(checkpoint.get("boundary") == "epoch", "RESUME_NOT_EPOCH_COMMITTED")


def publish_generation(run, drive):
    """Publish immutable full-state generations; only update pointer after readback."""
    run, drive = Path(run), Path(drive)
    source = run / "weights" / "resume-last.pt"
    require(source.is_file(), "NO_COMMITTED_RESUME_CHECKPOINT")
    digest = sha256(source)
    generation = drive / "resume-generations" / digest
    generation.mkdir(parents=True, exist_ok=True)
    files = {}
    for rel in ("weights/resume-last.pt", "weights/selection-best.pt", "results.csv", "run-identity.json"):
        src = run / rel
        if not src.is_file(): continue
        dst = generation / rel; dst.parent.mkdir(parents=True, exist_ok=True)
        expected = sha256(src)
        if dst.exists(): require(sha256(dst) == expected, f"IMMUTABLE_GENERATION_CHANGED:{rel}")
        else:
            tmp = dst.with_name(dst.name + ".tmp"); shutil.copy2(src, tmp); os.replace(tmp, dst)
        require(sha256(dst) == expected, f"DRIVE_READBACK:{rel}")
        files[rel] = expected
    write_json(generation / "receipt.json", {"schema": "ocr-char-generation/1", "files": files})
    write_json(drive / "latest-resume.json", {"generation": digest, "checkpoint_sha256": digest})
    return generation / "weights/resume-last.pt"


def resolve_resume(drive):
    drive = Path(drive).resolve()
    pointer = json.loads((drive / "latest-resume.json").read_text(encoding="utf-8"))
    digest = pointer["generation"]
    require(len(digest) == 64 and all(c in "0123456789abcdef" for c in digest), "INVALID_GENERATION_POINTER")
    folder = drive / "resume-generations" / digest
    receipt = json.loads((folder / "receipt.json").read_text(encoding="utf-8"))
    require("weights/resume-last.pt" in receipt["files"], "INCOMPLETE_GENERATION")
    from .common import safe_path
    for rel, expected in receipt["files"].items():
        require(sha256(safe_path(folder, rel)) == expected, f"GENERATION_HASH:{rel}")
    require(receipt["files"]["weights/resume-last.pt"] == pointer["checkpoint_sha256"] == digest,
            "GENERATION_POINTER_MISMATCH")
    return folder / "weights/resume-last.pt"


def sync_artifacts(source, destination):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    require(source != destination and source not in destination.parents and destination not in source.parents,
            "OUTPUT_DIRECTORIES_OVERLAP")
    destination.mkdir(parents=True, exist_ok=True)
    receipt = {}
    for src in sorted(source.rglob("*")):
        if not src.is_file() or src.suffix == ".tmp": continue
        rel = src.relative_to(source)
        dst = destination / rel; dst.parent.mkdir(parents=True, exist_ok=True)
        digest = sha256(src)
        if not dst.exists() or sha256(dst) != digest:
            tmp = dst.with_name(dst.name + ".tmp"); shutil.copy2(src, tmp); os.replace(tmp, dst)
        require(sha256(dst) == digest, f"ARTIFACT_READBACK:{rel}")
        receipt[rel.as_posix()] = digest
    write_json(destination / "sync-receipt.json", {"files": receipt})
    return receipt


def prepare_weights(path, expected_sha256=""):
    colab_only()
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        import urllib.request
        url = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt"
        temporary = path.with_name(path.name + ".download")
        urllib.request.urlretrieve(url, temporary); os.replace(temporary, path)
    digest = sha256(path)
    if expected_sha256: require(digest == expected_sha256, "PRETRAINED_HASH_MISMATCH")
    write_json(path.with_suffix(".receipt.json"), {"sha256": digest, "source": "Ultralytics assets v8.3.0/yolo11n.pt"})
    return digest


def image_tensor(root, record, size, device, *, verify_hash=True):
    import numpy as np
    import cv2
    import torch
    from PIL import Image
    from .common import safe_path
    path = safe_path(root, record["image"])
    if verify_hash:
        require(sha256(path) == record["image_sha256"], f"IMAGE_DRIFT:{record['image_id']}")
    with Image.open(path) as im: rgb = np.array(im.convert("RGB"))
    height, width = rgb.shape[:2]
    require((width, height) == (record["width"], record["height"]), "IMAGE_DIMENSIONS")
    ratio = min(size / width, size / height)
    # Match pinned BaseDataset.load_image's native→long-edge resize (ceil),
    # then centered LetterBox padding. Actual per-axis scale is retained.
    new_w, new_h = min(math.ceil(width * ratio),size), min(math.ceil(height * ratio),size)
    left, top = round((size - new_w) / 2 - .1), round((size - new_h) / 2 - .1)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[top:top+new_h, left:left+new_w] = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    tensor = torch.from_numpy(np.ascontiguousarray(canvas.transpose(2, 0, 1))).to(device).float() / 255
    return tensor, {"sx": new_w / width, "sy": new_h / height, "left": left, "top": top,
                    "width": width, "height": height}


def batch_for(root, records, cfg, device):
    import torch
    tensors, boxes, classes, indices = [], [], [], []
    for i, record in enumerate(records):
        tensor, affine = image_tensor(root, record, cfg["imgsz"], device); tensors.append(tensor)
        for char in record["characters"]:
            x1, y1, x2, y2 = char["bbox_xyxy_native"]
            x1, x2 = x1*affine["sx"]+affine["left"], x2*affine["sx"]+affine["left"]
            y1, y2 = y1*affine["sy"]+affine["top"], y2*affine["sy"]+affine["top"]
            boxes.append([(x1+x2)/(2*cfg["imgsz"]), (y1+y2)/(2*cfg["imgsz"]),
                          (x2-x1)/cfg["imgsz"], (y2-y1)/cfg["imgsz"]])
            classes.append([char["class_id"]]); indices.append(i)
    require(boxes, "SMOKE_REQUIRES_ACCEPTED_CHARACTER_BOXES")
    return {"img": torch.stack(tensors), "bboxes": torch.tensor(boxes, device=device, dtype=torch.float32),
            "cls": torch.tensor(classes, device=device, dtype=torch.float32),
            "batch_idx": torch.tensor(indices, device=device)}


def build_character_model(weights, cfg, device):
    import torch
    from ultralytics import YOLO
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.cfg import get_cfg
    seed_all(cfg["seed"])
    source = YOLO(str(weights))
    model = DetectionModel(copy.deepcopy(source.model.yaml), nc=len(ALPHABET), verbose=False)
    model.load(source.model)
    model.args = get_cfg(overrides={"box": 7.5, "cls": .5, "dfl": 1.5})
    model.names = dict(enumerate(ALPHABET))
    model.to(device)
    require(model.model[-1].nc == len(ALPHABET), "CHARACTER_HEAD_NOT_34")
    del source
    return model


def preview_annotations(ctx, output, limit=8):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from PIL import Image
    rows = (ctx["train"][:limit//2] + ctx["validation"][:limit-limit//2])[:limit]
    require(rows, "NO_ACCEPTED_CHARACTER_ANNOTATIONS: gán và review bbox trước smoke/train")
    fig, axes = plt.subplots(len(rows), 1, figsize=(12, max(3, len(rows)*3)), squeeze=False)
    for axis, row in zip(axes.flat, rows):
        axis.imshow(Image.open(ctx["root"] / row["image"]).convert("RGB"))
        for char in row["characters"]:
            x1,y1,x2,y2 = char["bbox_xyxy_native"]
            axis.add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,color="lime"))
            axis.text(x1,y1,f"{char['reading_index']}:{char['character']}",color="red",fontsize=9)
        axis.set_title(f"{row['image_id']} | {row['split']} | {row['text']} | {row['layout']}"); axis.axis("off")
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(output/"annotations.png", dpi=130); plt.close(fig)
    return output/"annotations.png"


def smoke_or_pilot(ctx, cfg, weights, output, *, pilot=False):
    colab_only()
    import numpy as np
    import torch
    require(torch.cuda.is_available(), "CUDA_REQUIRED")
    require(ctx["train"] and ctx["validation"], "CHARACTER_ANNOTATIONS_NOT_READY")
    seed_all(cfg["seed"])
    model = build_character_model(weights,cfg,"cuda")
    optimizer = torch.optim.AdamW(model.parameters(),lr=cfg["lr0"],weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=cfg["amp"])
    repeats, warmup = (100,20) if pilot else (2,0)
    latencies=[]
    torch.cuda.reset_peak_memory_stats()
    try:
        for i in range(warmup+repeats):
            selected=[ctx["train"][(i*cfg["batch"]+j)%len(ctx["train"])]
                      for j in range(cfg["batch"] if pilot else min(2,len(ctx["train"])))]
            torch.cuda.synchronize(); start=time.perf_counter()
            batch=batch_for(ctx["root"],selected,cfg,"cuda")
            model.train(); optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda",enabled=cfg["amp"]):
                loss, _=model(batch); loss=loss.sum()
            require(bool(torch.isfinite(loss)), "NONFINITE_SMOKE_LOSS")
            scaler.scale(loss).backward()
            require(all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters()),
                    "NONFINITE_SMOKE_GRADIENT")
            scaler.step(optimizer); scaler.update()
            torch.cuda.synchronize()
            if i>=warmup: latencies.append(time.perf_counter()-start)
        model.eval()
        with torch.no_grad():
            sample,_=image_tensor(ctx["root"],ctx["validation"][0],cfg["imgsz"],"cuda")
            result=model(sample[None]); tensor=result[0] if isinstance(result,tuple) else result
            require(tensor.ndim==3 and tensor.shape[1]==4+len(ALPHABET), "YOLO_OUTPUT_SHAPE")
        report={"phase":"pilot" if pilot else "smoke", "scored_run":False,"timed_batches":len(latencies),
                "mean_seconds":float(np.mean(latencies)),"max_seconds":max(latencies),
                "peak_vram_allocated":torch.cuda.max_memory_allocated(),
                "warning":"Disposable manual loader/update calibration; not quality evidence or stock trainer epoch timing"}
        write_json(Path(output)/("pilot.json" if pilot else "smoke.json"),report)
        return report
    finally:
        del model, optimizer, scaler
        torch.cuda.empty_cache()


def train_args(cfg, yaml_path, weights):
    return {"model":str(weights),"data":str(yaml_path),"task":"detect","epochs":cfg["epochs"],
            "patience":cfg["patience"],"batch":cfg["batch"],"nbs":cfg["batch"],"imgsz":cfg["imgsz"],
            "workers":cfg["workers"],"seed":cfg["seed"],"amp":cfg["amp"],"device":0,"cache":False,
            "optimizer":"AdamW","lr0":cfg["lr0"],"lrf":cfg["lrf"],"momentum":.9,
            "weight_decay":cfg["weight_decay"],"cos_lr":True,"warmup_epochs":3.,"warmup_bias_lr":0.,
            "hsv_h":0.,"hsv_s":0.,"hsv_v":cfg["hsv_v"],"degrees":0.,"translate":0.,"scale":0.,
            "shear":0.,"perspective":0.,"flipud":0.,"fliplr":0.,"mosaic":0.,"mixup":0.,
            "copy_paste":0.,"cutmix":0.,"close_mosaic":0,"rect":False,"multi_scale":False,
            "single_cls":False,"compile":False,"deterministic":True,"plots":True,"val":True,
            "project":str(Path(cfg["local_run"]).parent),"name":Path(cfg["local_run"]).name,
            "exist_ok":True,"save":True,"save_period":-1,"conf":.001,"iou":.7,"max_det":300,
            "agnostic_nms":False}


def make_trainer(identity, cfg, initialization_sha256, resume_checkpoint=None, *, synchronize=True):
    """Subclass only instantiated/trained by explicit Colab cells; CPU fixtures may inspect state IO."""
    import torch
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.utils.torch_utils import unwrap_model

    class CharacterTrainer(DetectionTrainer):
        def __init__(self,*args,**kwargs):
            self.char_steps=0; self.selection_fitness=-math.inf; self.char_pending=None
            self.char_start=time.monotonic()
            super().__init__(*args,**kwargs)
            self.add_callback("on_train_batch_start",self._budget_guard)

        def _budget_guard(self,trainer):
            if cfg.get("probe_stop_after_epoch") is not None and self.epoch >= cfg["probe_stop_after_epoch"]:
                raise TimeoutError("EXPECTED_PROBE_INTERRUPT")
            if time.monotonic()-self.char_start >= cfg["gpu_budget_hours"]*3600:
                raise TimeoutError("GPU_BUDGET_EXHAUSTED: last committed epoch can be resumed; partial epoch replayed")

        def build_dataset(self,img_path,mode="train",batch=None):
            # Stock DetectionTrainer forces rectangular val batches even args.rect=False.
            from ultralytics.data import build_yolo_dataset
            stride=max(int(self.model.stride.max()) if self.model is not None else 0,32)
            dataset=build_yolo_dataset(self.args,img_path,batch,self.data,mode=mode,rect=False,stride=stride)
            import numpy as np
            # Label caches / stock verification must not silently drop positives.
            if isinstance(img_path,(str,Path)) and Path(img_path).is_dir():
                expected_images={str(p.resolve()) for p in Path(img_path).iterdir() if p.suffix.lower() in
                                 {".jpg",".jpeg",".png",".bmp",".tif",".tiff",".webp"}}
                require(set(map(lambda p:str(Path(p).resolve()),dataset.im_files))==expected_images,
                        "STOCK_LOADER_DROPPED_IMAGE")
            for label_file,label in zip(dataset.label_files,dataset.labels):
                source=np.loadtxt(label_file,ndmin=2)
                require(len(label["cls"])==len(source),"STOCK_LOADER_DROPPED_CHARACTER_LABEL")
            from ultralytics.data.augment import Compose, LetterBox, RandomHSV, Format
            # RandomPerspective filters tiny boxes even when its gains are all zero.
            # Build the controlled native-label-preserving recipe explicitly.
            operations=[LetterBox(new_shape=(self.args.imgsz,self.args.imgsz),auto=False,
                                   scaleup=True,center=True)]
            if mode=="train": operations.append(RandomHSV(0.,0.,self.args.hsv_v))
            operations.append(Format(bbox_format="xywh",normalize=True,batch_idx=True,bgr=0.))
            dataset.transforms=Compose(operations)
            return dataset

        def _setup_train(self):
            # Disable stock optional Albumentations blur/CLAHE for this controlled recipe.
            import ultralytics.data.augment as augment
            original=augment.Albumentations
            class IdentityAlbumentations:
                def __init__(self,*a,**k): self.transform=None
                def __call__(self,labels): return labels
            augment.Albumentations=IdentityAlbumentations
            try: super()._setup_train()
            finally: augment.Albumentations=original
            if resume_checkpoint is not None:
                c=resume_checkpoint
                unwrap_model(self.model).load_state_dict(c["model"].float().state_dict(),strict=True)
                self.scheduler.load_state_dict(c["scheduler"])
                vars(self.stopper).update(c["stopper"])
                self.char_steps=c["char_steps"]; self.selection_fitness=c["selection_fitness"]
                restore_rng(c["rng"])
                if c.get("loader_generator") is not None and self.train_loader.generator is not None:
                    self.train_loader.generator.set_state(c["loader_generator"].cpu())
                self.train_loader.reset()

        def optimizer_step(self):
            scale=self.scaler.get_scale()
            super().optimizer_step()
            if self.scaler.get_scale()>=scale: self.char_steps+=1

        def save_model(self):
            super().save_model()
            improved=float(self.fitness)>self.selection_fitness
            if improved: self.selection_fitness=float(self.fitness)
            checkpoint={"char_schema":"ocr-char-resume/1","char_identity":identity,"boundary":"epoch",
                        "initialization_sha256":initialization_sha256,"epoch":self.epoch,
                        "model":copy.deepcopy(unwrap_model(self.model)).float().cpu(),
                        "ema":copy.deepcopy(unwrap_model(self.ema.ema)).float().cpu(),
                        "updates":self.ema.updates,"optimizer":_cpu_state(self.optimizer.state_dict()),
                        "scaler":self.scaler.state_dict(),"scheduler":self.scheduler.state_dict(),
                        "stopper":copy.deepcopy(vars(self.stopper)),"rng":rng_state(),
                        "loader_generator":self.train_loader.generator.get_state() if self.train_loader.generator else None,
                        "char_steps":self.char_steps,"selection_fitness":self.selection_fitness,
                        "best_fitness":self.best_fitness,"train_args":vars(self.args),"version":"8.3.241"}
            save_torch(self.wdir/"resume-last.pt",checkpoint)
            if improved:
                # Independent best preserves earliest exact tie; selected EMA is inference-only.
                save_torch(self.wdir/"selection-best.pt",dict(checkpoint,optimizer=None,scheduler=None,rng=None))
            if synchronize: publish_generation(self.save_dir,cfg["drive_run"])

    return CharacterTrainer


def train(ctx,cfg,weights,yaml_path,resume_path=""):
    colab_only()
    import torch
    require(torch.cuda.is_available(),"CUDA_REQUIRED")
    require(cfg.get("gpu_budget_hours") and cfg["gpu_budget_hours"]>0,"SET_GPU_BUDGET_HOURS_BEFORE_TRAIN")
    require(ctx["train"] and ctx["validation"],"ANNOTATIONS_REQUIRED")
    missing=ctx["counts"]["missing_classes"]["train"]
    require(not missing or cfg["allow_partial_alphabet"], f"MISSING_TRAIN_CLASSES:{missing}: explicit partial-alphabet pilot only")
    checkpoint=None
    if resume_path:
        checkpoint=torch.load(resume_path,map_location="cpu",weights_only=False)
        init_sha=checkpoint["initialization_sha256"]
    else:
        require(Path(weights).is_file(),"RUN_WEIGHT_DOWNLOAD_OR_PROVIDE_PRETRAINED")
        init_sha=sha256(weights)
    identity=identity_for(ctx,cfg,init_sha)
    if checkpoint: validate_resume(checkpoint,identity,cfg["epochs"])
    run,drive=Path(cfg["local_run"]),Path(cfg["drive_run"])
    if checkpoint:
        require(not (drive/"training-status.json").is_file() or
                json.loads((drive/"training-status.json").read_text())["status"]!="completed",
                "RUN_ALREADY_COMPLETED: evaluate, or create a new fine-tune run")
        generation=Path(resume_path).parent.parent
        for rel in ("results.csv","run-identity.json","weights/selection-best.pt"):
            if (generation/rel).is_file():
                dst=run/rel; dst.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(generation/rel,dst)
    else:
        require(not run.exists() and not drive.exists(),"RUN_ID_EXISTS: new run ID or use verified resume generation")
    run.mkdir(parents=True,exist_ok=True)
    write_json(run/"run-identity.json",{"identity":identity,"config":cfg,"manifest_sha256":ctx["manifest_sha256"],
                                     "initialization_sha256":init_sha,"missing_train_classes":missing})
    args=train_args(cfg,yaml_path,resume_path or weights)
    if checkpoint: args.update(resume=str(resume_path),exist_ok=True)
    trainer_class=make_trainer(identity,cfg,init_sha,checkpoint)
    trainer=trainer_class(overrides=args)
    require(Path(trainer.save_dir).resolve()==run.resolve(),"TRAINER_RUN_DIRECTORY_CHANGED")
    write_json(drive/"training-status.json",{"status":"running","identity":identity})
    try:
        trainer.train()
        status="completed"
    except BaseException as exc:
        write_json(run/"training-status.json",{"status":"interrupted","identity":identity,
                   "error":str(exc),"partial_epoch_replay":True})
        sync_artifacts(run,drive)
        write_json(drive/"training-status.json",{"status":"interrupted","identity":identity})
        raise
    write_json(run/"training-status.json",{"status":status,"identity":identity})
    sync_artifacts(run,drive)
    return {"run":str(run),"checkpoint":str(run/"weights/selection-best.pt"),"identity":identity}


def load_trained_model(checkpoint,device="cuda"):
    import torch
    c=torch.load(checkpoint,map_location="cpu",weights_only=False)
    require(c.get("char_schema")=="ocr-char-resume/1" and c.get("epoch",-1)>=0,"TRAINED_CHARACTER_CHECKPOINT_REQUIRED")
    model=c["ema"].float().to(device).eval()
    require(model.model[-1].nc==len(ALPHABET),"CHECKPOINT_CLASS_COUNT")
    names=model.names
    require([names[i] for i in range(len(ALPHABET))]==list(ALPHABET),"CHECKPOINT_CLASS_MAPPING")
    return model,c


def predict_crop(model,root,row,cfg,*,collect_ledger=True):
    import numpy as np
    import torch
    from .ordering import stable_nms
    torch.cuda.synchronize(); started=time.perf_counter()
    tensor,affine=image_tensor(root,row,cfg["imgsz"],"cuda",verify_hash=False)
    torch.cuda.synchronize(); prepared=time.perf_counter()
    with torch.inference_mode(): raw=model(tensor[None])
    raw=raw[0] if isinstance(raw,tuple) else raw
    require(raw.ndim==3 and raw.shape[0]==1 and raw.shape[1]==4+len(ALPHABET),"RAW_YOLO_OUTPUT_SHAPE")
    torch.cuda.synchronize(); forwarded=time.perf_counter()
    raw=raw[0].float().cpu().numpy().T
    require(bool(np.isfinite(raw).all()),"NONFINITE_RAW_PREDICTIONS")
    transferred=time.perf_counter()
    classes=np.argmax(raw[:,4:],axis=1); scores=np.max(raw[:,4:],axis=1)
    detections=[]; invalid=[]
    for index in np.flatnonzero(scores>=cfg["confidence"]):
        cx,cy,w,h=map(float,raw[index,:4]); a=affine
        box=[max(0.,(cx-w/2-a["left"])/a["sx"]), max(0.,(cy-h/2-a["top"])/a["sy"]),
             min(a["width"],(cx+w/2-a["left"])/a["sx"]), min(a["height"],(cy+h/2-a["top"])/a["sy"])]
        if box[0]>=box[2] or box[1]>=box[3]:
            invalid.append(f"box-{index:05d}"); continue
        cls=int(classes[index])
        detections.append({"detection_id":f"box-{index:05d}","bbox_xyxy_native":box,"class_id":cls,
                           "character":ALPHABET[cls],"confidence":float(scores[index])})
    kept=stable_nms(detections,iou=cfg["nms_iou"],conf=cfg["confidence"])
    require(len(kept)<300,"PREDICTION_OVERFLOW: no plate-length truncation is permitted")
    parts={"decode_geometry_h2d_s":prepared-started,"model_s":forwarded-prepared,
                 "d2h_s":transferred-forwarded,"confidence_nms_s":time.perf_counter()-transferred,
                 "total_before_order_s":time.perf_counter()-started,"raw_candidates":len(raw),
                 "above_confidence":len(detections),"kept":len(kept)}
    if collect_ledger:
        kept_ids={d["detection_id"] for d in kept}
        parts["candidates_before_nms"]=detections
        parts["suppressed_ids"]=[d["detection_id"] for d in detections if d["detection_id"] not in kept_ids]
        parts["invalid_after_native_clip_ids"]=invalid
    return kept,parts


def verify_eval_images(ctx,rows):
    from .common import safe_path
    for row in rows:
        require(sha256(safe_path(ctx["root"],row["image"]))==row["image_sha256"],f"IMAGE_DRIFT:{row['image_id']}")


def cache_predictions(ctx,cfg,checkpoint,output,partition="validation",allow_test=False):
    require(partition in {"validation","test"},"EVALUATION_PARTITION")
    require(partition!="test" or allow_test,"TEST_DISABLED_BEFORE_CHECKPOINT_OR_IMAGE_ACCESS")
    colab_only()
    rows=ctx["ocr_validation"] if partition=="validation" else ctx["test"]
    require(rows,"EMPTY_OCR_EVALUATION_COHORT")
    verify_eval_images(ctx,rows)
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    require(not (output/"frozen-boxes.json").exists(),"CACHE_EXISTS: use a new evaluation ID; do not silently overwrite")
    model,checkpoint_state=load_trained_model(checkpoint)
    cache,timing,errors={},{},{}
    try:
        for row in rows:
            try: cache[row["image_id"]],timing[row["image_id"]]=predict_crop(model,ctx["root"],row,cfg)
            except Exception as exc:
                cache[row["image_id"]]=[]; errors[row["image_id"]]=str(exc)
        write_json(output/"frozen-boxes.json",cache)
        write_json(output/"cache-receipt.json",{"checkpoint_sha256":sha256(checkpoint),
                   "manifest_sha256":ctx["manifest_sha256"],"cache_sha256":sha256(output/"frozen-boxes.json"),
                   "cfg":cfg,"images":len(rows),"inference_errors":errors,"timing":timing,
                   "char_identity":checkpoint_state["char_identity"]})
        require(len(errors)/len(rows)<=.01,"TOO_MANY_INFERENCE_ERRORS: saved diagnostics; do not report this as a healthy model run")
        return cache
    finally:
        del model
        import torch
        torch.cuda.empty_cache()


def detector_validation(ctx,cfg,checkpoint,yaml_path,output):
    colab_only()
    from ultralytics import YOLO
    selected,_=load_trained_model(checkpoint)
    wrapper=YOLO("yolo11n.yaml"); wrapper.model=selected
    results=wrapper.val(data=str(yaml_path),split="val",imgsz=cfg["imgsz"],batch=cfg["batch"],
                        workers=cfg["workers"],device=0,half=False,rect=False,
                        conf=.001,iou=.7,agnostic_nms=False,max_det=300,plots=True,
                        project=str(Path(output).parent),name=Path(output).name,exist_ok=True)
    report={"metrics":results.results_dict,"annotated_validation_images":len(ctx["validation"]),
            "scope":"character boxes on annotated validation subset, not necessarily all OCR validation"}
    write_json(Path(output)/"detector-summary.json",report)
    return report


def benchmark(ctx,cfg,checkpoint,output,repeats=3,warmup=20):
    colab_only()
    import numpy as np
    from .ordering import order_detections
    rows=ctx["ocr_validation"]
    require(rows,"VALIDATION_REQUIRED")
    require(repeats>0 and warmup>=0,"BENCHMARK_COUNTS")
    verify_eval_images(ctx,rows)
    model,_=load_trained_model(checkpoint)
    samples=[]
    try:
        for i in range(warmup): predict_crop(model,ctx["root"],rows[i%len(rows)],cfg,collect_ledger=False)
        for repeat in range(repeats):
            for row in rows:
                detections,parts=predict_crop(model,ctx["root"],row,cfg,collect_ledger=False)
                start=time.perf_counter()
                order_detections(detections,row["height"],eps=cfg["eps"],min_samples=cfg["min_samples"])
                parts["ordering_s"]=time.perf_counter()-start
                parts["total_s"]=parts["total_before_order_s"]+parts["ordering_s"]
                samples.append(dict(image_id=row["image_id"],repeat=repeat,**parts))
        output=Path(output);output.mkdir(parents=True,exist_ok=True)
        with (output/"latency.csv").open("w",encoding="utf-8",newline="") as handle:
            writer=csv.DictWriter(handle,fieldnames=list(samples[0]));writer.writeheader();writer.writerows(samples)
        report={"model":"YOLO11n+DBSCAN","batch":1,"precision":"FP32","repeats":repeats,
                "warmup":warmup,"images":len(rows),"gpu":__import__('torch').cuda.get_device_name(0),
                "p50_seconds":float(np.percentile([s["total_s"] for s in samples],50)),
                "p95_seconds":float(np.percentile([s["total_s"] for s in samples],95)),
                "note":"No matched PARSeq speed claim until measured with its own isolated worker on the same GPU/crops."}
        write_json(output/"latency-summary.json",report)
        return report
    finally:
        del model
        __import__('torch').cuda.empty_cache()


def compare_parseq_csv(ctx,csv_path,output):
    """Evaluate externally exported PARSeq predictions on exact same current IDs/GT."""
    from .evaluation import edit_counts
    with Path(csv_path).open(encoding="utf-8-sig",newline="") as handle: predictions=list(csv.DictReader(handle))
    mapping={row["image_id"]:row for row in predictions}
    require(len(mapping)==len(predictions),"DUPLICATE_PARSEQ_IDS")
    expected={row["image_id"]:row for row in ctx["ocr_validation"]}
    require(set(mapping)==set(expected),"PARSEQ_COHORT_MISMATCH")
    correct=distance=characters=0
    for image_id,row in expected.items():
        p=mapping[image_id]
        require(p["ground_truth"]==row["text"],"PARSEQ_GT_VERSION_MISMATCH")
        correct+=p["prediction"]==row["text"]
        distance+=edit_counts(row["text"],p["prediction"])["edit_distance"];characters+=len(row["text"])
    report={"model":"PARSeq-Ti imported predictions","images":len(expected),"correct":correct,
            "exact_accuracy":correct/len(expected),"cer":distance/characters,"csv_sha256":sha256(csv_path),
            "manifest_sha256":ctx["manifest_sha256"],"latency":"NOT_MEASURED_BY_IMPORT"}
    write_json(Path(output)/"parseq-comparison.json",report)
    return report


def evaluate_frozen(ctx,cfg,folder,output,partition="validation",allow_test=False):
    require(partition in {"validation","test"},"EVALUATION_PARTITION")
    require(partition!="test" or allow_test,"TEST_DISABLED_BEFORE_CACHE_ACCESS")
    from .evaluation import evaluate_cache
    folder=Path(folder)
    receipt=json.loads((folder/"cache-receipt.json").read_text(encoding="utf-8"))
    require(receipt["manifest_sha256"]==ctx["manifest_sha256"],"CACHE_DATASET_VERSION_CHANGED")
    require(sha256(folder/"frozen-boxes.json")==receipt["cache_sha256"],"CACHE_HASH_CHANGED")
    cache=json.loads((folder/"frozen-boxes.json").read_text(encoding="utf-8"))
    rows=ctx["ocr_validation"] if partition=="validation" else ctx["test"]
    records=[dict(r,inference_error=receipt["inference_errors"].get(r["image_id"],""),
                  raw_detection_count=receipt.get("timing",{}).get(r["image_id"],{}).get("raw_candidates")) for r in rows]
    summary=evaluate_cache(records,cache,output,eps=cfg["eps"],min_samples=cfg["min_samples"],root=ctx["root"],partition=partition)
    write_json(Path(output)/"evaluation-provenance.json",{"cache_receipt_sha256":sha256(folder/"cache-receipt.json"),
               "checkpoint_sha256":receipt["checkpoint_sha256"],"cache_sha256":receipt["cache_sha256"],
               "manifest_sha256":ctx["manifest_sha256"],"inference_errors":receipt["inference_errors"]})
    return summary


def resume_probe(ctx,cfg,weights,output):
    """Two separate Colab processes, disposable real-annotation subset; no baseline score."""
    colab_only()
    import zipfile
    probe=Path(output)/("resume-probe-"+uuid.uuid4().hex[:10]);probe.mkdir(parents=True)
    rows=ctx["train"][:4]+ctx["validation"][:2]
    require(len(rows)>=2 and ctx["train"] and ctx["validation"],"PROBE_NEEDS_ACCEPTED_TRAIN_AND_VAL")
    root=probe/"dataset";root.mkdir()
    for row in rows:
        dst=root/row["image"];dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ctx["root"]/row["image"],dst)
    manifest=json.loads((ctx["root"]/"manifest.json").read_text(encoding="utf-8"))
    manifest["records"]=rows;manifest["dataset_version"]+="-diagnostic-subset"
    write_json(root/"manifest.json",manifest)
    local=dict(cfg,local_run=str(probe/"run"),drive_run=str(probe/"persistent"),
               epochs=3,patience=0,batch=2,workers=0,allow_partial_alphabet=True,gpu_budget_hours=.25)
    job={"root":str(root),"cfg":local,"weights":str(weights),"output":str(probe)}
    write_json(probe/"job.json",job)
    env=dict(os.environ)
    env["PYTHONPATH"]=str(Path(__file__).resolve().parents[1])+os.pathsep+env.get("PYTHONPATH","")
    for stage in ("interrupt","resume"):
        completed=subprocess.run([sys.executable,"-m","ocr_char.runtime","--probe",str(probe/"job.json"),stage],
                                 env=env,capture_output=True,text=True)
        (probe/f"{stage}.log").write_text(completed.stdout+completed.stderr,encoding="utf-8")
        require(completed.returncode==0,f"RESUME_PROBE_FAILED:{stage}: see {probe/stage}.log")
    report=json.loads((probe/"probe-result.json").read_text(encoding="utf-8"))
    require(report["status"]=="PASS","RESUME_PROBE_RESULT")
    report.update(parent_manifest_sha256=ctx["manifest_sha256"],diagnostic_only=True,
                  limitation="workers0 epoch-boundary probe; worker prefetch/bitwise trajectory equivalence not claimed")
    write_json(Path(output)/"resume-probe.json",report)
    return report


def _probe_worker(jobfile,stage):
    colab_only()
    import torch
    from .data import validate_dataset,export_yolo
    job=json.loads(Path(jobfile).read_text(encoding="utf-8"));cfg=job["cfg"]
    ctx=validate_dataset(job["root"]);yaml=export_yolo(ctx,Path(job["output"])/"yolo")
    if stage=="interrupt":
        cfg["probe_stop_after_epoch"]=1
        try: train(ctx,cfg,job["weights"],yaml)
        except TimeoutError as exc: require("EXPECTED_PROBE_INTERRUPT" in str(exc),str(exc))
        checkpoint=resolve_resume(cfg["drive_run"])
        saved=torch.load(checkpoint,map_location="cpu",weights_only=False)
        require(saved["epoch"]==0 and saved["char_steps"]>0,"PROBE_FIRST_EPOCH_COMMIT")
    else:
        checkpoint=resolve_resume(cfg["drive_run"])
        before=torch.load(checkpoint,map_location="cpu",weights_only=False)
        train(ctx,cfg,job["weights"],yaml,resume_path=checkpoint)
        after=torch.load(resolve_resume(cfg["drive_run"]),map_location="cpu",weights_only=False)
        require(after["epoch"]==2 and after["char_steps"]>before["char_steps"],"PROBE_DID_NOT_RESUME_UPDATES")
        write_json(Path(job["output"])/"probe-result.json",{"status":"PASS","processes":2,
                   "before_epoch":before["epoch"],"after_epoch":after["epoch"],"after_steps":after["char_steps"]})


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--probe",required=True);parser.add_argument("stage",choices=["interrupt","resume"])
    args=parser.parse_args();_probe_worker(args.probe,args.stage)
