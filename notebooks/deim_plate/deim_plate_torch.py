"""GPU/ONNX helpers for the DEIM plate notebook (need torch; run on Colab)."""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

import deim_plate_helpers as h

IMGSZ = 640
_TO_TENSOR = T.Compose([T.Resize((IMGSZ, IMGSZ)), T.ToTensor()])  # same as DEIM val + tools/inference


def load_state(ckpt):
    """Own checkpoints only: tensors/ints/dicts, so weights_only=True must succeed."""
    state = torch.load(ckpt, map_location='cpu', weights_only=True)
    return state['ema']['module'] if 'ema' in state else state['model']


def build_deim(deim_dir, config, ckpt, device):
    deim_dir = str(Path(deim_dir).resolve())
    if deim_dir not in sys.path:
        sys.path.insert(0, deim_dir)
    from engine.core import YAMLConfig
    cfg = YAMLConfig(str(config))
    if 'HGNetv2' in cfg.yaml_cfg:
        cfg.yaml_cfg['HGNetv2']['pretrained'] = False
    model = cfg.model
    model.load_state_dict(load_state(ckpt))

    class Deployed(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model.deploy()
            self.post = cfg.postprocessor.deploy()

        def forward(self, images, sizes):
            return self.post(self.model(images), sizes)

    return Deployed().to(device).eval()


@torch.no_grad()
def deim_predict(model, coco_path, img_root, out_path, device, batch=32, min_score=0.001):
    coco = json.loads(Path(coco_path).read_text(encoding='utf-8'))
    names = list(dict.fromkeys(im['file_name'] for im in coco['images']))
    preds, t0 = {}, time.time()
    for i in range(0, len(names), batch):
        chunk = names[i:i + batch]
        ims = [Image.open(Path(img_root) / n).convert('RGB') for n in chunk]
        x = torch.stack([_TO_TENSOR(im) for im in ims]).to(device)
        sizes = torch.tensor([[im.width, im.height] for im in ims], device=device)
        labels, boxes, scores = model(x, sizes)
        for n, b, s in zip(chunk, boxes.cpu().tolist(), scores.cpu().tolist()):
            preds[n] = [[sc, bx] for sc, bx in zip(s, b) if sc >= min_score]
    out = dict(model='deim', imgsz=IMGSZ, resize='stretch 640x640 (DEIM val transform)', min_score=min_score,
               images=len(names), seconds=time.time() - t0, device=str(device), predictions=preds)
    h.json_write(out_path, out)
    return out


def preprocess_deim(path):
    im = Image.open(path).convert('RGB')
    x = _TO_TENSOR(im).unsqueeze(0).numpy()
    return x, np.array([[im.width, im.height]], dtype=np.int64)


def letterbox_yolo(path, size=IMGSZ):
    im = Image.open(path).convert('RGB')
    r = min(size / im.width, size / im.height)
    nw, nh = round(im.width * r), round(im.height * r)
    canvas = Image.new('RGB', (size, size), (114, 114, 114))
    canvas.paste(im.resize((nw, nh), Image.BILINEAR), ((size - nw) // 2, (size - nh) // 2))
    return (np.asarray(canvas, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None]


def onnx_latency(onnx_path, feeds, threads, warmup=10, runs=100):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), so, providers=['CPUExecutionProvider'])
    names = [i.name for i in sess.get_inputs()]
    feed = dict(zip(names, feeds))
    for _ in range(warmup):
        sess.run(None, feed)
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        sess.run(None, feed)
        times.append((time.perf_counter() - t) * 1000)
    times.sort()
    return dict(threads=threads, runs=runs, median_ms=statistics.median(times),
                p90_ms=times[int(0.9 * (runs - 1))], min_ms=times[0])


def export_deim_onnx(model, out_path, opset=17):
    """Own export (DEIM's script forces onnxsim and the torch>=2.9 default dynamo exporter)."""
    import copy
    import onnx
    cpu = copy.deepcopy(model).cpu().eval()
    args = (torch.rand(1, 3, IMGSZ, IMGSZ), torch.tensor([[IMGSZ, IMGSZ]]))
    kw = dict(input_names=['images', 'orig_target_sizes'], output_names=['labels', 'boxes', 'scores'],
              dynamic_axes={'images': {0: 'N'}, 'orig_target_sizes': {0: 'N'}}, opset_version=opset,
              do_constant_folding=True)
    try:
        torch.onnx.export(cpu, args, str(out_path), dynamo=False, **kw)
    except TypeError:  # torch without the dynamo argument
        torch.onnx.export(cpu, args, str(out_path), **kw)
    onnx.checker.check_model(onnx.load(str(out_path)))
    return dict(onnx=str(out_path), sha256=h.sha256(out_path), opset=opset)


def onnx_deim_parity(model, onnx_path, image_paths, device):
    """Max |score| difference torch vs ONNX on a few validation images (sanity of export)."""
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
    diffs = []
    for p in image_paths:
        x, size = preprocess_deim(p)
        with torch.no_grad():
            _, _, s_t = model(torch.from_numpy(x).to(device), torch.from_numpy(size).to(device))
        _, _, s_o = sess.run(None, {'images': x, 'orig_target_sizes': size})
        diffs.append(float(np.abs(np.sort(s_t.cpu().numpy().ravel()) - np.sort(s_o.ravel())).max()))
    return dict(images=len(diffs), max_abs_score_diff=max(diffs))
