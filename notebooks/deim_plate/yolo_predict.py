"""Run in the separate YOLO venv: predictions of the D6 YOLO11n baseline, same JSON shape as DEIM.

python yolo_predict.py predict --weights best.pt --coco instances_validation.json --img-root DATA --out preds.json
python yolo_predict.py export --weights best.pt --out-dir DIR
"""
import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def predict(a):
    from ultralytics import YOLO
    coco = json.loads(Path(a.coco).read_text(encoding='utf-8'))
    names = list(dict.fromkeys(im['file_name'] for im in coco['images']))
    model = YOLO(a.weights)
    preds, t0 = {}, time.time()
    for i in range(0, len(names), a.batch):
        chunk = names[i:i + a.batch]
        results = model.predict([str(Path(a.img_root) / n) for n in chunk], imgsz=a.imgsz, conf=a.conf, iou=a.iou,
                                max_det=300, device=a.device, half=False, verbose=False)
        for n, r in zip(chunk, results):
            b = r.boxes
            preds[n] = [[float(s), [float(v) for v in xyxy]] for s, xyxy in zip(b.conf.tolist(), b.xyxy.tolist())]
    out = dict(model='yolo11n-d6', weights_sha256=sha256(a.weights), imgsz=a.imgsz, resize='letterbox (ultralytics)',
               min_score=a.conf, nms_iou=a.iou, images=len(names), seconds=time.time() - t0, device=a.device,
               predictions=preds)
    tmp = Path(a.out).with_suffix('.tmp')
    tmp.write_text(json.dumps(out), encoding='utf-8')
    tmp.replace(a.out)
    print(json.dumps({k: v for k, v in out.items() if k != 'predictions'}))


def export(a):
    from ultralytics import YOLO
    path = YOLO(a.weights).export(format='onnx', imgsz=a.imgsz, opset=17, dynamic=False, simplify=False, half=False)
    out = Path(a.out_dir) / 'yolo11n-d6-640.onnx'
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, out)
    print(json.dumps(dict(onnx=str(out), sha256=sha256(out))))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['predict', 'export'])
    p.add_argument('--weights', required=True)
    p.add_argument('--coco')
    p.add_argument('--img-root')
    p.add_argument('--out')
    p.add_argument('--out-dir')
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--conf', type=float, default=0.001)
    p.add_argument('--iou', type=float, default=0.7)
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--device', default='0')
    a = p.parse_args()
    predict(a) if a.mode == 'predict' else export(a)
