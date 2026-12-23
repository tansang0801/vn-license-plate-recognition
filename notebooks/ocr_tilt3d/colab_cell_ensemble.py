# A1 (Colab): ensemble trung bình softmax các checkpoint T1/T2 - CHỈ SUY LUẬN, không train, không dùng test.
# Dán vào một cell mới ở CUỐI notebook, sau khi đã chạy mục 1-12 (cần VAL_RECORDS, PARSEQ_TRANSFORM, DEVICE,
# load_parseq_tiny_model, rt). Đường dẫn dưới đây là đường dẫn Drive đã dùng ở các run trước; sửa nếu khác.
import itertools
import cv2
import numpy as np
import torch
from PIL import Image

BASE = "/content/drive/MyDrive/TLCN-KLTN/artifacts"
CKPTS = {
    "T1_s006": f"{BASE}/OCR-TILT3D-20261110-001/T1/best_tilt_candidate.pt",
    "T1_s007": f"{BASE}/OCR-TILT3D-20261112-002/T1/best_tilt_candidate.pt",
    "T2_s006": f"{BASE}/OCR-TILT3D-20261112-001/T2/best_tilt_candidate.pt",
    "T2_s007": f"{BASE}/OCR-TILT3D-20261112-002/T2/best_tilt_candidate.pt",
}

def _tensors(records):
    out = []
    for rec in records:
        path = rec["repacked_image_path"] if "repacked_image_path" in rec else rec["image_path"]
        bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        out.append(PARSEQ_TRANSFORM(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))))
    return torch.stack(out)

VAL_X = _tensors(VAL_RECORDS)                      # giống đường đánh giá của mục 16 (ảnh repack đã cache)
GT = [r["text"] for r in VAL_RECORDS]
WIDTH = [cv2.imread(r["image_path"], cv2.IMREAD_COLOR).shape[1] for r in VAL_RECORDS]

PROBS = {}
for name, path in CKPTS.items():
    model = load_parseq_tiny_model(path)
    chunks = []
    with torch.inference_mode():
        for i in range(0, len(VAL_X), 64):
            chunks.append(model(VAL_X[i:i + 64].to(DEVICE)).softmax(-1).float().cpu())
    PROBS[name] = torch.cat(chunks)
    del model
    torch.cuda.empty_cache()
    print("đã tính", name, tuple(PROBS[name].shape))

def score(names):
    mean = torch.stack([PROBS[n] for n in names]).mean(0)
    tok = load_parseq_tiny_model(CKPTS[names[0]]).tokenizer
    preds = []
    for i in range(0, len(mean), 64):
        preds += tok.decode(mean[i:i + 64])[0]
    exact = sum(p == g for p, g in zip(preds, GT))
    edit = sum(rt.levenshtein_distance(g, p) for p, g in zip(preds, GT))
    small = sum(rt.levenshtein_distance(g, p) for p, g, w in zip(preds, GT, WIDTH) if w < 45)
    return exact, edit, small

print(f"{'tổ hợp':32} đúng/646  edit  edit(<45px)")
combos = [(n,) for n in CKPTS] + [("T1_s006", "T1_s007"), ("T2_s006", "T2_s007"),
                                  ("T1_s006", "T2_s006"), ("T1_s007", "T2_s007"), tuple(CKPTS)]
for c in combos:   # in TẤT CẢ tổ hợp, không chỉ tổ hợp tốt nhất (tránh chọn theo validation)
    e, d, s = score(list(c))
    print(f"{'+'.join(c):32} {e:4d}  {d:5d}  {s:5d}")
print("Mốc: F 523/333; T1 528-535 / 316-320; T2 530-533 / 310-323 (checkpoint đơn).")
