import sys
sys.path.insert(0, r"D:\app")
import numpy as np, torch, cv2
from workers.detection_worker import DetectionWorker
from core.image_ops import prepare_detection_tensor, inverse_boxes

w = DetectionWorker(checkpoint=r"D:\app\models\detection\best.pt", device="cpu"); w.initialize()
rgb = np.load(r"D:\app\outputs\20261126-221841-d802ad5c\image-001\source-rgb.npy")
FRONT = [212, 787, 331, 860]  # front motorbike plate found by 640 (conf .68)
print("source", rgb.shape)
cv2.imwrite(r"C:\Users\PC\AppData\Local\Temp\claude\65bd5ce6d4899f30\17bb6c6a-e93b-4ab7-a89e-d058e50c9e9a\scratchpad\front.png",
            cv2.cvtColor(cv2.resize(rgb[760:890, 180:360], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST), cv2.COLOR_RGB2BGR))

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy; return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i)

def run(img, size):
    t, aff = prepare_detection_tensor(img, (size, size))
    with torch.inference_mode():
        p = w.model(torch.from_numpy(t).unsqueeze(0))
    p = (p[0] if isinstance(p, (tuple, list)) else p)[0].T.numpy()  # N x 5 (cx,cy,w,h,conf)
    boxes = np.stack([p[:,0]-p[:,2]/2, p[:,1]-p[:,3]/2, p[:,0]+p[:,2]/2, p[:,1]+p[:,3]/2], 1)
    src = inverse_boxes(boxes, aff)
    sx = img.shape[1] / rgb.shape[1]
    src = src / sx
    front = max((p[i,4] for i in range(len(p)) if iou(src[i], FRONT) > .3), default=0)
    k = p[:,4].argmax()
    return float(p[:,4].max()), float(front), [int(x) for x in src[k]], float(p[k,2]/size*size)

print("== A: same source, input size sweep (plate width in input px = 119*scale)")
for s in [512, 576, 640, 704, 768, 832, 896, 960, 1088, 1280]:
    mx, fr, box, _ = run(rgb, s)
    print(f"{s:5d} scale {s/1764:.2f} plate_w {119*s/1764:5.1f}px  max_conf {mx:.3f}  front_conf {fr:.3f}  top_box {box}")

print("== B: blur-out (downsample source to 640 wide then upsample back), run at 960/1280")
small = cv2.resize(rgb, (640, round(985*640/1764)), interpolation=cv2.INTER_AREA)
soft = cv2.resize(small, (1764, 985), interpolation=cv2.INTER_LINEAR)
for s in [640, 960, 1280]:
    mx, fr, box, _ = run(soft, s); print(f"soft {s}: max {mx:.3f} front {fr:.3f}")

print("== C: sharpen source, run at 640/960/1280")
sh = cv2.addWeighted(rgb, 1.8, cv2.GaussianBlur(rgb, (0, 0), 2), -0.8, 0)
for s in [640, 960, 1280]:
    mx, fr, box, _ = run(sh, s); print(f"sharp {s}: max {mx:.3f} front {fr:.3f}")

print("== D: JPEG-like: estimate sharpness (Laplacian var) of front plate region at each scale")
for s in [640, 960, 1280]:
    r = cv2.resize(rgb, None, fx=s/1764, fy=s/1764, interpolation=cv2.INTER_AREA)
    y1, y2, x1, x2 = [int(v*s/1764) for v in (787, 860, 212, 331)]
    print(s, "lapvar plate", round(cv2.Laplacian(cv2.cvtColor(r[y1:y2, x1:x2], cv2.COLOR_RGB2GRAY), cv2.CV_64F).var(), 1))

print("== E: fixed input 640, crop window around front plate -> vary plate pixel size only")
cx, cy = (212+331)//2, (787+860)//2
for C in [1764, 1200, 985, 800, 640, 500, 400]:
    C2 = min(C, 985) if C > 985 else C
    x1 = max(0, min(1764-C, cx-C//2)); y1 = max(0, min(985-C2, cy-C2//2))
    crop = rgb[y1:y1+C2, x1:x1+C]
    t, aff = prepare_detection_tensor(crop, (640, 640))
    with torch.inference_mode():
        p = w.model(torch.from_numpy(t).unsqueeze(0))
    p = (p[0] if isinstance(p, (tuple, list)) else p)[0].T.numpy()
    print(f"crop {C}x{C2}: plate_w {119*aff['sx']:5.1f}px in 640 input, max_conf {p[:,4].max():.3f}")

print("== F: whole image, input 960 but source shrunk first so plate is ~43px (scale .36), padded on canvas")
small = cv2.resize(rgb, (640, 357), interpolation=cv2.INTER_AREA)
canvas = np.full((672, 1176, 3), 114, np.uint8); canvas[:357, :640] = small
t, aff = prepare_detection_tensor(canvas, (960, 960))  # canvas 1176 wide -> scale .816 => plate ~35px
with torch.inference_mode():
    p = w.model(torch.from_numpy(t).unsqueeze(0))
p = (p[0] if isinstance(p, (tuple, list)) else p)[0].T.numpy()
print(f"960 input, plate ~{119*640/1764*aff['sx']:.1f}px: max_conf {p[:,4].max():.3f}")
