"""Tính nhãn K-Means / DBSCAN cho dữ liệu minh họa TỔNG HỢP của Hình 1.8–1.9 (Chương 1).

Chạy bằng venv có scikit-learn: D:\\app\\.venv-ocr\\Scripts\\python.exe -I scripts/thesis_fig_ch1_clusterdata.py <ra.json>
Dữ liệu là điểm tổng hợp (seed cố định), KHÔNG phải kết quả đo trên ảnh thật. Tham số DBSCAN của hàng ký tự
(eps = 0,105; min_samples = 2, trên tọa độ y chuẩn hóa) lấy đúng cấu hình của bước repack trong ứng dụng.
"""
import json
import sys

import numpy as np
from sklearn.cluster import DBSCAN, KMeans

rng = np.random.default_rng(20261107)

# --- Hình 1.8: khái niệm DBSCAN trên mặt phẳng ---
a = rng.normal([1.6, 1.8], 0.28, (16, 2))
b = rng.normal([4.2, 1.5], 0.30, (14, 2))
noise = np.array([[2.9, 3.4], [0.6, 3.3], [5.2, 3.2]])
EPS2, MIN2 = 0.62, 4
# điểm biên: thử các vị trí quanh cụm xanh, giữ điểm thuộc cụm nhưng không phải điểm lõi
base = np.vstack([a, b, noise])
cand = [[a[:, 0].max() + d, np.mean(a[:, 1]) + o] for d in (0.35, 0.45, 0.55) for o in (-0.5, -0.2, 0.2, 0.5)]
edge = []
for q in cand:
    P_try = np.vstack([base, edge + [q]])
    m = DBSCAN(eps=EPS2, min_samples=MIN2).fit(P_try)
    i = len(P_try) - 1
    if m.labels_[i] >= 0 and i not in set(m.core_sample_indices_) and (not edge or abs(q[1] - edge[-1][1]) > 0.5):
        edge.append(q)
    if len(edge) == 2:
        break
P = np.vstack([a, b, np.array(edge), noise])
db = DBSCAN(eps=EPS2, min_samples=MIN2).fit(P)
core = np.zeros(len(P), bool)
core[db.core_sample_indices_] = True
concept = {"points": P.tolist(), "labels": db.labels_.tolist(), "core": core.tolist(), "eps": EPS2, "min_samples": MIN2}

# --- Hình 1.9: tâm ký tự theo trục y (chuẩn hóa), có một vết nhiễu ---
def plate(rows, noise_y):
    xs, ys = [], []
    for y0, n in rows:
        x = np.linspace(0.12, 0.88, n) if len(rows) == 1 else np.linspace(0.2, 0.8, n)
        xs += list(x + rng.normal(0, 0.01, n))
        ys += list(y0 + rng.normal(0, 0.018, n))
    xs.append(0.5); ys.append(noise_y)  # vết bẩn / viền biển
    return np.array(xs), np.array(ys)

def _sort_labels_by_y(labels, ys):
    """Chuẩn hóa mã cụm tăng dần theo tung độ trung bình để so sánh trực quan K-Means vs DBSCAN."""
    labs = np.asarray(labels, dtype=int).copy()
    uniq = sorted({int(c) for c in labs if c >= 0}, key=lambda c: float(np.mean(ys[labs == c])))
    remap = {old: new for new, old in enumerate(uniq)}
    return [remap[int(c)] if c >= 0 else int(c) for c in labs]


cases = {}
for name, rows in {"two_row": [(0.28, 4), (0.72, 5)], "one_row": [(0.52, 8)]}.items():
    x, y = plate(rows, 0.06)
    f = y.reshape(-1, 1)
    km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(f)
    dbs = DBSCAN(eps=0.105, min_samples=2).fit(f)
    km_labels = _sort_labels_by_y(km.labels_, y)
    dbs_labels = _sort_labels_by_y(dbs.labels_, y)
    cases[name] = {"x": x.tolist(), "y": y.tolist(), "kmeans": km_labels,
                   "kmeans_centers": sorted(km.cluster_centers_.ravel().tolist()), "dbscan": dbs_labels}

json.dump({"concept": concept, "cases": cases}, open(sys.argv[1], "w"), indent=1)
print({k: sorted(set(v["dbscan"])) for k, v in cases.items()}, "concept clusters", sorted(set(db.labels_)),
      "border points", int(((db.labels_ >= 0) & ~core).sum()))
