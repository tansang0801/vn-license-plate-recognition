"""Theo dõi biển số qua các frame (IoU) + bỏ phiếu OCR. Chỉ dùng thư viện chuẩn để test bằng Python hệ thống.

Track: nối khung frame mới với track gần nhất theo IoU (hoặc khoảng cách tâm khi IoU thấp do xe chạy).
Vote: lấy độ dài chuỗi phổ biến nhất (theo tổng điểm OCR), rồi bỏ phiếu từng vị trí ký tự có trọng số điểm OCR.
Kết quả chỉ "chốt" khi track có >= min_hits lần đọc hợp lệ (crop đủ rộng) và tỉ lệ đồng thuận >= min_agree.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

# Mẫu biển VN thường gặp (ô tô 51C09505 / 51C095051, xe máy 59X312345, 2 chữ 51LD12345). Chỉ để gắn cờ, không lọc.
PLATE_RE = re.compile(r"^\d{2}[A-ZĐ]{1,2}\d{4,6}$")


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def center_dist_ratio(a, b) -> float:
    """Khoảng cách tâm chia cho bề rộng khung lớn hơn."""
    ca = ((a[0] + a[2]) / 2, (a[1] + a[3]) / 2)
    cb = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    w = max(a[2] - a[0], b[2] - b[0], 1.0)
    return ((ca[0] - cb[0]) ** 2 + (ca[1] - cb[1]) ** 2) ** 0.5 / w


def vote(reads: list[tuple[str, float]]) -> tuple[str, float]:
    """reads = [(text, score)]. Trả (chuỗi, tỉ lệ đồng thuận 0..1 theo trọng số)."""
    reads = [(t, max(s, 1e-3)) for t, s in reads if t]
    if not reads:
        return "", 0.0
    by_len = defaultdict(float)
    for t, s in reads:
        by_len[len(t)] += s
    L = max(by_len, key=by_len.get)
    same = [(t, s) for t, s in reads if len(t) == L]
    chars, agree = [], []
    for i in range(L):
        c = defaultdict(float)
        for t, s in same:
            c[t[i]] += s
        best = max(c, key=c.get)
        chars.append(best)
        agree.append(c[best] / sum(c.values()))
    total = sum(s for _, s in reads)
    # đồng thuận = (phần trọng số có cùng độ dài) × (vị trí kém đồng thuận nhất)
    return "".join(chars), (by_len[L] / total) * min(agree)


@dataclass
class Track:
    tid: int
    box: list
    first_t: float
    last_t: float
    hits: int = 1
    reads: list = field(default_factory=list)  # (text, score, width)
    best_crop: object = None
    best_score: float = -1.0
    emitted: bool = False

    def good_reads(self, min_w: float):
        return [(t, s) for t, s, w in self.reads if w >= min_w]

    def result(self, min_w: float):
        return vote(self.good_reads(min_w))


class PlateTracker:
    def __init__(self, iou_thr=0.2, dist_thr=2.5, max_age_s=1.5, min_hits=3, min_agree=0.5, min_w=30.0,
                 stop_ocr_after=6, min_exact=2, size_ratio=1.8):
        self.iou_thr, self.dist_thr, self.max_age_s = iou_thr, dist_thr, max_age_s
        self.min_hits, self.min_agree, self.min_w = min_hits, min_agree, min_w
        self.stop_ocr_after = stop_ocr_after
        self.min_exact, self.size_ratio = min_exact, size_ratio
        self.tracks: dict[int, Track] = {}
        self._next = 1

    def assign(self, boxes, t):
        """Gán mỗi khung vào track (greedy theo IoU). Trả list tid cùng thứ tự boxes."""
        pairs = []
        for i, b in enumerate(boxes):
            for tid, tr in self.tracks.items():
                if t - tr.last_t > self.max_age_s:
                    continue
                v = iou(b, tr.box)
                if v >= self.iou_thr:
                    pairs.append((v + 1.0, i, tid))
                else:
                    wb, wt = b[2] - b[0], tr.box[2] - tr.box[0]
                    if max(wb, wt) > self.size_ratio * max(min(wb, wt), 1e-6):
                        continue  # kích thước quá khác -> không phải cùng biển
                    d = center_dist_ratio(b, tr.box)
                    if d <= self.dist_thr:
                        pairs.append((1.0 - d / (self.dist_thr + 1e-9), i, tid))
        pairs.sort(reverse=True)
        out, used_b, used_t = [None] * len(boxes), set(), set()
        for _, i, tid in pairs:
            if i in used_b or tid in used_t:
                continue
            out[i] = tid; used_b.add(i); used_t.add(tid)
            tr = self.tracks[tid]; tr.box = list(boxes[i]); tr.last_t = t; tr.hits += 1
        for i, b in enumerate(boxes):
            if out[i] is None:
                tid = self._next; self._next += 1
                self.tracks[tid] = Track(tid, list(b), t, t)
                out[i] = tid
        return out

    def needs_ocr(self, tid) -> bool:
        tr = self.tracks[tid]
        good = tr.good_reads(self.min_w)
        if len(good) < self.stop_ocr_after:
            return True
        _, agree = vote(good)
        return agree < 0.8  # đã đọc đủ và rất đồng thuận thì thôi gọi OCR cho track này

    def add_read(self, tid, text, score, width, crop=None):
        tr = self.tracks[tid]
        tr.reads.append((text, float(score), float(width)))
        if crop is not None and width >= self.min_w and score > tr.best_score:
            tr.best_score, tr.best_crop = float(score), crop

    def confirmed(self, tr: Track):
        good = tr.good_reads(self.min_w)
        if len(good) < self.min_hits:
            return None
        text, agree = vote(good)
        if agree < self.min_agree or not text:
            return None
        if sum(1 for t, _ in good if t == text) < self.min_exact:
            return None  # chuỗi chốt phải được đọc y hệt ít nhất min_exact lần
        return text, agree, len(good)

    def pop_finished(self, t, force=False):
        """Track đã mất quá max_age_s (hoặc force) -> trả về và xóa."""
        done = [tid for tid, tr in self.tracks.items() if force or t - tr.last_t > self.max_age_s]
        return [self.tracks.pop(tid) for tid in done]


def plate_format_ok(text: str) -> bool:
    return bool(PLATE_RE.match(text))
