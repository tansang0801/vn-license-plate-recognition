"""Chuyển detection ký tự (YOLO, dataset plate-ocr.v1i.yolov11) -> chuỗi biển số VN.

Dataset Roboflow 'plate-ocr' có 30 class, tên class chỉ là SỐ THỨ TỰ '0'..'29'
(không phải ký tự). Mapping tên class -> ký tự suy ra bằng cách cắt mẫu từng class và đọc
bằng mắt (xem README.md cùng thư mục):
    0..8  -> '1'..'9'      9..28 -> A B C D E F G H K L M N P S T U V X Y Z      29 -> '0'
Lưu ý: file nhãn lưu class-id = chỉ số trong danh sách `names` của data.yaml (sắp xếp theo
chuỗi: '0','1','10','11',...), KHÔNG phải số trong tên class. Phải đi 2 bước id -> name -> ký tự.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# data.yaml -> names (thứ tự đúng như trong file)
YAML_NAMES = ['0', '1', '10', '11', '12', '13', '14', '15', '16', '17', '18', '19', '2', '20',
              '21', '22', '23', '24', '25', '26', '27', '28', '29', '3', '4', '5', '6', '7', '8', '9']
# tên class (số) -> ký tự
NAME_TO_CHAR = {str(i): c for i, c in enumerate("123456789ABCDEFGHKLMNPSTUVXYZ0")}
ID_TO_CHAR = {i: NAME_TO_CHAR[n] for i, n in enumerate(YAML_NAMES)}
CHAR_TO_ID = {c: i for i, c in ID_TO_CHAR.items()}

# Nhầm lẫn hình dạng chữ <-> số (dùng khi vị trí ép buộc kiểu ký tự)
LETTER_TO_DIGIT = {'D': '0', 'B': '8', 'S': '5', 'Z': '2', 'G': '6', 'T': '7', 'A': '4'}
DIGIT_TO_LETTER = {'0': 'D', '8': 'B', '5': 'S', '2': 'Z', '6': 'G', '7': 'T', '4': 'A'}

# Mã tỉnh/thành (kiểm mềm, không dùng để loại bỏ)
PROVINCES = set(map(str, [11, 12, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33,
                          34, 35, 36, 37, 38, 39, 40, 41, 43, 47, 48, 49, *range(50, 61), 61, 62, 63, 64, 65, 66, 67, 68, 69,
                          70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 88, 89, 90, 92, 93,
                          94, 95, 97, 98, 99]))

RE_TWO = re.compile(r'^\d{2}[A-Z]{1,2}\d?$')          # dòng 1: 29B1, 29MD1, 80NG, 54T1
RE_NUM = re.compile(r'^\d{4,5}$')                      # dòng 2: 4-5 số
RE_ONE = re.compile(r'^\d{2}[A-Z]{1,2}\d?\d{4,5}$')    # 1 dòng: 30A12345, 51F12345, 29MD112345
MAX_CORR = 2          # sửa nhiều hơn mức này => không tin là biển VN
# biển châu Âu hay gặp trong dataset (Czech 7B1 4095 / Croatia ZG 1778-B ...): chỉ để NHẬN RA, không đọc theo luật VN
RE_FOREIGN = re.compile(r'^(?:\d[A-Z0-9]{2}\d{4}|[A-Z]{1,3}\d{3,5}[A-Z]{0,2}|[A-Z]{2,3}\d{3,4}[A-Z]?)$')


@dataclass
class Det:
    cls: int            # class-id trong file nhãn / model
    cx: float
    cy: float
    w: float
    h: float
    conf: float = 1.0

    @property
    def ch(self) -> str:
        return ID_TO_CHAR[self.cls]


@dataclass
class PlateResult:
    raw: str                    # đọc thô theo thứ tự hình học ('|' ngăn dòng)
    text: str                   # sau sửa lỗi theo vị trí (không dấu cách/gạch)
    lines: list[str]
    pretty: str                 # dạng hiển thị: 29-B1 123.45 / 30A-123.45
    n_lines: int
    valid: bool                 # khớp cú pháp biển VN (sau sửa, <= MAX_CORR sửa)
    province_ok: bool           # mã tỉnh nằm trong danh sách (kiểm mềm)
    corrections: list[str] = field(default_factory=list)
    kind: str = 'unknown'       # vn_1line | vn_2line | foreign | unknown | reject
    strict: bool = False        # khớp cú pháp VN ngay từ chuỗi thô, không cần sửa


def _iou(a: Det, b: Det) -> float:
    ax1, ax2, ay1, ay2 = a.cx - a.w / 2, a.cx + a.w / 2, a.cy - a.h / 2, a.cy + a.h / 2
    bx1, bx2, by1, by2 = b.cx - b.w / 2, b.cx + b.w / 2, b.cy - b.h / 2, b.cy + b.h / 2
    iw, ih = min(ax2, bx2) - max(ax1, bx1), min(ay2, by2) - max(ay1, by1)
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / (a.w * a.h + b.w * b.h - inter)


def dedupe(dets: list[Det], iou_thr: float = 0.5) -> list[Det]:
    """NMS không phân biệt class: 2 ký tự không bao giờ chồng nhau nhiều."""
    keep: list[Det] = []
    for d in sorted(dets, key=lambda d: -d.conf):
        if all(_iou(d, k) < iou_thr for k in keep):
            keep.append(d)
    return keep


def _fit(g: list[Det]):
    n = len(g)
    mx, my = sum(d.cx for d in g) / n, sum(d.cy for d in g) / n
    den = sum((d.cx - mx) ** 2 for d in g)
    a = sum((d.cx - mx) * (d.cy - my) for d in g) / den if den > 1e-9 else 0.0
    return a, my - a * mx


def split_lines(dets: list[Det]) -> list[list[Det]]:
    """Tách 1 dòng / 2 dòng. 2 dòng khi khe hở lớn nhất giữa các cy > 0.6 x chiều cao ký tự trung vị.
    Sau đó tinh chỉnh bằng đường thẳng giữa 2 cụm để chịu biển nghiêng nhẹ."""
    if len(dets) < 2:
        return [dets] if dets else []
    med_h = sorted(d.h for d in dets)[len(dets) // 2]
    ys = sorted(d.cy for d in dets)
    gap, i = max((ys[k + 1] - ys[k], k) for k in range(len(ys) - 1))
    one = [sorted(dets, key=lambda d: d.cx)]
    if gap < 0.6 * med_h:
        return one
    thr = (ys[i] + ys[i + 1]) / 2
    top = [d for d in dets if d.cy <= thr]
    bot = [d for d in dets if d.cy > thr]
    if len(top) >= 2 and len(bot) >= 2:
        (a1, b1), (a2, b2) = _fit(top), _fit(bot)
        a, b = (a1 + a2) / 2, (b1 + b2) / 2
        t2 = [d for d in dets if d.cy <= a * d.cx + b]
        b2_ = [d for d in dets if d.cy > a * d.cx + b]
        if len(t2) >= 2 and len(b2_) >= 2:
            top, bot = t2, b2_
    if len(top) < 2 or len(bot) < 2:      # cụm 1 ký tự => nhiễu, coi như 1 dòng
        return one
    return [sorted(top, key=lambda d: d.cx), sorted(bot, key=lambda d: d.cx)]


def _force(ch: str, want: str, corr: list[str], pos: str) -> str:
    """want: 'D' (digit) | 'L' (letter)."""
    if want == 'D' and not ch.isdigit():
        n = LETTER_TO_DIGIT.get(ch)
        if n:
            corr.append(f"{pos}:{ch}->{n}")
            return n
    if want == 'L' and ch.isdigit():
        n = DIGIT_TO_LETTER.get(ch)
        if n:
            corr.append(f"{pos}:{ch}->{n}")
            return n
    return ch


def _fix_two_line(l1: str, l2: str, corr: list[str]):
    """Biển 2 dòng: dòng 1 = 2 số + 1-2 chữ + [số]; dòng 2 = 4-5 số."""
    if not (3 <= len(l1) <= 5):
        return l1, l2
    a = ''.join(_force(c, 'D', corr, f"L1[{i}]") for i, c in enumerate(l1[:2]))
    b = _force(l1[2], 'L', corr, "L1[2]")
    rest = l1[3:]
    # ký tự 4 (29B1 số / 29MD chữ): để nguyên; ký tự 5 (nếu có) là số
    rest = rest[:1] + ''.join(_force(c, 'D', corr, f"L1[{4 + i}]") for i, c in enumerate(rest[1:]))
    l2n = ''.join(_force(c, 'D', corr, f"L2[{i}]") for i, c in enumerate(l2))
    return a + b + rest, l2n


def _fix_one_line(s: str, corr: list[str]):
    """Biển 1 dòng: ép chắc chắn 2 ký tự đầu = số, ký tự thứ 3 = chữ, 4 ký tự cuối = số
    (vùng giữa để nguyên vì series có thể là chữ hoặc số)."""
    if len(s) < 7:
        return s
    out = list(s)
    for i in (0, 1):
        out[i] = _force(out[i], 'D', corr, f"[{i}]")
    out[2] = _force(out[2], 'L', corr, "[2]")
    for i in range(len(s) - 4, len(s)):
        out[i] = _force(out[i], 'D', corr, f"[{i}]")
    return ''.join(out)


def _vn_check(lines: list[str]) -> bool:
    if len(lines) == 2:
        return bool(RE_TWO.match(lines[0]) and RE_NUM.match(lines[1]))
    if len(lines) == 1:
        return bool(RE_ONE.match(lines[0]))
    return False


def _pretty(fixed: list[str]) -> str:
    if len(fixed) == 2:
        l1, l2 = fixed
        return f"{l1[:2]}-{l1[2:]} " + (f"{l2[:3]}.{l2[3:]}" if len(l2) == 5 else l2)
    m = re.match(r'^(\d{2}[A-Z]{1,2}\d??)(\d{5}|\d{4})$', fixed[0])   # lười ở series: ưu tiên đuôi 5 số
    g = m.group(2)
    return f"{m.group(1)}-{g[:3]}.{g[3:]}" if len(g) == 5 else f"{m.group(1)}-{g}"


def decode(dets: list[Det]) -> PlateResult:
    """list[Det] (toạ độ chuẩn hoá, có thể kèm conf) -> PlateResult."""
    dets = dedupe(dets)
    if dets:  # bỏ box quá nhỏ (nhiễu) so với trung vị chiều cao
        med = sorted(d.h for d in dets)[len(dets) // 2]
        dets = [d for d in dets if d.h >= 0.5 * med]
    lines = split_lines(dets)
    raw_lines = [''.join(d.ch for d in ln) for ln in lines]
    raw = '|'.join(raw_lines)
    if not dets or len(dets) > 14:                      # rỗng / ảnh bảng font / nhãn hỏng
        return PlateResult(raw, ''.join(raw_lines), raw_lines, '', len(raw_lines), False, False, [], 'reject', False)
    strict = _vn_check(raw_lines)
    corr: list[str] = []
    if len(raw_lines) == 2:
        fixed = list(_fix_two_line(raw_lines[0], raw_lines[1], corr))
        limit = MAX_CORR
    elif not strict and RE_FOREIGN.match(raw_lines[0]):
        # 1 dòng không khớp VN mà khớp dạng châu Âu (vd Czech 4B2 1234): KHÔNG sửa, tránh biến thành
        # '48Z1234' giả biển VN
        fixed, limit = raw_lines, 0
    else:
        fixed = [_fix_one_line(raw_lines[0], corr)]
        limit = 1          # biển 1 dòng: chỉ tin tối đa 1 lần sửa
    valid = _vn_check(fixed) and len(corr) <= limit
    if not valid:                                       # không ép sửa khi vẫn không hợp lệ VN
        fixed, corr = raw_lines, []
    text = ''.join(fixed)
    if valid and corr:
        kind = 'vn_fixed'      # hợp lệ chỉ nhờ sửa => khi xử lý NHÃN GT thì coi là đáng ngờ (xem README)
    elif valid:
        kind = 'vn_2line' if len(fixed) == 2 else 'vn_1line'
    elif len(fixed) == 1 and RE_FOREIGN.match(text):
        kind = 'foreign'
    else:
        kind = 'unknown'
    return PlateResult(raw=raw, text=text, lines=fixed, pretty=_pretty(fixed) if valid else ' '.join(fixed),
                       n_lines=len(fixed), valid=valid, province_ok=bool(valid and text[:2] in PROVINCES),
                       corrections=corr, kind=kind, strict=strict)


def read_yolo_label(path: str) -> list[Det]:
    out = []
    with open(path, encoding='utf8') as f:
        for ln in f:
            p = ln.split()
            if len(p) >= 5:
                out.append(Det(int(p[0]), *map(float, p[1:5]), conf=float(p[5]) if len(p) > 5 else 1.0))
    return out


def dets_from_ultralytics(result) -> list[Det]:
    """1 kết quả ultralytics (model.predict) -> list[Det] (toạ độ chuẩn hoá)."""
    b = result.boxes
    xywhn, cls, conf = b.xywhn.cpu().tolist(), b.cls.cpu().tolist(), b.conf.cpu().tolist()
    return [Det(int(c), *xy, conf=float(s)) for xy, c, s in zip(xywhn, cls, conf)]
