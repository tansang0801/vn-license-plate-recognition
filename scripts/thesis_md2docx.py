"""Chuyển một chương Markdown (quy ước trong docs/tieu-luan/noi-dung/) thành .docx Mẫu 5.

Quy ước:
  # CHƯƠNG n. TÊN      -> tên chương        ## n.m TÊN  -> mục mức 1
  ### n.m.k Tên        -> mục mức 2         #### Tên    -> mục mức 3
  "Bảng: <tên>" + bảng Markdown + (tùy chọn) "> chú thích"
  ![<tên hình>](<đường dẫn tương đối>){width=<cm>}
  "- " gạch đầu dòng; khối <!-- ... --> bị bỏ qua (ghi chú làm việc).
  $$ tex $$ (một dòng) = công thức Word có đánh số (cú pháp TeX rút gọn, xem thesis_math.py)
  _{x} chỉ số dưới, ^{x} chỉ số trên trong văn bản; *nghiêng*; **đậm**
  [@khoa] hoặc [@khoa1; @khoa2] = trích dẫn; số [n] tự đánh theo thứ tự ABC trên MỌI chương trong noi-dung/
Chạy: python scripts/thesis_md2docx.py <chuong.md> <ra.docx> [--refs]   (--refs: in danh mục tài liệu tham khảo tạm)
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from thesis_docx import build  # noqa: E402

TEXT_WIDTH_CM = 16.0


def clean(s):
    return s.replace("`", "").replace("[CHƯA CHẠY]", "[CHƯA CHẠY]").strip()


def parse(md_path):
    src = Path(md_path)
    text = re.sub(r"<!--.*?-->", "", src.read_text(encoding="utf-8"), flags=re.S)
    lines = text.splitlines()
    blocks, chapter_no, i, pending_caption = [], 1, 0, None
    pending_widths, pending_split = None, False
    para = []

    def flush():
        if para:
            blocks.append(("p", clean(" ".join(para))))
            para.clear()

    while i < len(lines):
        ln = lines[i].rstrip()
        s = ln.strip()
        if not s:
            flush(); i += 1; continue
        m = re.match(r"^(#{1,4})\s+(.*)$", s)
        if m:
            flush()
            lvl, title = len(m.group(1)), clean(m.group(2))
            if lvl == 1:
                cm = re.search(r"CHƯƠNG\s+(\d+)", title)
                if cm:
                    chapter_no = int(cm.group(1))
            blocks.append((["chapter", "h1", "h2", "h3"][lvl - 1], title))
            i += 1; continue
        m = re.match(r"^\$\$(.+)\$\$$", s)
        if m:
            flush()
            eqs = [m.group(1).strip()]
            i += 1
            while i < len(lines):
                m2 = re.match(r"^\$\$(.+)\$\$$", lines[i].strip())
                if not m2:
                    break
                eqs.append(m2.group(1).strip())
                i += 1
            blocks.append(("equation", eqs[0]) if len(eqs) == 1 else ("equations", eqs))
            continue
        if s.startswith("Bảng:"):
            flush()
            mw = re.search(r"\s*\{widths=([\d.\s]+)\}\s*$", s)  # tùy chọn: {widths=1.3 2 2.5 ...} (tỉ lệ cột)
            pending_widths = [float(x) for x in mw.group(1).split()] if mw else None
            s = s[:mw.start()] if mw else s
            pending_split = s.rstrip().endswith("{split}")  # tùy chọn: cho phép bảng ngắt trang (lặp hàng tiêu đề)
            s = s.rstrip()[:-7] if pending_split else s
            pending_caption = clean(s[5:]); i += 1; continue
        if s.startswith("|"):
            flush()
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [clean(c) for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            note = None
            j = i
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines) and lines[j].strip().startswith(">"):
                note = clean(lines[j].strip()[1:]); i = j + 1
            header, body = rows[0], rows[1:]
            ncol = len(header)
            plain = [[re.sub(r"\*", "", r[c]) for c in range(ncol)] for r in rows]
            lens = [max(len(r[c]) for r in plain) for c in range(ncol)]
            word = [max(len(w) for r in plain for w in (r[c].split(" ") or [""])) for c in range(ncol)]
            weights = [max(word[c] * 1.15 + 3, min(lens[c], 36) * 0.6, 5) for c in range(ncol)]
            tot = sum(weights)
            if pending_widths and len(pending_widths) == ncol:
                weights, tot = pending_widths, sum(pending_widths)
            pending_widths = None
            widths = [round(TEXT_WIDTH_CM * w / tot, 2) for w in weights]
            body_lens = [max((len(r[c]) for r in plain[1:]), default=0) for c in range(ncol)]
            align = ["left" if (L > 14 and c == 0) or L > 28 else "center" for c, L in enumerate(body_lens)]
            blocks.append(("table", {"caption": pending_caption or "", "header": header, "rows": body,
                                     "widths_cm": widths, "note": note, "align": align, "split": pending_split}))
            pending_split = False
            pending_caption = None
            continue
        m = re.match(r"^!\[(.*)\]\((.*?)\)(\{width=([\d.]+)\})?$", s)
        if m:
            flush()
            path = (src.parent / m.group(2)).resolve()
            blocks.append(("figure", {"path": str(path), "caption": clean(m.group(1)),
                                      "width_cm": float(m.group(4) or 15.5)}))
            i += 1; continue
        if s.startswith("- "):
            flush(); blocks.append(("bullet", clean(s[2:]))); i += 1; continue
        if s.startswith(">"):
            flush(); blocks.append(("p", clean(s[1:]))); i += 1; continue
        para.append(s); i += 1
    flush()
    return blocks, chapter_no


CITE = re.compile(r"\[@([^\]]+)\]")
REF_FILE = Path(__file__).resolve().parents[1] / "docs" / "tieu-luan" / "noi-dung" / "tai-lieu-tham-khao.json"


def _keys_in(text):
    for m in CITE.finditer(re.sub(r"<!--.*?-->", "", text, flags=re.S)):
        for k in m.group(1).split(";"):
            yield k.strip().lstrip("@")


def numbering(content_dir):
    """Số [n] theo thứ tự ABC của MỌI khóa được trích trong các chương ở content_dir."""
    refs = {r["key"]: r for r in json.load(open(REF_FILE, encoding="utf-8"))["refs"]}
    cited = set()
    for f in sorted(Path(content_dir).glob("*.md")):
        cited.update(_keys_in(f.read_text(encoding="utf-8")))
    unknown = sorted(cited - set(refs))
    if unknown:
        raise SystemExit(f"Khóa trích dẫn chưa có trong tai-lieu-tham-khao.json: {unknown}")
    order = sorted(cited, key=lambda k: refs[k]["sort"])
    return {k: n for n, k in enumerate(order, 1)}, refs


def format_ref(r):
    parts = [r["authors"], r["title"], r["venue"]]
    if r.get("vol"):
        parts.append(r["vol"] + (f"({r['no']})" if r.get("no") else ""))
    parts.append(r["year"])
    if r.get("pages"):
        pg = r["pages"]
        if pg.startswith(("art. ", "pp. ", "p. ")):
            parts.append(pg)
        else:
            parts.append(("art. " if r["venue"] == "Journal of Big Data" else "pp. ") + pg)
    if r.get("extra"):
        parts.append(r["extra"])
    return (", ".join(parts) + ".").replace("?, ", "? ")


def apply_citations(blocks, num):
    def sub(m):
        ns = sorted(num[k.strip().lstrip("@")] for k in m.group(1).split(";"))
        return "[" + ", ".join(map(str, ns)) + "]"

    out = []
    for kind, val in blocks:
        if isinstance(val, str) and kind not in ("equation",):
            val = CITE.sub(sub, val)
        elif isinstance(val, dict):
            val = {k: (CITE.sub(sub, v) if isinstance(v, str) else v) for k, v in val.items()}
            if "rows" in val:
                val["rows"] = [[CITE.sub(sub, c) for c in row] for row in val["rows"]]
        out.append((kind, val))
    return out


if __name__ == "__main__":
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    blocks, ch = parse(args[0])
    num, refs = numbering(Path(args[0]).resolve().parent)
    blocks = apply_citations(blocks, num)
    if "--refs" in sys.argv:
        mine = sorted({k for k in _keys_in(Path(args[0]).read_text(encoding="utf-8"))}, key=lambda k: num[k])
        blocks.append(("refs_title", "TÀI LIỆU THAM KHẢO"))
        blocks += [("ref", f"[{num[k]}] {format_ref(refs[k])}") for k in mine]
    out = build(blocks, args[1], title=f"Chương {ch}", chapter_no=ch)
    kinds = {}
    for k, _ in blocks:
        kinds[k] = kinds.get(k, 0) + 1
    print("built", out, "chapter", ch, kinds)
