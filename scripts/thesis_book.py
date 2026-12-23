"""Ghép cuốn báo cáo TLCN hoàn chỉnh thành một file .docx (Mẫu 5).

Thứ tự (quy-tac-viet-bao-cao.md mục 4, 12 — 01/12/2026):
  Phần 1 (không số trang): bìa chính, bìa phụ.
  Phần 2 (số trang La Mã i, ii…): nhận xét GVHD, nhận xét GVPB, lời cảm ơn, đề cương chi tiết (Mẫu 4),
      mục lục, danh mục chữ viết tắt, danh mục hình, danh mục bảng, tóm tắt.
  Phần 3 (số trang 1, 2… từ Mở đầu): Mở đầu, Chương 1–4, Kết luận, Tài liệu tham khảo, Phụ lục A–D.

- Không sửa file chương gốc: đọc noi-dung/*.md bằng parse() của thesis_md2docx.py.
- Số [n] đánh theo thứ tự ABC (trường "sort") CHỈ trên các file có trong cuốn, liên tục cả cuốn; một danh mục chung.
- Chú thích hình/bảng/công thức dùng trường SEQ mã ASCII (Hinh, Bang, CongThuc) đặt lại theo Heading 1,
  nên Word tự sinh Danh mục hình/bảng (TOC \\c); Mục lục là trường TOC theo style tiêu đề.
- Thông tin cá nhân lấy từ một file cấu hình duy nhất: docs/tieu-luan/thong-tin-cuon.json.

Chạy:  python -X utf8 scripts/thesis_book.py [ra.docx]
Sau đó cập nhật trường + xuất PDF:  powershell -NoProfile -ExecutionPolicy Bypass -File scripts/word_book_update_pdf.ps1 <ra.docx>
"""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

sys.path.insert(0, str(Path(__file__).resolve().parent))
from thesis_docx import (CM, CONTENT_TYPES, EMU_CM, FONT, NUMBERING, ROOT_RELS, STYLES, _p, _png_size,  # noqa: E402
                         _rpr, _runs)
from thesis_math import tex_to_omml  # noqa: E402
from thesis_md2docx import CITE, REF_FILE, _keys_in, format_ref, parse  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TL = ROOT / "docs" / "tieu-luan"
ND = TL / "noi-dung"
CONFIG = TL / "thong-tin-cuon.json"

FRONT_FILES = ["loi-cam-on.md", "de-cuong.md"]          # trước mục lục
FRONT_AFTER_TOC = ["chu-viet-tat.md"]                  # sau mục lục, trước danh mục hình/bảng
FRONT_LAST = ["tom-tat.md"]                            # sau danh mục hình/bảng
MAIN_FILES = ["mo-dau.md", "chuong-1.md", "chuong-2.md", "chuong-3.md", "chuong-4.md", "ket-luan.md"]
APPENDIX_FILES = ["phu-luc.md"]
CITED_FILES = FRONT_FILES + FRONT_AFTER_TOC + FRONT_LAST + MAIN_FILES + APPENDIX_FILES

TEXT_W = int(16 * CM)  # bề rộng vùng chữ (twips)
SEQ_ID = {"Hình": "Hinh", "Bảng": "Bang", "Công thức": "CongThuc"}

EXTRA_STYLES = f"""
<w:style w:type="paragraph" w:styleId="FrontHeading"><w:name w:val="Front Heading"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>
 <w:pPr><w:keepNext/><w:pageBreakBefore/><w:spacing w:before="0" w:after="360"/><w:ind w:firstLine="0"/><w:jc w:val="center"/><w:outlineLvl w:val="0"/></w:pPr>
 <w:rPr><w:b/><w:bCs/><w:caps/><w:sz w:val="28"/><w:szCs w:val="28"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="FrontHeadingNoBreak"><w:name w:val="Front Heading No Break"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/>
 <w:pPr><w:keepNext/><w:spacing w:before="0" w:after="240"/><w:ind w:firstLine="0"/><w:jc w:val="center"/><w:outlineLvl w:val="0"/></w:pPr>
 <w:rPr><w:b/><w:bCs/><w:caps/><w:sz w:val="28"/><w:szCs w:val="28"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="FrontTitleNoToc"><w:name w:val="Front Title No TOC"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/>
 <w:pPr><w:keepNext/><w:pageBreakBefore/><w:spacing w:before="0" w:after="360"/><w:ind w:firstLine="0"/><w:jc w:val="center"/></w:pPr>
 <w:rPr><w:b/><w:bCs/><w:caps/><w:sz w:val="28"/><w:szCs w:val="28"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Plain"><w:name w:val="Plain"/><w:basedOn w:val="Normal"/>
 <w:pPr><w:spacing w:before="0" w:after="0" w:line="312" w:lineRule="auto"/><w:ind w:firstLine="0"/><w:jc w:val="left"/></w:pPr></w:style>
<w:style w:type="paragraph" w:styleId="TOC1"><w:name w:val="toc 1"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:uiPriority w:val="39"/>
 <w:pPr><w:tabs><w:tab w:val="right" w:leader="dot" w:pos="{TEXT_W}"/></w:tabs><w:spacing w:before="60" w:after="0" w:line="300" w:lineRule="auto"/><w:ind w:firstLine="0"/><w:jc w:val="left"/></w:pPr>
 <w:rPr><w:b/><w:bCs/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="TOC2"><w:name w:val="toc 2"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:uiPriority w:val="39"/>
 <w:pPr><w:tabs><w:tab w:val="right" w:leader="dot" w:pos="{TEXT_W}"/></w:tabs><w:spacing w:before="0" w:after="0" w:line="300" w:lineRule="auto"/><w:ind w:left="{int(0.5 * CM)}" w:firstLine="0"/><w:jc w:val="left"/></w:pPr></w:style>
<w:style w:type="paragraph" w:styleId="TOC3"><w:name w:val="toc 3"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:uiPriority w:val="39"/>
 <w:pPr><w:tabs><w:tab w:val="right" w:leader="dot" w:pos="{TEXT_W}"/></w:tabs><w:spacing w:before="0" w:after="0" w:line="300" w:lineRule="auto"/><w:ind w:left="{int(1.0 * CM)}" w:firstLine="0"/><w:jc w:val="left"/></w:pPr></w:style>
<w:style w:type="paragraph" w:styleId="TableofFigures"><w:name w:val="table of figures"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:uiPriority w:val="99"/>
 <w:pPr><w:tabs><w:tab w:val="right" w:leader="dot" w:pos="{TEXT_W}"/></w:tabs><w:spacing w:before="0" w:after="60" w:line="276" w:lineRule="auto"/><w:ind w:left="{int(1.2 * CM)}" w:hanging="{int(1.2 * CM)}" w:firstLine="0"/><w:jc w:val="left"/></w:pPr></w:style>
<w:style w:type="character" w:styleId="Hyperlink"><w:name w:val="Hyperlink"/><w:uiPriority w:val="99"/><w:rPr/></w:style>
</w:styles>"""

FOOTER_XML = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:ftr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
<w:p><w:pPr><w:pStyle w:val="Footer"/></w:pPr><w:r>{_rpr(13)}<w:fldChar w:fldCharType="begin"/></w:r><w:r>{_rpr(13)}<w:instrText xml:space="preserve"> PAGE </w:instrText></w:r><w:r>{_rpr(13)}<w:fldChar w:fldCharType="separate"/></w:r><w:r>{_rpr(13)}<w:t>1</w:t></w:r><w:r>{_rpr(13)}<w:fldChar w:fldCharType="end"/></w:r></w:p>
</w:ftr>"""


# ----------------------------------------------------------------- tiện ích XML
def format_gvhd_cover(gvhd: str) -> str:
    """Giữ đúng chữ hoa/thường tiền tố học vị (ThS., TS., PGS.TS., GS.TS.…), chỉ in hoa phần họ tên."""
    m = re.match(r"^((?:(?:PGS|GS|TS|ThS|KS|CN)\.\s*)+)(.+)$", gvhd.strip())
    if m:
        return m.group(1) + m.group(2).upper()
    return gvhd.strip().upper()


def para(text, size=13, bold=False, italic=False, jc="center", before=0, after=0, line=312, caps=False, extra=""):
    ppr = f'<w:spacing w:before="{before}" w:after="{after}" w:line="{line}" w:lineRule="auto"/><w:ind w:firstLine="0"/>{extra}'
    runs = _runs(text, size, bold, italic)
    if caps:
        runs = runs.replace("<w:rPr>", "<w:rPr><w:caps/>")
    return _p(runs, jc=jc, extra_ppr=ppr)


def field(instr, placeholder="Nhấn F9 hoặc cập nhật trường để hiện nội dung.", size=13):
    return (f'<w:p><w:pPr><w:ind w:firstLine="0"/></w:pPr>'
            f'<w:r><w:fldChar w:fldCharType="begin" w:dirty="true"/></w:r>'
            f'<w:r><w:instrText xml:space="preserve"> {escape(instr)} </w:instrText></w:r>'
            f'<w:r><w:fldChar w:fldCharType="separate"/></w:r>'
            f'<w:r>{_rpr(size, italic=True)}<w:t xml:space="preserve">{escape(placeholder)}</w:t></w:r>'
            f'<w:r><w:fldChar w:fldCharType="end"/></w:r></w:p>')


def dotted_line(label="", size=13):
    tabs = f'<w:tabs><w:tab w:val="right" w:leader="dot" w:pos="{TEXT_W - 20}"/></w:tabs>'
    inner = (_runs(label, size) if label else "") + f'<w:r>{_rpr(size)}<w:tab/></w:r>'
    return _p(inner, extra_ppr=f'{tabs}<w:spacing w:before="0" w:after="0" w:line="360" w:lineRule="auto"/><w:ind w:firstLine="0"/>')


def pagebreak():
    return '<w:p><w:pPr><w:spacing w:before="0" w:after="0" w:line="240" w:lineRule="auto"/><w:ind w:firstLine="0"/></w:pPr><w:r><w:br w:type="page"/></w:r></w:p>'


def no_border_table(cells_xml, widths):
    grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in widths)
    nb = "".join(f'<w:{b} w:val="nil"/>' for b in ("top", "left", "bottom", "right", "insideH", "insideV"))
    mar = '<w:tblCellMar><w:top w:w="0" w:type="dxa"/><w:left w:w="0" w:type="dxa"/><w:bottom w:w="0" w:type="dxa"/><w:right w:w="0" w:type="dxa"/></w:tblCellMar>'
    tcs = "".join(f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/></w:tcPr>{c}</w:tc>' for c, w in zip(cells_xml, widths))
    return (f'<w:tbl><w:tblPr><w:tblW w:w="{sum(widths)}" w:type="dxa"/><w:jc w:val="center"/><w:tblBorders>{nb}</w:tblBorders>'
            f'{mar}<w:tblLayout w:type="fixed"/></w:tblPr><w:tblGrid>{grid}</w:tblGrid><w:tr>{tcs}</w:tr></w:tbl>')


def sect_break(kind):
    """Đoạn chứa sectPr kết thúc một phần. kind: cover | roman | (phần cuối dùng sectPr của body)."""
    common = (f'<w:pgSz w:w="11906" w:h="16838"/>'
              f'<w:pgMar w:top="{2 * CM}" w:right="{2 * CM}" w:bottom="{2 * CM}" w:left="{3 * CM}" w:header="709" w:footer="567" w:gutter="0"/>')
    if kind == "cover":
        borders = "".join(f'<w:{s} w:val="double" w:sz="12" w:space="20" w:color="000000"/>' for s in ("top", "left", "bottom", "right"))
        sp = f'<w:sectPr><w:type w:val="nextPage"/>{common}<w:pgBorders w:offsetFrom="text">{borders}</w:pgBorders><w:pgNumType w:start="1"/></w:sectPr>'
    else:
        sp = (f'<w:sectPr><w:footerReference w:type="default" r:id="rIdFooter"/><w:type w:val="nextPage"/>{common}'
              f'<w:pgNumType w:fmt="lowerRoman" w:start="1"/></w:sectPr>')
    return f'<w:p><w:pPr><w:spacing w:before="0" w:after="0" w:line="20" w:lineRule="exact"/><w:ind w:firstLine="0"/>{sp}</w:pPr></w:p>'


FINAL_SECT = (f'<w:sectPr><w:footerReference w:type="default" r:id="rIdFooter"/><w:type w:val="nextPage"/>'
              f'<w:pgSz w:w="11906" w:h="16838"/>'
              f'<w:pgMar w:top="{2 * CM}" w:right="{2 * CM}" w:bottom="{2 * CM}" w:left="{3 * CM}" w:header="709" w:footer="567" w:gutter="0"/>'
              f'<w:pgNumType w:fmt="decimal" w:start="1"/></w:sectPr>')


# ------------------------------------------------------------------ bộ dựng
class Book:
    def __init__(self, cfg):
        self.cfg = cfg
        self.body = []
        self.images = []  # (rid, path, name)
        self.seq = {}
        self.label = "0"

    # ---- ảnh
    def image_run(self, path, width_cm, height_cm=None):
        rid = f"rIdImg{len(self.images) + 1}"
        name = f"image{len(self.images) + 1}.png"
        self.images.append((rid, path, name))
        pw, ph = _png_size(path)
        cx = int(width_cm * EMU_CM)
        cy = int(cx * ph / pw)
        if height_cm and cy > height_cm * EMU_CM:
            cy = int(height_cm * EMU_CM)
            cx = int(cy * pw / ph)
        n = len(self.images)
        return (f'<w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0">'
                f'<wp:extent cx="{cx}" cy="{cy}"/><wp:docPr id="{n}" name="Hinh {n}"/>'
                f'<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                f'<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
                f'<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
                f'<pic:nvPicPr><pic:cNvPr id="{n}" name="{name}"/><pic:cNvPicPr/></pic:nvPicPr>'
                f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
                f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
                f"</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r>")

    # ---- chú thích SEQ
    def caption(self, kind, text, keep_next=True):
        sid = SEQ_ID[kind]
        self.seq[sid] = self.seq.get(sid, 0) + 1
        n = self.seq[sid]
        inner = (f'<w:r>{_rpr(11, True)}<w:t xml:space="preserve">{escape(kind)} {self.label}.</w:t></w:r>'
                 f'<w:fldSimple w:instr=" SEQ {sid} \\* ARABIC \\s 1 "><w:r>{_rpr(11, True)}<w:t>{n}</w:t></w:r></w:fldSimple>'
                 + _runs(f": {text}", 11, True))
        x = _p(inner, style="Caption")
        if not keep_next:
            x = x.replace('<w:pStyle w:val="Caption"/>', '<w:pStyle w:val="Caption"/><w:keepNext w:val="0"/>')
        return x

    def new_heading1(self, label):
        self.label = label
        self.seq = {}

    # ---- khối nội dung (giống thesis_docx.build, thêm chế độ front)
    def blocks(self, blocks, front=False):
        b = self.body
        for kind, val in blocks:
            if kind == "chapter":
                if front:
                    b.append(_p(_runs(val, 14), style="FrontHeading"))
                else:
                    m = re.search(r"CHƯƠNG\s+(\d+)", val) or re.search(r"PHỤ LỤC\s+([A-Z])", val)
                    self.new_heading1(m.group(1) if m else "0")
                    b.append(_p(_runs(val, 14), style="Heading1"))
            elif kind == "h1":
                b.append(_p(_runs(val, 14), style="Heading2") if not front else para(f"**{val}**", 13, jc="left", before=120, after=60))
            elif kind == "h2":
                b.append(_p(_runs(val, 13), style="Heading3"))
            elif kind == "h3":
                b.append(_p(_runs(val, 13), style="Heading4"))
            elif kind == "p":
                b.append(_p(_runs(val, 13)))
            elif kind == "raw":
                b.append(val)
            elif kind == "bullet":
                b.append(_p(_runs(val, 13), style="ListBullet"))
            elif kind in ("equation", "equations"):
                self.equations([val] if kind == "equation" else list(val))
            elif kind == "table":
                self.table(val)
            elif kind == "figure":
                f = val
                b.append(_p(self.image_run(f["path"], f.get("width_cm", 15.5)), jc="center",
                            extra_ppr='<w:keepNext/><w:spacing w:before="120" w:after="0"/><w:ind w:firstLine="0"/>'))
                b.append(self.caption("Hình", f["caption"], keep_next=False))
            else:
                raise ValueError(kind)

    def equations(self, eqs):
        w_left, w_right = int(0.85 * CM), int(1.32 * CM)
        w_mid = TEXT_W - w_left - w_right
        rows = []
        for idx, tex in enumerate(eqs):
            self.seq["CongThuc"] = self.seq.get("CongThuc", 0) + 1
            n = self.seq["CongThuc"]
            num = (f'<w:r>{_rpr(13)}<w:t>({self.label}.</w:t></w:r>'
                   f'<w:fldSimple w:instr=" SEQ CongThuc \\* ARABIC \\s 1 "><w:r>{_rpr(13)}<w:t>{n}</w:t></w:r></w:fldSimple>'
                   f'<w:r>{_rpr(13)}<w:t>)</w:t></w:r>')
            last = idx == len(eqs) - 1
            after, kn = (160, "") if last else (60, "<w:keepNext/>")

            def cell(w, inner, jc):
                return (f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>'
                        f'<w:p><w:pPr>{kn}<w:spacing w:before="60" w:after="{after}" w:line="240" w:lineRule="auto"/>'
                        f'<w:ind w:firstLine="0"/><w:jc w:val="{jc}"/></w:pPr>{inner}</w:p></w:tc>')
            mid = (f'<w:tc><w:tcPr><w:tcW w:w="{w_mid}" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>'
                   f'<w:p><w:pPr>{kn}<w:spacing w:before="60" w:after="{after}" w:line="240" w:lineRule="auto"/>'
                   f'<w:ind w:firstLine="0"/></w:pPr>{tex_to_omml(tex)}</w:p></w:tc>')
            rows.append(f'<w:tr><w:trPr><w:cantSplit/></w:trPr>{cell(w_left, "", "left")}{mid}{cell(w_right, num, "right")}</w:tr>')
        self.body.append(
            f'<w:tbl><w:tblPr><w:tblW w:w="{TEXT_W}" w:type="dxa"/><w:jc w:val="center"/><w:tblLayout w:type="fixed"/>'
            '<w:tblCellMar><w:top w:w="0" w:type="dxa"/><w:left w:w="0" w:type="dxa"/><w:bottom w:w="0" w:type="dxa"/><w:right w:w="0" w:type="dxa"/></w:tblCellMar>'
            f'</w:tblPr><w:tblGrid><w:gridCol w:w="{w_left}"/><w:gridCol w:w="{w_mid}"/><w:gridCol w:w="{w_right}"/></w:tblGrid>{"".join(rows)}</w:tbl>')

    def table(self, t):
        if t["caption"]:
            self.body.append(self.caption("Bảng", t["caption"]))
        widths = [int(w * CM) for w in t["widths_cm"]]
        grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in widths)
        border = '<w:{0} w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        borders = "".join(border.format(x) for x in ("top", "left", "bottom", "right", "insideH", "insideV"))
        rows_xml = []
        allrows = [t["header"]] + t["rows"]
        for r_i, row in enumerate(allrows):
            cells = []
            for c_i, cell in enumerate(row):
                plain_cell = re.sub(r"\*", "", cell).strip()
                col_align = t.get("align", ["center"] * len(row))[c_i]
                align = "center" if (r_i == 0 or col_align == "center" or re.fullmatch(r"[\d.,]+", plain_cell)) else "left"
                keep = r_i == 0 or (r_i < len(t["rows"]) and (not t.get("split") or r_i == 1))
                cells.append(f'<w:tc><w:tcPr><w:tcW w:w="{widths[c_i]}" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>'
                             + _p(_runs(cell, 12, bold=(r_i == 0)), style="TableText", jc=align,
                                  extra_ppr="<w:keepNext/>" if keep else "") + "</w:tc>")
            trpr = "<w:trPr><w:tblHeader/><w:cantSplit/></w:trPr>" if r_i == 0 else "<w:trPr><w:cantSplit/></w:trPr>"
            rows_xml.append(f"<w:tr>{trpr}{''.join(cells)}</w:tr>")
        self.body.append(f'<w:tbl><w:tblPr><w:tblW w:w="{sum(widths)}" w:type="dxa"/><w:jc w:val="center"/>'
                         f'<w:tblBorders>{borders}</w:tblBorders><w:tblLayout w:type="fixed"/></w:tblPr>'
                         f"<w:tblGrid>{grid}</w:tblGrid>{''.join(rows_xml)}</w:tbl>")
        if t.get("note"):
            raise SystemExit("Quy tắc 27/11/2026: không được có ghi chú dưới bảng: " + t["note"][:80])
        self.body.append('<w:p><w:pPr><w:spacing w:before="0" w:after="120" w:line="20" w:lineRule="exact"/><w:ind w:firstLine="0"/></w:pPr></w:p>')

    # ---- trang đặc biệt
    def cover(self):
        c = self.cfg
        b = self.body
        b.append(para(c["truong"], 14, True, before=0))
        b.append(para(c["khoa"], 14, True))
        bo_mon = (c.get("bo_mon") or "").strip()
        if bo_mon:
            b.append(para(f"BỘ MÔN {bo_mon}", 13, True))
        logo = (c.get("logo") or "").strip()
        logo_path = (Path(logo) if Path(logo).is_absolute() else ROOT / logo) if logo else None
        if logo_path and logo_path.is_file():
            b.append(_p(self.image_run(str(logo_path.resolve()), 4.0, 4.0), jc="center",
                        extra_ppr='<w:spacing w:before="480" w:after="480" w:line="240" w:lineRule="auto"/><w:ind w:firstLine="0"/>'))
        else:
            b.append(para("", 13, before=1600))
        for sv in c["sinh_vien"]:
            b.append(para(f"{sv['ho_ten']} – {sv['mssv']}", 14, True, after=60, caps=True))
        b.append(para("Đề tài:", 13, before=600, after=120))
        b.append(para(c["ten_de_tai"], 18, True, caps=True, line=360, after=600))
        b.append(para(c["loai_bao_cao"], 14, True, after=60))
        b.append(para(f"NGÀNH {c['nganh']}", 13, True, after=540, caps=True))
        b.append(para("GIÁO VIÊN HƯỚNG DẪN", 13, True, after=60))
        b.append(para(format_gvhd_cover(c["gvhd"]), 14, True, after=540))
        b.append(para(f"KHÓA {c['khoa_hoc']}", 13, True, after=60))
        b.append(para(f"{c['noi_lam']}, {c['han_nop']}", 13, True, before=600))

    def review_page(self, who, first=False):
        c = self.cfg
        left = (para(c["truong_ngan"], 11, True) + para("KHOA CNTT", 12, True) + para("*******", 12))
        right = (para("CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM", 11, True) + para("Độc lập – Tự do – Hạnh phúc", 12, True) + para("*******", 12))
        b = self.body
        if not first:
            b.append(pagebreak())
        b.append(no_border_table([left, right], [int(7.4 * CM), int(8.6 * CM)]))
        title = "GIÁO VIÊN HƯỚNG DẪN" if who == "hd" else "GIÁO VIÊN PHẢN BIỆN"
        b.append(para(f"PHIẾU NHẬN XÉT CỦA {title}", 14, True, before=360, after=240))
        for sv in c["sinh_vien"]:
            b.append(para(f"Họ và tên sinh viên: {sv['ho_ten']}          MSSV: {sv['mssv']}", 13, jc="left", line=330))
        b.append(para(f"Ngành: {c['nganh']}", 13, jc="left", line=330))
        b.append(para(f"Tên đề tài: {c['ten_de_tai']}", 13, jc="left", line=330))
        gvhd = (c.get("gvhd") or "").strip()
        if who == "hd" and gvhd and gvhd != "[..]":
            b.append(para(f"Họ và tên giáo viên hướng dẫn: {gvhd}", 13, jc="left", line=330))
        else:
            b.append(dotted_line("Họ và tên " + ("giáo viên hướng dẫn: " if who == "hd" else "giáo viên phản biện: ")))
        b.append(para("NHẬN XÉT", 13, True, before=200, after=60))
        b.append(para("1. Về nội dung đề tài và khối lượng thực hiện:", 13, jc="left", line=330))
        b += [dotted_line() for _ in range(4)]
        b.append(para("2. Ưu điểm:", 13, jc="left", line=330))
        b += [dotted_line() for _ in range(3)]
        b.append(para("3. Khuyết điểm:", 13, jc="left", line=330))
        b += [dotted_line() for _ in range(3)]
        b.append(dotted_line("4. Đề nghị cho bảo vệ hay không? "))
        b.append(dotted_line("5. Đánh giá loại: "))
        b.append(dotted_line("6. Điểm: "))
        sign_left = para("", 13, before=200)
        sign_right = (
            para(f"{c['noi_lam']}, ngày …… tháng …… năm 20……", 13, italic=True, before=200)
            + para("Giáo viên hướng dẫn" if who == "hd" else "Giáo viên phản biện", 13, True)
            + para("(Ký và ghi rõ họ tên)", 12, italic=True)
        )
        b.append(no_border_table([sign_left, sign_right], [int(5.8 * CM), int(10.2 * CM)]))

    def de_cuong_head(self):
        c = self.cfg
        x = [pagebreak(),
             para(c["truong_thuong"], 13, True, jc="left"),
             para("Khoa: Công nghệ Thông tin", 13, True, jc="left", after=240),
             _p(_runs(f"ĐỀ CƯƠNG CHI TIẾT {c['loai_bao_cao']}", 14), style="FrontHeadingNoBreak")]
        for sv in c["sinh_vien"]:
            x.append(para(f"Họ và tên sinh viên thực hiện: {sv['ho_ten']}          Mã số sinh viên: {sv['mssv']}", 13, jc="left", line=330))
        x.append(para(f"Thời gian làm tiểu luận: {c['thoi_gian_thuc_hien']}", 13, jc="left", line=330))
        x.append(para(f"Chuyên ngành: {c['nganh']}", 13, jc="left", line=330))
        x.append(para(f"Tên tiểu luận: {c['ten_de_tai']}", 13, jc="left", line=330))
        x.append(para(f"Giáo viên hướng dẫn: {c['gvhd']}", 13, jc="left", line=330, after=120))
        return "".join(x)

    def de_cuong_sign(self):
        c = self.cfg
        left = (para("Ý kiến của", 13, True) + para("giáo viên hướng dẫn", 13, True)
                + para("(Ký và ghi rõ họ tên)", 12, italic=True))
        right = (para(f"{c['noi_lam']}, ngày …… tháng …… năm 20……", 13, italic=True) + para("Người viết đề cương", 13, True)
                 + para("", 13, before=900) + para(c["sinh_vien"][0]["ho_ten"], 13, True))
        return para("", 13, before=240) + no_border_table([left, right], [int(6.0 * CM), int(10.0 * CM)])

    def cam_on_sign(self):
        c = self.cfg
        left = para("", 13)
        ngay_ky = c.get("ngay_ky_cam_on") or "ngày 09 tháng 12 năm 2026"
        right = (para(f"{c['noi_lam']}, {ngay_ky}", 13, italic=True)
                 + para("Sinh viên thực hiện", 13, True)
                 + para("", 13, before=720)
                 + para(c["sinh_vien"][0]["ho_ten"], 13, True))
        return para("", 13, before=240) + no_border_table([left, right], [int(6.8 * CM), int(9.2 * CM)])


# ------------------------------------------------------------------ đọc nội dung
def load_blocks(name, subs, num, tmpdir):
    src = ND / name
    text = src.read_text(encoding="utf-8")
    for k, v in subs.items():
        text = text.replace("{{" + k + "}}", v)
    tmp = Path(tmpdir) / name
    tmp.write_text(text, encoding="utf-8")
    blocks, _ = parse(tmp)
    # parse() giải đường dẫn ảnh theo thư mục của tệp tạm -> đổi lại theo thư mục noi-dung/ gốc
    for kind, val in blocks:
        if kind == "figure":
            rel = os.path.relpath(val["path"], tmp.parent)
            val["path"] = str((src.parent / rel).resolve())

    def sub(m):
        ns = sorted(num[k.strip().lstrip("@")] for k in m.group(1).split(";"))
        return "[" + ", ".join(map(str, ns)) + "]"

    out = []
    for kind, val in blocks:
        if isinstance(val, str):
            val = CITE.sub(sub, val)
        elif isinstance(val, dict):
            val = {k: (CITE.sub(sub, v) if isinstance(v, str) else v) for k, v in val.items()}
            if "rows" in val:
                val["rows"] = [[CITE.sub(sub, c) for c in row] for row in val["rows"]]
                val["header"] = [CITE.sub(sub, c) for c in val["header"]]
        out.append((kind, val))
    return out


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else TL / "cuon-hoan-chinh-v3.docx"
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    refs = {r["key"]: r for r in json.loads(REF_FILE.read_text(encoding="utf-8"))["refs"]}
    cited = set()
    for f in CITED_FILES:
        cited.update(_keys_in((ND / f).read_text(encoding="utf-8")))
    unknown = sorted(cited - set(refs))
    if unknown:
        raise SystemExit(f"Khóa trích dẫn chưa có trong tai-lieu-tham-khao.json: {unknown}")
    order = sorted(cited, key=lambda k: refs[k]["sort"])
    num = {k: i for i, k in enumerate(order, 1)}

    book = Book(cfg)
    subs = {"noi_lam": cfg["noi_lam"], "sinh_vien_ten": ", ".join(s["ho_ten"] for s in cfg["sinh_vien"]),
            "khung_dau_de_cuong": "@@RAW_DAU@@", "khung_ky_de_cuong": "@@RAW_KY@@",
            "khung_ky_cam_on": "@@RAW_KY_CAM_ON@@"}
    raw = {"@@RAW_DAU@@": book.de_cuong_head(), "@@RAW_KY@@": book.de_cuong_sign(),
           "@@RAW_KY_CAM_ON@@": book.cam_on_sign()}

    with tempfile.TemporaryDirectory() as tmpdir:
        def blocks_of(name):
            bl = load_blocks(name, subs, num, tmpdir)
            return [("raw", raw[v]) if kind == "p" and v in raw else (kind, v) for kind, v in bl]

        # Phần 1: bìa chính, bìa phụ
        book.cover()
        book.body.append(pagebreak())
        book.cover()
        book.body.append(sect_break("cover"))
        # Phần 2: số La Mã
        book.review_page("hd", first=True)
        book.review_page("pb")
        for f in FRONT_FILES:
            book.blocks(blocks_of(f), front=True)
        book.body.append(_p(_runs("MỤC LỤC", 14), style="FrontTitleNoToc"))
        book.body.append(field('TOC \\o "1-3" \\h \\z \\u'))
        for f in FRONT_AFTER_TOC:
            book.blocks(blocks_of(f), front=True)
        book.body.append(_p(_runs("DANH MỤC HÌNH", 14), style="FrontHeading"))
        book.body.append(field('TOC \\h \\z \\c "Hinh"'))
        book.body.append(_p(_runs("DANH MỤC BẢNG", 14), style="FrontHeading"))
        book.body.append(field('TOC \\h \\z \\c "Bang"'))
        for f in FRONT_LAST:
            book.blocks(blocks_of(f), front=True)
        book.body.append(sect_break("roman"))
        # Phần 3: nội dung chính
        for f in MAIN_FILES:
            book.blocks(blocks_of(f))
        book.new_heading1("R")
        book.body.append(_p(_runs("TÀI LIỆU THAM KHẢO", 14), style="Heading1"))
        for k in order:
            ref_txt = format_ref(refs[k]).replace("?, ", "? ")
            book.body.append(_p(_runs(f"[{num[k]}] {ref_txt}", 11), style="Reference"))
        for f in APPENDIX_FILES:
            book.blocks(blocks_of(f))

    document = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
        'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture" '
        'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math">'
        f"<w:body>{''.join(book.body)}{FINAL_SECT}</w:body></w:document>")
    styles = STYLES.replace("</w:styles>", EXTRA_STYLES)
    rels = [
        '<Relationship Id="rIdStyles" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>',
        '<Relationship Id="rIdNum" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/numbering" Target="numbering.xml"/>',
        '<Relationship Id="rIdFooter" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer" Target="footer1.xml"/>',
        '<Relationship Id="rIdSettings" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/settings" Target="settings.xml"/>',
    ] + [f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/{name}"/>'
         for rid, _, name in book.images]
    settings = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<w:settings xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                '<w:defaultTabStop w:val="709"/><w:themeFontLang w:val="vi-VN"/></w:settings>')
    ctypes = CONTENT_TYPES.replace(
        "</Types>", '<Override PartName="/word/settings.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.settings+xml"/></Types>')
    core = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
            f'xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>{escape(cfg["ten_de_tai"])}</dc:title></cp:coreProperties>')
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", ctypes)
        z.writestr("_rels/.rels", ROOT_RELS)
        z.writestr("docProps/core.xml", core)
        z.writestr("word/document.xml", document)
        z.writestr("word/styles.xml", styles)
        z.writestr("word/numbering.xml", NUMBERING)
        z.writestr("word/footer1.xml", FOOTER_XML)
        z.writestr("word/settings.xml", settings)
        z.writestr("word/_rels/document.xml.rels",
                   '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                   '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">' + "".join(rels) + "</Relationships>")
        for _, src, name in book.images:
            z.write(src, f"word/media/{name}")
    print("built", out, "| refs", len(order), "| images", len(book.images))


if __name__ == "__main__":
    main()
