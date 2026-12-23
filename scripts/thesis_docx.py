"""Dựng file .docx theo quy định trình bày Mẫu 5 (Khoa CNTT) — chỉ dùng thư viện chuẩn Python.

Định dạng: A4 đứng; Times New Roman; giãn dòng 1.5; lề trên/dưới 2 cm, trái 3 cm, phải 2 cm;
số trang giữa dưới. Tên chương 14 IN HOA đậm giữa; mục 1 13 IN HOA đậm trái; mục 2 13 đậm;
mục 3 13 nghiêng; nội dung 13 đều 2 bên; bảng 12 giữa; tên bảng 11 đậm trên bảng; chú thích
bảng 10 nghiêng dưới bảng; tên hình 11 đậm dưới hình; tài liệu tham khảo 11 trái.

Tiêu đề dùng style Heading 1/2/3 có outline level nên Word sinh được Mục lục tự động;
chú thích hình/bảng dùng trường SEQ nên Word sinh được Danh mục hình/bảng.

Nội dung truyền vào là danh sách block:
  ("chapter", "CHƯƠNG 1: ...")   ("h1", "1.1 ...")   ("h2", "1.1.1 ...")   ("h3", "...")
  ("p", "văn bản, *nghiêng*, **đậm**")   ("bullet", "...")
  ("table", {"caption": "...", "header": [...], "rows": [[...]], "widths_cm": [...], "note": "..."})
  ("figure", {"path": "...", "caption": "...", "width_cm": 15.5})
  ("refs_title", "TÀI LIỆU THAM KHẢO")   ("ref", "[1] ...")   ("pagebreak", None)
"""
from __future__ import annotations

import re
import struct
import zipfile
from xml.sax.saxutils import escape

from thesis_math import tex_to_omml

CM = 567  # twips / cm
EMU_CM = 360000
FONT = "Times New Roman"


def _rpr(size_pt=13, bold=False, italic=False, caps=False, vert=None, font=FONT):
    s = f'<w:rFonts w:ascii="{font}" w:hAnsi="{font}" w:cs="{font}" w:eastAsia="{font}"/>'
    if bold:
        s += "<w:b/><w:bCs/>"
    if italic:
        s += "<w:i/><w:iCs/>"
    if caps:
        s += "<w:caps/>"
    s += f'<w:sz w:val="{int(size_pt * 2)}"/><w:szCs w:val="{int(size_pt * 2)}"/>'
    if vert:
        s += f'<w:vertAlign w:val="{vert}"/>'
    s += '<w:lang w:val="vi-VN"/>'
    return f"<w:rPr>{s}</w:rPr>"


def _runs(text, size_pt=13, bold=False, italic=False):
    """*nghiêng*, **đậm**, _{chỉ số dưới}, ^{chỉ số trên}."""
    out = []
    for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|_\{[^}]*\}|\^\{[^}]*\}|\U0001d7d9)", text):
        if not part:
            continue
        b_, i_, t, vert, fn = bold, italic, part, None, FONT
        if part == "\U0001d7d9":
            fn = "Cambria Math"
        elif len(part) > 4 and part.startswith("**") and part.endswith("**") and "*" not in part[2:-2]:
            b_, t = True, part[2:-2]
        elif len(part) > 2 and part.startswith("*") and part.endswith("*") and "*" not in part[1:-1]:
            i_, t = True, part[1:-1]
        elif part.startswith("_{") and part.endswith("}"):
            t, vert = part[2:-1], "subscript"
        elif part.startswith("^{") and part.endswith("}"):
            t, vert = part[2:-1], "superscript"
        out.append(f'<w:r>{_rpr(size_pt, b_, i_, vert=vert, font=fn)}<w:t xml:space="preserve">{escape(t)}</w:t></w:r>')
    return "".join(out)


def _p(inner, style=None, jc=None, extra_ppr=""):
    ppr = ""
    if style:
        ppr += f'<w:pStyle w:val="{style}"/>'
    ppr += extra_ppr
    if jc:
        ppr += f'<w:jc w:val="{jc}"/>'
    return f"<w:p><w:pPr>{ppr}</w:pPr>{inner}</w:p>"


def _seq_caption(label, chapter_no, text, size_pt=11):
    # "Bảng 1.{SEQ}: text" — số chương viết tĩnh, số thứ tự dùng trường SEQ (reset theo chương).
    return (
        f'<w:r>{_rpr(size_pt, True)}<w:t xml:space="preserve">{escape(label)} {chapter_no}.</w:t></w:r>'
        f'<w:fldSimple w:instr=" SEQ {label} \\* ARABIC \\s 1 "><w:r>{_rpr(size_pt, True)}<w:t>{{N}}</w:t></w:r></w:fldSimple>'
        + _runs(f": {text}", size_pt, True)
    )


def _png_size(path):
    with open(path, "rb") as f:
        head = f.read(24)
    w, h = struct.unpack(">II", head[16:24])
    return w, h


STYLES = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
<w:docDefaults>
 <w:rPrDefault><w:rPr><w:rFonts w:ascii="{FONT}" w:hAnsi="{FONT}" w:cs="{FONT}" w:eastAsia="{FONT}"/><w:sz w:val="26"/><w:szCs w:val="26"/><w:lang w:val="vi-VN"/></w:rPr></w:rPrDefault>
 <w:pPrDefault><w:pPr><w:spacing w:before="0" w:after="120" w:line="360" w:lineRule="auto"/></w:pPr></w:pPrDefault>
</w:docDefaults>
<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:qFormat/>
 <w:pPr><w:ind w:firstLine="{int(1 * CM)}"/><w:jc w:val="both"/></w:pPr><w:rPr><w:sz w:val="26"/><w:szCs w:val="26"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>
 <w:pPr><w:keepNext/><w:pageBreakBefore/><w:spacing w:before="0" w:after="360"/><w:ind w:firstLine="0"/><w:jc w:val="center"/><w:outlineLvl w:val="0"/></w:pPr>
 <w:rPr><w:b/><w:bCs/><w:caps/><w:sz w:val="28"/><w:szCs w:val="28"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>
 <w:pPr><w:keepNext/><w:spacing w:before="240" w:after="120"/><w:ind w:firstLine="0"/><w:jc w:val="left"/><w:outlineLvl w:val="1"/></w:pPr>
 <w:rPr><w:b/><w:bCs/><w:caps/><w:sz w:val="28"/><w:szCs w:val="28"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading3"><w:name w:val="heading 3"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>
 <w:pPr><w:keepNext/><w:spacing w:before="180" w:after="120"/><w:ind w:firstLine="0"/><w:jc w:val="left"/><w:outlineLvl w:val="2"/></w:pPr>
 <w:rPr><w:b/><w:bCs/><w:sz w:val="26"/><w:szCs w:val="26"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading4"><w:name w:val="heading 4"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>
 <w:pPr><w:keepNext/><w:spacing w:before="120" w:after="120"/><w:ind w:firstLine="0"/><w:jc w:val="left"/><w:outlineLvl w:val="3"/></w:pPr>
 <w:rPr><w:i/><w:iCs/><w:sz w:val="26"/><w:szCs w:val="26"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Caption"><w:name w:val="caption"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>
 <w:pPr><w:keepNext/><w:spacing w:before="120" w:after="120" w:line="276" w:lineRule="auto"/><w:ind w:firstLine="0"/><w:jc w:val="center"/></w:pPr>
 <w:rPr><w:b/><w:bCs/><w:sz w:val="22"/><w:szCs w:val="22"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="TableNote"><w:name w:val="Table Note"/><w:basedOn w:val="Normal"/>
 <w:pPr><w:spacing w:before="60" w:after="200" w:line="240" w:lineRule="auto"/><w:ind w:firstLine="0"/><w:jc w:val="center"/></w:pPr>
 <w:rPr><w:i/><w:iCs/><w:sz w:val="20"/><w:szCs w:val="20"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="TableText"><w:name w:val="Table Text"/><w:basedOn w:val="Normal"/>
 <w:pPr><w:spacing w:before="40" w:after="40" w:line="264" w:lineRule="auto"/><w:ind w:firstLine="0"/><w:jc w:val="center"/></w:pPr>
 <w:rPr><w:sz w:val="24"/><w:szCs w:val="24"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Reference"><w:name w:val="Reference"/><w:basedOn w:val="Normal"/>
 <w:pPr><w:spacing w:after="80" w:line="300" w:lineRule="auto"/><w:ind w:left="{int(0.8 * CM)}" w:hanging="{int(0.8 * CM)}" w:firstLine="0"/><w:jc w:val="left"/></w:pPr>
 <w:rPr><w:sz w:val="22"/><w:szCs w:val="22"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="ListBullet"><w:name w:val="List Bullet"/><w:basedOn w:val="Normal"/>
 <w:pPr><w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr><w:spacing w:after="60"/><w:ind w:left="{int(1.2 * CM)}" w:hanging="{int(0.5 * CM)}" w:firstLine="0"/></w:pPr></w:style>
<w:style w:type="paragraph" w:styleId="Footer"><w:name w:val="footer"/><w:basedOn w:val="Normal"/>
 <w:pPr><w:spacing w:after="0" w:line="240" w:lineRule="auto"/><w:ind w:firstLine="0"/><w:jc w:val="center"/></w:pPr></w:style>
<w:style w:type="table" w:default="1" w:styleId="TableNormal"><w:name w:val="Normal Table"/><w:tblPr><w:tblInd w:w="0" w:type="dxa"/>
 <w:tblCellMar><w:top w:w="0" w:type="dxa"/><w:left w:w="108" w:type="dxa"/><w:bottom w:w="0" w:type="dxa"/><w:right w:w="108" w:type="dxa"/></w:tblCellMar></w:tblPr></w:style>
</w:styles>"""

NUMBERING = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:numbering xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
<w:abstractNum w:abstractNumId="0"><w:multiLevelType w:val="singleLevel"/>
 <w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="bullet"/><w:lvlText w:val="–"/><w:lvlJc w:val="left"/>
  <w:pPr><w:ind w:left="{int(1.2 * CM)}" w:hanging="{int(0.5 * CM)}"/></w:pPr><w:rPr><w:rFonts w:ascii="{FONT}" w:hAnsi="{FONT}"/></w:rPr></w:lvl>
</w:abstractNum>
<w:num w:numId="1"><w:abstractNumId w:val="0"/></w:num>
</w:numbering>"""

FOOTER = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:ftr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
<w:p><w:pPr><w:pStyle w:val="Footer"/></w:pPr><w:fldSimple w:instr=" PAGE "><w:r>{_rpr(13)}<w:t>1</w:t></w:r></w:fldSimple></w:p>
</w:ftr>"""

CONTENT_TYPES = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
<Default Extension="xml" ContentType="application/xml"/>
<Default Extension="png" ContentType="image/png"/>
<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
<Override PartName="/word/numbering.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.numbering+xml"/>
<Override PartName="/word/footer1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/>
<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
</Types>"""

ROOT_RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>
</Relationships>"""


def build(blocks, out_path, title="Báo cáo", chapter_no=1):
    body = []
    images = []  # (rid, src_path, name)
    seq = {"Bảng": 0, "Hình": 0, "Công thức": 0}

    def caption(label, text):
        seq[label] += 1
        return _p(_seq_caption(label, chapter_no, text).replace("{N}", str(seq[label])), style="Caption")

    for kind, val in blocks:
        if kind == "chapter":
            body.append(_p(_runs(val, 14), style="Heading1"))
        elif kind == "h1":
            body.append(_p(_runs(val, 14), style="Heading2"))
        elif kind == "h2":
            body.append(_p(_runs(val, 13), style="Heading3"))
        elif kind == "h3":
            body.append(_p(_runs(val, 13), style="Heading4"))
        elif kind == "p":
            body.append(_p(_runs(val, 13)))
        elif kind in ("equation", "equations"):
            eq_list = [val] if kind == "equation" else list(val)
            w_left, w_right = int(0.85 * CM), int(1.32 * CM)
            w_mid = int(16 * CM) - w_left - w_right
            eq_rows = []
            for eq_idx, eq_tex in enumerate(eq_list):
                seq["Công thức"] += 1
                n = seq["Công thức"]
                omml = tex_to_omml(eq_tex)
                num = (f'<w:r>{_rpr(13)}<w:t>({chapter_no}.</w:t></w:r>'
                       f'<w:fldSimple w:instr=" SEQ Công_thức \\* ARABIC \\s 1 "><w:r>{_rpr(13)}<w:t>{n}</w:t></w:r></w:fldSimple>'
                       f'<w:r>{_rpr(13)}<w:t>)</w:t></w:r>')
                is_last = (eq_idx == len(eq_list) - 1)
                after_dxa = 160 if is_last else 60
                kn = "" if is_last else "<w:keepNext/>"
                side_cell = lambda w_dxa, inner, jc: (
                    f'<w:tc><w:tcPr><w:tcW w:w="{w_dxa}" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>'
                    f'<w:p><w:pPr>{kn}<w:spacing w:before="60" w:after="{after_dxa}" w:line="240" w:lineRule="auto"/>'
                    f'<w:ind w:firstLine="0"/><w:jc w:val="{jc}"/></w:pPr>{inner}</w:p></w:tc>'
                )
                mid_cell = (
                    f'<w:tc><w:tcPr><w:tcW w:w="{w_mid}" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>'
                    f'<w:p><w:pPr>{kn}<w:spacing w:before="60" w:after="{after_dxa}" w:line="240" w:lineRule="auto"/>'
                    f'<w:ind w:firstLine="0"/></w:pPr>{omml}</w:p></w:tc>'
                )
                eq_rows.append(f'<w:tr><w:trPr><w:cantSplit/></w:trPr>{side_cell(w_left, "", "left")}{mid_cell}{side_cell(w_right, num, "right")}</w:tr>')
            body.append(
                '<w:tbl><w:tblPr><w:tblW w:w="%d" w:type="dxa"/><w:jc w:val="center"/><w:tblLayout w:type="fixed"/>'
                '<w:tblCellMar><w:top w:w="0" w:type="dxa"/><w:left w:w="0" w:type="dxa"/><w:bottom w:w="0" w:type="dxa"/><w:right w:w="0" w:type="dxa"/></w:tblCellMar>'
                '</w:tblPr>'
                '<w:tblGrid><w:gridCol w:w="%d"/><w:gridCol w:w="%d"/><w:gridCol w:w="%d"/></w:tblGrid>%s</w:tbl>'
                % (int(16 * CM), w_left, w_mid, w_right, "".join(eq_rows))
            )
        elif kind == "bullet":
            body.append(_p(_runs(val, 13), style="ListBullet"))
        elif kind == "refs_title":
            body.append(_p(_runs(val, 14), style="Heading1"))
        elif kind == "ref":
            body.append(_p(_runs(val, 11), style="Reference"))
        elif kind == "pagebreak":
            body.append('<w:p><w:r><w:br w:type="page"/></w:r></w:p>')
        elif kind == "table":
            t = val
            body.append(caption("Bảng", t["caption"]))
            widths = [int(w * CM) for w in t["widths_cm"]]
            total = sum(widths)
            grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in widths)
            border = '<w:{0} w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
            borders = "".join(border.format(b) for b in ("top", "left", "bottom", "right", "insideH", "insideV"))
            rows_xml = []
            for r_i, row in enumerate([t["header"]] + t["rows"]):
                cells = []
                for c_i, cell in enumerate(row):
                    shade = ""  # bảng thường, không tô màu (yêu cầu 08/11/2026)
                    plain_cell = re.sub(r"\*", "", cell).strip()
                    col_align = t.get("align", ["center"] * len(row))[c_i]
                    align = "center" if (r_i == 0 or col_align == "center" or re.fullmatch(r"[\d.,]+", plain_cell)) else "left"
                    keep = (
                        r_i == 0
                        or (r_i < len(t["rows"]) and (not t.get("split") or r_i == 1))
                        or (r_i == len(t["rows"]) and bool(t.get("note")))
                    )
                    cells.append(
                        f'<w:tc><w:tcPr><w:tcW w:w="{widths[c_i]}" w:type="dxa"/>{shade}<w:vAlign w:val="center"/></w:tcPr>'
                        + _p(_runs(cell, 12, bold=(r_i == 0)), style="TableText", jc=align,
                             extra_ppr="<w:keepNext/>" if keep else "")
                        + "</w:tc>"
                    )
                trpr = "<w:trPr><w:tblHeader/><w:cantSplit/></w:trPr>" if r_i == 0 else "<w:trPr><w:cantSplit/></w:trPr>"
                rows_xml.append(f"<w:tr>{trpr}{''.join(cells)}</w:tr>")
            body.append(
                f'<w:tbl><w:tblPr><w:tblW w:w="{total}" w:type="dxa"/><w:jc w:val="center"/>'
                f"<w:tblBorders>{borders}</w:tblBorders><w:tblLayout w:type=\"fixed\"/></w:tblPr>"
                f"<w:tblGrid>{grid}</w:tblGrid>{''.join(rows_xml)}</w:tbl>"
            )
            if t.get("note"):
                body.append(_p(_runs(t["note"], 10, italic=True), style="TableNote"))
            else:
                body.append('<w:p><w:pPr><w:spacing w:before="0" w:after="120" w:line="20" w:lineRule="exact"/><w:ind w:firstLine="0"/></w:pPr></w:p>')
        elif kind == "figure":
            f = val
            rid = f"rIdImg{len(images) + 1}"
            name = f"image{len(images) + 1}.png"
            images.append((rid, f["path"], name))
            pw, ph = _png_size(f["path"])
            cx = int(f.get("width_cm", 15.5) * EMU_CM)
            cy = int(cx * ph / pw)
            n = len(images)
            drawing = (
                f'<w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0">'
                f'<wp:extent cx="{cx}" cy="{cy}"/><wp:docPr id="{n}" name="Hinh {n}"/>'
                f'<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                f'<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
                f'<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
                f'<pic:nvPicPr><pic:cNvPr id="{n}" name="{name}"/><pic:cNvPicPr/></pic:nvPicPr>'
                f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
                f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
                f"</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r>"
            )
            body.append(_p(drawing, jc="center", extra_ppr='<w:keepNext/><w:spacing w:before="120" w:after="0"/><w:ind w:firstLine="0"/>'))
            body.append(caption("Hình", f["caption"]).replace('<w:pStyle w:val="Caption"/>', '<w:pStyle w:val="Caption"/><w:keepNext w:val="0"/>'))
        else:
            raise ValueError(kind)

    sect = (
        '<w:sectPr><w:footerReference w:type="default" r:id="rIdFooter"/>'
        '<w:pgSz w:w="11906" w:h="16838"/>'
        f'<w:pgMar w:top="{2 * CM}" w:right="{2 * CM}" w:bottom="{2 * CM}" w:left="{3 * CM}" w:header="709" w:footer="567" w:gutter="0"/>'
        "</w:sectPr>"
    )
    document = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
        'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture" '
        'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math">'
        f"<w:body>{''.join(body)}{sect}</w:body></w:document>"
    )
    rels = [
        '<Relationship Id="rIdStyles" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>',
        '<Relationship Id="rIdNum" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/numbering" Target="numbering.xml"/>',
        '<Relationship Id="rIdFooter" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer" Target="footer1.xml"/>',
    ]
    for rid, _, name in images:
        rels.append(f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/{name}"/>')
    doc_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">' + "".join(rels) + "</Relationships>"
    )
    core = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>' + escape(title) + "</dc:title></cp:coreProperties>"
    )
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", CONTENT_TYPES)
        z.writestr("_rels/.rels", ROOT_RELS)
        z.writestr("docProps/core.xml", core)
        z.writestr("word/document.xml", document)
        z.writestr("word/styles.xml", STYLES)
        z.writestr("word/numbering.xml", NUMBERING)
        z.writestr("word/footer1.xml", FOOTER)
        z.writestr("word/_rels/document.xml.rels", doc_rels)
        for _, src, name in images:
            z.write(src, f"word/media/{name}")
    return out_path
