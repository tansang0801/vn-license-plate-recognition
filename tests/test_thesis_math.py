"""Kiểm thử chuyển đổi TeX rút gọn -> OMML trong scripts/thesis_math.py."""
from __future__ import annotations

import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import thesis_math as tm  # noqa: E402

M = "http://schemas.openxmlformats.org/officeDocument/2006/math"
OMML_NS = (
    'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math" '
    'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
)


def _parse_omml(tex: str) -> ET.Element:
    xml_str = tm.tex_to_omml(tex)
    wrapped = f"<root {OMML_NS}>{xml_str}</root>"
    return ET.fromstring(wrapped)


def _extract_chapter_eqs(md_path: Path) -> list[str]:
    text = re.sub(r"<!--.*?-->", "", md_path.read_text(encoding="utf-8"), flags=re.S)
    eqs = []
    for line in text.splitlines():
        m = re.match(r"^\$\$(.+)\$\$$", line.strip())
        if m:
            eqs.append(m.group(1).strip())
    return eqs


def test_nary_left_not_stopped_by_le_prefix():
    """\\left không được khớp tiền tố với \\le trong _NARY_STOP_CMDS."""
    root = _parse_omml(r"J=\sum_{k=1}^{K}\sum_{x\in C_k}\left\|x-\mu_k\right\|^{2}")
    narys = root.findall(f".//{{{M}}}nary")
    assert len(narys) == 2
    inner_e = narys[1].find(f"{{{M}}}e")
    assert inner_e is not None
    inner_text = "".join(inner_e.itertext())
    assert inner_text == "x-μk2", f"Unexpected inner <m:e>: {inner_text!r}"
    # Outer <m:e> wraps inner <m:nary>
    outer_e = narys[0].find(f"{{{M}}}e")
    assert outer_e is not None and outer_e.find(f"{{{M}}}nary") is not None


def test_nary_parenthesized_args_not_split():
    """G(i-x,j-y) và p_interp(r) bên trong ∑ / ∫ không bị cắt hở ngoặc."""
    r13 = _parse_omml(r"T(x,y)=\sum_{(i,j)\in B(x,y)}G(i-x,j-y)\,I(i,j)-C")
    e13 = "".join(r13.find(f".//{{{M}}}nary/{{{M}}}e").itertext())
    assert e13.count("(") == e13.count(")") == 2
    assert "G(i-x,j-y)" in e13 and "I(i,j)" in e13
    assert "-C" not in e13

    r20 = _parse_omml(r"\mathrm{AP}=\int_{0}^{1}p_{\mathrm{interp}}(r)\,dr")
    e20 = "".join(r20.find(f".//{{{M}}}nary/{{{M}}}e").itertext())
    assert e20.count("(") == e20.count(")") == 1
    assert "pinterp(r)" in e20 and "dr" in e20


def test_nary_plm_acc_cer_mcnemar():
    """Các công thức có \\left sau \\sum giữ trọn biểu thức trong <m:e>."""
    cases = [
        (r"\mathcal{L}_{\mathrm{PLM}}(\theta)=\mathbb{E}_{\pi\sim\mathcal{Z}_T}\left[\sum_{t=1}^{T}\log\,p_{\theta}\left(y_{\pi_t}\mid y_{\pi_{<t}},x\right)\right]", "yπt"),
        (r"\mathrm{Acc}=\frac{1}{N}\sum_{i=1}^{N}\mathbb{1}\left[\hat{y}^{(i)}=y^{(i)}\right]", "y(i)=y(i)"),
        (r"\mathrm{CER}=\frac{\sum_{i=1}^{N}d\left(\hat{y}^{(i)},y^{(i)}\right)}{\sum_{i=1}^{N}\left|y^{(i)}\right|}", "dy(i),y(i)"),
        (r"p=\min\left\{1,\,2\sum_{i=0}^{\min(b,c)}\binom{n}{i}\left(\frac{1}{2}\right)^{n}\right\}", "12n"),
    ]
    for tex, needle in cases:
        root = _parse_omml(tex)
        narys = root.findall(f".//{{{M}}}nary")
        assert narys
        first_e = "".join(narys[0].find(f"{{{M}}}e").itertext())
        assert first_e.strip() != ""
        assert needle in first_e, f"Expected {needle!r} inside {first_e!r} for {tex}"


def test_hat_uses_combining_circumflex_and_limlow():
    """\\hat dùng U+0302 (không dùng '^' ASCII), \\arg\\max dùng <m:limLow>."""
    r17 = _parse_omml(r"\theta_{t+1}=\theta_t-\eta\left(\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}+\lambda\,\theta_t\right)")
    accs = r17.findall(f".//{{{M}}}acc")
    assert len(accs) == 2
    for acc in accs:
        chr_el = acc.find(f"{{{M}}}accPr/{{{M}}}chr")
        assert chr_el is not None and chr_el.attrib.get(f"{{{M}}}val") == "\u0302"

    r12 = _parse_omml(r"t^{*}=\arg\,\max_{t}\,\sigma_B^{2}(t)")
    lim = r12.find(f".//{{{M}}}limLow")
    assert lim is not None


def test_all_thesis_chapters_omml_clean():
    """Mọi công thức trong chuong-1..4.md đều parse thành XML hợp lệ, 0 <m:e/> rỗng, 0 ngoặc hở."""
    content_dir = ROOT / "docs" / "tieu-luan" / "noi-dung"
    total_eqs = 0
    for name in ("chuong-1.md", "chuong-2.md", "chuong-3.md", "chuong-4.md"):
        for tex in _extract_chapter_eqs(content_dir / name):
            total_eqs += 1
            root = _parse_omml(tex)
            for nary in root.findall(f".//{{{M}}}nary"):
                e = nary.find(f"{{{M}}}e")
                assert e is not None
                txt = "".join(e.itertext())
                assert txt.strip() != "", f"Empty <m:e/> in {name}: {tex}"
                assert txt.count("(") == txt.count(")"), f"Unbalanced () in <m:e>: {txt!r} for {tex}"
                assert txt.count("[") == txt.count("]"), f"Unbalanced [] in <m:e>: {txt!r} for {tex}"
    assert total_eqs >= 22
