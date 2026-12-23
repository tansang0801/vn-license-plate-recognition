"""Chuyển công thức dạng TeX rút gọn thành OMML (công thức Word, sửa được trong Word).

Hỗ trợ: \\frac{a}{b}  \\sqrt{x}  x_{i}  x^{2}  x_i^2  \\sum_{a}^{b}  \\prod  \\hat{x}
        \\left( ... \\right)  \\text{chữ thường}  \\operatorname{tên}  \\lfloor \\rfloor
        \\cdot \\times \\le \\ge \\ne \\approx \\in \\mid \\sim \\to \\leftarrow \\Rightarrow \\, \\quad
Chữ Hy Lạp và ký hiệu viết trực tiếp dạng Unicode (α, ε, ρ, μ, σ, ∑ ...).
Ví dụ: tex_to_omml(r"\\mathrm{IoU}=\\frac{|A\\cap B|}{|A\\cup B|}")
"""
from __future__ import annotations

from xml.sax.saxutils import escape

M = "http://schemas.openxmlformats.org/officeDocument/2006/math"
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"

SYMBOLS = {
    "cdot": "·", "times": "×", "le": "≤", "leq": "≤", "ge": "≥", "geq": "≥", "ne": "≠", "neq": "≠",
    "approx": "≈", "in": "∈", "mid": "∣", "sim": "∼", "to": "→", "leftarrow": "←", "Rightarrow": "⇒",
    "top": "⊤", "cap": "∩", "cup": "∪", "pm": "±", "infty": "∞", "ldots": "…", "cdots": "⋯", "partial": "∂",
    "nabla": "∇", "forall": "∀", "exists": "∃", "emptyset": "∅", "subset": "⊂", "land": "∧", "lor": "∨",
    "lfloor": "⌊", "rfloor": "⌋", "lceil": "⌈", "rceil": "⌉", "sum": "∑", "prod": "∏", "int": "∫",
    "quad": " ", "qquad": "  ", ",": " ", ";": " ", "!": "", "|": "‖", "{": "{", "}": "}", "%": "%",
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "varepsilon": "ε",
    "theta": "θ", "lambda": "λ", "mu": "μ", "pi": "π", "rho": "ρ", "sigma": "σ", "tau": "τ",
    "phi": "φ", "omega": "ω", "eta": "η", "Sigma": "Σ", "Delta": "Δ", "Theta": "Θ",
}
UPRIGHT_FUNCS = {"log", "ln", "exp", "max", "min", "arg", "sin", "cos", "softmax", "lim", "arctan"}
LIM_FUNCS = {"max", "min", "lim"}
NARY = {"sum", "prod", "int"}
_NARY_STOP_CMDS = {"right", "le", "leq", "ge", "geq", "ne", "neq", "approx", "sim", "to", "Rightarrow", "quad", "qquad"}


def _run(text, normal=False, upright=False):
    props = ""
    if normal:
        props = "<m:rPr><m:nor/></m:rPr>"
    elif upright:
        props = '<m:rPr><m:sty m:val="p"/></m:rPr>'
    wr = '<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/><w:sz w:val="26"/></w:rPr>'
    return f"<m:r>{props}{wr}<m:t xml:space=\"preserve\">{escape(text)}</m:t></m:r>"


class _Parser:
    def __init__(self, s: str):
        self.s, self.i = s, 0

    def peek(self):
        return self.s[self.i] if self.i < len(self.s) else ""

    def eof(self):
        return self.i >= len(self.s)

    def read_cmd(self):
        # đã đứng tại "\"
        self.i += 1
        if self.eof():
            return ""
        c = self.s[self.i]
        if not c.isalpha():
            self.i += 1
            return c
        j = self.i
        while j < len(self.s) and self.s[j].isalpha():
            j += 1
        name = self.s[self.i:j]
        self.i = j
        return name

    def group(self):
        """Đọc {...} và trả về OMML bên trong (hoặc một atom nếu không có ngoặc)."""
        while self.peek() == " ":
            self.i += 1
        if self.peek() == "{":
            self.i += 1
            out = self.expr(until="}")
            if self.peek() == "}":
                self.i += 1
            return out
        return self.atom()

    def raw_group(self):
        while self.peek() == " ":
            self.i += 1
        assert self.peek() == "{", f"cần {{ tại vị trí {self.i}: {self.s[self.i:self.i+20]}"
        depth, j = 0, self.i
        while j < len(self.s):
            if self.s[j] == "{":
                depth += 1
            elif self.s[j] == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        text = self.s[self.i + 1:j]
        self.i = j + 1
        return text

    def expr(self, until=None):
        out = []
        while not self.eof() and self.peek() != until:
            if until == "right":
                break
            a = self.atom_with_scripts()
            if a:
                out.append(a)
        return "".join(out)

    def _peek_cmd(self):
        if self.peek() != "\\":
            return ""
        j = self.i + 1
        if j >= len(self.s):
            return ""
        if not self.s[j].isalpha():
            return self.s[j]
        k = j
        while k < len(self.s) and self.s[k].isalpha():
            k += 1
        return self.s[j:k]

    def expr_until_right(self):
        out = []
        while not self.eof():
            if self._peek_cmd() == "right":
                break
            a = self.atom_with_scripts()
            if a:
                out.append(a)
        return "".join(out)

    def _nary_body(self):
        parts = []
        paren_depth = 0
        while not self.eof():
            while self.peek() == " ":
                self.i += 1
            if self.eof():
                break
            c = self.peek()
            if paren_depth == 0:
                if c in ("+", "-", "=", ",", ";", "}", ")", "]"):
                    break
                if c == "\\" and self._peek_cmd() in _NARY_STOP_CMDS:
                    break
            else:
                if c == "}" or (c == "\\" and self._peek_cmd() == "right"):
                    break
            if c in ("(", "["):
                paren_depth += 1
            elif c in (")", "]") and paren_depth > 0:
                paren_depth -= 1
            a = self.atom_with_scripts()
            if not a:
                break
            parts.append(a)
        return "".join(parts)

    def atom_with_scripts(self):
        # \sum_{a}^{b} body  hoặc  \arg\max_{t}
        if self.s.startswith("\\", self.i):
            save = self.i
            name = self.read_cmd()
            if name in NARY:
                sub = sup = ""
                while self.peek() in ("_", "^"):
                    t = self.peek(); self.i += 1
                    g = self.group()
                    if t == "_":
                        sub = g
                    else:
                        sup = g
                body = self._nary_body()
                chr_ = SYMBOLS[name]
                hide = ""
                if not sub:
                    hide += '<m:subHide m:val="1"/>'
                if not sup:
                    hide += '<m:supHide m:val="1"/>'
                loc = "subSup" if name == "int" else "undOvr"
                return (f'<m:nary><m:naryPr><m:chr m:val="{chr_}"/><m:limLoc m:val="{loc}"/>{hide}</m:naryPr>'
                        f"<m:sub>{sub}</m:sub><m:sup>{sup}</m:sup><m:e>{body}</m:e></m:nary>")
            if name == "arg":
                j = self.i
                sep = ""
                while j < len(self.s):
                    if self.s[j] == " ":
                        j += 1
                    elif self.s.startswith("\\,", j):
                        sep = "\u2009"; j += 2
                    else:
                        break
                if self.s.startswith("\\max", j) or self.s.startswith("\\min", j):
                    fn = self.s[j + 1:j + 4]
                    if j + 4 == len(self.s) or not self.s[j + 4].isalpha():
                        self.i = j + 4
                        op = _run(f"arg{sep or ' '}{fn}", upright=True)
                        if self.peek() == "_":
                            self.i += 1
                            sub = self.group()
                            return f"<m:limLow><m:e>{op}</m:e><m:lim>{sub}</m:lim></m:limLow>"
                        return op
            is_lim_fn = name in LIM_FUNCS
            self.i = save
        else:
            is_lim_fn = False
        base = self.atom()
        if not base:
            return ""
        sub = sup = None
        while self.peek() in ("_", "^"):
            t = self.peek(); self.i += 1
            g = self.group()
            if t == "_":
                sub = g
            else:
                sup = g
        if is_lim_fn and sub is not None and sup is None:
            return f"<m:limLow><m:e>{base}</m:e><m:lim>{sub}</m:lim></m:limLow>"
        if sub is not None and sup is not None:
            return f"<m:sSubSup><m:e>{base}</m:e><m:sub>{sub}</m:sub><m:sup>{sup}</m:sup></m:sSubSup>"
        if sub is not None:
            return f"<m:sSub><m:e>{base}</m:e><m:sub>{sub}</m:sub></m:sSub>"
        if sup is not None:
            return f"<m:sSup><m:e>{base}</m:e><m:sup>{sup}</m:sup></m:sSup>"
        return base

    def atom(self):
        c = self.peek()
        if c == "":
            return ""
        if c == " ":
            self.i += 1
            return ""
        if c == "{":
            return self.group()
        if c == "\\":
            name = self.read_cmd()
            if name == "frac":
                a = self.group(); b = self.group()
                return f"<m:f><m:num>{a}</m:num><m:den>{b}</m:den></m:f>"
            if name == "sqrt":
                a = self.group()
                return f'<m:rad><m:radPr><m:degHide m:val="1"/></m:radPr><m:deg/><m:e>{a}</m:e></m:rad>'
            if name == "hat":
                a = self.group()
                return f'<m:acc><m:accPr><m:chr m:val="\u0302"/></m:accPr><m:e>{a}</m:e></m:acc>'
            if name == "binom":
                a = self.group(); b = self.group()
                return ('<m:d><m:dPr><m:begChr m:val="("/><m:endChr m:val=")"/></m:dPr><m:e><m:f><m:fPr><m:type m:val="noBar"/></m:fPr>'
                        f"<m:num>{a}</m:num><m:den>{b}</m:den></m:f></m:e></m:d>")
            if name in ("mathbf", "mathcal"):
                txt = self.raw_group()
                wr = '<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/><w:sz w:val="26"/></w:rPr>'
                rpr = '<m:rPr><m:sty m:val="b"/></m:rPr>' if name == "mathbf" else '<m:rPr><m:scr m:val="script"/></m:rPr>'
                return f"<m:r>{rpr}{wr}<m:t>{escape(txt)}</m:t></m:r>"
            if name == "mathbb":
                txt = self.raw_group()
                wr = '<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/><w:sz w:val="26"/></w:rPr>'
                return f'<m:r><m:rPr><m:scr m:val="double-struck"/><m:sty m:val="p"/></m:rPr>{wr}<m:t>{escape(txt)}</m:t></m:r>'
            if name in ("text", "mathrm", "operatorname"):
                txt = self.raw_group()
                return _run(txt, normal=(name == "text"), upright=(name != "text"))
            if name == "left":
                if self.s[self.i] == "\\":
                    open_ = SYMBOLS.get(self.read_cmd(), "")
                else:
                    open_ = self.s[self.i]; self.i += 1
                inner = self.expr_until_right()
                close = ""
                if self.s.startswith("\\right", self.i):
                    self.i += len("\\right")
                    if self.s[self.i] == "\\":
                        close = SYMBOLS.get(self.read_cmd(), "")
                    else:
                        close = self.s[self.i]; self.i += 1
                if open_ == ".":
                    open_ = ""
                if close == ".":
                    close = ""
                return (f'<m:d><m:dPr><m:begChr m:val="{open_}"/><m:endChr m:val="{close}"/></m:dPr>'
                        f"<m:e>{inner}</m:e></m:d>")
            if name in UPRIGHT_FUNCS:
                return _run(name, upright=True)
            if name in SYMBOLS:
                return _run(SYMBOLS[name])
            raise ValueError(f"lệnh TeX chưa hỗ trợ: \\{name}")
        self.i += 1
        return _run(c, upright=c.isdigit())


def tex_to_omml(tex: str) -> str:
    p = _Parser(tex.strip())
    body = p.expr()
    if not p.eof():
        raise ValueError(f"không phân tích hết công thức tại {p.i}: {tex[p.i:p.i+30]}")
    return f'<m:oMathPara><m:oMathParaPr><m:jc m:val="center"/></m:oMathParaPr><m:oMath>{body}</m:oMath></m:oMathPara>'


if __name__ == "__main__":
    import sys
    print(tex_to_omml(sys.argv[1] if len(sys.argv) > 1 else r"\mathrm{IoU}=\frac{|A\cap B|}{|A\cup B|}"))
