"""원고 합본(thesis_full_draft.md)의 표를 XeLaTeX 독립 문서(.tex)와 미리보기 PNG로 저장한다. 2026-11-30.

  python scripts/tables_to_latex.py            # figures/tables/table_NN.png (.tex는 임시 폴더에서만 — 2026-12-01 사용자 「png만 남김」)
.tex는 xelatex로 바로 컴파일된다(xeCJK, booktabs, tabulary, Noto Serif CJK KR).
PNG는 xelatex가 있으면 컴파일한 PDF를 pdftoppm(300 dpi)으로 바꾼 것이고, 없으면 같은 표를 booktabs 모양의 HTML로 그려
Chrome으로 찍은 미리보기로 대신한다(2026-11-30 TeX Live 2022 설치 뒤 전자로 생성).
"""
import re, subprocess, html, os, shutil, tempfile
from pathlib import Path
from PIL import Image, ImageChops
from table_polish import polish    # 2026-12-02 숫자만·영어·RR 굵게(원고 표는 그대로)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures/tables"
SRC = ROOT / "thesis_full_draft.md"


def parse():
    lines = SRC.read_text().splitlines()
    tabs, i = [], 0
    while i < len(lines):
        m = re.match(r"^\*\*<표 (\d+)>\*\* (.+)$", lines[i])
        if m:
            j = i + 1
            while j < len(lines) and not lines[j].startswith("|"):
                j += 1
            rows = []
            while j < len(lines) and lines[j].startswith("|"):
                cells = [c.strip() for c in lines[j].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
                    rows.append(cells)
                j += 1
            tabs.append((int(m.group(1)), m.group(2).strip(), rows))
            i = j
        else:
            i += 1
    return tabs


def vlen(s):                                  # 화면 폭 추정: 한글 2, 나머지 1
    return sum(2 if ord(ch) > 0x2E80 else 1 for ch in re.sub(r"\*\*|`", "", s))


TEX_ESC = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
           "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


NUMRUN = re.compile(r"[\d./,]+( · [\d./,]+)+( dB)?")   # 「0.0559 · 0.0558 · 0.0554」, 「1/32 · 1/64 · 1/128」 — 줄바꿈하지 않는다


VALPAREN = re.compile(r"[\d.,/]+ \([\d.,/†]+\)")   # 「0.1189 (0.2478)」 2026-12-02
ITALIC_C = re.compile(r"(?<![A-Za-z\\])c(?![A-Za-z])")   # 변수 c는 기울임꼴(2026-12-02)


def tex_cell(s):
    out = _tex_cell(s)
    plain = s.replace("**", "")
    if (NUMRUN.fullmatch(plain) and not NUMRUN.fullmatch(s)) or VALPAREN.fullmatch(plain):   # 수열·「값 (괄호 값)」은 줄바꿈하지 않는다
        out = r"\mbox{" + out + "}"
    return ITALIC_C.sub(r"\\textit{c}", out)


def _tex_cell(s):
    if NUMRUN.fullmatch(s):
        return r"\mbox{" + "".join(TEX_ESC.get(ch, ch) for ch in s) + "}"
    out, k = [], 0
    for part in re.split(r"(\*\*.+?\*\*|`[^`]+`)", s):
        if not part:
            continue
        if part.startswith("**"):
            out.append(r"\textbf{" + _tex_cell(part[2:-2]) + "}")
        elif part.startswith("`"):
            code = "".join(TEX_ESC.get(ch, ch) for ch in part[1:-1])
            out.append(r"\texttt{" + code.replace("/", r"/\allowbreak{}").replace("-", r"-\allowbreak{}") + "}")   # 긴 체크포인트 이름 줄바꿈
        else:
            out.append("".join(TEX_ESC.get(ch, ch) for ch in part))
    return "".join(out)


def colspec(rows):
    """넓은 표는 tabulary(L·C 열)로 — LaTeX가 실제 글자 폭을 재서 열 폭을 내용에 맞게 나눈다."""
    n = len(rows[0])
    w = [max(vlen(r[k]) if k < len(r) else 0 for r in rows) for k in range(n)]
    wide = sum(w) + 3 * n > 100               # 반각 100자 ≈ \small에서 17cm
    if not wide:
        return "l" + "c" * (n - 1), False
    def atomic(k):                             # 본문 칸이 모두 한 덩어리이고 그중 긴 것(12자 초과)이 있으면 줄바꿈하지 않는 열
        body = [r[k] if k < len(r) else "" for r in rows[1:]]
        whole = all(NUMRUN.fullmatch(c) or not re.search(r"\s", c) for c in body)
        return whole and (max(vlen(c) for c in body) > 12 or vlen(rows[0][k]) <= 8)   # 긴 값이 있거나 제목이 짧으면 고정
    def first():                               # 첫 열(대상 이름): 짧으면 한 줄, 길면 두 줄 고정 폭 — tabulary가 좁히지 않게
        if w[0] <= 30 or (not any(re.search(r"[가-힣]", r[0]) for r in rows) and w[0] <= 42):   # 영어 이름(2026-12-02)은 42자까지 한 줄
            return "l"
        tok = max(vlen(t) for r in rows for t in re.split(r"\s+", r[0]))
        return r">{\raggedright\arraybackslash}p{%.1fcm}" % max(tok * 0.172 + 0.1, w[0] * 0.46 * 0.172 + 0.1)   # 양쪽 맞춤의 넓은 띄어쓰기 방지
    return "".join(first() if k == 0 else ("c" if atomic(k) else "C") for k in range(n)), True


def to_tex(num, cap, rows, notes=()):
    spec, wide = colspec(rows)
    env = (r"\begin{tabulary}{17cm}{" + spec + "}") if wide else (r"\begin{tabular}{" + spec + "}")
    end = r"\end{tabulary}" if wide else r"\end{tabular}"
    body = [r"\toprule", " & ".join(r"\textbf{" + tex_cell(c) + "}" if c else "" for c in rows[0]) + r" \\", r"\midrule"]
    for r in rows[1:]:
        r = r + [""] * (len(rows[0]) - len(r))
        body.append(" & ".join(tex_cell(c) for c in r) + r" \\")
    body.append(r"\bottomrule")
    return "\n".join([
        f"% 원고 <표 {num}> — scripts/tables_to_latex.py가 thesis_full_draft.md에서 생성. 컴파일: xelatex table_{num:02d}.tex",
        r"\documentclass[border=8pt,varwidth=18cm]{standalone}",
        # 2026-12-02 사용자 「논문용 폰트, 영어와 괴리감 없는」: 영문·숫자는 TeX Gyre Termes(Times 계열), 한글은 Noto Serif CJK KR(명조).
        # kotex(xetexko)가 한글을 어절 단위로 줄바꿈한다(이전 xeCJK 설정과 같은 동작).
        r"\usepackage{fontspec}", r"\usepackage{kotex}",
        r"\setmainfont{TeX Gyre Termes}", r"\setmainhangulfont{Noto Serif CJK KR}", r"\setmonofont{DejaVu Sans Mono}",
        r"\usepackage{booktabs,tabulary,array}",
        r"\renewcommand{\arraystretch}{1.15}",
        r"\hyphenpenalty=10000",                                  # 영어 단어 자동 하이픈 금지
        r"\setlength{\tymin}{2.4cm}",                              # tabulary 최소 열 폭 — 끊을 수 없는 단어가 칸을 넘지 않게
        r"\begin{document}", r"\small",
        r"\noindent\textbf{<표 " + str(num) + r">} " + tex_cell(cap) + r"\par\smallskip",
        env, *body, end,
        *([r"\par\smallskip{\footnotesize " + " ".join(tex_cell(n) for n in notes) + "}"] if notes else []),
        r"\end{document}", ""])


def html_cell(s):
    s = html.escape(s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", s)


def to_html(num, cap, rows):
    _, wide = colspec(rows)
    th = "".join(f"<th>{html_cell(c)}</th>" for c in rows[0])
    trs = "".join("<tr>" + "".join(f"<td>{html_cell(c)}</td>" for c in r) + "</tr>" for r in rows[1:])
    width = "max-width:1020px;" if wide else ""
    return f"""<!doctype html><html><head><meta charset="utf-8"><style>
body{{margin:0;background:#fff;font-family:'Noto Serif CJK KR',serif;color:#111;font-size:15px;word-break:keep-all}}
#w{{display:inline-block;padding:14px 18px;{width}}}
.cap{{margin:0 0 8px 0}} table{{border-collapse:collapse}}
th,td{{padding:4px 10px;text-align:center;vertical-align:top}} th:first-child,td:first-child{{text-align:left}}
thead th{{border-top:1.6px solid #000;border-bottom:0.8px solid #000;font-weight:700}}
tbody tr:last-child td{{border-bottom:1.6px solid #000}} code{{font-family:'DejaVu Sans Mono',monospace;font-size:13px}}
</style></head><body><div id="w"><p class="cap"><b>&lt;표 {num}&gt;</b> {html_cell(cap)}</p>
<table><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table></div></body></html>"""


CANVAS = 2200   # 2026-12-01 사용자 「table_05, table_06 등에서 글자 크기가 다른 것 같음」: 모든 표 PNG를 같은 폭으로 —
                # 좁은 표를 「쪽 너비에 맞춤」으로 넣으면 확대되어 글자가 커 보였다. 글자 크기(\small, 300 dpi)는 그대로, 좌우 흰 여백으로 가운데


def pad_width(png):
    im = Image.open(png).convert("RGB")
    W = max(CANVAS, im.size[0])
    if im.size[0] < W:
        bg = Image.new("RGB", (W, im.size[1]), "white"); bg.paste(im, ((W - im.size[0]) // 2, 0)); im = bg
    # 2026-12-02 사용자 「복붙할 때 같은지」: 300 dpi를 기록해 한글·워드에 붙이면 모든 표가 같은 크기(2200px = 18.6cm, 글자 \small 9pt)로 들어간다
    im.save(png, dpi=(300, 300))


def snap(htmlfile, png):
    subprocess.run(["google-chrome", "--headless=new", "--disable-gpu", "--no-sandbox", "--hide-scrollbars",
                    "--force-device-scale-factor=2", "--window-size=1200,1400", f"--screenshot={png}",
                    f"file://{htmlfile}"], check=True, capture_output=True)
    im = Image.open(png).convert("RGB")
    box = ImageChops.difference(im, Image.new("RGB", im.size, "white")).getbbox()
    im.crop((max(0, box[0] - 16), max(0, box[1] - 16), min(im.size[0], box[2] + 16), min(im.size[1], box[3] + 16))).save(png)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    tabs = parse()
    for num, cap, rows in tabs:
        rows, notes, bold_cols = polish(num, rows)
        rows = [rows[0]] + [[(f"**{c}**" if k in bold_cols and c and not c.startswith("**") and c != "—" else c)
                             for k, c in enumerate(r)] for r in rows[1:]]
        png = OUT / f"table_{num:02d}.png"
        if shutil.which("xelatex"):
            with tempfile.TemporaryDirectory() as td:
                Path(td, f"table_{num:02d}.tex").write_text(to_tex(num, cap, rows, notes))
                r = subprocess.run(["xelatex", "-interaction=nonstopmode", "-halt-on-error", f"-output-directory={td}",
                                    str(Path(td, f"table_{num:02d}.tex"))], capture_output=True, text=True)
                log = Path(td, f"table_{num:02d}.log").read_text(errors="ignore")
                if r.returncode != 0:
                    raise SystemExit(f"표 {num} 컴파일 실패:\n" + "\n".join(l for l in log.splitlines() if l.startswith("!")))
                warn = [l for l in log.splitlines() if l.startswith(("Overfull", "Missing character"))]
                subprocess.run(["pdftoppm", "-r", "300", "-png", "-singlefile", str(Path(td, f"table_{num:02d}.pdf")),
                                str(png.with_suffix(""))], check=True)
            how = "xelatex" + (f" (경고 {len(warn)}: {warn[0][:60]})" if warn else "")
        else:
            h = OUT / f"table_{num:02d}.html"
            h.write_text(to_html(num, cap, rows))
            snap(h, png)
            h.unlink()
            how = "HTML 미리보기"
        pad_width(png)
        print(f"표 {num:2d}: {len(rows)-1}행 × {len(rows[0])}열 → table_{num:02d}.png ({how})")
