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
        m = re.match(r"^\*\*<(부록 )?표 (\d+)>\*\* (.+)$", lines[i])   # 2026-12-03 부록 표도 (번호 "A1")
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
            tabs.append((f"A{m.group(2)}" if m.group(1) else int(m.group(2)), m.group(3).strip(), rows))
            i = j
        else:
            i += 1
    return tabs


def vlen(s):                                  # 화면 폭 추정: 한글 2, 나머지 1
    return sum(2 if ord(ch) > 0x2E80 else 1 for ch in re.sub(r"\*\*|`", "", s))


TEX_ESC = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
           "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
           "↑": r"$\smash{\uparrow}$", "↓": r"$\smash{\downarrow}$"}   # 2026-12-09 지표 방향 화살표


NUMRUN = re.compile(r"[\d./,]+( · [\d./,]+)+( dB)?")   # 「0.0559 · 0.0558 · 0.0554」, 「1/32 · 1/64 · 1/128」 — 줄바꿈하지 않는다


VALPAREN = re.compile(r"[\d.,/]+ \([\d.,/†]+\)")   # 「0.1189 (0.2478)」 2026-12-02
ITALIC_C = re.compile(r"(?<![A-Za-z\\])c(?![A-Za-z])")   # 변수 c는 기울임꼴(2026-12-02)


SHORTPAREN = re.compile(r"\(([^()]*\s[^()]*)\)")
NB = "\x01"                                      # 줄을 바꾸지 않는 빈칸 표지 → TeX의 ~


LATIN_PARTICLE = re.compile(r"(?<![\\A-Za-z0-9.])([A-Za-z0-9][A-Za-z0-9.]*[가-힣]+)")


def keep_paren(s):
    """괄호 묶음(「(fp32 경로)」「(본 논문)」), 수와 단위, 「fp16 + RR」 안에서는 줄을 바꾸지 않는다 — 괄호 앞에서만 꺾인다(2026-12-07 사용자 표 1).
    묶음이 열 폭에 들어갈 때만 쓴다(colspec의 PAREN_FIT, 칸마다) — 길이 상한 30은 그 판정의 보조."""
    s = SHORTPAREN.sub(lambda m: "(" + re.sub(r"\s+", NB, m.group(1)) + ")" if vlen(m.group(1)) <= 30 else m.group(0), s)
    s = re.sub(r"(\d[\d,]*) (tokens|장|개)\b", r"\1" + NB + r"\2", s)        # 「280 tokens」: 수와 단위
    return re.sub(r"fp16 \+ RR", "fp16" + NB + "+" + NB + "RR", s)            # 「fp16 + RR」은 한 이름


PAREN_FIT = None                                 # colspec이 정한 판정: (칸, 열) → 묶은 덩어리가 열 폭에 들어가는가


def tex_cell(s, paren=True):
    s = re.sub(r" ([↑↓])", "\x02" + r"\1", s)    # 2026-12-09 화살표 앞은 좁은 빈칸(\,) — 줄을 바꾸지 않고 폭도 적게
    s = keep_paren(s) if paren else s
    out = _tex_cell(s).replace(NB, "~").replace("\x02", r"\,")
    plain = s.replace("**", "")
    if (NUMRUN.fullmatch(plain) and not NUMRUN.fullmatch(s)) or VALPAREN.fullmatch(plain):   # 수열·「값 (괄호 값)」은 줄바꿈하지 않는다
        out = r"\mbox{" + out + "}"
    out = LATIN_PARTICLE.sub(r"\\mbox{\1}", out)   # 「fp32에서」「MLP를」: 영문·숫자 낱말과 붙은 조사 사이에서 줄을 바꾸지 않는다(2026-12-07 표 1)
    return ITALIC_C.sub(r"\\textit{c}", out).replace("¶", r"\par ")   # ¶: 칸 안 줄바꿈(2026-12-02, 표 6 원문값) — \par라야 가운데 맞춤이 줄마다 된다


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
    """열 폭을 직접 나눈다(2026-12-02, 본문 폭 13.3cm·8pt) — tabulary의 경험 규칙은 좁은 폭에서 표가 넘쳐 잘렸다.
    자연 폭으로 들어가면 l·c 그대로, 넘으면 숫자 열(끊을 수 없는 칸)은 필요한 폭만, 나머지 폭을 글 열에 글 길이 비례로 준다.
    합이 언제나 INNER_CM 안이다. 반환: (열 지정, wide) — wide면 p 열로 짠 tabular."""
    n = len(rows[0])
    U = 0.142 * (8 / 8)                        # 반각 한 자 폭(cm) 근사: \footnotesize(8pt) Termes·명조
    SEP = 2 * 3.5 / 72 * 2.54                  # 열 하나의 좌우 여백(cm), \tabcolsep 3.5pt
    plain = lambda c: re.sub(r"\*\*|`", "", c)
    def need(c, bold=False):                   # 한 줄로 쓸 때 폭 — 고정폭(`…`) 글자는 1.35배, ¶로 나눈 칸은 긴 줄
        if "¶" in c:
            return max(need(x, bold or c.startswith("**")) for x in c.split("¶"))
        code = sum(vlen(m) for m in re.findall(r"`([^`]+)`", c))
        arrow = -0.67 * len(re.findall(r" [↑↓]", c))   # 「\,↑」(좁은 빈칸 1/6em + 화살표 0.5em)는 반각 약 1.33자 — vlen의 2자보다 좁다(2026-12-09)
        return (vlen(plain(c)) + 0.35 * code + arrow) * U * (1.07 if (bold or c.startswith("**")) else 1.0)
    def word(c, paren=False):                  # 끊을 수 없는 가장 긴 덩어리 (paren: 짧은 괄호 묶음도 한 덩어리로)
        code = "`" in c
        c = keep_paren(plain(c)) if paren else plain(c)
        if NUMRUN.fullmatch(c) or VALPAREN.fullmatch(c):
            return vlen(c) * U * 1.07
        toks = re.split(r"\s+|¶|(?<=[/·-])" if code else r"\s+|¶", c)   # 고정폭 이름은 /·-에서, ¶는 줄바꿈 표지
        return max((vlen(t) for t in toks if t), default=0) * U * (1.35 if code else 1.07)
    nat = [max(max(need(r[k]) for r in rows[1:]), need(rows[0][k], True)) for k in range(n)]
    avail = INNER_CM - n * SEP
    if sum(nat) <= avail * 0.9:               # 추정 오차에 10% 여유
        return "l" + "c" * (n - 1), False
    body = lambda k: [r[k] if k < len(r) else "" for r in rows[1:]]
    atomic = [all(NUMRUN.fullmatch(plain(c)) or VALPAREN.fullmatch(plain(c)) or not re.search(r"\s", plain(c)) for c in body(k))
              for k in range(n)]
    minw = [max([word(c) for c in body(k)] + [word(rows[0][k])]) for k in range(n)]   # 머리글은 접을 수 있다 — 가장 긴 낱말만
    # 물 채우기(2026-12-02): 각 열을 바닥(끊을 수 없는 덩어리 / 숫자 열은 본문 한 줄)에서 시작해, 남는 폭을
    # 아직 한 줄에 못 들어간 열(머리글 포함)에 고르게 나눠 준다. 다 들어가면 남은 폭은 쓰지 않는다(표가 좁아질 뿐).
    floor = [max(max(need(c) for c in body(k)), minw[k]) if (atomic[k] and k > 0) else minw[k] for k in range(n)]
    width = list(floor)
    rest = avail - sum(width)
    nat_body = [max(need(c) for c in body(k)) for k in range(n)]
    prose = any(re.search(r"[가-힣]", c) for r in rows[1:] for c in r[1:])   # 설명 표(칸이 한국어 문장)
    first = [list(nat_body)] if not prose else [[t if k else floor[0] for k, t in enumerate(nat_body)]]
    for target in (*first, nat_body, nat):     # 설명 표는 첫 열(이름)보다 설명 열을 먼저 넓힌다 → 줄 수를 줄인다
        while rest > 1e-3:
            short = [k for k in range(n) if width[k] < target[k] - 1e-6]
            if not short:
                break
            step = min(rest / len(short), min(target[k] - width[k] for k in short))
            for k in short:
                width[k] += step
            rest -= step * len(short)
    # 짧은 괄호 묶음(keep_paren)은 폭을 바꾸지 않고, 이미 정한 폭에 들어가는 열에서만 묶는다(2026-12-07).
    # 묶음에 맞춰 열을 넓히면 다른 열의 글이 줄어 줄 수가 늘었다(표 3·15).
    global PAREN_FIT
    PAREN_FIT = lambda c, k: word(c, True) <= width[k] + 1e-6     # 칸마다: 묶은 덩어리가 그 열 폭에 들어가는가
    def col(k):
        al = r"\raggedright" if k == 0 else r"\centering"   # 첫 열 내어쓰기는 2026-12-08 사용자 「표 들여쓰기 취소」로 뺐다(행 사이 간격만 유지)
        return r">{%s\arraybackslash}p{%.2fcm}" % (al, width[k])
    return "".join(col(k) for k in range(n)), True


CAP_UNIT = re.compile(r"(\d[\d,.]*(?:스텝|장|개|회|토큰|배))")


def cap_tex(cap):
    """캡션: 숫자와 단위(「4스텝」「799장」)가 줄 끝에서 갈라지지 않게 묶는다(2026-12-03 표 7·11 캡션)."""
    return CAP_UNIT.sub(r"\\mbox{\1}", tex_cell(cap))


def to_tex(num, cap, rows, notes=()):
    spec, wide = colspec(rows)
    env = r"\begin{tabular}{" + spec + "}"      # 2026-12-02: 넓은 표도 colspec이 정한 p 열 폭의 tabular
    end = r"\end{tabular}"
    fit = (lambda c, k: PAREN_FIT(c, k)) if wide else (lambda c, k: True)   # 자연 폭(l·c 열)이면 줄바꿈이 없어 모두 묶는다
    body = [r"\toprule", " & ".join(r"\textbf{" + tex_cell(c, fit(c, k)) + "}" if c else "" for k, c in enumerate(rows[0])) + r" \\", r"\midrule"]
    for i, r in enumerate(rows[1:], 1):
        r = r + [""] * (len(rows[0]) - len(r))
        body.append(" & ".join(tex_cell(c, fit(c, k)) for k, c in enumerate(r)) + r" \\" + (r" \addlinespace[3pt]" if wide and i < len(rows) - 1 else ""))   # 행 사이 간격: 행 경계가 줄 간격과 구별되게(2026-12-07)
    body.append(r"\bottomrule")
    return "\n".join([
        f"% 원고 <표 {num}> — scripts/tables_to_latex.py가 thesis_full_draft.md에서 생성. 컴파일: xelatex table_{num:02d}.tex" if isinstance(num, int) else f"% 원고 <부록 표 {num[1:]}> — scripts/tables_to_latex.py가 생성",
        r"\documentclass[border=8pt,varwidth=%.1fcm]{standalone}" % INNER_CM,
        # 2026-12-02 사용자 「논문용 폰트, 영어와 괴리감 없는」: 영문·숫자는 TeX Gyre Termes(Times 계열), 한글은 Noto Serif CJK KR(명조).
        # kotex(xetexko)가 한글을 어절 단위로 줄바꿈한다(이전 xeCJK 설정과 같은 동작).
        r"\usepackage{fontspec}", r"\usepackage{kotex}",
        r"\setmainfont{TeX Gyre Termes}", r"\setmainhangulfont{Noto Serif CJK KR}", r"\setmonofont{DejaVu Sans Mono}",
        r"\usepackage{booktabs,tabulary,array}",
        r"\renewcommand{\arraystretch}{1.15}", r"\setlength{\tabcolsep}{3.5pt}",   # 2026-12-02 본문 폭에 넣으려고 열 사이 여백 6pt → 3.5pt
        r"\hyphenpenalty=10000",                                  # 영어 단어 자동 하이픈 금지
        r"\setlength{\tymin}{1.3cm}",                              # tabulary 최소 열 폭 (2026-12-02 본문 폭 13.3cm·8pt에 맞춰 2.4 → 1.3cm)
        r"\begin{document}", TABLE_FONT,
        # 2026-12-03 사용자 「표에 제목은 그림 안에 포함하지 않음」: 캡션은 원고(한글 문서) 글자로 넣고 이미지는 표 본체만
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
</style></head><body><div id="w">
<table><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table></div></body></html>"""


# 2026-12-02 사용자 「일반적인 본문 폭」: 같은 학교 졸업생 논문(석사학위논문_성시호_제출용.pdf, A4)의 본문이 x = 120~496pt,
# 폭 376pt = 13.3cm. 표 PNG를 그 폭(300 dpi 1571px)으로 맞춰, 붙여 넣어 100%로 두면 쪽 폭과 같고 글자는 TABLE_FONT 크기 그대로다.
TEXT_CM = 13.0                    # 2026-12-03 사용자 「표, 그림 figure 너비는 130mm」 → 권장안 반영 (이전 13.3cm)
# 2026-12-09 사용자 「표에도 한 칸에 한 줄이 넘어가지 않도록」(발표): TABLE_SLIDE=1이면 발표용 — 글자 크기는 그대로, 폭만 17.4cm
# (발표 화면 1700px에서 원고판 1272px과 같은 글자 크기), 결과는 figures/tables/slide/. 원고 표는 그대로다.
SLIDE = os.environ.get("TABLE_SLIDE") == "1"
if SLIDE:
    TEXT_CM = 17.4
    OUT = OUT / "slide"

# 발표용 칸 글(원고 표는 그대로): 한 칸 한 줄이 되도록 줄인 것. 표 1~4는 행 전체, 나머지는 머리글만 바꾼다.
SLIDE_ROWS = {
    1: [["", "형식 승격", "미세조정", "고정 배수 축소", "잔차 재조정"],
        ["사례", "Gemma 4 공식 구현", "SDXL-VAE-FP16-Fix", "Draw Things", "본 논문"],
        ["변경하는 것", "연산을 fp32로 계산", "가중치 재학습", "블록 축소, 잔차 fp32", "기록 층·eps·출력부"],
        ["fp16만으로 실행", "아니오", "예", "아니오", "예"],
        ["학습 필요", "아니오", "예", "아니오", "아니오"],
        ["모델마다 정할 것", "승격할 연산", "학습 설정", "블록과 배수", "없음 (진단·도구)"]],
    2: [["모델", "기록 층 (×c)", "입력 정규화 (eps ×c²)", "출력부 (×1/c)"],
        ["Qwen2.5-VL-3B", "패치 임베딩, 어텐션·MLP 출력 투영", "블록 RMSNorm, 병합 층 정규화", "없음"],
        ["Gemma 4", "패치 투영, 위치 임베딩, 사후 정규화, 표준화 편향", "층마다 입력 RMSNorm", "표준화 배율"],
        ["SDXL decoder", "업샘플·잔차 블록 둘째 합성곱", "잔차 블록·출력 GroupNorm", "없음"],
        ["SDXL encoder", "다운샘플·잔차 블록 합성곱, 어텐션 출력", "잔차 블록·어텐션·출력 GroupNorm", "없음"],
        ["FLUX.1-schnell", "입력 임베딩, 어텐션·MLP 출력 투영", "블록·출력 LayerNorm", "없음"]],
    3: [["모델", "체크포인트", "형식 변경 범위", "비교 구성"],
        ["Qwen2.5-VL-3B", "`Qwen/Qwen2.5-VL-3B-Instruct`", "비전 인코더, 모델 전체", "bf16, fp16, fp16+RR"],
        ["Gemma 4", "`google/gemma-4-{26B-A4B,31B}-it`", "비전 인코더", "bf16, fp16, fp16+RR"],
        ["SDXL VAE", "`stabilityai/sdxl-vae`, FP16-Fix", "인코더·디코더", "bf16, fp16, FP16-Fix, fp16+RR"],
        ["FLUX.1-schnell", "`black-forest-labs/FLUX.1-schnell`", "transformer", "bf16, fp16, Draw Things, fp16+RR"]],
    4: [["모델", "평가", "진단 집합", "후보 집합"],
        ["Qwen2.5-VL-3B, Gemma 4", "DriveLM val (799장)", "DriveLM train (100장)", "DriveLM train (500장)"],
        ["SDXL VAE (재구성)", "COCO val2017 (5,000장)", "COCO train2017 (100장)", "COCO train2017 (500장)"],
        ["SDXL VAE (생성 잠재)", "DriveLM val 장면 (149개)", "DriveLM train 장면 (100개)", "DriveLM train 장면 (500개)"],
        ["FLUX.1-schnell", "DriveLM val 장면 (149개)", "DriveLM train 장면 (100개)", "DriveLM train 장면 (500개)"]],
}
SLIDE_HEAD = {
    7: ["Configuration", "Loss", "Rel. err. median (max) ↓", "PSNR median (min) (dB) ↑"],
    8: ["Model, tokens", "Max. M", "c", "fp16 loss (no promo.)", "Official loss (fp32 promo.)", "RR fp16 loss"],   # 2026-12-09 경로 이름을 뜻으로
    10: ["Model, tokens", "fp16 loss", "bf16 rel. err. (max) ↓", "bf16 cos. min ↑", "RR loss", "RR rel. err. (max) ↓", "RR cos. min ↑"],
    13: ["Target", "Start", "Region", "Writers/eps/exits", "n", "fp32 cosine min ↑", "RR fp16 loss"],
    14: ["Target", "Max ÷ M", "> M (/500)", "N=10", "N=25", "N=50", "N=100", "N=200"],
    15: ["Target (n)", "c (1× · 2× · 4×)", "Loss", "Difference (1× · 2× · 4×)"],
}
INNER_CM = TEXT_CM - 0.6          # standalone 테두리 8pt × 2 ≈ 0.56cm
TABLE_FONT = r"\footnotesize"     # 8pt — 9pt(\small)는 13.3cm에서 표 10개가 넘쳐(표 13은 91pt) 모든 표를 함께 한 단계 낮춤
CANVAS = round(TEXT_CM / 2.54 * 300)   # 1535px
_OLD_CANVAS = 2200   # 2026-12-01 사용자 「table_05, table_06 등에서 글자 크기가 다른 것 같음」: 모든 표 PNG를 같은 폭으로 —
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
        stem = f"table_{num:02d}" if isinstance(num, int) else f"table_{num}"   # 부록 표: table_A1
        rows, notes, bold_cols = polish(num, rows) if isinstance(num, int) else (rows, [], set())   # 부록 표는 설명 표처럼 원고 글 그대로
        if SLIDE and num in SLIDE_ROWS:
            rows = [list(r) for r in SLIDE_ROWS[num]]
        if SLIDE and num in SLIDE_HEAD:
            assert len(SLIDE_HEAD[num]) == len(rows[0]), num
            rows = [list(SLIDE_HEAD[num])] + rows[1:]
        if SLIDE and num in (8, 10):                   # 2026-12-09 머리글 「Model, tokens」가 토큰을 말하므로 칸의 「 tokens」는 뺀다 — 화살표로 넓어진 머리글이 한 줄에 들도록
            rows = [rows[0]] + [[r[0].replace(" tokens", "")] + r[1:] for r in rows[1:]]
        rows = [rows[0]] + [[(f"**{c}**" if k in bold_cols and c and not c.startswith("**") and c != "—" else c)
                             for k, c in enumerate(r)] for r in rows[1:]]
        png = OUT / f"{stem}.png"
        if shutil.which("xelatex"):
            with tempfile.TemporaryDirectory() as td:
                Path(td, f"{stem}.tex").write_text(to_tex(num, cap, rows, notes))
                r = subprocess.run(["xelatex", "-interaction=nonstopmode", "-halt-on-error", f"-output-directory={td}",
                                    str(Path(td, f"{stem}.tex"))], capture_output=True, text=True)
                log = Path(td, f"{stem}.log").read_text(errors="ignore")
                if r.returncode != 0:
                    raise SystemExit(f"표 {num} 컴파일 실패:\n" + "\n".join(l for l in log.splitlines() if l.startswith("!")))
                warn = [l for l in log.splitlines() if l.startswith(("Overfull", "Missing character"))]
                subprocess.run(["pdftoppm", "-r", "300", "-png", "-singlefile", str(Path(td, f"{stem}.pdf")),
                                str(png.with_suffix(""))], check=True)
            how = "xelatex" + (f" (경고 {len(warn)}: {warn[0][:60]})" if warn else "")
        else:
            h = OUT / f"{stem}.html"
            h.write_text(to_html(num, cap, rows))
            snap(h, png)
            h.unlink()
            how = "HTML 미리보기"
        pad_width(png)
        print(f"표 {num!s:>3}: {len(rows)-1}행 × {len(rows[0])}열 → {stem}.png ({how})")
