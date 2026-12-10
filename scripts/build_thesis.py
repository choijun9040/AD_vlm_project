"""
학위 논문 합본 생성 — 장별 초안을 하나의 원고(thesis_full_draft.md)로 묶는다.

**생성물은 직접 고치지 않는다.** 고칠 것은 장별 초안(thesis_ch*_draft.md, thesis_abstract_draft.md,
thesis_references_draft.md, thesis_appendix_draft.md, thesis_figures.md)이고, 이 스크립트를 다시 돌리면 합본이 따라온다.

하는 일
  1. 각 초안의 머리말(첫 `---`까지의 작성 메모)을 떼고 본문만 잇는다.
  2. **내부 정정 기록을 뺀다** — 첫 줄에 "정정"이 들어간 인용 블록(`> **정정 …`, `> *정정 기록.*`).
     작업 기록으로는 필요하지만 제출 원고의 본문은 아니다. (개수를 출력한다)
  3. **인용 번호를 매긴다** — 본문에 처음 나오는 순서. arXiv 표기 "(arXiv:XXXX.XXXXX, …)"는 [n]으로 바꾸고,
     모델·데이터셋·도구는 **장마다 처음 나올 때**(`# N장` 제목에서 다시 센다) 한 번 인용한다. 제목·코드 블록·코드 스팬
     안은 건드리지 않는다. 처리는 줄 단위다.
     참고문헌 목록은 새 번호 순서로 다시 적는다. 인용되지 않은 항목은 경고한다.
  4. **그림을 넣는다** — 기준 줄(표 아래 조건 줄) 뒤에 그림과 캡션(thesis_figures.md)을 넣고, 기준 줄에
     「[그림 N]」을 붙여 본문이 그림을 가리키게 한다. 번호는 전체 일련이고 캡션은 그림 아래다(2026-10-12 학교 양식).
  5. 목차·그림 차례·표 차례를 만든다(합본 앞과 `thesis_toc.md` 따로). 그림 제목은 캡션 첫 문장, 표는
     `**표 [키].** 제목`을 전체 일련번호 「[표 N]」으로 바꿔 표 아래에 두고, 본문 `[표:키]`도 그 번호로 바꾼다.

실행:
    python scripts/build_thesis.py            # → thesis_full_draft.md
    python scripts/build_thesis.py --check    # 쓰지 않고 통계만
"""

import argparse
import datetime as dt
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# 파일명의 장 번호는 실제 장 번호와 같다(2026-10-26 5장 해체 뒤 새 이름) — 합본의 장 번호는 각 파일의 `# N장` 제목에서 온다
CHAPTERS = ["thesis_ch1_ch2_draft.md", "thesis_ch3_draft.md", "thesis_ch4_draft.md",
            "thesis_ch5_draft.md", "thesis_ch6_draft.md"]   # 2026-10-30 재편: 서론·관련 연구 / 방법 / 실험 구성 / 결과 / 결론

# ── 인용: 참고문헌 초안의 (옛) 번호 → 본문에서 그 문헌을 가리키는 표기 ────────────────────
ARXIV = {"2601.21288": 3, "2303.06884": 6, "2305.04526": 7, "2605.01330": 8, "2407.08044": 9,
         "2502.09003": 10, "2403.06497": 11, "2402.17762": 12, "2605.15572": 13, "2510.04547": 14,
         "2607.08029": 15, "2503.01873": 16, "2604.26857": 18, "2506.24044": 19, "2512.16760": 20,
         "2510.24795": 21, "2608.30144": 22,
         # 2026-11-06 전면 수정(#11) — 새 문헌 53~67
         "2307.01952": 53, "2206.10789": 55, "1405.0312": 56, "1801.03924": 57, "2211.10438": 59, "1710.03740": 60,
         "1910.03771": 61, "1607.06450": 62, "1803.08494": 63, "1910.07467": 64, "1905.12322": 65}
# 장마다 처음 한 번 인용한다. (정규식, 옛 번호). 뒤에 붙는 모델 크기 등(-7B, -Instruct)은 토큰째 넘긴다.
# 처리는 줄 단위라 줄을 넘는 패턴은 쓸 수 없다 — vLLM 이슈는 「#40290」만 필수로 둔다(2026-10-24: 「vLLM\n이슈」 줄바꿈으로 2장 인용이 빠졌다).
NAMED = [
    (r"Qwen2\.5-VL", 1), (r"FitNets", 2), (r"EM-VLM4AD", 4), (r"MiniDrive", 5),
    (r"(?:vLLM\s+)?(?:이슈\s+)?#40290", 17), (r"(?<![A-Za-z])nuScenes(?![A-Za-z-])", 23), (r"DriveLM", 24),
    (r"NuScenes-QA", 25), (r"CODA-LM", 26), (r"(?<![A-Za-z])CODA(?![A-Za-z-])", 27),
    (r"(?<![A-Za-z])LoRA(?![A-Za-z])", 28), (r"지식 증류", 29), (r"Spearman", 30),
    (r"Qwen2-VL", 31), (r"(?<![A-Za-z-])AWQ(?![A-Za-z-])", 33), (r"Qwen3-VL", 34),
    (r"(?<![A-Za-z_])Phi(?![A-Za-z_])", 35), (r"LLaVA", 36), (r"InternVL3", 37), (r"SmolVLM", 38), (r"Pixtral", 39),
    (r"GLM-4\.1V", 40), (r"Kimi-VL", 41), (r"(?<![A-Za-z])DLA(?![A-Za-z])", 42),
    # 2026-10-30: Orin Nano 8GB를 한 이름으로 — 「Orin Nano[7] 8GB」처럼 모델명 중간에 번호가 들어가지 않게
    # 2026-12-01: 실험 보드(Super 키트)는 [68], 모듈 규격은 [43]
    (r"Orin Nano Super 개발자 키트", 68), (r"Orin Nano(?: 8GB)?(?! Super)", 43), (r"TensorRT 11(?![0-9])", 44),
    (r"Gemma 4(?![0-9])", 45),
    # 2026-10-30: SigLIP·CLIP·TensorRT. TensorRT 11은 위의 출시 노트([44])가 맡으므로 일반 규칙에서 뺀다
    (r"SigLIP", 46), (r"(?<![A-Za-z])CLIP(?![A-Za-z])", 47), (r"TensorRT(?! 11(?![0-9]))(?: 10(?:\.[0-9]+)*)?", 48),
    # 2026-10-31: 오버플로 실무 도구·사례 (2.2절)
    # 2026-11-06 전면 수정(#11): 디버깅 도구는 [49], transformers 라이브러리는 arXiv:1910.03771([61]).
    # SDXL 자체는 [53], 미세조정본 SDXL-VAE-FP16-Fix는 [51] — 「SDXL-」로 이어지면 [53]에 걸리지 않게 한다
    (r"transformers의 디버깅 도구", 49), (r"Polygraphy", 50), (r"SDXL-VAE-FP16-Fix", 51), (r"Draw Things", 52),
    (r"SDXL(?![-A-Za-z])", 53), (r"FLUX\.1", 54), (r"PartiPrompts", 55), (r"(?<![A-Za-z])COCO(?![A-Za-z])", 56),
    (r"(?<![A-Za-z])LPIPS(?![A-Za-z])", 57), (r"(?<![A-Za-z])SSIM(?![A-Za-z])", 58), (r"SmoothQuant", 59), (r"PyTorch(?![A-Za-z])", 69), (r"(?<![A-Za-z])diffusers(?![A-Za-z])", 70), (r"(?<![A-Za-z])ONNX(?![A-Za-z])", 71), (r"토론 #7", 66), (r"draw-things-community", 67),
]
TOKEN_TAIL = r"[A-Za-z0-9.\-]*"

# ── 그림: (일련번호, 캡션 키, 파일, 기준 줄이 포함하는 글자) ────────────────────────────
# 기준 글자에는 표본 수를 넣지 않는다(2026-10-22) — 표본 수 옆에 ⟦799⟧ 표시를 달거나 799장 값으로 고칠 때마다 기준이 깨졌다.
# **번호는 전체 일련이다 (2026-10-12, 학교 양식).** 졸업생 논문(2026-08)이 `[그림 1]`~`[그림 19]`로
# 장과 무관하게 이어 붙인다. 캡션 키("4-1" 등)는 `thesis_figures.md` 쪽 식별자라 그대로 둔다 —
# 번호와 키를 분리해야 그림을 끼워 넣어도 캡션 파일을 건드리지 않는다.
FIGURES = [
    # 2026-11-06 전면 수정(#11): 학생 모델 그림(fig0~fig7)은 원고에서 빠졌다. 기준 글자는 본문 문장의 일부
    ("1", "3-1", "figures/fig_03.png", "잔차 재조정의 구조를 [그림:3-1]에 제시한다."),
    ("1", "5-1", "figures/fig_06.png", "복호 결과의 예를 [그림:5-1]에 제시한다."),
    ("3", "5-2", "figures/fig_08.png", "최댓값과 c를 [그림:5-2]에 제시한다."),
    ("4", "5-3", "figures/fig_10.png", "가까웠다([그림:5-3])."),
    ("5", "5-4", "figures/fig_11.png", "A100 지연을 [그림:5-4]에 제시한다."),
    ("1", "1-1", "figures/fig_01.png", "출력 상실 예를 [그림:1-1]에 제시한다."),
    ("3", "3-0", "figures/fig_02.png", "전체 흐름을 [그림:3-0]에 제시한다."),
    ("5", "5-5", "figures/fig_09.png", "세 장면의 답을 [그림:5-5]에 제시한다."),
    ("3", "3-3", "figures/fig_04.png", "블록별 최댓값을 [그림:3-3]에 제시한다."),
    ("3", "3-4", "figures/fig_05.png", "영역 탐색 모식도를 [그림:3-4]에 제시한다."),   # 2026-12-03 다시 포함
    ("2", "5-6", "figures/fig_07.png", "생성 결과를 [그림:5-6]에 제시한다."),
]


def body_of(path):
    """첫 `---` 뒤부터가 본문이다(그 앞은 작성 메모)."""
    text = (ROOT / path).read_text()
    i = text.index("\n---\n")
    return text[i + 5:].strip("\n")


def drop_correction_quotes(text):
    """첫 줄이 `> **정정` 또는 `> *정정 기록.*`인 인용 블록을 통째로 뺀다.

    처음에는 첫 줄에 '정정'이 **들어 있기만** 하면 뺐는데, 각주 인용 블록에 `⟦799: 정정 때 삭제⟧` 표시를 달자
    각주가 통째로 사라졌다(2026-10-22). 메모 형식으로만 판정한다.
    """
    out, lines, i, dropped = [], text.split("\n"), 0, 0
    while i < len(lines):
        ln = lines[i]
        if re.match(r"> ?(\*\*정정|\*정정 기록)", ln):
            dropped += 1
            while i < len(lines) and lines[i].startswith(">"):
                i += 1
            if out and out[-1] == "" and i < len(lines) and lines[i] == "":
                i += 1                      # 빈 줄이 겹치지 않게
            continue
        out.append(ln)
        i += 1
    return "\n".join(out), dropped


def protect(line):
    """코드 스팬·링크 주소를 가려 치환에서 빼고, 되돌리는 함수를 준다."""
    saved = []
    def keep(m):
        saved.append(m.group(0))
        return f"\x00{len(saved) - 1}\x00"
    line = re.sub(r"`[^`]*`|\]\([^)]*\)|https?://\S+", keep, line)
    return line, lambda s: re.sub(r"\x00(\d+)\x00", lambda m: saved[int(m.group(1))], s)


def cite_chapter(text):
    """한 장 안에서 인용 표지(옛 번호)를 넣는다: «R12» 꼴의 임시 표지."""
    text = text.replace("[44]", "")                      # 초안에 손으로 넣은 표지는 규칙으로 다시 단다
    seen, out, in_fence = set(), [], False
    for line in text.split("\n"):
        if line.startswith("```"):
            in_fence = not in_fence
        if not in_fence and re.match(r"^# \d+장", line):
            seen = set()                                  # 장이 바뀌면 이름 인용을 다시 센다 (원고 파일에 장이 여럿 든다)
        if in_fence or line.startswith("#") or re.match(r"^\*\*(?:표 \[|<표 |<그림 )", line):
            out.append(line)                              # 2026-10-30: 표·그림 제목에는 인용 번호를 넣지 않는다(표 차례에 찍힌다)
            continue
        s, restore = protect(line)
        for aid, n in ARXIV.items():                     # arXiv 표기는 매번 번호로 바꾼다
            s = re.sub(r"\(arXiv:%s(?:, [^)]*)?\)" % re.escape(aid), f"«R{n}»", s)
            s = re.sub(r", arXiv:%s" % re.escape(aid), f"«R{n}»", s)
            s = re.sub(r"arXiv:%s" % re.escape(aid), f"«R{n}»", s)
            if f"«R{n}»" in s:
                seen.add(n)
        for pat, n in NAMED:                             # 이름은 장마다 처음 한 번
            if n in seen:
                continue
            m = re.search(pat + TOKEN_TAIL, s)
            if m:
                end = m.end()
                while end > m.start() and s[end - 1] in ".-":
                    end -= 1
                s = s[:end] + f"«R{n}»" + s[end:]
                seen.add(n)
        out.append(restore(s))
    # 줄머리의 표지는 앞 줄 끝에 붙인다 — 원문이 "(arXiv:…)"를 다음 줄에 둔 경우 "이름 [n]"처럼 띄어진다
    return re.sub(r"\n«R", "«R", "\n".join(out))


def parse_references():
    """참고문헌 초안의 번호 목록을 {옛 번호: 본문} 으로."""
    text = (ROOT / "thesis_references_draft.md").read_text()
    body = text.split("\n---\n")[1]
    refs, cur = {}, None
    for ln in body.split("\n"):
        m = re.match(r"^(\d+)\. (.*)", ln)
        if m:
            cur = int(m.group(1)); refs[cur] = m.group(2).strip()
        elif cur and re.match(r"^\s{2,}\S", ln):      # 이어지는 줄 (2026-10-24: 3칸 들여쓰기 항목이 잘렸다)
            refs[cur] += " " + ln.strip()
        elif ln.startswith("## "):
            break
    return refs


def parse_captions():
    text = (ROOT / "thesis_figures.md").read_text()
    caps = {}
    for m in re.finditer(r"^\*\*그림 (\d-\d)\.\*\* (.*?)(?=\n\n)", text, flags=re.M | re.S):
        caps[m.group(1)] = " ".join(m.group(2).split())
    return caps


def insert_figures(text, caps):
    """그림을 기준 줄 뒤에 넣고 **캡션은 그림 아래**에 둔다 (학교 양식).

    캡션 표기는 `**[그림 N]** …`이다 — 졸업생 논문(2026-08)이 `[그림 1]` 형태를 쓴다.
    """
    # 2026-10-30: 번호는 설정 순서가 아니라 본문에 나오는 순서로 매긴다(장 재편으로 그림 위치가 바뀐다)
    miss = [key for _, key, _, a in FIGURES if text.find(a) < 0]
    if miss:
        raise SystemExit(f"그림 기준 줄을 찾지 못했다: {miss}")
    unref = [key for _, key, _, _ in FIGURES if f"[그림:{key}]" not in text]
    if unref:
        raise SystemExit(f"본문이 인용하지 않는 그림: {unref} — 본문 문장에 `[그림:키]`를 넣는다(학교 지침)")
    pos = sorted((text.find(a), key, path, a) for _, key, path, a in FIGURES)
    figs = [(str(k + 1), key, path, a) for k, (_, key, path, a) in enumerate(pos)]
    # 2026-12-01 사용자 「이름은 원고와 맞춰서 fig_n」: 파일명 번호가 합본의 <그림 N>과 어긋나면 멈춘다(그림 순서가 바뀌면 파일명도 바꾼다)
    bad = [(num, path) for num, _, path, _ in figs if Path(path).name != f"fig_{int(num):02d}.png"]
    if bad:
        raise SystemExit(f"그림 번호와 파일명이 어긋난다(파일을 fig_NN.png로 바꾼다): {bad}")
    for num, key, path, anchor in reversed(figs):   # 뒤에서부터 넣어야 앞 그림의 위치가 밀리지 않는다
        i = text.find(anchor)
        # 2026-11-09: 기준 문장이 있는 줄 뒤가 아니라 **그 문장이 속한 문단 끝** 뒤에 넣는다 — 줄 뒤에 넣으면 문단이
        # 그림 앞뒤로 갈라져 문장이 줄 중간에서 끊겼다(그림 2·3)
        j = text.find("\n\n", i)
        j = len(text) if j < 0 else j
        line = text[text.rfind("\n", 0, i) + 1:text.index("\n", i)]
        # 2026-10-30 학교 지침 「표와 그림의 번호는 본문에 반드시 인용」: 기준 줄 꼬리표(「; <그림 N>」)를 없애고
        # 본문 문장이 `[그림:키]`로 직접 가리키게 한다 — 가리키지 않는 그림은 아래에서 멈춘다
        new_line = line
        block = (f"\n\n**<그림 {num}>** {caps[key]}\n\n![그림 {num}]({path})")   # 2026-10-27 학교 작성 방법: 제목은 그림 상단
        text = text[:j] + block + text[j:]
    # 본문의 그림 참조 `[그림:4-2]`(캡션 키) → `[그림 N]` (2026-10-25 — 서론·관련 연구에서 그림을 가리키려고)
    key2num = {key: num for num, key, _, _ in figs}
    def fig_ref(m):
        if m.group(1) not in key2num:
            raise SystemExit(f"없는 그림을 가리킨다: [그림:{m.group(1)}]")
        return f"<그림 {key2num[m.group(1)]}>"
    return re.sub(r"\[그림:([\w-]+)\]", fig_ref, text)


ROMAN = ["", "Ⅰ", "Ⅱ", "Ⅲ", "Ⅳ", "Ⅴ", "Ⅵ", "Ⅶ", "Ⅷ", "Ⅸ", "Ⅹ"]


def style_chapters(text):
    """장절 번호를 학교 양식으로 (2026-10-12). 졸업생 논문(2026-08): `Ⅰ. 서론` / `1. 연구 배경`.

    **본문 참조도 함께 바꾼다** — 제목만 로마자로 하면 「7.3절」이 가리키는 곳이 사라진다.
    `N.M절` → `Ⅹ장 M절`, `N장` → `Ⅹ장`.

    **「250장」과 충돌하지 않는다.** 장 참조는 한 자리이고 앞에 숫자·쉼표가 오지 않는다 —
    `(?<![0-9,])`가 「799장」의 `9장`, 「250장」의 `0장`을 막는다(0은 [1-9]가 아니다).
    「4·6장」처럼 묶어 쓴 것도 각 숫자를 바꾼다.

    **한 자리 「장」이 이미지 수일 때 (2026-10-14).** 앞자리만 보면 「프레임 1장만 본다」가
    「프레임 Ⅰ장만 본다」가 된다. 실제로 **네 곳이 그렇게 깨져 있었다** — 「모두 2장을 보고」,
    「2장 달랐다」, 「10장 중 8장이 발산」, 「프레임 1장만」. 뒤 단어로는 다 막지 못한다
    (`을 보고`·`이 발산`·`달랐다`는 장 참조에도 쓰는 꼴이다).

    그래서 둘로 막는다. ① 앞뒤에 수량 신호가 있으면 치환하지 않는다. ② 그래도 남는 것은
    **화이트리스트 검증**이 잡는다 — 바뀐 `Ⅹ장` 뒤가 「N절」·조사·구두점 같은 참조 꼴이
    아니면 목록으로 알린다. 자동 판별은 원리적으로 끝나지 않으므로,
    **초안에서 이미지 수는 한글 수사로 쓴다**(「두 장」·「여덟 장」). 그 편이 읽기도 낫다.

    장별 초안은 손대지 않는다 — 초안은 `# 4장 …` / `## 4.8 …`로 쓰고 여기서 양식을 입힌다.
    """
    def chap_title(m):
        return f"# {ROMAN[int(m.group(1))]}. {m.group(2)}"
    text = re.sub(r"^# (\d+)장 (.*)$", chap_title, text, flags=re.M)
    # 절 제목: 장 안에서 1부터 — `## 4.8 제목` → `## 8. 제목`
    text = re.sub(r"^## \d+\.(\d+) (.*)$", lambda m: f"## {m.group(1)}. {m.group(2)}", text, flags=re.M)
    # 소절 제목: `### 5.1.2 제목` → `### 1.2 제목` (2026-11-10 — 절이 `1.`인데 소절이 `5.1.2`로 남았다)
    text = re.sub(r"^### \d+\.(\d+)\.(\d+) (.*)$", lambda m: f"### {m.group(1)}.{m.group(2)} {m.group(3)}", text, flags=re.M)
    # 절 범위: `5.1~5.3절`·`5.1·5.2절` → `Ⅴ장 1~3절`·`Ⅴ장 1·2절` (2026-12-10: 앞쪽에 「절」이 없어 뒤쪽만 바뀌던 문제 — 「5.1~Ⅴ장 3절」)
    text = re.sub(r"(?<![\d.])(\d+)\.(\d+)([~·])\1\.(\d+)절",
                  lambda m: f"{ROMAN[int(m.group(1))]}장 {m.group(2)}{m.group(3)}{m.group(4)}절", text)
    # 절 참조: `7.3절` → `Ⅶ장 3절`
    text = re.sub(r"(?<![\d.])(\d+)\.(\d+)절",
                  lambda m: f"{ROMAN[int(m.group(1))]}장 {m.group(2)}절", text)
    # 같은 장 안의 절 범위: `Ⅲ장 2절~Ⅲ장 3절` → `Ⅲ장 2~3절` (2026-11-10)
    text = re.sub(r"([ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩ])장 (\d+)절~\1장 (\d+)절", r"\1장 \2~\3절", text)
    text = re.sub(r"([ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩ])장 (\d+)절·\1장 (\d+)절", r"\1장 \2·\3절", text)   # 「Ⅴ장 1절·Ⅴ장 2절」 → 「Ⅴ장 1·2절」
    # 장 참조: `6장` · `4·6장` · `4~6장`
    def chap_ref(m):
        body = m.group(1)
        return "".join(ROMAN[int(c)] if c.isdigit() else c for c in body) + "장"
    # 앞뒤에 수량 신호가 있으면 이미지 수다 — 「10장 중 8장」·「모두 2장」·「1장 차이」
    QTY_BEFORE = r"(?<!모두 )(?<!총 )(?<!각 )(?<!중 )(?<!약 )(?<!최대 )(?<!최소 )(?<!나머지 )"
    QTY_AFTER = r"(?!\s*(?:중|만|뿐|차이|씩|이상|이하|가운데|당|짜리))"
    text = re.sub(r"(?<![0-9,])" + QTY_BEFORE + r"([1-9](?:[·~][1-9])*)장" + QTY_AFTER,
                  chap_ref, text)

    # 바뀐 `Ⅹ장` 뒤에 수량 서술이 오면 이미지 수를 장으로 바꾼 것이다 — 「Ⅱ장 달랐다」
    # (참조 꼴 전체를 화이트리스트로 적으면 「Ⅳ장 이후의」·「Ⅶ장 도구」까지 걸려 경고가 무뎌진다)
    ROM = "".join(ROMAN[1:])
    QTY_VERB = r"\s*(?:달랐|발산|남았|빠졌|섞였|유한|정상|상실|되었|였|이었|씩|뿐)"
    bad = []
    for m in re.finditer(rf"[{ROM}](?:[·~][{ROM}])*장{QTY_VERB}", text):
        s0 = max(0, m.start() - 20)
        bad.append(text[s0:m.end() + 6].replace("\n", " "))
    if bad:
        print(f"  ⚠ 이미지 수를 장으로 바꿨을 수 있다 {len(bad)}곳 — 초안에서 한글 수사로 쓴다:")
        for b in bad:
            print(f"      …{b}…")

    # 치환하지 않고 남긴 `N장`도 알린다 (수량으로 본 것)
    left = sorted(set(re.findall(r"(?<![0-9,])[1-9]장", text)))
    if left:
        print(f"  (이미지 수로 보아 그대로 둔 `N장`: {', '.join(left)})")
    return text


# 숫자의 마지막 자리 읽기에 받침이 있는가 — 영(0)·일·삼·육·칠·팔은 받침, 이·사·오·구는 없음. 10·20…은 「십」이라 받침.
_BATCHIM = {"0": True, "1": True, "2": False, "3": True, "4": False, "5": False, "6": True, "7": True, "8": True, "9": False}
_RIEUL = {"1", "7", "8"}          # 받침이 ㄹ이면 「로」 (일로·칠로·팔로)
_PAIRS = {"과": ("과", "와"), "와": ("과", "와"), "은": ("은", "는"), "는": ("은", "는"),
          "이": ("이", "가"), "가": ("이", "가"), "을": ("을", "를"), "를": ("을", "를")}


def fix_particles(text):
    """`[표:…]`·`[그림:…]`을 번호로 바꾸면 초안에서 한글 꼬리표에 맞춰 붙인 조사가 틀린다(2026-11-10: 「<표 5>과」·「<표 6>와」).
    `<표 N>`·`<그림 N>` 바로 뒤 조사를 번호의 마지막 자리 읽기에 맞춘다. 조사 뒤에 한글이 이어지면(「이다」 등) 건드리지 않는다."""
    def fix(m):
        num, p = m.group(2), m.group(3)
        bat = _BATCHIM[num[-1]]
        if p in ("으로", "로"):
            q = "로" if (not bat or num[-1] in _RIEUL) else "으로"
        else:
            q = _PAIRS[p][0] if bat else _PAIRS[p][1]
        return m.group(1) + q
    return re.sub(r"(<(?:표|그림) (\d+)>)(으로|로|과|와|은|는|이|가|을|를)(?![가-힣])", fix, text)


def toc(text):
    """차례 (2026-10-12 학교 양식). 졸업생 논문(2026-08)의 배치를 따른다.

      앞부분(국문 초록·Abstract·표 차례·그림 차례)이 먼저 붙어서 오고,
      **장마다 앞에 빈 줄 두 개**, 절은 **네 칸 들여쓰기**, 마지막에 참고 문헌·부록(감사의 글은 2026-10-28부터 싣지 않는다).

    **점선 리더와 쪽 번호는 넣지 않는다.** 졸업생 논문은 `Ⅰ. 서 론 ·········· 1`처럼 점선으로
    쪽수를 잇는데, 쪽수는 조판(한글) 전에는 정해지지 않는다. 점선만 넣으면 **허공으로 가는
    줄**이 되고, 한글에서는 탭 리더로 자동 생성하는 것이 정석이라 오히려 지워야 할 것이 된다.
    마크다운 합본은 **구조만** 맞추고 리더는 조판에서 붙인다.

    목록 기호(`- `)도 쓰지 않는다 — 졸업생 논문의 차례는 평문이다.
    """
    out = []
    for ln in text.split("\n"):
        m = re.match(r"^(#{1,2}) (.*)", ln)
        if not m:
            continue
        title = m.group(2).replace("`", "")
        if title.startswith("차 례"):
            continue
        if len(m.group(1)) == 2:
            out.append("    " + title)
            continue
        if re.match(r"^[ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩ]\.", title):   # 장 앞은 두 줄 띄운다
            out += ["", ""]
        out.append(title)
    return "\n".join(out)


def number_tables(text):
    """표 번호와 캡션 위치 (2026-10-12 학교 양식으로 개정).

    **전체 일련번호**(`[표 1]`~)이고 **캡션은 표 아래**다 — 졸업생 논문(2026-08)이 그렇다.
    2026-10-02 판은 장별 번호(`표 4-2`)에 캡션이 표 **위**였는데, 둘 다 양식과 달랐다.

    장별 초안은 여전히 `**표 [키].** 제목`을 표 **앞**에 적는다(쓰기 편한 자리다). 이 함수가
    캡션을 떼어 **뒤따르는 표 블록 아래로 옮긴다.** 본문의 `[표:키]`는 `[표 N]`으로 바꾼다.
    """
    lines = text.split("\n")
    out, numbers, items = [], {}, []
    k, i = 0, 0
    while i < len(lines):
        m = re.match(r"^\*\*표 \[([\w-]+)\]\.\*\* (.*)$", lines[i])
        if not m:
            out.append(lines[i])
            i += 1
            continue
        key, title = m.group(1), m.group(2)
        if key in numbers:
            raise SystemExit(f"표 키 중복: {key}")
        k += 1
        numbers[key] = str(k)
        items.append(f"표 {k}. {title.replace('`', '')}")
        i += 1
        blanks = []
        while i < len(lines) and not lines[i].strip():
            blanks.append(lines[i])
            i += 1
        tbl = []
        while i < len(lines) and lines[i].lstrip().startswith("|"):
            tbl.append(lines[i])
            i += 1
        if not tbl:
            raise SystemExit(f"표 {key}의 캡션 뒤에 표가 없다 — 캡션은 표 바로 앞에 둔다")
        # 2026-10-27 학교 작성 방법(「표와 그림의 제목은 상단에」, 표기 `<표 1>`): 캡션을 표 위에 둔다
        out.append(f"**<표 {k}>** {title}")
        out.append("")
        out.extend(tbl)
    text = "\n".join(out)

    def ref(m):
        if m.group(1) not in numbers:
            raise SystemExit(f"없는 표를 가리킨다: [표:{m.group(1)}]")
        return f"<표 {numbers[m.group(1)]}>"
    text = re.sub(r"\[표:([\w-]+)\]", ref, text)
    return text, "\n".join(items)


def figure_list(text):
    """그림 목차 — 캡션 첫 문장을 제목으로 쓴다 (2026-10-02)."""
    items = []
    # 캡션은 `**[그림 N]** …` (학교 양식). `\d+`이므로 번호가 10을 넘어도 빠지지 않는다
    for m in re.finditer(r"^\*\*<그림 (\d+)>\*\* (.*)$", text, flags=re.M):
        first = re.split(r"(?<=\.)\s", m.group(2), maxsplit=1)[0].rstrip(".")
        items.append(f"그림 {m.group(1)}. {first.replace('**', '').replace('`', '')}")
    return "\n".join(items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--out", default="thesis_full_draft.md")
    args = ap.parse_args()

    abstract = body_of("thesis_abstract_draft.md")
    # 2026-10-30: 국문 초록은 싣지 않는다 (사용자 결정 — 학교 지침의 기재 순서에는 외국문 요약만 있다). 원고는 남겨 둔다
    en = abstract[abstract.index("## Abstract"):].replace("## Abstract", "# Abstract")

    parts, dropped = [], 0
    for f in CHAPTERS:
        b, d = drop_correction_quotes(body_of(f))
        b = re.sub(r"\n+-{3,}\s*$", "", b.rstrip())   # 2026-10-30: 장 끝 「---」가 장 사이 구분선과 겹쳐 두 번 나오지 않게
        dropped += d
        parts.append(cite_chapter(b))
    main_text = "\n\n---\n\n".join(parts)

    # 인용 번호: 처음 나오는 순서
    order = []
    for m in re.finditer(r"«R(\d+)»", main_text):
        n = int(m.group(1))
        if n not in order:
            order.append(n)
    new_no = {old: i + 1 for i, old in enumerate(order)}
    main_text = re.sub(r"«R(\d+)»", lambda m: f"[{new_no[int(m.group(1))]}]", main_text)
    # 2026-10-28: 굵게 끝에 붙은 인용 번호는 굵게 밖으로 — `**NuScenes-QA[3]**는`은 닫는 `**` 앞이 `]`라
    # 마크다운에서 굵게가 닫히지 않고 별표가 글자로 남는다. `**NuScenes-QA**[3]는`이면 정상이다
    main_text = re.sub(r"\*\*([^*\n]+?)((?:\[\d+(?:[,–-]\s*\d+)*\])+)\*\*", r"**\1**\2", main_text)
    # 2026-11-16 (지도교수 피드백 3): 인용 번호 바로 뒤의 괄호는 마크다운 링크 `[13](GPU)`가 되어 대괄호가 사라지고
    # 「Orin Nano13」으로 보인다. 괄호 설명을 번호 앞으로 옮긴다 — `Orin Nano(GPU)[13]`
    main_text = re.sub(r"((?:\[\d+(?:[,–-]\s*\d+)*\])+)(\((?:[^()]|\([^()]*\))*\))", r"\2\1", main_text)
    if re.search(r"\[\d+(?:[,–-]\s*\d+)*\]\(", main_text):
        raise SystemExit("인용 번호 뒤에 괄호가 붙어 마크다운 링크가 된다 — 괄호를 번호 앞으로 옮긴다")
    # 2026-11-23: 닫는 `**` 앞이 문장부호이고 뒤에 조사가 붙으면(「…RR)**이다」) CommonMark에서 굵게가 닫히지 않아 `**`가 글자로 보인다.
    # 미리보기(VS Code)와 같은 markdown-it으로 렌더링해 남은 `**`를 찾는다 — markdown-it이 없으면(CI) 건너뛴다
    try:
        from markdown_it import MarkdownIt
        _h = re.sub(r"<code>.*?</code>", "", MarkdownIt("commonmark").enable("table").render(main_text), flags=re.S)
        _left = [re.sub(r"<[^>]+>", "", _h[max(0, m.start() - 40):m.start() + 20]).replace("\n", " ") for m in re.finditer(r"\*\*", _h)]
        if _left:
            raise SystemExit("굵게가 닫히지 않아 `**`가 글자로 남는다 — 굵게를 용어에만 씌우고 괄호·조사는 밖으로: " + " | ".join(_left[:5]))
    except ImportError:
        pass

    refs = parse_references()
    uncited = sorted(set(refs) - set(order))
    # `[N] 저자, "제목," 출처, 년.` — 졸업생 논문(2026-08)의 표기 (2026-10-12)
    bib = "\n".join(f"[{new_no[o]}] {refs[o]}" for o in order)

    main_text = insert_figures(main_text, parse_captions())
    main_text, table_items = number_tables(main_text)
    main_text = style_chapters(main_text)      # 장절 번호와 본문 참조를 함께 바꾼다
    main_text = fix_particles(main_text)       # 번호로 바뀐 표·그림 참조 뒤의 조사를 번호에 맞춘다

    today = dt.date.today().isoformat()
    head = (f"<!-- 자동 생성: scripts/build_thesis.py ({today}). 직접 고치지 말 것 — 장별 초안을 고치고 다시 생성한다. -->\n\n"
            "# 비전-언어 모델과 확산 모델의 저정밀 배포를 위한 오버플로 진단 및 잔차 재조정\n\n"
            "*Overflow Diagnosis and Residual Rescaling for Low-Precision Deployment of Vision-Language and Diffusion Models*\n\n"
            f"석사학위논문 초안 · 합본 생성 {today} · 학교 양식 적용 전\n\n---\n\n")
    # 구성 순서 (2026-10-12 학교 양식) — 졸업생 논문(2026-08):
    #   표지 → 속표지 → 차례 → Abstract → 표 차례 → 그림 차례 → 본문 → 참고 문헌 → 부록 (감사의 글은 2026-10-28부터 제외)
    # **국문 초록은 남긴다 (사용자 결정)** — 졸업생 논문에는 없으나 빼야 할 이유도 없다.
    # 한국 논문 관행대로 Abstract 앞에 둔다. 표지·속표지·쪽 번호는 조판 단계(한글)에서 붙인다.
    # 2026-10-28: 감사의 글은 싣지 않는다 (사용자 결정). 원고 thesis_acknowledgment_draft.md는 남겨 둔다
    # 부록 (2026-10-22) — 본문을 결과 중심으로 고치며 옮긴 측정 환경·빌드 조건. 참고 문헌 뒤·감사의 글 앞
    appx = drop_correction_quotes(body_of("thesis_appendix_draft.md"))[0]
    appx = re.sub(r"^<!--.*?-->\s*", "", appx, flags=re.S)
    # 2026-10-26: 5장 해체로 부록 C가 본문 절(「6.2절」 등)을 가리킨다 — 부록에도 장절 양식을 입힌다.
    # 부록 표는 본문 일련에 넣지 않고 `**[부록 표 N]**`으로 직접 적는다(number_tables는 본문만 센다)
    appx = style_chapters(appx)
    # 부록 표도 표 차례에 싣는다(2026-10-26) — 본문 일련 뒤에 「부록 표 N.」으로 잇는다
    appx_tables = [f"부록 표 {m.group(1)}. {m.group(2).replace('`', '')}"
                   for m in re.finditer(r"^\*\*<부록 표 (\d+)>\*\* (.*)$", appx, flags=re.M)]
    if [int(t.split()[2].rstrip('.')) for t in appx_tables] != list(range(1, len(appx_tables) + 1)):
        raise SystemExit(f"부록 표 번호가 1부터 이어지지 않는다: {appx_tables}")
    table_items = "\n".join([table_items] + appx_tables)
    body = (f"{en}\n\n---\n\n{main_text}"
            f"\n\n---\n\n# 참고 문헌\n\n{bib}\n\n---\n\n{appx}\n")
    toc_items, figure_items = toc(body), figure_list(main_text)
    # 표·그림 차례는 별도 쪽이라 본문 제목 훑기에 잡히지 않는다 — 차례에 손으로 끼운다
    toc_lines = toc_items.split("\n")
    for idx, ln in enumerate(toc_lines):
        if ln.strip() == "Abstract":
            toc_lines[idx + 1:idx + 1] = ["표 차례", "그림 차례"]
            break
    else:
        raise SystemExit("차례에 Abstract 항목이 없다 — 초록 제목을 확인한다")
    toc_items = "\n".join(toc_lines)
    # 2026-10-27: 차례 항목은 빈 줄 없이 이어져 마크다운 미리보기에서 한 문단으로 합쳐진다 —
    # 다음 줄도 항목이면 줄 끝에 강제 줄바꿈(공백 두 칸)을 붙인다. 빈 줄을 넣으면 네 칸 들여쓰기가 코드 블록이 된다
    def hard_breaks(items):
        ls = items.split("\n")
        return "\n".join(ln + "  " if ln.strip() and i + 1 < len(ls) and ls[i + 1].strip() else ln
                         for i, ln in enumerate(ls))
    # 절 제목의 네 칸 들여쓰기는 문단 안에서 지워진다 — 줄바꿈 없는 공백(U+00A0)으로 바꿔 미리보기에서도 들여 보이게 한다
    toc_shown = re.sub(r"^    ", "\u00a0" * 4, toc_items, flags=re.M)
    front = (f"# 차 례\n\n{hard_breaks(toc_shown)}\n\n---\n\n{en}"
             f"\n\n---\n\n# 표 차례\n\n{hard_breaks(table_items)}\n\n---\n\n# 그림 차례\n\n{hard_breaks(figure_items)}")
    lists = front
    out = (head + front + "\n\n---\n\n" + main_text
           + f"\n\n---\n\n# 참고 문헌\n\n{bib}\n\n---\n\n{appx}\n")
    # 목차만 따로 (2026-10-02). 합본과 같은 실행에서 쓰므로 항상 맞는다
    toc_doc = head.replace("석사학위논문 초안 · 합본 생성", "석사학위논문 목차 · 합본 생성") + lists + "\n"

    # 원고 집계 (2026-10-02). **사람이 grep으로 세지 않는다** — `**표 3-3에서 주장하는…**` 같은
    # 문단 제목이 표 제목 패턴에 걸리고, `## 그림 목차`·`## 표 목차`가 본문 절로 세어진다.
    # 둘 다 실제로 틀렸다(표 41·절 59로 보고했으나 40·57이었다). 아래는 목차를 만든 바로 그
    # 자료에서 세므로 정의상 어긋날 수 없고, 어긋나면 그것이 결함이라 아래 검증이 멈춘다.
    # 차례의 절은 **네 칸 들여쓰기**다(2026-10-12 양식). 2026-10-02 판은 `  - `였고,
    # 양식을 바꾸면서 이 집계가 0을 내도 아무도 막지 않았다 — 그래서 아래에 대조를 넣었다.
    n_sec = sum(1 for l in toc_items.split("\n") if l.startswith("    ") and l.strip())
    n_tab = len([l for l in table_items.split("\n") if l.strip()])
    n_fig = len([l for l in figure_items.split("\n") if l.strip()])

    # 번호를 손으로 적은 표가 섞이면 본문과 목차가 어긋난다 — 번호 매김 뒤 패턴 수로 잡는다
    # 절 참조가 실재하는 절을 가리키는가 (2026-10-12). 절을 합치면서 참조 57건을 다시
    # 매겼는데, `thesis_figures.md`·초록·참고문헌을 **치환 대상에서 빠뜨려** 그림 캡션이
    # 사라진 절(`Ⅳ장 8절`)을 가리키고 있었다. 수동 확인으로 겨우 잡았으므로 여기 건다.
    chap_secs, cur = {}, None
    for ln in main_text.split("\n"):
        m = re.match(r"^# ([ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩ])\. ", ln)
        if m:
            cur = m.group(1)
            chap_secs[cur] = 0
        elif cur and re.match(r"^## \d+\.", ln):
            chap_secs[cur] += 1
    bad = sorted({(c, n) for c, n in re.findall(r"([ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩ])장 (\d+)절", main_text + "\n" + appx)
                  if int(n) > chap_secs.get(c, 0)})
    if bad:
        raise SystemExit("없는 절을 가리키는 참조: "
                         + ", ".join(f"{c}장 {n}절" for c, n in bad)
                         + f" — 장별 절 수는 {chap_secs}")

    # 2026-10-24: 부록 A·B도 `##` 절이라 차례에 나온다 — 본문 쪽 집계에도 부록을 넣는다
    n_body_sec = len(re.findall(r"^## ", main_text + "\n" + appx, flags=re.M))
    if n_body_sec != n_sec:
        raise SystemExit(f"절 수 불일치: 본문 {n_body_sec} ≠ 차례 {n_sec} — "
                         "차례의 들여쓰기 규칙과 집계가 어긋났는지 본다")

    # 2026-10-26: 표 차례에 부록 표도 싣는다 — 본문 쪽 집계에 `**[부록 표 N]**`을 더한다
    n_body_tab = len(re.findall(r"^\*\*<(?:부록 )?표 \d+>\*\*", main_text + "\n" + appx, flags=re.M))
    if n_body_tab != n_tab:
        raise SystemExit(f"표 수 불일치: 본문 {n_body_tab} ≠ 목차 {n_tab} — "
                         "`**<표 N>**`를 직접 쓴 표가 있는지 본다 (키 형식 `**표 [키].**`를 쓸 것)")
    if n_fig != len(FIGURES):
        raise SystemExit(f"그림 수 불일치: 캡션 {n_fig} ≠ 삽입 설정 {len(FIGURES)} — "
                         "thesis_figures.md의 캡션과 FIGURES 목록 둘 다 본다")

    n_cite = len(re.findall(r"\[\d+\]", main_text))
    print(f"장 {len(chap_secs)}개(초안 파일 {len(CHAPTERS)}개) · 정정 블록 {dropped}개 제거 · 인용 표지 {n_cite}개 · 인용 문헌 {len(order)}개")
    print(f"절 {n_sec}개 · 표 {n_tab}개 · 그림 {n_fig}개 — 본문·목차 대조 통과")
    print(f"그림 {len(FIGURES)}개 · 번호 대응(옛→새): " + ", ".join(f"{o}→{new_no[o]}" for o in order))
    if uncited:
        print(f"⚠ 인용되지 않은 참고문헌(옛 번호): {uncited}")
    if not args.check:
        (ROOT / args.out).write_text(out)
        print(f"→ {args.out} ({out.count(chr(10)) + 1}줄)")
        toc_path = Path(args.out).with_name("thesis_toc.md")
        (ROOT / toc_path).write_text(toc_doc)
        print(f"→ {toc_path} ({toc_doc.count(chr(10)) + 1}줄)")


if __name__ == "__main__":
    main()
