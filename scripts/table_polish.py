"""원고 표 → 표 이미지의 표기 다듬기 (2026-12-02, 사용자 「테이블에 숫자만 / Bold로 우리 방법 / 수치는 영어로 / 논문용 폰트」 → 「권장안대로 반영」).

원고의 마크다운 표(합본)는 그대로 두고, 표 이미지를 만들 때만 바꾼다. 값은 원고 칸에서 그대로 가져오므로 수치가 어긋나지 않는다.
  - 결과 표(5~15): 칸에는 숫자만 — 단위(dB·ms·MiB)는 머리글로, 「기준」→ref., 「없음」→0, 원문 보고값은 † 주석.
  - 머리글·행 이름·수량은 영어로, 캡션과 주석은 한국어로 둔다.
  - 본 논문 방법(RR)은 굵게: 이미 굵은 RR 행에 더해 표 1·8·10의 RR 열, 표 15의 2× 값.
  - 설명 표(1~4): 문장은 한국어로 두고 모델 이름·수량만 영어로.
polish(num, rows) → (rows, notes, bold_cols)
"""
import re

# ── 머리글 (결과 표) ─────────────────────────────────────────────────────────────
HEAD = {
    "상실": "Loss", "상대 오차 중앙 (최대)": "Rel. err. median (max)", "PSNR 중앙 (최소)": "PSNR median (min), dB",
    "최종 잠재 상대 오차 중앙 (최대)": "Final-latent rel. err. median (max)", "코사인 최소 / 중앙": "Cosine min / median",
    "지연 p50 / p95": "Latency p50 / p95, ms", "가중치": "Weights, MiB", "메모리 정점": "Peak memory, MiB",
    "fp32 엔진 대비 코사인 최소 / 중앙": "Cosine vs. fp32 engine, min / median",
    "fp32 엔진 대비 코사인 중앙 (최소)": "Cosine vs. fp32 engine, median (min)", "코사인 중앙 (최소)": "Cosine median (min)",
    "원본 fp32 출력 대비 PSNR": "PSNR vs. original fp32, dB",
    "디코더": "Decoder", "구성": "Configuration", "형식": "Format", "엔진": "Engine",
    "모델 · 비전 토큰": "Model, vision tokens", "최댓값 M": "Max. M", "c": "c",
    "무교정 fp16 상실": "Loss, fp16 (uncorr.)", "무교정 fp16(승격 없음) 상실": "Loss, fp16 (uncorr., no promo.)",
    "공식 구현(fp32 승격) 상실": "Loss, official (fp32 promo.)", "RR fp16 상실": "Loss, fp16 + RR",   # 2026-12-09 「경로 (i)·(ii)」 이름을 뜻으로
    "bf16 상대 오차 중앙 (최대)": "bf16 rel. err. median (max)", "bf16 코사인 최소": "bf16 cosine min",
    "RR 상실": "RR loss", "RR 상대 오차 중앙 (최대)": "RR rel. err. median (max)", "RR 코사인 최소": "RR cosine min",
    "대상": "Target", "출발점": "Start ops", "영역 연산": "Region ops", "기록 층 / eps / 출력부": "Writers / eps / exits",
    "평가 입력": "n", "fp32 코사인 최소": "fp32 cosine min", "교정 후 fp16 상실": "fp16 loss after RR",
    "후보 집합 최댓값 ÷ M": "Candidate max ÷ M", "후보 집합 500개 중 M 초과": "Candidates > M (of 500)",
    "대상 (평가 입력)": "Target (n), metric", "c (1배 · 2배 · 4배)": "c (1× · 2× · 4×)",
    "상실 (세 c 모두)": "Loss (all three c)", "차이 (1배 · 2배 · 4배)": "Difference (1× · 2× · 4×)",
}
# 단위를 머리글로 옮긴 열 — 칸의 단위는 지운다
UNIT_STRIP = {   # 2026-12-10 단위는 쉼표 뒤로(괄호는 최악값·설명에만)
              "PSNR median (min), dB": " dB", "Latency p50 / p95, ms": " ms", "Weights, MiB": " MiB",
              "Peak memory, MiB": " MiB", "PSNR vs. original fp32, dB": " dB", "Difference (1× · 2× · 4×)": " dB"}

# ── 행 이름·칸 (순서대로 적용) ───────────────────────────────────────────────────
LABEL = [
    ("원본 VAE ", "Original VAE "), ("fp16 무교정", "fp16 (uncorrected)"),
    ("fp16, 클리핑 끔", "fp16, clipping off"), (" 기본(±65,504 클리핑)", " default (±65,504 clipping)"),
    (" 공개 설정 (잔차 fp32)", " public config. (fp32 residual)"), ("(인코더·디코더, ", "(encoder–decoder, "),
    (" 비전 인코더", " vision encoder"), ("인코더·디코더", "encoder–decoder"), (" 디코더", " decoder"), (" 인코더", " encoder"),
    (" 트랜스포머", " transformer"), (" 토큰", " tokens"), ("(생성 잠재 149개)", "(generated latents, 149)"),
    ("(생성 잠재)", "(generated latents)"), ("(COCO 5,000장)", "(COCO, 5,000)"), ("(799장)", "(799)"), ("(149개)", "(149)"),
]
COUNT = re.compile(r"(\d[\d,]*)(장|개|회)\b")


def _label(s):
    for a, b in LABEL:
        s = s.replace(a, b)
    s = COUNT.sub(r"\1", s)
    return s.replace(" · ", ", ") if not re.search(r"[가-힣]", s) else s   # 영어 이름 안의 가운뎃점은 쉼표로


def _bold(s):
    return s if (not s or s.startswith("**") or s in ("—",)) else f"**{s}**"


ARROW = re.compile(r"\s*([↑↓])$")


def polish(num, rows):
    """머리글 끝의 지표 방향 화살표(↑ 높을수록, ↓ 낮을수록 좋음; 2026-12-09)를 떼어 두고 다듬은 뒤 같은 열에 다시 붙인다."""
    rows = [list(r) for r in rows]
    arrows = [ARROW.search(h.replace("**", "")) for h in rows[0]]
    rows[0] = [ARROW.sub("", h) for h in rows[0]]
    out, notes, bold_cols = _polish(num, rows)
    if any(arrows):
        assert len(out[0]) == len(arrows), num        # 화살표가 있는 표는 열 수가 그대로여야 한다
        out[0] = [h + " " + a.group(1) if a else h for h, a in zip(out[0], arrows)]
    return out, notes, bold_cols


def _polish(num, rows):
    rows = [list(r) for r in rows]
    notes, bold_cols = [], set()
    head = rows[0]

    if num == 1:                                   # 처방 비교 — 본 논문 열을 굵게
        bold_cols.add(len(head) - 1)
        return rows, notes, bold_cols
    if num == 2:                                   # 변경하는 층 — 모델 이름만 영어로
        for r in rows[1:]:
            r[0] = _label(r[0])
        return rows, notes, bold_cols
    if num == 3:                                   # 대상 모델
        for r in rows[1:]:
            r[:] = [c.replace("(공식)", "(official)").replace("(원본)", "(original)").replace("fp16 무교정", "fp16 (uncorr.)")
                    .replace("트랜스포머(transformer)", "transformer") for c in r]
        return rows, notes, bold_cols
    if num == 4:                                   # 데이터 — 수량·분할 이름을 영어로
        rep = [("검증 전방 카메라", "val CAM_FRONT"), ("학습 전방 카메라", "train CAM_FRONT"),
               ("검증 장면 설명", "val scene descriptions"), ("학습 장면 설명", "train scene descriptions"),
               ("(재구성)", "(reconstruction)"), ("(생성 잠재)", "(generated latents)")]
        for r in rows[1:]:
            out = []
            for k, c in enumerate(r):
                for a, b in rep:
                    c = c.replace(a, b)
                if k:                                  # 수량은 단위와 함께 괄호로(2026-12-09: 「(799)」만으로는 무엇의 수인지 몰랐다 — 장 = 이미지, 개 = 장면 설명)
                    c = re.sub(r" (\d[\d,]*)(장|개)$", r" (\1\2)", c)
                else:                                  # 첫 열(모델 이름, 「Gemma 4」)은 그대로
                    c = COUNT.sub(r"\1", c)   # 2026-12-09 수는 괄호로 — 「val2017, 5,000」의 쉼표가 천 단위 쉼표와 섞이던 문제
                out.append(c)
            r[:] = out
        return rows, notes, bold_cols

    # ── 결과 표(5~15) ──
    new_head = [HEAD.get(h.replace("**", ""), h) for h in head]
    # 인용 번호가 붙은 머리글(LPIPS[12] 등)은 그대로
    rows[0] = new_head
    strip = {k: UNIT_STRIP[h] for k, h in enumerate(new_head) if h in UNIT_STRIP}
    for r in rows[1:]:
        for k, c in enumerate(r):
            b = c.startswith("**") and c.endswith("**")
            v = c[2:-2] if b else c
            if k in strip:
                v = v.replace(strip[k], "")
            v = {"기준": "ref.", "없음": "0"}.get(v, v)
            v = re.sub(r" ?\(원문 ([\d.]+)\)", r"¶(\1†)", v)   # 원문 보고값은 칸 안 둘째 줄에(본문 폭 13.3cm)
            v = _label(v) if k == 0 else COUNT.sub(r"\1", v)
            r[k] = f"**{v}**" if b else v

    if num == 6:
        notes.append("† 원문(SDXL-VAE-FP16-Fix 토론 #7) 보고값.")
        rows[-1][0] = rows[-1][0].replace("(encoder–decoder, ", "(")   # 본문 폭 13.3cm — 인코더·디코더는 표 제목(재구성)과 본문이 밝힌다(2026-12-09 주석에서도 뺌)
    if num == 8:
        bold_cols.add(len(head) - 1)
    if num == 10:
        bold_cols |= {4, 5, 6}
    if num == 13:                                  # 평가 입력 → 수만, 기록 층 칸의 글자 → 숫자와 주석
        for r in rows[1:]:
            r[0] = r[0].replace(" vision encoder", "")   # 첫 열을 한 줄로(표 폭 안에) — 대상은 제목과 본문이 밝힌다
            r[4] = re.sub(r"^\D*?([\d,]+)\D*$", r"\1", r[4].replace("val2017", "").replace("COCO", ""))
            r[3] = (r[3].replace("(+편향만 1)", "(+1)").replace("없음", "0")
                    .replace("매개변수 57", "57*").replace("표준화 배율", "1*"))
        notes.append("+1: 편향만 c배 하는 층. * Gemma 4: 기록 층은 c배 하는 매개변수 수, 출력부는 표준화 배율.")
    if num == 15:                                  # 지표 열 → 행 이름, 본 논문의 2× 값 굵게
        metric = {"상대 오차 중앙 ↓": "", "PSNR 평균 ↑": "PSNR mean, dB ↑",      # 대부분 상대 오차 중앙 — 다른 지표만 행 이름에
                  "최종 잠재 상대 오차 중앙 ↓": "final-latent rel. err. ↓"}
        out = [["Target (n)"] + rows[0][2:]]
        notes.append("차이는 상대 오차 중앙(↓)이다(행 이름에 지표를 적은 행 제외).")
        for r in rows[1:]:
            m = metric.get(r[1], r[1])
            lab = f"{r[0]}, {m}" if m else r[0]
            def mid(s):
                p = s.split(" · ")
                if len(p) == 3:
                    p[1] = f"**{p[1]}**"
                return " · ".join(p)
            out.append([lab, mid(r[2]), r[3], mid(r[4])])
        rows = out
    return rows, notes, bold_cols
