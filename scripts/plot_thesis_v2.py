"""원고 전면 수정(#11) 그림 — 결과 파일에서 다시 만든다. 2026-11-09.

  저장 이름은 원고 합본의 <그림 N>에 맞춘 figures/fig_NN.png (png만, 2026-12-01) — 대응은 FIGNUM.
  fig_05(그림 5-1, SDXL 복호 예)는 여기서 그리지 않는다: scripts/cmp_sdxl_view.py 결과(env8/sdxl_gen_view.png)를 복사.

그림 속 글자는 영문, 캡션은 국문(thesis_figures.md).

    python scripts/plot_thesis_v2.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
C = ROOT / "eval_results/cmp"
OUT = ROOT / "figures"
COL = {"fp16": "#c0392b", "bf16": "#8e959b", "prior": "#e08e2b", "R": "#1f5fa8", "fp32": "#2f2f2f"}
FIGW = 13.0 / 2.54          # 2026-12-02 사용자 「그림 크기도 통일」: 본문 폭 13.3cm(같은 학교 졸업생 논문 A4)로 그린다
FIG_PX = round(13.0 / 2.54 * 300)   # 1535px (2026-12-03 사용자 「표, 그림 figure 너비는 130mm」, 이전 13.3cm·1571px) — 저장 뒤 이 폭의 캔버스에 맞춘다(표와 같다)
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})
J = lambda f: json.load(open(C / f))


# 2026-12-01 사용자: 그림은 png만, 이름은 원고 번호(<그림 N>)로 fig_NN — 함수 이름(옛 파일 이름) → 번호
# 2026-12-01 그림 5(영역 탐색 모식도) 원고에서 생략 → 2026-12-03 사용자 「3장 4절 slide_region_search 포함」: 다시 그림 5(3.4절), 뒤 그림은 6~11
FIGNUM = {"fig_teaser": 1, "fig_flow": 2, "fig_resid_schematic": 3, "fig_block_profile": 4, "fig_region": 5, "fig_sdxl_gen_view": 6, "fig_flux_qual": 7, "fig_calib_c": 8, "fig_qwen_qual": 9, "fig_fidelity": 10, "fig_deploy": 11}


def save(fig, name):
    name = f"fig_{FIGNUM[name]:02d}" if name in FIGNUM else name   # 원고 번호가 없는 그림(발표 전용)은 이름 그대로
    out = OUT / f"{name}.png"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    fit_width(out)
    print("저장", out)


def fit_width(png):
    """2026-12-02: 모든 그림을 본문 폭 FIG_PX(2026-12-03부터 1535px = 13.0cm, 300 dpi) 캔버스에 둔다 — 붙여 넣어 100%면 글자 크기가 그림끼리 같다.
    여백을 자른 그림이 더 넓으면 배치를 고쳐야 한다(축소하면 글자가 작아지므로 하지 않는다)."""
    from PIL import Image as _I
    im = _I.open(png).convert("RGB")
    if im.size[0] > FIG_PX:                    # 흰 여백(pad_inches) 때문일 수 있다 — 내용 상자로 먼저 자른다
        from PIL import ImageChops as _C
        box = _C.difference(im, _I.new("RGB", im.size, "white")).getbbox()
        if box and box[2] - box[0] <= FIG_PX:
            im = im.crop((box[0], 0, box[2], im.size[1]))
    if im.size[0] > FIG_PX:
        print(f"  ⚠ {png.name} 폭 {im.size[0]}px > {FIG_PX}px — 배치를 좁힐 것")
    else:
        bg = _I.new("RGB", (FIG_PX, im.size[1]), "white"); bg.paste(im, ((FIG_PX - im.size[0]) // 2, 0)); im = bg
    im.save(png, dpi=(300, 300))


def sdxl_view():
    """그림 5-1(fig_06): cmp_sdxl_view.py가 만든 생성 이미지 격자(env8/sdxl_gen_view.png, 8열 × 4행, 칸 256px)에
    2026-12-09 사용자 「그림 6 왼쪽에 fp32, fp16, fp16-fix, 잔차 재조정 표시」로 행 이름을 붙인다."""
    from PIL import Image as _I
    import numpy as _np
    im = _np.asarray(_I.open(C / "env8/sdxl_gen_view.png").convert("RGB"))
    L = 0.16                                                             # 왼쪽 행 이름 폭(그림 폭 비율)
    fig = plt.figure(figsize=(FIGW, FIGW * (1 - L) * im.shape[0] / im.shape[1]))
    ax = fig.add_axes([L, 0, 1 - L, 1]); ax.imshow(im, interpolation="lanczos")
    ax.set_xticks([]); ax.set_yticks([128 + 256 * i for i in range(4)])
    ax.set_yticklabels(["original fp32", "original fp16", "FP16-Fix fp16", "fp16 + RR"], fontsize=7)
    for t, c in zip(ax.get_yticklabels(), ["#2f2f2f", COL["fp16"], COL["prior"], COL["R"]]):
        t.set_color(c); t.set_fontweight("bold")
    ax.tick_params(length=0, pad=3)
    for sp in ax.spines.values(): sp.set_visible(False)
    save(fig, "fig_sdxl_gen_view")


def schematic():
    """그림 3-1: 잔차 재조정 구조 (2026-12-02 본문 폭 13.3cm: 그림 폭 전체, 상자 글자 7pt, 상자 폭 재배치)."""
    fig, ax = plt.subplots(figsize=(FIGW, 2.35))
    ax.set_xlim(0, 100); ax.set_ylim(-1, 40); ax.axis("off")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    y = 27
    ax.annotate("", xy=(96, y), xytext=(2, y), arrowprops=dict(arrowstyle="-", lw=2.0, color=COL["R"]))
    ax.text(49, y + 8, "residual stream  h → c·h     (diagnosis max:  M·c ≤ 32,752)", ha="center", color=COL["R"], fontsize=8, fontweight="bold")
    def box(x, w, t, col, yb=9, h=8, ls="-", tc="black"):
        ax.add_patch(FancyBboxPatch((x, yb), w, h, boxstyle="round,pad=0.4", fc="white", ec=col, lw=1.2, ls=ls))
        ax.text(x + w / 2, yb + h / 2, t, ha="center", va="center", fontsize=7, color=tc)
    arr = lambda a, b, c="#555", lw=1: ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, color=c, lw=lw))
    box(0.6, 13, "entry ×c\n(embedding)", COL["R"])
    arr((7.1, 17.6), (7.1, y - 0.4), COL["R"], 1.1)                              # 입력부가 흐름을 시작
    for x0 in (16.5, 50):                                                      # 블록: 입력 정규화 → f → 기록 층 → 더하기
        box(x0, 9, "norm\neps ×c²", "#555"); box(x0 + 11.5, 8, "block\nf(·)", "#b3b3b3", ls="--", tc="#666"); box(x0 + 22, 9, "writer\n×c", COL["R"])   # 점선 = 편집하지 않음
        ax.plot([x0 + 4.5], [y], "o", ms=3, color="#555")
        arr((x0 + 4.5, y - 0.3), (x0 + 4.5, 17.6))
        arr((x0 + 9.6, 13), (x0 + 11.0, 13)); arr((x0 + 20.1, 13), (x0 + 21.5, 13))
        arr((x0 + 26.5, 17.6), (x0 + 26.5, y - 0.4), COL["R"], 1.1)
        ax.text(x0 + 27.6, y + 0.9, "+", color=COL["R"], fontsize=8, ha="left", va="bottom")
    box(84, 12, "exit ×1/c", "#2f2f2f")
    arr((90, y), (90, 17.6), "#2f2f2f", 1.1)
    ax.text(90, 6.4, "(a non-norm layer\nreading the stream)", ha="center", va="top", fontsize=7, color="#555")
    ax.text(40, 3.6, "norm(c·h) with eps·c² = norm(h)  ⇒  fp32 output unchanged", ha="center", fontsize=7, color="#333")
    ax.text(40, 0.2, "only the magnitude of the residual stream shrinks by c", ha="center", fontsize=7, color="#333")
    save(fig, "fig_resid_schematic")


def calib_c():
    """그림 5-2: 측정용 최댓값 M과 c (2026-11-10)."""
    rows = [("Qwen2.5-\nVL-3B", J("env4/dlm_gen_qwen.json.calib.json")["max_worst"], J("dlm_diag_qwen.json")["diagnosis_bf16"]["max_worst"],
             J("env4/dlm_gen_qwen.json.calib.json")["c"])]
    for m, mm in (("26B-A4B", "Gemma 4 26B-A4B"), ("31B", "Gemma 4 31B")):
        for t in (280, 1120):
            cal = J(f"calib100_gemma_{m}_{t}.json")
            rows.append((f"Gemma 4\n{m}\n{t} tok.", cal["max_worst"], J(f"dlm_diag_gemma_{m}_{t}.json")["diagnosis_bf16"]["max_worst"], cal["c"]))
    sc = J("env8/sdxl_calib.json"); rows.append(("SDXL VAE\ndecoder", sc["max_worst"], J("env8/sdxl_gen_cmp.json")["diag_orig"]["max_worst"], sc["c"]))   # 개정 44: 운전 장면 프롬프트
    fc = J("env8/flux_calib.json")["diagnosis_bf16"]; rows.append(("FLUX.1-\nschnell", fc["max_worst"], fc["max_worst"], J("env8/flux_rev35.json")["c"]))
    fig, ax = plt.subplots(figsize=(FIGW, 2.3))                           # 2026-11-10 사용자 「평가 최댓값 생략, 그림은 안 1」: 측정용 M과 c만
    x = range(len(rows))
    ax.bar(list(x), [r[1] for r in rows], 0.55, color="#4a4f55", label="max $M$ (100 diagnosis inputs)")
    for i, r in enumerate(rows):
        ax.text(i, r[1] * 1.15, f"$c$ = 1/{round(1 / r[3])}", ha="center", va="bottom", fontsize=7)
    ax.axhline(65504, color=COL["fp16"], lw=1, ls="--", label="fp16 limit 65,504"); ax.axhline(32752, color="#333", lw=0.9, label="target 32,752")
    ax.set_yscale("log"); ax.set_ylim(2e4, 5e6)
    ax.set_xticks(list(x)); ax.set_xticklabels([r[0] for r in rows], fontsize=7)   # 2026-12-02 두 줄 이름(기울임 없음)
    ax.set_ylabel("max |activation| (bf16)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=3, frameon=False, fontsize=7)
    save(fig, "fig_calib_c")


def fidelity():
    q, f = J("env4/dlm_fid_qwen.json"), J("env8/flux_rev35.json")      # Qwen 개정 40, FLUX 개정 44(운전 장면 149, 같은 실행)
    b = J("env8/sdxl_gen_bf16.json")                                   # 개정 44: SDXL 원본 bf16·FP16-Fix·RR 같은 실행(149)
    groups = [("SDXL VAE\ndecoder\n(149)", [("bf16", b["orig_bf16"]["rel_err"]["median"], "bf16"), ("FP16-Fix", b["fix_fp16"]["rel_err"]["median"], "prior"), ("RR", b["resid_fp16"]["rel_err"]["median"], "R")]),
              ("FLUX.1-\nschnell\n(149)", [("bf16", f["bf16"]["rel_err_vs_fp32"]["median"], "bf16"),
                                                 ("Draw Things", f["b2_drawthings_engine"]["rel_err_vs_fp32"]["median"], "prior"),   # 2026-11-11 (b2) 하나만
                                                 ("RR", f["c_resid"]["rel_err_vs_fp32"]["median"], "R")]),
              ("Qwen2.5-\nVL-3B\n(799)", [("bf16", q["bf16"]["rel_err"]["median"], "bf16"), ("RR", q["fp16_resid"]["rel_err"]["median"], "R")])]
    for m, mm in (("26B-A4B", "Gemma 4 26B-A4B"), ("31B", "Gemma 4 31B")):
        for t in (280, 1120):
            d = J(f"dlm_fid_gemma_{m}_{t}.json")
            groups.append(("Gemma 4\n" + mm.split()[-1] + f"\n{t} tok.\n(799)", [("bf16", d["bf16"]["rel_err"]["median"], "bf16"), ("RR", d["fp16_resid"]["rel_err"]["median"], "R")]))
    fig, ax = plt.subplots(figsize=(FIGW, 2.7))
    pos, ticks, seen = 0.0, [], set()
    SLOTS = ("bf16", "FP16-Fix", "Draw Things", "RR")                    # 2026-12-07 사용자: 묶음마다 같은 네 자리, 없는 비교는 빈칸(RR은 늘 끝)
    for name, bars in groups:
        have = {lab: (lab, v, k) for lab, v, k in bars}
        assert set(have) <= set(SLOTS), have
        slot_x = [pos + i * 0.8 for i in range(len(SLOTS))]
        xs = [slot_x[SLOTS.index(lab)] for lab, _, _ in bars]
        bars = [have[l] for l in SLOTS if l in have]; xs = sorted(xs)
        for j, (xx, (lab, v, k)) in enumerate(zip(xs, bars)):
            ax.bar(xx, v, 0.72, color=COL[k], hatch={"Draw Things": "///", "Draw Things (fp16 acc.)": "xxx"}.get(lab), edgecolor="white" if lab.startswith("Draw Things") else None,
                   label=None if lab in seen else lab)
            seen.add(lab)
            nd = 5 if name.startswith("SDXL") else 4                       # 대상마다 결과 표와 같은 자릿수(표 5 다섯째, 표 7·9·10 넷째)
            nxt = bars[j + 1][1] if j + 1 < len(bars) else 0; prv = bars[j - 1][1] if j else 0
            # 라벨이 막대보다 넓어 더 높은 이웃 막대에 닿으면, 그 반대쪽 막대 가장자리에 맞춘다
            ha, xt = ("right", xx + 0.36) if nxt > v else ("left", xx - 0.36) if prv > v else ("center", xx)
            ax.text(xx, v * 1.15, f"{v:.{nd}f}", ha="center", va="bottom", rotation=90, fontsize=7)   # 2026-12-02 본문 폭: 값은 세워서(이웃과 겹치지 않게)
        ticks.append((sum(slot_x) / len(slot_x), name)); pos = slot_x[-1] + 1.9   # 2026-12-03 13.0cm: 이름이 붙지 않게 그룹 간격 1.5 → 1.9
    ax.set_yscale("log"); ax.set_ylim(1e-3, 8.0); ax.set_yticks([1e-3, 1e-2, 1e-1, 1])   # 세운 값 라벨 자리
    ax.set_xticks([t[0] for t in ticks]); ax.set_xticklabels([t[1] for t in ticks], fontsize=7)
    ax.set_ylabel("rel. err. vs. original fp32 (median)")   # 한 줄 — 축 폭 확보(로그 축은 캡션)
    h, l = ax.get_legend_handles_labels(); hl = dict(zip(l, h))         # 범례도 자리 순서로
    ax.legend([hl[x] for x in SLOTS], list(SLOTS), loc="upper center", bbox_to_anchor=(0.5, -0.36), ncol=5, frameon=False, fontsize=7)
    save(fig, "fig_fidelity")


def deploy():
    orin = {k: json.load(open(ROOT / f"eval_results/orin_dlm/results/orin_official_dlm1596h_{k}.json")) for k in ("typed", "resid_typed")}
    loss = [("PyTorch\n(A100)", 100 * J("dlm_diag_qwen.json")["fp16_actual_loss"]["rate"], 0.0),
            ("TensorRT\n(A100)", 100 * J("dlm_lat_f16.json")["modes"]["typed"]["nan_rate"], 100 * J("dlm_lat_f16_resid.json")["modes"]["typed"]["nan_rate"]),
            ("TensorRT\n(Orin Nano)", 100 * orin["typed"]["nan_rate"], 100 * orin["resid_typed"]["nan_rate"])]
    L799 = J("dlm_lat799.json")["engines"]                              # 2026-12-01 개정 46: 799장 전체 p50(이미지별 기록에서 재계산, 약점 L23)
    lat = [("fp32", L799["dlm_lat_f32"]["p50"], "fp32"), ("bf16", L799["dlm_lat_bf16"]["p50"], "bf16"),
           ("fp16\n(uncorr.)", L799["dlm_lat_f16"]["p50"], "fp16"), ("fp16+RR", L799["dlm_lat_f16_resid"]["p50"], "R")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FIGW, 1.89), gridspec_kw={"width_ratios": [1.3, 1]})
    w = 0.36
    for i, (n, u, r) in enumerate(loss):
        a1.bar(i - w / 2, u, w, color=COL["fp16"], label="fp16 (uncorrected)" if i == 0 else None)
        a1.bar(i + w / 2, r, w, color=COL["R"], label="fp16 + RR" if i == 0 else None)
        a1.text(i - w / 2, u + 2, f"{u:.1f}", ha="center", fontsize=7); a1.text(i + w / 2, r + 2, f"{r:.0f}", ha="center", fontsize=7)
    a1.set_xticks(range(3)); a1.set_xticklabels([l[0] for l in loss], fontsize=7); a1.set_ylabel("output loss (%)"); a1.set_ylim(0, 105)
    a1.legend(frameon=False, fontsize=7, loc="upper center", ncol=2); a1.set_title("(a) loss, 799 images", fontsize=8)
    for i, (n, v, k) in enumerate(lat):
        a2.bar(i, v, 0.6, color=COL[k]); a2.text(i, v + 3, f"{v:.1f}", ha="center", fontsize=7)
    a2.set_xticks(range(4)); a2.set_xticklabels([l[0] for l in lat], fontsize=7); a2.set_ylabel("latency p50 (ms)"); a2.set_ylim(0, 225)
    a2.set_title("(b) A100 TensorRT latency", fontsize=8)
    fig.tight_layout()
    save(fig, "fig_deploy")


KFONT = "Noto Sans CJK JP"                                   # 한국어 라벨 개념도(그림 2-1, 3-0)용


def example_items(n):
    """그림 1·9 예 선정(개정 45, 2026-12-01 답 보기 전 등록): 무교정 fp16이 상실한 문항 중 nuScenes 장면 설명에
    rain·night가 없는 장면에서, 장면마다 평가 순서의 첫 문항을 n개. 답과 무관한 규칙이며 결과를 보고 다시 고르지 않는다."""
    from dataloader import build_token_to_images
    V = ROOT / "data/QA_dataset_nus/v1_1_val_nus_q_only.json"
    tok2scene = {t: s for s, v in json.load(open(V)).items() for t in v["key_frames"]}
    desc = {s["token"]: s["description"] for s in json.load(open(next(ROOT.glob("data/**/scene.json"))))}
    toks = [t for t, c in build_token_to_images(str(V)).items() if "CAM_FRONT" in c]
    bad = J("env4/dlm_gen_qwen.json")["fp16"]["per_q_bad"]
    out, seen = [], set()
    for i, b in enumerate(bad):
        s = tok2scene[toks[i]]
        if b and s not in seen and not any(w in desc[s].lower() for w in ("rain", "night")):
            seen.add(s); out.append(i)
        if len(out) == n:
            break
    return out


def teaser():
    """그림 1-1: (a) 세 형식의 비트 구성과 상한, (b) DriveLM 전방 카메라 이미지에 대한 Qwen2.5-VL-3B 생성 답 — 원본 fp32 / fp16 무교정 / fp16 + RR."""
    from PIL import Image
    fig = plt.figure(figsize=(FIGW, 3.55))                               # 2026-12-02 본문 폭: (a) 위, (b) 아래로 쌓는다
    ax = fig.add_axes([0.0, 0.60, 1.0, 0.40]); ax.set_xlim(0, 100); ax.set_ylim(5, 40); ax.axis("off")
    fmts = [("fp32", 8, 23, "max ≈ 3.4×10³⁸"), ("bf16", 8, 7, "max ≈ 3.4×10³⁸"), ("fp16", 5, 10, "max = 65,504")]
    unit = 58 / 32
    for k, (n, e, m, mx) in enumerate(fmts):
        y = 30 - k * 11
        ax.text(0, y + 2.2, n, fontsize=8, fontweight="bold", va="center")
        x = 9
        for w, col, lab in ((1, "#2f2f2f", "s"), (e, COL["bf16"], f"exp {e}"), (m, "#d9d9d9", f"mantissa {m}" if m > 8 else f"mant. {m}")):
            ax.add_patch(plt.Rectangle((x, y), w * unit, 4.4, fc=col, ec="white", lw=0.8))
            if w > 1:
                ax.text(x + w * unit / 2, y + 2.2, lab, ha="center", va="center", fontsize=7, color="white" if col != "#d9d9d9" else "#333")
            x += w * unit
        ax.text(x + 1.5, y + 2.2, mx, fontsize=7, va="center", color=COL["fp16"] if n == "fp16" else "#333")
    ax.text(0, 38.5, "(a) Floating-point formats and their limits", fontsize=8)
    # (b) 2026-11-30 피드백 「그림이 자율주행과 관련이 없다」: SDXL 복호 예 → DriveLM 전방 카메라에서의 Qwen 생성 답(그림 5-5와 같은 결과 파일·선정 규칙의 첫 문항)
    import sys, textwrap
    sys.path.insert(0, str(ROOT / "scripts"))
    from dataloader import build_token_to_images
    first = {}
    for q in json.load(open(ROOT / "data/nuscenes_qa/NuScenes_val_questions.json"))["questions"]:
        first.setdefault(q["sample_token"], q["question"])
    rows = [{"image": str(c["CAM_FRONT"]), "q": first.get(t)} for t, c in
            build_token_to_images(str(ROOT / "data/QA_dataset_nus/v1_1_val_nus_q_only.json")).items() if "CAM_FRONT" in c]
    g = J("env4/dlm_gen_qwen.json"); P = g["predictions"]
    i0 = example_items(1)[0]                                              # 개정 45 선정 규칙(그림 9의 첫 예와 같다)
    a = fig.add_axes([0.0, 0.12, 0.36, 0.40]); im = Image.open(rows[i0]["image"]).convert("RGB"); im.thumbnail((640, 360))
    a.imshow(im); a.axis("off")
    fig.text(0.0, 0.115, "nuScenes front camera (DriveLM val)", fontsize=7, color="#555", va="top")
    t = fig.add_axes([0.39, 0.0, 0.61, 0.53]); t.axis("off"); t.set_xlim(0, 1); t.set_ylim(0, 1)
    qtxt = textwrap.fill("Q: " + rows[i0]["q"], 52)
    t.text(0, 1.0, qtxt, fontsize=7, fontweight="bold", va="top")
    top = 1.0 - 0.075 * (qtxt.count("\n") + 1) - 0.04                  # 질문 줄 수만큼 답을 내린다(개정 45, 긴 질문)
    for j, (key, lab, c) in enumerate((("fp32", "original fp32", "#2f2f2f"), ("fp16", "fp16 (uncorrected)", COL["fp16"]),
                                       ("fp16_resid", "fp16 + RR", COL["R"]))):
        yy = top - j * (top + 0.02) / 3
        t.text(0, yy, lab, fontsize=7, color=c, fontweight="bold", va="top")
        ans = "!" * 40 + "…" if key == "fp16" else textwrap.shorten(P[key][i0].replace("\n", " "), 104, placeholder="…").replace(".…", ". …")
        t.text(0, yy - 0.075, textwrap.fill(ans, 54), fontsize=7, color=c if key == "fp16" else "#222", va="top", linespacing=1.2)
    fig.text(0.0, 0.56, "(b) Qwen2.5-VL-3B, fp16 vision encoder", fontsize=8)
    save(fig, "fig_teaser")


def remedies():
    """그림 2-1: fp16 오버플로 처방 비교 (한국어 라벨). 내용은 2장 본문과 같다."""
    with plt.rc_context({"font.family": KFONT}):
        cols = ["형식 승격\n(fp32 경로)", "미세조정\n(SDXL-VAE-FP16-Fix)", "고정 배수 축소\n(Draw Things)", "잔차 재조정\n(본 논문)"]
        rows = ["변경하는 것", "fp16만으로 실행", "학습 필요", "모델마다 정할 것"]
        cells = [["오버플로 연산을\nfp32로 계산", "VAE 가중치를\n다시 학습", "특정 블록 MLP를\n축소·fp32 복원,\n잔차 흐름은 fp32", "기록 층 ×c\n정규화 eps ×c²\n출력부 ×1/c"],
                 ["아니오", "예", "아니오", "예"],
                 ["아니오", "예", "아니오", "아니오"],
                 ["승격할 연산", "학습 설정", "축소할 블록과 배수", "c (진단 집합으로 결정),\n편집 층 (자동 구성 도구)"]]
        fig, ax = plt.subplots(figsize=(FIGW, 2.18)); ax.set_xlim(0, 100); ax.set_ylim(5.5, 50); ax.axis("off")
        x0, cw, rh = 16, 21, 8.2
        for j, c in enumerate(cols):
            fc = "#e8eef6" if j == 3 else "#efefef"
            ax.add_patch(plt.Rectangle((x0 + j * cw, 40), cw - 0.6, 9.6, fc=fc, ec="none"))
            ax.text(x0 + j * cw + cw / 2 - 0.3, 44.8, c, ha="center", va="center", fontsize=8, fontweight="bold", color=COL["R"] if j == 3 else "#222")
        for i, r in enumerate(rows):
            hs = [11.5, 6.5, 6.5, 9.0]; h = hs[i]; y = 40 - sum(hs[:i + 1])
            ax.text(0.5, y + h / 2, r, ha="left", va="center", fontsize=8, fontweight="bold", color="#333")
            ax.plot([0, 100], [y, y], color="#cccccc", lw=0.6)
            for j in range(4):
                t = cells[i][j]
                good = (i == 1 and t == "예") or (i == 2 and t == "아니오")
                colr = (COL["R"] if j == 3 else "#222") if (i in (0, 3) or good) else "#9a9a9a"
                ax.text(x0 + j * cw + cw / 2 - 0.3, y + h / 2, t, ha="center", va="center", fontsize=7 if i in (0, 3) else 8, color=colr)
        save(fig, "fig_remedies")


def flow():
    """그림 3-0: 방법 전체 흐름 (2026-12-02 본문 폭 13.3cm: 세 줄 — 진단 → c / 모델 → 자동 구성 도구 / 확인, 글자 7pt)."""
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig, ax = plt.subplots(figsize=(FIGW, 2.75)); ax.set_xlim(0, 100); ax.set_ylim(-1, 58); ax.axis("off")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)   # 모식도는 그림 폭 전체를 쓴다
    def box(x, y, w, h, t, ec="#777", fc="white", fs=7):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.5", fc=fc, ec=ec, lw=1.0))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs)
    def arr(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9, color="#555", lw=1.0, shrinkA=0, shrinkB=0))
    # 위 줄: 진단 → c
    box(1, 45, 21, 11, "diagnosis set\n(100 inputs disjoint\nfrom evaluation)")
    box(26, 46, 20, 9, "bf16 diagnosis\n(per-op max)")
    box(50, 46, 20, 9, "overflow point\nand max M")
    box(74, 46, 22, 9, "choose c\nM·c ≤ 32,752")
    for a, b in ((22.7, 25.4), (46.7, 49.4), (70.7, 73.4)):
        arr(a, 50.5, b, 50.5)
    # 가운데 줄: 모델 → 자동 구성 도구
    box(1, 23, 13, 10, "model\n(original\nweights)")
    ax.add_patch(FancyBboxPatch((18, 19), 79, 18.5, boxstyle="round,pad=0.5", fc="#f3f6fa", ec=COL["R"], lw=1.0))
    ax.text(19.5, 34.8, "automatic configuration tool", ha="left", va="center", fontsize=7, fontweight="bold", color=COL["R"])
    box(23, 21.5, 16, 9, "trace\ngraph"); box(52, 21.5, 16, 9, "search\nregion"); box(77, 21.5, 16, 9, "apply\nedit")
    arr(14.8, 26, 22.4, 26); arr(39.7, 26, 51.4, 26); arr(68.7, 26, 76.4, 26)
    arr(60, 45.4, 60, 31.1); ax.text(61, 40.5, "start point", fontsize=7, color="#444", ha="left")      # 오버플로 지점 → 영역 탐색
    arr(85, 45.4, 85, 31.1); ax.text(86, 40.5, "c", fontsize=8, color=COL["R"], fontstyle="italic", ha="left")   # c → 편집 적용
    # 아래 줄: 확인
    box(74, 1, 22, 9, "fp32 equivalence\n(evaluation inputs)")
    box(46, 1, 22, 9, "fp16 / runtime\nloss check")
    arr(85, 18.4, 85, 10.6); arr(73.4, 5.5, 68.6, 5.5)
    save(fig, "fig_flow")


def region():
    """그림 5(fig_05, 3장 4절, 캡션 키 3-4): 자동 구성 도구 영역 탐색 모식도 (실제 모델이 아닌 예시). 2026-12-03 전에는 발표 전용(slide_region_search.png)이었다.
    2026-12-01 개정(그림 안 ①②③ 번호와 ①·③ 설명 줄은 이어서 삭제, 슬라이드 글머리와 중복): ①그래프 기록 ②영역 탐색 ③적용과 확인을 그래프 하나에 겹쳐 그림 — 같은 연산이 한 번씩만 나오고,
    회색 상자 = 기록한 연산, 파란 띠 = 영역, 빨강 = 출발점·탐색 방향, 파란 굵은 글자 = 경계 층에 적용하는 편집."""
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig, ax = plt.subplots(figsize=(FIGW, FIGW * 0.45)); ax.set_xlim(0, 166); ax.set_ylim(-6, 56); ax.axis("off")   # 2026-12-03 원고 그림 5(13.0cm)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01)
    RED, BLUE, GR = COL["fp16"], COL["R"], "#555"
    Y = 34
    def node(x, y, t, ec=GR, w=11, h=7, fs=7, ls="-", tc="black"):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.3", fc="white", ec=ec, lw=1.2, ls=ls, zorder=3))
        ax.text(x, y, t, ha="center", va="center", fontsize=fs, color=tc, zorder=4)
    def arr(x1, y1, x2, y2, c=GR, ls="-", lw=1.1, ms=10):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=ms, color=c, lw=lw, ls=ls, shrinkA=0, shrinkB=0, zorder=2))
    edit = lambda x, y, t, va: ax.text(x, y, t, ha="center", va=va, fontsize=7, fontweight="bold", color=BLUE, zorder=5)
    tap = lambda x: ax.plot([x], [Y], "o", ms=3.4, color=GR, zorder=5)
    # ② 영역(c배 텐서) 띠
    ax.add_patch(plt.Rectangle((26, Y - 6), 97, 12, fc="#cddcf0", ec=BLUE, lw=1.1, ls=(0, (4, 2.5)), zorder=1))   # 진한 바탕 + 파란 점선 테두리
    ax.text(27.8, Y + 3.7, "region (×c tensors)", ha="left", va="center", fontsize=7, fontweight="bold", color=BLUE, zorder=4)
    # ① 기록한 그래프: 잔차 흐름 + 블록 하나 + 다음 블록의 입력 정규화
    node(7, Y, "input", ec="#2f2f2f", w=9)
    node(20, Y, "entry", ec=BLUE); edit(20, Y + 5.2, "×c", "bottom")
    node(76, Y, "add", ec=RED, w=9, tc=RED)
    node(132, Y, "exit", ec="#2f2f2f"); edit(132, Y + 5, "×1/c", "bottom")
    arr(11.8, Y, 14.3, Y); arr(25.7, Y, 71.3, Y, BLUE); arr(80.7, Y, 126.3, Y, BLUE)
    tap(34); tap(98)
    node(34, 13, "norm"); node(50, 13, "block f(·)", ec="#b3b3b3", w=17, ls="--", tc="#666"); node(66, 13, "writer", ec=BLUE)
    edit(34, 7.6, "eps ×c²", "top"); edit(66, 7.6, "×c", "top")
    arr(34, Y - 0.4, 34, 16.7); arr(39.7, 13, 41.2, 13); arr(58.8, 13, 60.3, 13); arr(67.5, 16.7, 74.5, Y - 3.7, BLUE)
    node(98, 13, "norm"); edit(98, 7.6, "eps ×c²", "top")
    arr(98, Y - 0.4, 98, 16.7); arr(103.7, 13, 109, 13); ax.text(110, 13, "next block …", ha="left", va="center", fontsize=7, color="#888")
    # ② 출발점에서 양쪽으로
    S = 49
    arr(76, S, 27, S, RED, "--", 1.4, 12); arr(76, S, 122, S, RED, "--", 1.4, 12)
    ax.plot([76, 76], [Y + 6, S], ":", color=RED, lw=1.1, zorder=1)
    ax.text(76, S + 1.6, "start (> 32,752)", ha="center", va="bottom", fontsize=7, color=RED)
    # ③ 경계 층에 편집(파란 굵은 글자) → 확인
    arr(137.7, Y, 141.5, Y)
    ax.add_patch(FancyBboxPatch((142, Y - 8), 23, 16, boxstyle="round,pad=0.3", fc="#f6f6f4", ec=GR, lw=1.2, zorder=3))
    ax.text(153.5, Y + 3.6, "fp32\nequivalent?", ha="center", va="center", fontsize=7, zorder=4)
    ax.text(153.5, Y - 3.8, "fp16\noutput loss?", ha="center", va="center", fontsize=7, zorder=4)
    ax.text(153.5, Y + 9.8, "check", ha="center", va="bottom", fontsize=7, color=BLUE)
    # 2026-12-09 사용자 「그림 5 빨강, 파란 띠, 파란 굵은 글자 표시」: 캡션의 부연을 그림 안 범례로
    ax.text(83, -1.8, "red: start ops (> 32,752), search direction     blue band: region\nbold blue: edits on boundary layers     dashed box: not edited",
            ha="center", va="center", fontsize=6.3, color="#333", linespacing=1.3)
    save(fig, "fig_region")


def qwen_qual():
    """그림 5-5: Qwen2.5-VL-3B 생성 답 예 — example_items(3)(개정 45 선정 규칙)."""
    import sys
    from PIL import Image
    sys.path.insert(0, str(ROOT / "scripts"))
    from dataloader import build_token_to_images                      # 평가 순서 = make_drivelm_official_lists.py와 같다
    first = {}
    for q in json.load(open(ROOT / "data/nuscenes_qa/NuScenes_val_questions.json"))["questions"]:
        first.setdefault(q["sample_token"], q["question"])
    rows = [{"image": str(c["CAM_FRONT"]), "q": first.get(t)} for t, c in
            build_token_to_images(str(ROOT / "data/QA_dataset_nus/v1_1_val_nus_q_only.json")).items() if "CAM_FRONT" in c]
    g = J("env4/dlm_gen_qwen.json"); P = g["predictions"]
    idx = example_items(3)                                              # 개정 45 선정 규칙: 서로 다른 세 장면
    sel = [{**rows[i], "pred": {k: P[k][i] for k in ("fp32", "bf16", "fp16", "fp16_resid")}} for i in idx]
    fig = plt.figure(figsize=(FIGW, 4.36))
    import textwrap
    def cut(t, n=78):                                                   # 2026-12-02 낱말 경계에서 줄인다(경계 없는 답은 글자 수로)
        if len(t) <= n:
            return t
        w = textwrap.shorten(t, n, placeholder="…")
        return w if w != "…" else t[:n - 1] + "…"
    for k, r in enumerate(sel):
        y0 = 1 - (k + 1) * 0.325
        a = fig.add_axes([0.0, y0 + 0.03, 0.27, 0.27]); im = Image.open(r["image"]).convert("RGB"); im.thumbnail((640, 360))
        a.imshow(im); a.axis("off")
        t = fig.add_axes([0.29, y0 + 0.02, 0.71, 0.29]); t.axis("off"); t.set_xlim(0, 1); t.set_ylim(0, 1)
        t.text(0, 0.93, cut("Q: " + r["q"], 56), fontsize=8, fontweight="bold", va="top")   # 긴 질문은 한 줄로 줄인다(개정 45)
        for j, (key, lab, c) in enumerate((("fp32", "fp32", "#2f2f2f"), ("bf16", "bf16", COL["bf16"]),
                                           ("fp16", "fp16 (uncorr.)", COL["fp16"]), ("fp16_resid", "fp16 + RR", COL["R"]))):
            yy = 0.72 - j * 0.19
            t.text(0, yy, lab, fontsize=7, color=c, fontweight="bold", va="top")
            shown = cut(r["pred"][key].replace("\n", " "), 54)
            ref = cut(r["pred"]["fp32"].replace("\n", " "), 54)
            diff = key in ("bf16", "fp16_resid") and shown != ref       # 2026-12-07: 표시한 앞부분이 fp32와 다른 정상 답은 노란 바탕(상실은 이미 빨강)
            t.text(0.24, yy, shown, fontsize=7, color="#222" if key != "fp16" else c, va="top", wrap=True,
                   bbox=dict(boxstyle="round,pad=0.25", fc="#FFF1A8", ec="none") if diff else None)
    fig.text(0.29 + 0.71 * 0.24, 0.004, "yellow: shown part differs from fp32", fontsize=6.3, color="#333",
             bbox=dict(boxstyle="round,pad=0.2", fc="#FFF1A8", ec="none"))   # 2026-12-09 캡션의 부연을 그림 안으로
    save(fig, "fig_qwen_qual")


def block_profile():
    """그림 3-3: Qwen2.5-VL-3B 비전 인코더 블록 출력 최댓값, 진단 집합 100장, bf16, 교정 전·잔차 재조정 뒤(개정 42 ①)."""
    d = J("env6/qwen_block_profile.json")
    fig, ax = plt.subplots(figsize=(FIGW, 1.89))
    for k, lab, col, mk in (("before", "uncorrected", COL["fp16"], "o"), ("after", "RR (c = 1/4)", COL["R"], "s")):
        pb = [b for b in d[k]["per_block"] if b["block"] != "tower_out"]
        ax.plot([b["block"] for b in pb], [b["max_worst"] for b in pb], marker=mk, ms=3, lw=1.2, color=col, label=lab)
    ax.axhline(65504, color=COL["fp16"], lw=1, ls="--", label="fp16 limit 65,504"); ax.axhline(32752, color="#333", lw=0.9, label="target 32,752")
    ax.set_yscale("log"); ax.set_xlabel("vision encoder block"); ax.set_ylabel("max |block output| (bf16)")
    ax.set_xlim(-0.5, 31.5)
    ax.legend(loc="lower right", frameon=False, fontsize=7, ncol=2)
    save(fig, "fig_block_profile")


def flux_qual():
    """그림 5-6: FLUX.1-schnell 정성 결과 — 운전 장면 평가 프롬프트 1~4번, 원본 fp32·fp16 클리핑 끔·Draw Things 공개 설정·fp16 + RR (개정 44)."""
    from PIL import Image
    import textwrap
    D = C / "env8/flux_qual"
    d = json.load(open(D / "flux_qual.json"))
    rows = [("fp32", "original fp32", None), ("fp16_noclip", "fp16, no clipping", "fp16_noclip"),
            ("drawthings", "Draw Things", "drawthings"), ("resid", "fp16 + RR", "resid")]
    fig, axes = plt.subplots(4, 4, figsize=(FIGW, 5.53))
    for r, (name, lab, key) in enumerate(rows):
        for i in range(4):
            ax = axes[r][i]; ax.imshow(Image.open(D / f"{name}_{i}.png")); ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r == 0:
                desc = d["prompts"][i].split(": ", 1)[1]                      # 고정 접두어는 캡션에 적고 장면 설명만
                ax.set_title("\n".join(textwrap.wrap(desc, 17)), fontsize=7)
            if i == 0:
                ax.set_ylabel(lab, fontsize=8)
            if key:
                rw = d["rows"][key][i]
                ax.text(0.5, -0.06, "lost (NaN/Inf)" if not rw["finite"] else f"rel. err {rw['rel']:.4f}", transform=ax.transAxes,
                        ha="center", va="top", fontsize=7)
    fig.subplots_adjust(wspace=0.04, hspace=0.18)
    save(fig, "fig_flux_qual")


if __name__ == "__main__":
    schematic(); region(); calib_c(); fidelity(); deploy(); teaser(); flow(); qwen_qual(); block_profile(); flux_qual(); sdxl_view()
