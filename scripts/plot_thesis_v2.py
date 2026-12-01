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
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})
J = lambda f: json.load(open(C / f))


# 2026-12-01 사용자: 그림은 png만, 이름은 원고 번호(<그림 N>)로 fig_NN — 함수 이름(옛 파일 이름) → 번호
# 2026-12-01 그림 5(영역 탐색 모식도) 원고에서 생략 — region()은 발표판(make_big_summary_figs.py)만 쓴다
FIGNUM = {"fig_teaser": 1, "fig_flow": 2, "fig_resid_schematic": 3, "fig_block_profile": 4, "fig_sdxl_gen_view": 5, "fig_flux_qual": 6, "fig_calib_c": 7, "fig_qwen_qual": 8, "fig_fidelity": 9, "fig_deploy": 10}


def save(fig, name):
    name = f"fig_{FIGNUM[name]:02d}" if name in FIGNUM else name   # 원고 번호가 없는 그림(발표 전용)은 이름 그대로
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
    print("저장", OUT / f"{name}.png")


def schematic():
    """그림 3-1: 잔차 재조정 구조 (2026-12-01 개정: 원고 용어 entry·norm·writer·exit, ×c 상자는 파랑, 출력부 연결)."""
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    ax.set_xlim(0, 100); ax.set_ylim(-1, 40); ax.axis("off")
    y = 27
    ax.annotate("", xy=(93, y), xytext=(3, y), arrowprops=dict(arrowstyle="-", lw=2.2, color=COL["R"]))
    ax.text(48, y + 8, "residual stream  h → c·h     (diagnosis max:  M·c ≤ 32,752)", ha="center", color=COL["R"], fontsize=9.2, fontweight="bold")
    def box(x, w, t, col, yb=9, h=8, ls="-", tc="black"):
        ax.add_patch(FancyBboxPatch((x, yb), w, h, boxstyle="round,pad=0.4", fc="white", ec=col, lw=1.3, ls=ls))
        ax.text(x + w / 2, yb + h / 2, t, ha="center", va="center", fontsize=7.8, color=tc)
    arr = lambda a, b, c="#555", lw=1: ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, color=c, lw=lw))
    box(0.5, 13, "entry ×c\n(embedding)", COL["R"])
    arr((7, 17.6), (7, y - 0.4), COL["R"], 1.2)                                  # 입력부가 흐름을 시작
    for x0 in (17, 51):                                                          # 블록: 입력 정규화 → f → 기록 층 → 더하기
        box(x0, 8, "norm\neps ×c²", "#555"); box(x0 + 11, 8, "block\nf(·)", "#b3b3b3", ls="--", tc="#666"); box(x0 + 22, 8, "writer\n×c", COL["R"])   # 점선 = 편집하지 않음
        ax.plot([x0 + 4], [y], "o", ms=3, color="#555")
        arr((x0 + 4, y - 0.3), (x0 + 4, 17.6))
        arr((x0 + 8.6, 13), (x0 + 10.6, 13)); arr((x0 + 19.6, 13), (x0 + 21.6, 13))
        arr((x0 + 26, 17.6), (x0 + 26, y - 0.4), COL["R"], 1.2)
        ax.text(x0 + 27.2, y + 0.9, "+", color=COL["R"], fontsize=11, ha="left", va="bottom")
    box(86, 12, "exit ×1/c", "#2f2f2f")
    arr((92, y), (92, 17.6), "#2f2f2f", 1.2)
    ax.text(92, 6.6, "(a non-norm layer\nreading the stream)", ha="center", va="top", fontsize=6.8, color="#555")
    ax.text(48, 3.4, "norm(c·h) with eps·c² = norm(h)  ⇒  fp32 output unchanged", ha="center", fontsize=7.8, color="#333")
    ax.text(48, 0.0, "only the magnitude of the residual stream shrinks by c", ha="center", fontsize=7.8, color="#333")
    save(fig, "fig_resid_schematic")


def calib_c():
    """그림 5-2: 측정용 최댓값 M과 c (2026-11-10)."""
    rows = [("Qwen2.5-VL-3B", J("env4/dlm_gen_qwen.json.calib.json")["max_worst"], J("dlm_diag_qwen.json")["diagnosis_bf16"]["max_worst"],
             J("env4/dlm_gen_qwen.json.calib.json")["c"])]
    for m, mm in (("26B-A4B", "Gemma 4 26B-A4B"), ("31B", "Gemma 4 31B")):
        for t in (280, 1120):
            cal = J(f"calib100_gemma_{m}_{t}.json")
            rows.append((f"{mm}·{t}", cal["max_worst"], J(f"dlm_diag_gemma_{m}_{t}.json")["diagnosis_bf16"]["max_worst"], cal["c"]))
    sc = J("env8/sdxl_calib.json"); rows.append(("SDXL VAE dec.", sc["max_worst"], J("env8/sdxl_gen_cmp.json")["diag_orig"]["max_worst"], sc["c"]))   # 개정 44: 운전 장면 프롬프트
    fc = J("env8/flux_calib.json")["diagnosis_bf16"]; rows.append(("FLUX.1-schnell", fc["max_worst"], fc["max_worst"], J("env8/flux_rev35.json")["c"]))
    fig, ax = plt.subplots(figsize=(7.2, 2.7))                          # 2026-11-10 사용자 「평가 최댓값 생략, 그림은 안 1」: 측정용 M과 c만
    x = range(len(rows))
    ax.bar(list(x), [r[1] for r in rows], 0.55, color="#4a4f55", label="max $M$ (100 diagnosis inputs)")
    for i, r in enumerate(rows):
        ax.text(i, r[1] * 1.15, f"$c$ = 1/{round(1 / r[3])}", ha="center", va="bottom", fontsize=7)
    ax.axhline(65504, color=COL["fp16"], lw=1, ls="--", label="fp16 limit 65,504"); ax.axhline(32752, color="#333", lw=0.9, label="target 32,752")
    ax.set_yscale("log"); ax.set_ylim(2e4, 5e6)
    ax.set_xticks(list(x)); ax.set_xticklabels([r[0] for r in rows], fontsize=7.4, rotation=12)
    ax.set_ylabel("max |activation| (bf16)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=3, frameon=False, fontsize=7.6)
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
            groups.append(("Gemma 4\n" + mm.split()[-1] + f"·{t}\n(799)", [("bf16", d["bf16"]["rel_err"]["median"], "bf16"), ("RR", d["fp16_resid"]["rel_err"]["median"], "R")]))
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    pos, ticks, seen = 0.0, [], set()
    for name, bars in groups:
        xs = [pos + i * 0.8 for i in range(len(bars))]
        for xx, (lab, v, k) in zip(xs, bars):
            ax.bar(xx, v, 0.72, color=COL[k], hatch={"Draw Things": "///", "Draw Things (fp16 acc.)": "xxx"}.get(lab), edgecolor="white" if lab.startswith("Draw Things") else None,
                   label=None if lab in seen else lab)
            seen.add(lab)
            ax.text(xx, v * 1.12, f"{v:#.3g}", ha="center", fontsize=6.4)   # 이웃 막대 라벨과 겹치지 않게
        ticks.append((sum(xs) / len(xs), name)); pos = xs[-1] + 1.5
    ax.set_yscale("log"); ax.set_ylim(1e-3, 1.0)
    ax.set_xticks([t[0] for t in ticks]); ax.set_xticklabels([t[1] for t in ticks], fontsize=7)
    ax.set_ylabel("rel. error vs. original fp32\n(median, log)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=5, frameon=False, fontsize=8)
    save(fig, "fig_fidelity")


def deploy():
    orin = {k: json.load(open(ROOT / f"eval_results/orin_dlm/results/orin_official_dlm1596h_{k}.json")) for k in ("typed", "resid_typed")}
    loss = [("PyTorch\n(A100)", 100 * J("dlm_diag_qwen.json")["fp16_actual_loss"]["rate"], 0.0),
            ("TensorRT\n(A100)", 100 * J("dlm_lat_f16.json")["modes"]["typed"]["nan_rate"], 100 * J("dlm_lat_f16_resid.json")["modes"]["typed"]["nan_rate"]),
            ("TensorRT\n(Orin Nano)", 100 * orin["typed"]["nan_rate"], 100 * orin["resid_typed"]["nan_rate"])]
    lat = [("fp32", J("dlm_lat_f32.json")["modes"]["fp32"]["latency_ms"]["p50"], "fp32"), ("bf16", J("dlm_lat_bf16.json")["modes"]["bf16"]["latency_ms"]["p50"], "bf16"),
           ("fp16\n(uncorr.)", J("dlm_lat_f16.json")["modes"]["typed"]["latency_ms"]["p50"], "fp16"), ("fp16+RR", J("dlm_lat_f16_resid.json")["modes"]["typed"]["latency_ms"]["p50"], "R")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1.3, 1]})
    w = 0.36
    for i, (n, u, r) in enumerate(loss):
        a1.bar(i - w / 2, u, w, color=COL["fp16"], label="fp16 (uncorrected)" if i == 0 else None)
        a1.bar(i + w / 2, r, w, color=COL["R"], label="fp16 + RR" if i == 0 else None)
        a1.text(i - w / 2, u + 2, f"{u:.1f}", ha="center", fontsize=7); a1.text(i + w / 2, r + 2, f"{r:.0f}", ha="center", fontsize=7)
    a1.set_xticks(range(3)); a1.set_xticklabels([l[0] for l in loss], fontsize=7.6); a1.set_ylabel("output loss (%)"); a1.set_ylim(0, 105)
    a1.legend(frameon=False, fontsize=7.5, loc="upper center", ncol=2); a1.set_title("(a) loss, 799 images", fontsize=8.5)
    for i, (n, v, k) in enumerate(lat):
        a2.bar(i, v, 0.6, color=COL[k]); a2.text(i, v + 3, f"{v:.1f}", ha="center", fontsize=7)
    a2.set_xticks(range(4)); a2.set_xticklabels([l[0] for l in lat], fontsize=7.6); a2.set_ylabel("latency p50 (ms)"); a2.set_ylim(0, 225)
    a2.set_title("(b) A100 TensorRT latency", fontsize=8.5)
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
    fig = plt.figure(figsize=(7.2, 2.5))
    ax = fig.add_axes([0.0, 0.0, 0.52, 1.0]); ax.set_xlim(0, 100); ax.set_ylim(5, 40); ax.axis("off")
    fmts = [("fp32", 8, 23, "max ≈ 3.4×10³⁸"), ("bf16", 8, 7, "max ≈ 3.4×10³⁸"), ("fp16", 5, 10, "max = 65,504")]
    unit = 62 / 32
    for k, (n, e, m, mx) in enumerate(fmts):
        y = 30 - k * 11
        ax.text(0, y + 2.2, n, fontsize=9, fontweight="bold", va="center")
        x = 11
        for w, col, lab in ((1, "#2f2f2f", "s"), (e, COL["bf16"], f"exp {e}"), (m, "#d9d9d9", f"mantissa {m}" if m > 8 else f"mant. {m}")):
            ax.add_patch(plt.Rectangle((x, y), w * unit, 4.4, fc=col, ec="white", lw=0.8))
            if w > 1:
                ax.text(x + w * unit / 2, y + 2.2, lab, ha="center", va="center", fontsize=6.8, color="white" if col != "#d9d9d9" else "#333")
            x += w * unit
        ax.text(x + 1.5, y + 2.2, mx, fontsize=7.4, va="center", color=COL["fp16"] if n == "fp16" else "#333")
    ax.text(0, 38.5, "(a) Floating-point formats and their limits", fontsize=8.5)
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
    a = fig.add_axes([0.545, 0.40, 0.20, 0.44]); im = Image.open(rows[i0]["image"]).convert("RGB"); im.thumbnail((640, 360))
    a.imshow(im); a.axis("off")
    fig.text(0.545, 0.40, "nuScenes front camera\n(DriveLM val)", fontsize=6.6, color="#555", va="top")
    t = fig.add_axes([0.765, 0.04, 0.235, 0.84]); t.axis("off"); t.set_xlim(0, 1); t.set_ylim(0, 1)
    qtxt = textwrap.fill("Q: " + rows[i0]["q"], 40)
    t.text(0, 1.0, qtxt, fontsize=6.8, fontweight="bold", va="top")
    top = 1.0 - 0.055 * (qtxt.count("\n") + 1) - 0.05                  # 질문 줄 수만큼 답을 내린다(개정 45, 긴 질문)
    for j, (key, lab, c) in enumerate((("fp32", "original fp32", "#2f2f2f"), ("fp16", "fp16 (uncorrected)", COL["fp16"]),
                                       ("fp16_resid", "fp16 + RR", COL["R"]))):
        yy = top - j * (top + 0.02) / 3
        t.text(0, yy, lab, fontsize=6.8, color=c, fontweight="bold", va="top")
        ans = "!" * 26 + "…" if key == "fp16" else textwrap.shorten(P[key][i0].replace("\n", " "), 112, placeholder="…")
        t.text(0, yy - 0.065, textwrap.fill(ans, 40), fontsize=6.6, color=c if key == "fp16" else "#222", va="top", linespacing=1.2)
    fig.text(0.545, 0.95, "(b) Qwen2.5-VL-3B, fp16 vision encoder", fontsize=8.5)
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
        fig, ax = plt.subplots(figsize=(7.2, 3.0)); ax.set_xlim(0, 100); ax.set_ylim(5.5, 50); ax.axis("off")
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
                ax.text(x0 + j * cw + cw / 2 - 0.3, y + h / 2, t, ha="center", va="center", fontsize=7.2 if i in (0, 3) else 8, color=colr)
        save(fig, "fig_remedies")


def flow():
    """그림 3-0: 방법 전체 흐름 (2026-12-01 개정: 영문 라벨 — 그림 속 글자는 영문 규칙, 수직 연결, 파랑은 자동 구성 도구만)."""
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig, ax = plt.subplots(figsize=(7.2, 2.9)); ax.set_xlim(0, 100); ax.set_ylim(-1.5, 40); ax.axis("off")
    def box(x, y, w, h, t, ec="#777", fc="white", fs=7.4):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.5", fc=fc, ec=ec, lw=1.1))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs)
    def arr(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=10, color="#555", lw=1.1, shrinkA=0, shrinkB=0))
    # 위 줄: 진단 → c
    box(1, 28, 18, 10, "diagnosis set\n(100 inputs disjoint\nfrom evaluation)", fs=7)
    box(23, 28.5, 15, 9, "bf16 diagnosis\n(per-op max)")
    box(42, 28.5, 16, 9, "overflow point\nand max M")
    box(62, 28.5, 16, 9, "choose c\nM·c ≤ 32,752")
    for a, b in ((19.8, 22.4), (38.8, 41.4), (58.8, 61.4)):
        arr(a, 33, b, 33)
    # 아래 줄: 모델 → 자동 구성 도구 → 확인
    box(1, 5.5, 14, 8, "model\n(original\nweights)", fs=7)
    ax.add_patch(FancyBboxPatch((21, 1.5), 55, 18, boxstyle="round,pad=0.5", fc="#f3f6fa", ec=COL["R"], lw=1.1))
    ax.text(23, 16.4, "automatic\nconfiguration tool", ha="left", va="center", fontsize=7.6, fontweight="bold", color=COL["R"])
    box(23.5, 4, 14, 8.5, "trace\ngraph"); box(43, 4, 12, 8.5, "search\nregion"); box(62, 4, 12, 8.5, "apply\nedit")
    arr(15.8, 9.5, 22.9, 9.5); arr(38.3, 8.2, 42.4, 8.2); arr(55.8, 8.2, 61.4, 8.2)
    arr(50, 27.9, 50, 13.1); ax.text(51, 22.5, "start point", fontsize=6.8, color="#444", ha="left")      # 오버플로 지점 → 영역 탐색
    arr(70, 27.9, 70, 13.1); ax.text(71, 22.5, "c", fontsize=8, color=COL["R"], fontstyle="italic", ha="left")   # c → 편집 적용
    box(81, 11.5, 18, 8, "fp32 equivalence\n(evaluation inputs)", fs=7)
    box(81, 0.5, 18, 8, "fp16 / runtime\nloss check", fs=7)
    arr(76.8, 15.5, 80.4, 15.5); arr(90, 10.9, 90, 9.1)
    save(fig, "fig_flow")


def region():
    """그림 3-2: 자동 구성 도구의 영역 탐색 모식도 (실제 모델이 아니다). 2026-12-01 개정 2: 탐색 화살표를 흐름 바로 위에 두고
    경계 층(편집하는 층)에서 멈춤 표시, 편집하지 않는 block f(·)는 점선, 범례 한 줄, 둘째 블록의 norm·shortcut은 한 분기점."""
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig, ax = plt.subplots(figsize=(7.2, 3.8)); ax.set_xlim(0, 100); ax.set_ylim(-12.5, 42); ax.axis("off")
    Y, S, RED = 21, 28.5, COL["fp16"]
    ax.add_patch(plt.Rectangle((1.5, Y - 3), 86.5, 6, fc="#e8eef6", ec="none"))
    ax.text(13, Y + 3.4, "region: tensors scaled by c", fontsize=7.4, color=COL["R"], va="bottom")
    def node(x, y, t, ec="#777", w=8, h=6.4, fs=7.4, ls="-", tc="black"):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.35", fc="white", ec=ec, lw=1.1, ls=ls))
        ax.text(x, y, t, ha="center", va="center", fontsize=fs, color=tc)
    def arr(x1, y1, x2, y2, c="#555", ls="-", lw=1, ms=9):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=ms, color=c, lw=lw, ls=ls, shrinkA=0, shrinkB=0))
    stop = lambda x, y: ax.plot([x], [y], "s", ms=3.4, color=RED, zorder=6)     # 탐색이 멈추는 경계(편집하는 층)
    tap = lambda x: ax.plot([x], [Y], "o", ms=2.6, color="#555", zorder=5)
    node(6, Y, "entry ×c\n(writer)", ec=COL["R"], w=9); stop(11.2, Y)
    node(38, Y, "add", ec=COL["R"], w=5.5, h=4.6)
    node(74, Y, "add", ec=RED, w=5.5, h=4.6)
    ax.text(81.5, Y - 4.6, "start point\n(> 32,752)", ha="center", va="top", fontsize=7.2, color=RED)
    node(94, Y, "exit\n×1/c", ec="#2f2f2f", w=7); stop(90.2, Y)
    arr(11, Y, 35.1, Y, COL["R"]); arr(40.9, Y, 71.1, Y, COL["R"]); arr(76.9, Y, 88.9, Y, COL["R"])
    for xn, xa in ((15, 38), (49, 74)):                             # 블록: 입력 정규화 → f → 기록 층 → 더하기
        node(xn, 5, "norm\neps ×c²", ec="#555", w=7.5); node(xn + 11, 5, "block\nf(·)", ec="#b3b3b3", w=7.5, ls="--", tc="#666")
        node(xn + 22, 5, "writer\n×c (proj)", ec=COL["R"], w=8.5)
        tap(xn); arr(xn, Y - 0.4, xn, 8.6); stop(xn, 8.9)
        arr(xn + 4.2, 5, xn + 6.8, 5); arr(xn + 15.2, 5, xn + 17.3, 5)
        arr(xn + 23, 8.6, xa - 1.3, Y - 2.5, COL["R"]); stop(xn + 22.6, 8.9)
    node(60, 35.5, "shortcut\nbias only ×c", ec=COL["R"], w=11)
    arr(49, Y + 0.4, 55, 32.1); arr(64.5, 32.1, 72.8, Y + 2.5, COL["R"]); stop(60, 31.9)   # 둘째 블록 입력을 norm과 같은 점에서 읽는다
    # 탐색 방향: 출발점에서 흐름을 따라 뒤로(생산자)·앞으로(소비자), 경계 층에서 멈춘다
    arr(74, S, 11.6, S, RED, "--", 1.2, 10); arr(74, S, 89.6, S, RED, "--", 1.2, 10)
    ax.plot([74, 74], [Y + 2.5, S], color=RED, lw=0.9, ls=":")
    ax.text(27, S + 0.9, "region grows both ways from the start point", ha="center", va="bottom", fontsize=7.4, color=RED)
    # 범례
    ly = -3
    for x0, kind, lab in ((4, "R", "data in region"), (27, "g", "reads region"), (48, "s", "search direction"), (71, "q", "search stops (edited layer)")):
        if kind == "q":
            ax.plot([x0 + 1.5], [ly], "s", ms=3.4, color=RED)
        else:
            ax.plot([x0, x0 + 4], [ly, ly], color={"R": COL["R"], "g": "#555", "s": RED}[kind], lw=1.2, ls="--" if kind == "s" else "-")
        ax.text(x0 + 5, ly, lab, va="center", fontsize=7.2, color="#333")
    # 멈춤 규칙(생산자/소비자별) — 2026-12-01 검토: 탐색은 방향이 아니라 영역의 모든 텐서에서 생산자·소비자를 함께 확인한다
    ax.text(4, -7.2, "producers stop at:  writer ×c (or parameter),  bias-only ×c (input already in region)", fontsize=7.4, color=RED, va="center")
    ax.text(4, -10.6, "consumers stop at:  norm (eps ×c²),  exit ×1/c (output leaves the region)", fontsize=7.4, color=RED, va="center")
    save(fig, "slide_region_search")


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
    fig = plt.figure(figsize=(7.2, 6.0))
    cut = lambda t, n=78: t if len(t) <= n else t[:n - 1] + "…"
    for k, r in enumerate(sel):
        y0 = 1 - (k + 1) * 0.325
        a = fig.add_axes([0.0, y0 + 0.03, 0.27, 0.27]); im = Image.open(r["image"]).convert("RGB"); im.thumbnail((640, 360))
        a.imshow(im); a.axis("off")
        t = fig.add_axes([0.29, y0 + 0.02, 0.71, 0.29]); t.axis("off"); t.set_xlim(0, 1); t.set_ylim(0, 1)
        t.text(0, 0.93, cut("Q: " + r["q"], 84), fontsize=7.8, fontweight="bold", va="top")   # 긴 질문은 한 줄로 줄인다(개정 45)
        for j, (key, lab, c) in enumerate((("fp32", "fp32", "#2f2f2f"), ("bf16", "bf16", COL["bf16"]),
                                           ("fp16", "fp16 (uncorr.)", COL["fp16"]), ("fp16_resid", "fp16 + RR", COL["R"]))):
            yy = 0.72 - j * 0.19
            t.text(0, yy, lab, fontsize=7.2, color=c, fontweight="bold", va="top")
            t.text(0.2, yy, cut(r["pred"][key].replace("\n", " ")), fontsize=7, color="#222" if key != "fp16" else c, va="top", wrap=True)
    save(fig, "fig_qwen_qual")


def block_profile():
    """그림 3-3: Qwen2.5-VL-3B 비전 인코더 블록 출력 최댓값, 진단 집합 100장, bf16, 교정 전·잔차 재조정 뒤(개정 42 ①)."""
    d = J("env6/qwen_block_profile.json")
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    for k, lab, col, mk in (("before", "uncorrected", COL["fp16"], "o"), ("after", "RR (c = 1/4)", COL["R"], "s")):
        pb = [b for b in d[k]["per_block"] if b["block"] != "tower_out"]
        ax.plot([b["block"] for b in pb], [b["max_worst"] for b in pb], marker=mk, ms=3, lw=1.2, color=col, label=lab)
    ax.axhline(65504, color=COL["fp16"], lw=1, ls="--", label="fp16 limit 65,504"); ax.axhline(32752, color="#333", lw=0.9, label="target 32,752")
    ax.set_yscale("log"); ax.set_xlabel("vision encoder block"); ax.set_ylabel("max |block output| (bf16)")
    ax.set_xlim(-0.5, 31.5)
    ax.legend(loc="lower right", frameon=False, fontsize=7.5, ncol=2)
    save(fig, "fig_block_profile")


def flux_qual():
    """그림 5-6: FLUX.1-schnell 정성 결과 — 운전 장면 평가 프롬프트 1~4번, 원본 fp32·fp16 클리핑 끔·Draw Things 공개 설정·fp16 + RR (개정 44)."""
    from PIL import Image
    import textwrap
    D = C / "env8/flux_qual"
    d = json.load(open(D / "flux_qual.json"))
    rows = [("fp32", "original fp32", None), ("fp16_noclip", "fp16, no clipping", "fp16_noclip"),
            ("drawthings", "Draw Things", "drawthings"), ("resid", "fp16 + RR", "resid")]
    fig, axes = plt.subplots(4, 4, figsize=(7.2, 7.6))
    for r, (name, lab, key) in enumerate(rows):
        for i in range(4):
            ax = axes[r][i]; ax.imshow(Image.open(D / f"{name}_{i}.png")); ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r == 0:
                desc = d["prompts"][i].split(": ", 1)[1]                      # 고정 접두어는 캡션에 적고 장면 설명만
                ax.set_title("\n".join(textwrap.wrap(desc, 24)), fontsize=7)
            if i == 0:
                ax.set_ylabel(lab, fontsize=8)
            if key:
                rw = d["rows"][key][i]
                ax.text(0.5, -0.06, "lost (NaN/Inf)" if not rw["finite"] else f"rel. err {rw['rel']:#.3g}", transform=ax.transAxes,
                        ha="center", va="top", fontsize=7)
    fig.subplots_adjust(wspace=0.04, hspace=0.18)
    save(fig, "fig_flux_qual")


if __name__ == "__main__":
    schematic(); calib_c(); fidelity(); deploy(); teaser(); remedies(); flow(); qwen_qual(); block_profile(); flux_qual()
