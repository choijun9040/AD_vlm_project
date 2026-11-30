"""개정 44: 기존 대상(VLM 다섯 조건, COCO 인코더·디코더)의 후보 집합을 「진단 100개 다음의 첫 500개(기존 순서), 진단 제외」로 다시 정의해
민감도를 다시 계산한다. GPU 없음 — env7/sens_*.json의 입력별 최댓값을 그대로 쓴다. 2026-11-30 (사전 등록: 개요 개정 44).

    python scripts/rev44_reanalyze.py          # → eval_results/cmp/env7/rev44_reanalysis.json
c 결정식·재표집 방식(random.Random(seed).sample, 시드 0~999)은 diag_sensitivity.analyze와 같고, 추출 대상만 후보 집합 500개로 바뀐다.
"""
import json, random, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from diag_sensitivity import choose_c, NS, RESAMPLES                      # noqa: E402

D = Path(__file__).resolve().parent.parent / "eval_results/cmp/env7"
N_DIAG, N_CAND = 100, 500
SRC = {"Qwen2.5-VL-3B": ("sens_qwen1000.json", None), "Gemma 4 26B-A4B · 280": ("sens_gemma_26B-A4B_280.json", None),
       "Gemma 4 26B-A4B · 1,120": ("sens_gemma_26B-A4B_1120.json", None), "Gemma 4 31B · 280": ("sens_gemma_31B_280.json", None),
       "Gemma 4 31B · 1,120": ("sens_gemma_31B_1120.json", None), "SDXL VAE 인코더 (COCO)": ("sens_coco.json", "encoder"),
       "SDXL VAE 디코더 (COCO)": ("sens_coco.json", "decoder")}


def per_input(f, part):
    d = json.load(open(D / f))
    v = (d[part] if part else d)["per_input_max"]
    return list(v.values()) if isinstance(v, dict) else list(v)


def analyze(v):
    diag, cand = v[:N_DIAG], v[N_DIAG:N_DIAG + N_CAND]
    assert len(cand) == N_CAND
    M = max(diag); c_paper = choose_c(M)
    out = {"M": M, "c_paper": c_paper, "cand_n": len(cand), "cand_max": max(cand), "cand_over_M": max(cand) / M,
           "cand_exceed_M": sum(x > M for x in cand), "cand_c": choose_c(max(cand)), "by_n": {}, "same_c": {}}
    for n in NS:
        cs = [choose_c(max(random.Random(s).sample(cand, n))) for s in range(RESAMPLES)]
        out["by_n"][n] = {f"{c:g}": k for c, k in sorted(Counter(cs).items())}
        out["same_c"][n] = sum(c == c_paper for c in cs)
    return out


if __name__ == "__main__":
    res = {"rule": "후보 집합 = 기존 입력별 최댓값의 101~600번째(진단 100개 다음 첫 500개, 진단 제외); 재표집은 후보 집합에서",
           "NS": NS, "resamples": RESAMPLES, "targets": {}}
    for name, (f, part) in SRC.items():
        r = analyze(per_input(f, part)); res["targets"][name] = r
        print(f"{name:24s} M={r['M']:>9,.0f} 후보÷M={r['cand_over_M']:.3f} 초과={r['cand_exceed_M']:>2} 후보c={r['cand_c']:g} 같은c="
              + " ".join(f"{r['same_c'][n]}" for n in NS))
    json.dump(res, open(D / "rev44_reanalysis.json", "w"), ensure_ascii=False, indent=1)
    print("→", D / "rev44_reanalysis.json")
