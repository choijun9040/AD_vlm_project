"""개정 43 ① — 진단 표본 수·추출 시드 민감도. 2026-11-16, 결과 보기 전 등록.

원고의 진단 집합(DriveLM train 전방 카메라 100장, 시드 0)에 같은 풀(4,072장)에서 400장을 더한 500장 풀의 입력별 최댓값을
원고와 같은 조건(공식 처리기 기본값, bf16, 연산 단위 측정)으로 잰다. 그다음 GPU 없이 N = 10·25·50·100·200을 시드 1,000개로
다시 뽑아 c = min(1, 2^⌊log2(32,752/M_N)⌋)의 분포를 센다. 평가 입력(val 799장)은 쓰지 않는다.

    venv_main:  python scripts/diag_sensitivity.py qwen --out eval_results/cmp/sens_qwen.json
    venv_gemma: python scripts/diag_sensitivity.py gemma --model_dir /workspace/gemma4_vision/gemma-4-31B-it --tokens 1120 --out ...
    분석만:     python scripts/diag_sensitivity.py analyze --out eval_results/cmp/sens_qwen.json
"""
import argparse, json, math, random, sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

FP16_MAX, TARGET, POOL_EXTRA, SEED_EXTRA = 65504.0, 2.0, 400, 1
POOL_EXTRA2, SEED_EXTRA2 = 500, 2                              # 개정 43 보완 2: 풀 1,000장
NS, RESAMPLES = (10, 25, 50, 100, 200), 1000                  # N = 500은 뺌(풀의 절반 — 사용자 결정 2026-11-16)


def pool_paths():
    from calib_train100 import train_paths
    from dataloader import build_token_to_images
    base, n_all = train_paths()                                   # 원고의 진단 100장(시드 0) — 앞쪽 100개
    tok = build_token_to_images("data/QA_dataset_nus/v1_0_train_nus.json")
    allp = sorted(str(v["CAM_FRONT"]) for v in tok.values() if "CAM_FRONT" in v)
    rest = sorted(set(allp) - set(base))
    ext1 = random.Random(SEED_EXTRA).sample(rest, POOL_EXTRA)                # 앞 500장은 처음 등록과 같다
    rest2 = sorted(set(rest) - set(ext1))
    return base + ext1 + random.Random(SEED_EXTRA2).sample(rest2, POOL_EXTRA2), n_all


def choose_c(m, target=TARGET):
    return min(1.0, 2.0 ** math.floor(math.log2(FP16_MAX / (target * m))))


def analyze(d):
    v = d["per_input_max"]
    out = {"pool": len(v), "pool_max": max(v), "pool_c": choose_c(max(v)), "diag100_max": max(v[:100]), "diag100_c": choose_c(max(v[:100])),
           "frac_over_fp16max": sum(x > FP16_MAX for x in v) / len(v),
           "quantiles": {q: sorted(v)[min(len(v) - 1, int(q * len(v)))] for q in (0.5, 0.9, 0.99)}, "by_n": {}}
    for n in [n for n in NS if n < len(v)]:
        cs = [choose_c(max(random.Random(s).sample(v, n))) for s in range(RESAMPLES)]
        out["by_n"][n] = {f"{c:g}": k for c, k in sorted(Counter(cs).items())}
    return out


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("which", choices=["qwen", "gemma", "analyze"])
    ap.add_argument("--model_dir", default=None)
    ap.add_argument("--tokens", type=int, default=280)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reuse", default=None, help="이미 잰 풀(json)의 입력별 값을 앞부분으로 다시 쓴다 — 경로가 같아야 한다")
    a = ap.parse_args()
    if a.which == "analyze":
        d = json.load(open(a.out)); d["analysis"] = analyze(d)
        Path(a.out).write_text(json.dumps(d, ensure_ascii=False, indent=1)); print(json.dumps(d["analysis"], ensure_ascii=False, indent=1)); return
    import torch
    from PIL import Image
    import headroom_ext as HX
    import resume as RS
    RS.setup(a.out)                                              # 이어 하기 — 연산 단위 측정을 50개마다 저장(감시가 다시 걸 때)
    paths, n_all = pool_paths()
    old = json.load(open(a.reuse)) if a.reuse else {"paths": [], "per_input_max": []}
    assert old["paths"] == paths[:len(old["paths"])], "재사용할 풀의 경로가 다르다"
    done, paths_all, paths = old["per_input_max"], paths, paths[len(old["paths"]):]
    if a.which == "qwen":                                         # fidelity_rwqa.py와 같은 적재·전처리
        import awq_compat; awq_compat.patch()
        import qwen_vision_mask_cache; qwen_vision_mask_cache.patch()
        import headroom_guard as G
        from transformers import AutoProcessor
        proc = AutoProcessor.from_pretrained(G.BASE_3B)          # 공식 기본값
        tb = G.load_tower("none", G.BASE_3B, "bfloat16", attn=None)
        cache = G.build_cache(proc, paths, "bfloat16", device="cpu")
        fwd = lambda t, x: G.tower_forward(t, x[0].to("cuda", next(t.parameters()).dtype), x[1].to("cuda"))
    else:
        from transformers import AutoImageProcessor
        from probe_gemma4_vision import load_vision, forward_points
        ip = AutoImageProcessor.from_pretrained(a.model_dir, max_soft_tokens=a.tokens)
        tb = load_vision(a.model_dir, "float32")
        try:
            tb.config._attn_implementation = "sdpa"
        except Exception:
            pass
        tb = tb.to(torch.bfloat16)
        cache = []
        for p in paths:
            e = ip(images=[Image.open(p).convert("RGB")], return_tensors="pt")
            cache.append((e["pixel_values"], e["image_position_ids"]))
        fwd = lambda m, x: forward_points(m, x[0], x[1], upcast=False)["final"]
    tag = Path(a.out).stem
    with torch.no_grad():
        ops = HX.profile_ops(tb, cache, fwd, FP16_MAX, TARGET, tag=tag)
    assert ops["per_input_max"] is not None and len(ops["per_input_max"]) == len(paths)
    d = {"which": a.which, "model_dir": a.model_dir, "tokens": a.tokens if a.which == "gemma" else None, "reused": len(done),
         "pool_all": n_all, "paths": paths_all, "global_point": ops["global_max"]["point"], "per_input_max": done + ops["per_input_max"]}
    d["analysis"] = analyze(d)
    Path(a.out).write_text(json.dumps(d, ensure_ascii=False, indent=1))
    print(json.dumps(d["analysis"], ensure_ascii=False, indent=1))
    RS.done(); print(f"저장: {a.out}")


if __name__ == "__main__":
    main()
