"""개정 43 ①② — SDXL VAE 디코더(생성 잠재): 진단 표본 수·시드와 안전 여유의 민감도. 2026-11-16, 결과 보기 전 등록.

① pool:   원고 진단 잠재(PartiPrompts 101~200번, sdxl_calib.latents.pt 그대로) + 같은 생성 설정의 201~1,100번(시드 = 번호) = 1,000개 풀(개정 43 보완 2).
          원래 디코더(post_quant_conv 뒤) bf16 연산 단위 측정의 입력별 최댓값 → N·시드를 다시 뽑아 c 분포(diag_sensitivity.analyze).
② margin: 평가 잠재(1~100번, sdxl_gen_cmp.latents.pt 그대로), 원래 VAE fp32(TF32 끔) 기준, 잔차 재조정 fp16을 c 목록으로.
          지표는 sdxl_gen_bf16.py와 같다(복호 이미지 상대 오차 중앙·최대, [0,1] PSNR 중앙·최소).
환경: venv_gemma(torch 2.11.0+cu128) + PYTHONPATH=/workspace/pylib_diffusers041(diffusers 0.41.0), sdxl-vae 판 6f5909a7.

    python scripts/sens_sdxl.py pool --tsv data/PartiPrompts.tsv --calib_lat eval_results/cmp/sdxl_calib.latents.pt --out eval_results/cmp/env7/sens_sdxl.json
    python scripts/sens_sdxl.py margin --latents eval_results/cmp/sdxl_gen_cmp.latents.pt --c_list 0.03125,0.015625,0.0078125 --out eval_results/cmp/env7/margin_sdxl.json
"""
import argparse, copy, csv, json, math, sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import headroom_ext as HX                                       # noqa: E402
from diag_sensitivity import analyze                            # noqa: E402
from sdxl_gen_bf16 import apply_resid_vae, REV_VAE               # noqa: E402

FP16_MAX, TARGET = 65504.0, 2.0
EXTRA_START, EXTRA_N = 200, 900                                 # 개정 43 보완 2: 풀 1,000개(101~1,100번)


def vae32():
    from diffusers import AutoencoderKL
    return AutoencoderKL.from_pretrained("stabilityai/sdxl-vae", revision=REV_VAE, torch_dtype=torch.float32).to("cuda").eval()


def pool(a):
    import resume as RS
    RS.setup(a.out)                                              # 이어 하기 — 연산 단위 측정을 50개마다 저장(감시가 다시 걸 때)
    v = vae32()
    lat = list(torch.load(a.calib_lat))
    assert len(lat) == 100
    ext = Path(a.out).with_suffix(".extra_latents.pt")
    if ext.exists():
        more = torch.load(ext)
    else:                                                        # cmp_sdxl_calib.py와 같은 생성 설정
        from diffusers import StableDiffusionXLPipeline
        with open(a.tsv, newline="") as f:
            prompts = [r["Prompt"] for r in csv.DictReader(f, delimiter="\t")][a.extra_start:a.extra_start + a.extra_n]
        pipe = StableDiffusionXLPipeline.from_pretrained("stabilityai/stable-diffusion-xl-base-1.0", torch_dtype=torch.float16,
                                                         variant="fp16", use_safetensors=True, vae=v).to("cuda")
        more = []
        for i, p in enumerate(prompts):
            out = pipe(prompt=p, num_inference_steps=30, guidance_scale=5.0, height=1024, width=1024,
                       generator=torch.Generator("cuda").manual_seed(a.extra_start + i), output_type="latent")
            more.append((out.images.float() / v.config.scaling_factor).cpu())
            if (i + 1) % 50 == 0:
                print(f"  생성 {i + 1}/{len(prompts)}", flush=True)
        torch.save(more, ext)
        del pipe; torch.cuda.empty_cache()
    lat += list(more)
    mb = v.to(torch.bfloat16)
    with torch.no_grad():
        cache = [mb.post_quant_conv(z.cuda().to(torch.bfloat16)) for z in lat]
    ops = HX.profile_ops(mb.decoder, cache, lambda m, x: m(x), FP16_MAX, TARGET, tag=Path(a.out).stem)
    d = {"target": "sdxl_vae_decoder", "inputs": a.label or f"PartiPrompts 101~200번(원고 진단) + {a.extra_start + 1}~{a.extra_start + a.extra_n}번",
         "global_point": ops["global_max"]["point"], "per_input_max": ops["per_input_max"]}
    if a.rev44:                                                  # 개정 44: 진단 100 + 후보 extra_n(진단 제외)
        from rev44_reanalyze import analyze as analyze44
        d["analysis_rev44"] = analyze44(d["per_input_max"][:100] + d["per_input_max"][100:100 + a.extra_n]) if a.extra_n == 500 else None
    else:
        d["analysis"] = analyze(d)
    Path(a.out).write_text(json.dumps(d, ensure_ascii=False, indent=1))
    print(json.dumps(d.get("analysis_rev44") or d.get("analysis"), ensure_ascii=False, indent=1)); RS.done(); print(f"저장: {a.out}")


def margin(a):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    import diffusers
    lat = torch.load(a.latents)
    v = vae32()
    with torch.no_grad():
        ref = [v.decode(z.cuda()).sample.float().cpu() for z in lat]
    res = {"n": len(lat), "latents": a.latents, "tf32": False, "torch": torch.__version__, "diffusers": diffusers.__version__,
           "gpu": torch.cuda.get_device_name(0), "rev_vae": REV_VAE, "runs": {}}
    for c in [float(x) for x in a.c_list.split(",")]:
        r = copy.deepcopy(v); apply_resid_vae(r, c, eps=True); r = r.half()
        bad, errs, psnr = 0, [], []
        with torch.no_grad():
            for z, y in zip(lat, ref):
                o = r.decode(z.cuda().half()).sample.float().cpu()
                if not torch.isfinite(o).all():
                    bad += 1; continue
                errs.append(float((o.double() - y.double()).norm() / y.double().norm()))
                mse = float((((o + 1) / 2).clamp(0, 1) - ((y + 1) / 2).clamp(0, 1)).pow(2).mean())
                psnr.append(10 * math.log10(1 / mse) if mse > 0 else float("inf"))
        fe, fp = sorted(errs), sorted(psnr)
        q = lambda s, f: s[min(len(s) - 1, int(f * len(s)))] if s else None
        res["runs"][f"{c:g}"] = {"c": c, "nonfinite": bad, "rel_err": {"median": q(fe, .5), "max": fe[-1] if fe else None},
                                 "psnr_db": {"median": q(fp, .5), "min": fp[0] if fp else None}}
        print(f"[c={c:g}] 비유한 {bad}/{len(lat)} · 상대 오차 중앙 {q(fe, .5)} · 최대 {fe[-1] if fe else None} · PSNR 중앙 {q(fp, .5)}", flush=True)
        del r; torch.cuda.empty_cache()
        Path(a.out + ".partial").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1)); Path(a.out + ".partial").unlink(missing_ok=True)
    print(f"저장: {a.out}")


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("mode", choices=["pool", "margin"])
    ap.add_argument("--tsv", default="data/PartiPrompts.tsv")
    ap.add_argument("--extra_start", type=int, default=EXTRA_START, help="후보 프롬프트 시작 행(0부터) = 생성 시드 시작. 개정 44: 0")
    ap.add_argument("--extra_n", type=int, default=EXTRA_N, help="후보 프롬프트 수. 개정 44: 500(진단 제외)")
    ap.add_argument("--rev44", action="store_true", help="개정 44 분석: 후보 집합 = 진단 뒤 extra_n개(진단 제외), 재표집은 후보 집합에서")
    ap.add_argument("--label", default=None, help="결과 파일의 입력 출처 표기")
    ap.add_argument("--calib_lat", default="eval_results/cmp/sdxl_calib.latents.pt")
    ap.add_argument("--latents", default="eval_results/cmp/sdxl_gen_cmp.latents.pt")
    ap.add_argument("--c_list", default="0.03125,0.015625,0.0078125")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    (pool if a.mode == "pool" else margin)(a)


if __name__ == "__main__":
    main()
