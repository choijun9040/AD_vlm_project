"""개정 43 ①② — FLUX.1-schnell: 진단 표본 수·시드와 안전 여유의 민감도. 2026-11-16, 결과 보기 전 등록.

① pool:   원고 진단 프롬프트(PartiPrompts 101~200번, flux_prompts_calib.pt 그대로) + 201~1,100번(flux_embed.py로 같은 설정) = 1,000개 풀(개정 43 보완 2).
          변환기 bf16 연산 단위 측정(4스텝 전부, cmp_flux.py와 같은 생성 설정)에서 입력별로 **흐름 연산**(cmp_flux.py의 블록 안 연산 제외
          규칙과 같다)의 최댓값 → N·시드를 다시 뽑아 c 분포(diag_sensitivity.analyze).
② margin: 평가 프롬프트 1~100번(flux_prompts.pt 그대로), 무교정 fp32(TF32 끔) 4스텝 최종 잠재 기준, 잔차 재조정 fp16(diffusers 자르기 끔)을
          c 목록으로. 잔차 재조정은 c마다 bf16 체크포인트를 다시 읽어 fp32에서 적용한 뒤 fp16으로 바꾼다. 지표: 최종 잠재 상대 오차, 복호 PSNR.
환경: venv_gemma(torch 2.11.0+cu128) + PYTHONPATH=/workspace/pylib_diffusers041(diffusers 0.41.0) — 개정 42와 같다.

    python scripts/sens_flux.py pool --emb eval_results/cmp/flux_prompts_calib.pt,eval_results/cmp/env7/flux_prompts_pool.pt,eval_results/cmp/env7/flux_prompts_pool2.pt --out eval_results/cmp/env7/sens_flux.json
    python scripts/sens_flux.py margin --emb eval_results/cmp/flux_prompts.pt --c_list 0.25,0.125,0.0625 --out eval_results/cmp/env7/margin_flux.json
"""
import argparse, gc, json, math, sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import headroom_ext as HX                                       # noqa: E402
from cmp_flux import REPO, apply_resid_flux, no_diffusers_clip   # noqa: E402
from diag_sensitivity import analyze                            # noqa: E402

FP16_MAX, TARGET = 65504.0, 2.0
INNER = (".ff.net.0", ".ff_context.net.0", ".proj_mlp", ".act_mlp", ".attn.norm_q", ".attn.norm_k", ".attn.norm_added_q",
         ".attn.norm_added_k", ".attn.to_q", ".attn.to_k", ".attn.to_v", ".attn.add_q_proj", ".attn.add_k_proj", ".attn.add_v_proj")


def is_inner(pt):                                                # cmp_flux.py와 같은 규칙
    return any(k in pt.split("::")[0] + "." for k in INNER) or pt.split("::")[0].endswith(".attn")


def setup():
    from huggingface_hub import snapshot_download
    from diffusers import FluxPipeline, FluxTransformer2DModel, AutoencoderKL
    local = snapshot_download(REPO, allow_patterns=["model_index.json", "scheduler/*", "transformer/*", "vae/*"])
    vae = AutoencoderKL.from_pretrained(local, subfolder="vae", torch_dtype=torch.float32).to("cuda").eval()
    load_tr = lambda: FluxTransformer2DModel.from_pretrained(local, subfolder="transformer", torch_dtype=torch.bfloat16).to("cuda").eval()
    global load_tr_cpu
    load_tr_cpu = lambda: FluxTransformer2DModel.from_pretrained(local, subfolder="transformer", torch_dtype=torch.bfloat16).eval()
    tr = load_tr()
    pipe = FluxPipeline.from_pretrained(local, transformer=tr, vae=vae, text_encoder=None, text_encoder_2=None,
                                        tokenizer=None, tokenizer_2=None, torch_dtype=torch.bfloat16)
    return pipe, vae, tr, load_tr


def make_latents_of(pipe):
    @torch.no_grad()
    def latents_of(item):
        E, i = item
        tr = pipe.transformer; dt = next(tr.parameters()).dtype
        return pipe(prompt_embeds=E["prompt_embeds"][i].to("cuda", dt), pooled_prompt_embeds=E["pooled"][i].to("cuda", dt),
                    num_inference_steps=4, guidance_scale=0.0, height=1024, width=1024,
                    generator=torch.Generator("cuda").manual_seed(int(E.get("start", 0)) + i), output_type="latent").images
    return latents_of


def pool(a):
    import resume as RS
    RS.setup(a.out)                                              # 이어 하기 — 연산 단위 측정을 50개마다 저장(감시가 다시 걸 때)
    pipe, vae, tr, _ = setup()
    latents_of = make_latents_of(pipe)
    embs = [torch.load(p) for p in a.emb.split(",")]
    items = [(E, i) for E in embs for i in range(len(E["prompts"]))]
    assert len(embs[0]["prompts"]) == 100 and (a.rev44 or int(embs[0].get("start", -1)) == 100)   # 앞 100개 = 진단 집합
    ops = HX.profile_ops(tr, items, lambda m, it: latents_of(it), FP16_MAX, TARGET, tag=Path(a.out).stem, return_vals=True)
    stream = [k for k, v in ops["vals"].items() if not is_inner(k) and max(v) > 0]
    per = [max(ops["vals"][k][j] for k in stream) for j in range(len(items))]
    d = {"target": "flux_schnell", "inputs": [E.get("source") for E in embs], "n_stream_ops": len(stream),
         "global_point": ops["global_max"]["point"], "per_input_max": per}
    if a.rev44:                                                  # 개정 44: 진단 100 + 후보 500(진단 제외), 재표집은 후보에서
        from rev44_reanalyze import analyze as analyze44
        d["analysis_rev44"] = analyze44(per)
    else:
        d["analysis"] = analyze(d)
    Path(a.out).write_text(json.dumps(d, ensure_ascii=False, indent=1))
    print(json.dumps(d.get("analysis_rev44") or d.get("analysis"), ensure_ascii=False, indent=1)); RS.done(); print(f"저장: {a.out}")


def margin(a):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    import diffusers
    pipe, vae, tr, load_tr = setup()
    latents_of = make_latents_of(pipe)
    E = torch.load(a.emb); n = min(a.n, len(E["prompts"]))

    @torch.no_grad()
    def decode(lat):
        lat = pipe._unpack_latents(lat.cuda().float(), 1024, 1024, pipe.vae_scale_factor)
        return vae.decode(lat / vae.config.scaling_factor + vae.config.shift_factor).sample.float().cpu()

    tr.float()
    ref = [latents_of((E, i)).float().cpu() for i in range(n)]
    ref_img = [decode(l) for l in ref]
    res = {"n": n, "tf32": False, "torch": torch.__version__, "diffusers": diffusers.__version__, "gpu": torch.cuda.get_device_name(0), "runs": {}}
    for c in [float(x) for x in a.c_list.split(",")]:
        # 2026-11-17: 옛 변환기(fp32 기준, 약 48 GB)를 먼저 해제하고, 새 변환기는 CPU에서 fp32 → 잔차 재조정 → fp16으로 바꾼 뒤 GPU로 옮긴다
        # (GPU에서 .float() 하면 옛 변환기와 겹쳐 메모리가 부족했다). 2의 거듭제곱 곱과 fp16 변환은 CPU·GPU 결과가 같다.
        pipe.transformer = None; del tr; gc.collect(); torch.cuda.empty_cache()
        # 2026-11-17 03:2x: 원고(cmp_flux.py·flux_qual.py)와 같은 순서 — 원본을 먼저 fp16으로 바꾼 뒤 c를 곱한다(fp16에서 2의 거듭제곱 곱).
        # fp32에서 c를 곱한 뒤 fp16으로 바꾸면 작은 가중치의 반올림이 달라 프롬프트 3번 오차가 0.0568(원고 0.0602)로 달라졌다.
        tr = load_tr().half(); apply_resid_flux(tr, c); pipe.transformer = tr
        bad, errs, psnr = 0, [], []
        with no_diffusers_clip():
            for i in range(n):
                l = latents_of((E, i)).float().cpu()
                if not torch.isfinite(l).all():
                    bad += 1; continue
                errs.append(float((l.double() - ref[i].double()).norm() / ref[i].double().norm()))
                mse = float((((decode(l) + 1) / 2).clamp(0, 1) - ((ref_img[i] + 1) / 2).clamp(0, 1)).pow(2).mean())
                psnr.append(10 * math.log10(1 / mse) if mse > 0 else float("inf"))
        fe, fp = sorted(errs), sorted(psnr)
        q = lambda s, f: s[min(len(s) - 1, int(f * len(s)))] if s else None
        res["runs"][f"{c:g}"] = {"c": c, "nonfinite": bad, "rel_err": {"median": q(fe, .5), "max": fe[-1] if fe else None},
                                 "psnr_db": {"median": q(fp, .5), "min": fp[0] if fp else None}}
        print(f"[c={c:g}] 비유한 {bad}/{n} · 잠재 상대 오차 중앙 {q(fe, .5)} · 최대 {fe[-1] if fe else None} · PSNR 중앙 {q(fp, .5)}", flush=True)
        Path(a.out + ".partial").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1)); Path(a.out + ".partial").unlink(missing_ok=True)
    print(f"저장: {a.out}")


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("mode", choices=["pool", "margin"])
    ap.add_argument("--emb", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--c_list", default="0.25,0.125,0.0625")
    ap.add_argument("--rev44", action="store_true", help="개정 44: 진단 임베딩의 시작 번호 가정을 풀고, 후보 집합 = 진단 뒤 500개(진단 제외)로 분석")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    (pool if a.mode == "pool" else margin)(a)


if __name__ == "__main__":
    main()
