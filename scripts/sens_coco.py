"""개정 43 보완 3 — SDXL VAE COCO 재구성(인코더·디코더): 진단 표본 수·시드(①)와 안전 여유(②). 2026-11-16, 결과 보기 전 등록.

① pool:  COCO train2017 S3 목록 순서 앞 1,000장(앞 100장 = 원고 진단 집합). 자르기는 원고와 같다(RandomCrop 256, 시드 = 이름 순 번호).
         인코더(인코더 + quant_conv) bf16 입력별 최댓값 — sdxl_encoder_resid.py처럼 1e30 미만 연산만;
         디코더 — 원래 VAE fp32 인코더 분포 평균 → post_quant_conv·디코더 bf16 입력별 최댓값(cmp_sdxl_calib_coco.py처럼 모든 연산).
         N·시드를 다시 뽑아 c 분포(diag_sensitivity.analyze).
② plans: 원고 인코더 계획(sdxl_enc_resid_plan_coco.json)의 c만 바꾼 사본을 만든다 — 평가는 cmp_sdxl_coco.py가 한다(사슬 rev43d.sh).

    python scripts/sens_coco.py pool --images /dev/shm/coco/train1000 --out eval_results/cmp/env7/sens_coco.json
    python scripts/sens_coco.py plans --plan eval_results/cmp/env7/sdxl_enc_resid_plan_coco.json --c_list 0.0625,0.03125,0.015625 --out_dir eval_results/cmp/env7
"""
import argparse, copy, json, sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import headroom_ext as HX                                       # noqa: E402
from diag_sensitivity import analyze                            # noqa: E402
from sdxl_encoder_resid import EncWrap                          # noqa: E402

FP16_MAX, TARGET = 65504.0, 2.0


def pool(a):
    import resume as RS
    RS.setup(a.out)                                              # 이어 하기 — 연산 단위 측정을 50개마다 저장(감시가 다시 걸 때)
    from diffusers import AutoencoderKL
    from torchvision import transforms
    from PIL import Image
    files = sorted(Path(a.images).glob("*.jpg"))
    assert len(files) == 1000, len(files)
    crop, to_t = transforms.RandomCrop(256, pad_if_needed=True), transforms.ToTensor()
    xs = []
    for i, f in enumerate(files):
        torch.manual_seed(i)
        xs.append((to_t(crop(Image.open(f).convert("RGB"))) * 2 - 1)[None])          # [-1,1]
    vae = AutoencoderKL.from_pretrained("stabilityai/sdxl-vae", torch_dtype=torch.float32).cuda().eval()
    with torch.no_grad():
        lat = [vae.encode(x.cuda()).latent_dist.mean.cpu() for x in xs]               # 디코더 입력(fp32 인코더)
    out = {"images": f"COCO train2017 {files[0].name}~{files[-1].name} ({len(files)}장)", "first100": [f.name for f in files[:100]]}
    # 인코더
    wb = copy.deepcopy(EncWrap(vae)).to(torch.bfloat16)
    with torch.no_grad():
        ops = HX.profile_ops(wb, xs, lambda m, x: m(x.cuda().to(torch.bfloat16)), FP16_MAX, TARGET, tag=Path(a.out).stem + "_enc", return_vals=True)
    keys = [k for k, v in ops["vals"].items() if max(v) < 1e30]
    enc = {"per_input_max": [max(ops["vals"][k][j] for k in keys) for j in range(len(xs))], "global_point": ops["global_max"]["point"]}
    enc["analysis"] = analyze(enc)
    del wb, ops; torch.cuda.empty_cache()
    # 디코더
    mb = vae.to(torch.bfloat16)
    with torch.no_grad():
        cache = [mb.post_quant_conv(z.cuda().to(torch.bfloat16)) for z in lat]
        ops = HX.profile_ops(mb.decoder, cache, lambda m, x: m(x), FP16_MAX, TARGET, tag=Path(a.out).stem + "_dec")
    dec = {"per_input_max": ops["per_input_max"], "global_point": ops["global_max"]["point"]}
    dec["analysis"] = analyze(dec)
    out.update({"encoder": enc, "decoder": dec})
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({"encoder": enc["analysis"], "decoder": dec["analysis"]}, ensure_ascii=False, indent=1)); RS.done(); print(f"저장: {a.out}")


def plans(a):
    ep = json.loads(Path(a.plan).read_text())
    for c in [float(x) for x in a.c_list.split(",")]:
        q = copy.deepcopy(ep); q["c"] = c; q["saved"]["c"] = c
        p = Path(a.out_dir) / f"enc_plan_c{c:g}.json"; p.write_text(json.dumps(q, ensure_ascii=False, indent=1)); print(f"저장: {p}")


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("mode", choices=["pool", "plans"])
    ap.add_argument("--images", default="/dev/shm/coco/train1000")
    ap.add_argument("--plan", default=None)
    ap.add_argument("--c_list", default="0.0625,0.03125,0.015625")
    ap.add_argument("--out_dir", default="eval_results/cmp/env7")
    ap.add_argument("--out", default="eval_results/cmp/env7/sens_coco.json")
    a = ap.parse_args()
    (pool if a.mode == "pool" else plans)(a)


if __name__ == "__main__":
    main()
