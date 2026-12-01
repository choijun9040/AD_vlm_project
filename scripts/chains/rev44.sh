#!/bin/bash
# 개정 44 — 확산 모델 평가를 운전 장면 프롬프트로 교체(사전 등록: 개요 개정 44). A100 80GB 하나에서 순서대로. 2026-11-30
#   bash scripts/chains/rev44_setup.sh   (한 번)
#   nohup bash scripts/chains/rev44.sh > logs/rev44.log 2>&1 & echo $! > logs/rev44.pid
# 단계마다 logs/steps/rev44_*.done — 끊겨 다시 걸면 끝난 단계는 건너뛴다.
set -u
cd /workspace/vlm_project_2
. scripts/chains/common.sh
export HF_HOME=${HF_HOME:-/workspace/.hf_home} OMP_NUM_THREADS=8
PY=/workspace/venv44/bin/python; O=eval_results/cmp/env8; P=data/rev44
mkdir -p $O logs
cval(){ $PY -c "import json,sys; d=json.load(open('$1')); print(d$2)"; }
clist(){ $PY - "$1" <<'PY'                                   # 목표 여유 1·2·4배의 c (원고 식, M에서)
import math, sys
M = float(sys.argv[1]); c = lambda t: min(1.0, 2.0 ** math.floor(math.log2(65504.0 / (t * M))))
print(",".join(repr(c(t)) for t in (1, 2, 4)))
PY
}
log "개정 44 사슬 시작 — $(nvidia-smi --query-gpu=name --format=csv,noheader)"
$PY -c 'from huggingface_hub import snapshot_download as s
W = ["*.json", "*.txt"]                                    # 설정·토크나이저 + 실제로 읽는 가중치만(fp16 변형, VAE는 safetensors 하나)
for r, pat in (("stabilityai/stable-diffusion-xl-base-1.0", W + ["tokenizer*/*", "scheduler/*", "unet/diffusion_pytorch_model.fp16.safetensors",
                 "text_encoder/model.fp16.safetensors", "text_encoder_2/model.fp16.safetensors", "vae/diffusion_pytorch_model.fp16.safetensors"]),
               ("stabilityai/sdxl-vae", W + ["diffusion_pytorch_model.safetensors"]), ("madebyollin/sdxl-vae-fp16-fix", W + ["diffusion_pytorch_model.safetensors"])):
    s(r, allow_patterns=pat); print("받음", r)' >> logs/rev44_dl.log 2>&1 || { log "SDXL 내려받기 실패"; exit 1; }

# 0 같은 환경 판정 — 기존 SDXL 생성 잠재(PartiPrompts 1~100)를 c = 1/64로: 상대 오차 중앙 0.0026167312625975814와 0.0005 이내
step rev44_sameenv $O/sameenv_sdxl.json -- bash -c "$PY scripts/sens_sdxl.py margin --latents data/rev44/old_sdxl_gen_cmp.latents.pt --c_list 0.015625 --out $O/sameenv_sdxl.json >> logs/rev44_sameenv.log 2>&1" || exit 1
log "같은 환경 판정: $(cval $O/sameenv_sdxl.json "['runs']['0.015625']['rel_err']['median']") (기준 0.0026167312625975814)"

# ── SDXL 생성 경로 ──
step rev44_sdxl_calib $O/sdxl_calib.json -- bash -c "$PY scripts/cmp_sdxl_calib.py --tsv $P/prompts_diag.tsv --start 0 --n 100 --label 'rev44 진단(nuScenes 학습 장면 설명)' --out $O/sdxl_calib.json >> logs/rev44_sdxl.log 2>&1" || exit 1
CS=$(cval $O/sdxl_calib.json "['c']"); MS=$(cval $O/sdxl_calib.json "['max_worst']"); log "SDXL M=$MS c=$CS"
step rev44_sdxl_gen $O/sdxl_gen_cmp.json -- bash -c "$PY scripts/cmp_sdxl_gen.py --tsv $P/prompts_eval.tsv --n 149 --no_tf32 --c $CS --label 'rev44 평가(DriveLM 검증 149개 장면 설명)' --out $O/sdxl_gen_cmp.json >> logs/rev44_sdxl.log 2>&1" || exit 1
step rev44_sdxl_bf16 $O/sdxl_gen_bf16.json -- bash -c "$PY scripts/sdxl_gen_bf16.py --latents $O/sdxl_gen_cmp.latents.pt --out $O/sdxl_gen_bf16.json >> logs/rev44_sdxl.log 2>&1" || exit 1
step rev44_sdxl_auto $O/auto_resid_vae.json -- bash -c "$PY scripts/test_auto_resid_vae.py --latents $O/sdxl_calib.latents.pt --eq_latents $O/sdxl_gen_cmp.latents.pt --out $O/auto_resid_vae.json >> logs/rev44_sdxl.log 2>&1" || exit 1
step rev44_sdxl_view $O/sdxl_gen_view.png -- bash -c "$PY scripts/cmp_sdxl_view.py --latents $O/sdxl_gen_cmp.latents.pt --c $CS --out $O/sdxl_gen_view.png >> logs/rev44_sdxl.log 2>&1" || exit 1
step rev44_sdxl_margin $O/margin_sdxl.json -- bash -c "$PY scripts/sens_sdxl.py margin --latents $O/sdxl_gen_cmp.latents.pt --c_list $(clist $MS) --out $O/margin_sdxl.json >> logs/rev44_sdxl.log 2>&1" || exit 1
step rev44_sdxl_sens $O/sens_sdxl.json -- bash -c "$PY scripts/sens_sdxl.py pool --tsv $P/prompts_cand.tsv --extra_start 0 --extra_n 500 --rev44 --calib_lat $O/sdxl_calib.latents.pt --label 'rev44 진단 100 + 후보 500(진단 제외)' --out $O/sens_sdxl.json >> logs/rev44_sdxl.log 2>&1" || exit 1

# ── FLUX.1-schnell ── (게이트 모델: HF 로그인 뒤. 로그인 전이면 기다린다 — SDXL 단계는 먼저 진행)
until $PY -c 'from huggingface_hub import snapshot_download as s; s("black-forest-labs/FLUX.1-schnell", allow_patterns=["model_index.json","scheduler/*","transformer/*","vae/*","text_encoder/*","text_encoder_2/*","tokenizer/*","tokenizer_2/*"]); print("받음 FLUX")' >> logs/rev44_dl.log 2>&1; do
  log "FLUX 내려받기 실패 — HF 로그인 기다림(5분 뒤 다시)"; sleep 300; done
for s in diag:100 eval:149 cand:500; do n=${s%%:*}; k=${s##*:}
  step rev44_flux_emb_$n $O/flux_prompts_$n.pt -- bash -c "$PY scripts/flux_embed.py --tsv $P/prompts_$n.tsv --start 0 --n $k --label $P/prompts_$n.tsv --out $O/flux_prompts_$n.pt >> logs/rev44_flux.log 2>&1" || exit 1
done
step rev44_flux_calib $O/flux_calib.json -- bash -c "$PY scripts/cmp_flux.py --emb $O/flux_prompts_diag.pt --calib_only --out $O/flux_calib.json >> logs/rev44_flux.log 2>&1" || exit 1
CF=$(cval $O/flux_calib.json "['diagnosis_bf16']['c']"); MF=$(cval $O/flux_calib.json "['diagnosis_bf16']['max_worst']"); log "FLUX M=$MF c=$CF"
step rev44_flux_main $O/flux_rev35.json -- bash -c "$PY scripts/flux_rev35.py --emb $O/flux_prompts_eval.pt --calib $O/flux_calib.json --n 149 --out $O/flux_rev35.json >> logs/rev44_flux.log 2>&1" || exit 1
step rev44_flux_auto $O/auto_resid_flux.json -- bash -c "$PY scripts/test_auto_resid_flux.py --emb $O/flux_prompts_diag.pt --n 100 --out $O/auto_resid_flux.json >> logs/rev44_flux.log 2>&1" || exit 1
step rev44_flux_qual $O/flux_qual/flux_qual.json -- bash -c "$PY scripts/flux_qual.py --emb $O/flux_prompts_eval.pt --calib $O/flux_calib.json --n 4 --out $O/flux_qual >> logs/rev44_flux.log 2>&1" || exit 1
step rev44_flux_margin $O/margin_flux.json -- bash -c "$PY scripts/sens_flux.py margin --emb $O/flux_prompts_eval.pt --n 149 --c_list $(clist $MF) --out $O/margin_flux.json >> logs/rev44_flux.log 2>&1" || exit 1
step rev44_flux_sens $O/sens_flux.json -- bash -c "$PY scripts/sens_flux.py pool --rev44 --emb $O/flux_prompts_diag.pt,$O/flux_prompts_cand.pt --out $O/sens_flux.json >> logs/rev44_flux.log 2>&1" || exit 1
log "개정 44 사슬 끝"
