#!/bin/bash
# 개정 43 보완 — FLUX.1-schnell의 진단 표본 수·시드(①)와 안전 여유(②). Hugging Face 인증 뒤 실행. 2026-11-16
# 내려받기·추가 임베딩(201~400번)은 바로, GPU를 많이 쓰는 단계는 SDXL 사슬(rev43b)이 끝난 뒤.
set -u
cd /workspace/vlm_project_2
export HF_HOME=/dev/shm/hf PYTHONPATH=/workspace/pylib_diffusers041 OMP_NUM_THREADS=8
export HF_TOKEN_PATH=/workspace/.hf_home/token          # 2026-11-16 재부팅 뒤 사용자 로그인(서버 디스크) — 모델 캐시는 램 디스크 그대로
PY=/workspace/venv_gemma/bin/python; O=eval_results/cmp/env7
mkdir -p $O logs
log(){ echo "[$(date '+%F %T')] $*"; }
run(){ local out=$1; shift; if [ -f "$out" ]; then log "건너뜀 $out"; else log "시작 $out"; "$@" || { log "실패 $out"; return 1; }; log "끝 $out"; fi; }
log "내려받기"
$PY -c 'from huggingface_hub import snapshot_download as s; s("black-forest-labs/FLUX.1-schnell", allow_patterns=["model_index.json","scheduler/*","transformer/*","vae/*","text_encoder/*","text_encoder_2/*","tokenizer/*","tokenizer_2/*"]); print("내려받기 끝")' >> logs/rev43c_dl.log 2>&1 || { log "내려받기 실패 — 인증 확인"; exit 1; }
run $O/flux_prompts_pool.pt bash -c "$PY scripts/flux_embed.py --tsv data/PartiPrompts.tsv --start 200 --n 200 --out $O/flux_prompts_pool.pt >> logs/rev43c_embed.log 2>&1" || exit 1
run $O/flux_prompts_pool2.pt bash -c "$PY scripts/flux_embed.py --tsv data/PartiPrompts.tsv --start 400 --n 700 --out $O/flux_prompts_pool2.pt >> logs/rev43c_embed.log 2>&1" || exit 1   # 개정 43 보완 2
log "VLM·SDXL·COCO 사슬 끝 기다림(FLUX는 GPU를 혼자 쓴다)"
. scripts/chains/rev43_lib.sh
until complete43 rev43 && complete43 rev43b && complete43 rev43d; do sleep 60; done   # 결과 파일 기준
run $O/margin_flux.json bash -c "$PY scripts/sens_flux.py margin --emb eval_results/cmp/flux_prompts.pt --out $O/margin_flux.json >> logs/rev43c_margin_flux.log 2>&1"
run $O/sens_flux.json   bash -c "$PY scripts/sens_flux.py pool --emb eval_results/cmp/flux_prompts_calib.pt,$O/flux_prompts_pool.pt,$O/flux_prompts_pool2.pt --out $O/sens_flux.json >> logs/rev43c_sens_flux.log 2>&1"
log "사슬 끝"
