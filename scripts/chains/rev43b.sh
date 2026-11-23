#!/bin/bash
# 개정 43 보완 — SDXL VAE의(FLUX는 rev43c.sh) 진단 표본 수·시드(①)와 안전 여유(②). 2026-11-16 (결과 보기 전 등록: 개정 43 보완)
# 내려받기·FLUX 추가 임베딩은 바로, GPU를 많이 쓰는 단계는 VLM 사슬(rev43)이 끝난 뒤. 끝난 단계는 결과 파일이 있으면 건너뛴다.
set -u
cd /workspace/vlm_project_2
export HF_HOME=/dev/shm/hf PYTHONPATH=/workspace/pylib_diffusers041 OMP_NUM_THREADS=8
PY=/workspace/venv_gemma/bin/python; O=eval_results/cmp/env7
mkdir -p $O logs
log(){ echo "[$(date '+%F %T')] $*"; }
run(){ local out=$1; shift; if [ -f "$out" ]; then log "건너뜀 $out"; else log "시작 $out"; "$@" || { log "실패 $out"; return 1; }; log "끝 $out"; fi; }
log "내려받기"
$PY - >> logs/rev43b_dl.log 2>&1 <<'PYEOF'
from huggingface_hub import snapshot_download
snapshot_download("stabilityai/stable-diffusion-xl-base-1.0", allow_patterns=["model_index.json", "scheduler/*", "unet/*fp16.safetensors", "unet/config.json",
                  "text_encoder/*fp16.safetensors", "text_encoder/config.json", "text_encoder_2/*fp16.safetensors", "text_encoder_2/config.json",
                  "tokenizer/*", "tokenizer_2/*", "vae/config.json"])
snapshot_download("stabilityai/sdxl-vae", revision="6f5909a7")
print("내려받기 끝")
PYEOF
tail -1 logs/rev43b_dl.log
# 2026-11-16 사용자 「동시 실행으로 진행」: VLM 사슬(Gemma)과 동시에 돈다 — VAE·Qwen은 메모리가 작고 측정값은 부하와 무관(같은 환경 판정으로 확인)
log "GPU 단계 시작"
run $O/sens_qwen1000.json env -u PYTHONPATH bash -c "/workspace/venv_main/bin/python scripts/diag_sensitivity.py qwen --reuse $O/sens_qwen.json --out $O/sens_qwen1000.json >> logs/rev43b_sens_qwen1000.log 2>&1"   # 개정 43 보완 2
run $O/margin_sdxl.json bash -c "$PY scripts/sens_sdxl.py margin --out $O/margin_sdxl.json >> logs/rev43b_margin_sdxl.log 2>&1"
run $O/sens_sdxl.json   bash -c "$PY scripts/sens_sdxl.py pool --out $O/sens_sdxl.json >> logs/rev43b_sens_sdxl.log 2>&1"
# FLUX는 Hugging Face 인증이 필요하다(2026-11-16 접근 거부) — 인증 뒤 scripts/chains/rev43c.sh로 따로
: run $O/margin_flux.json bash -c "$PY scripts/sens_flux.py margin --emb eval_results/cmp/flux_prompts.pt --out $O/margin_flux.json >> logs/rev43b_margin_flux.log 2>&1"
: run $O/sens_flux.json   bash -c "$PY scripts/sens_flux.py pool --emb eval_results/cmp/flux_prompts_calib.pt,$O/flux_prompts_pool.pt --out $O/sens_flux.json >> logs/rev43b_sens_flux.log 2>&1"
log "사슬 끝"
