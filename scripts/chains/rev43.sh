#!/bin/bash
# 개정 43 — 진단 표본 수·시드(①)와 안전 여유(②) 민감도, VLM 다섯 조건. 2026-11-16 (결과 보기 전 등록: thesis_outline 개정 43)
# 끝난 단계는 결과 파일이 있으면 건너뛴다(다시 실행하면 이어 한다).
set -u
cd /workspace/vlm_project_2
PY=/workspace/venv_main/bin/python; PG=/workspace/venv_gemma/bin/python
O=eval_results/cmp/env7; V=data/drivelm_official/val799.jsonl; C=data/drivelm_official/train100.jsonl
mkdir -p $O logs
log(){ echo "[$(date '+%F %T')] $*"; }
run(){ local out=$1; shift; if [ -f "$out" ]; then log "건너뜀 $out"; else log "시작 $out"; "$@" || { log "실패 $out"; return 1; }; log "끝 $out"; fi; }
run $O/sens_qwen.json   bash -c "$PY scripts/diag_sensitivity.py qwen --out $O/sens_qwen.json >> logs/rev43_sens_qwen.log 2>&1"
run $O/margin_qwen.json bash -c "$PY scripts/fidelity_rwqa.py qwen --no_tf32 --forms fp16_resid --c_list 0.5,0.125 --q $V --calib_q $C --out $O/margin_qwen.json >> logs/rev43_margin_qwen.log 2>&1"
for m in 31B 26B-A4B; do for t in 1120 280; do
  D=/workspace/gemma4_vision/gemma-4-$m-it
  run $O/sens_gemma_${m}_$t.json   bash -c "$PG scripts/diag_sensitivity.py gemma --model_dir $D --tokens $t --out $O/sens_gemma_${m}_$t.json >> logs/rev43_sens_gemma_${m}_$t.log 2>&1"
  run $O/margin_gemma_${m}_$t.json bash -c "$PG scripts/fidelity_rwqa.py gemma --model_dir $D --tokens $t --forms fp16_resid --c_list 0.5,0.125 --q $V --calib_q $C --out $O/margin_gemma_${m}_$t.json >> logs/rev43_margin_gemma_${m}_$t.log 2>&1"
done; done
log "사슬 끝"
