# 개정 43 사슬 공통 — 사슬별 결과 파일(모두 있어야 끝). 2026-11-16
O43=eval_results/cmp/env7
declare -A NEED43=(
  [rev43]="$O43/sens_qwen.json $O43/margin_qwen.json $(for m in 31B 26B-A4B; do for t in 1120 280; do echo -n "$O43/sens_gemma_${m}_$t.json $O43/margin_gemma_${m}_$t.json "; done; done)"
  [rev43b]="$O43/sens_qwen1000.json $O43/margin_sdxl.json $O43/sens_sdxl.json"
  [rev43d]="$O43/margin_coco_c0.03125.json $O43/margin_coco_c0.0625.json $O43/margin_coco_c0.015625.json $O43/sens_coco.json"
  [rev43c]="$O43/flux_prompts_pool.pt $O43/flux_prompts_pool2.pt $O43/margin_flux.json $O43/sens_flux.json")
complete43(){ local f; for f in ${NEED43[$1]}; do [ -f $f ] || return 1; done; }
