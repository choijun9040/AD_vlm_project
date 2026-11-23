#!/bin/bash
# 개정 43 보완 3 — SDXL VAE COCO 재구성(인코더·디코더)의 진단 표본 수·시드(①)와 안전 여유(②). 2026-11-16 (결과 보기 전 등록)
# 데이터·패키지는 바로, GPU 단계는 SDXL 사슬(rev43b)이 끝난 뒤. FLUX 사슬(rev43c)은 이 사슬이 끝난 뒤.
set -u
cd /workspace/vlm_project_2
export HF_HOME=/dev/shm/hf PYTHONPATH=/workspace/pylib_diffusers041:/workspace/pylib_coco OMP_NUM_THREADS=8
PY=/workspace/venv_gemma/bin/python; O=eval_results/cmp/env7; D=/dev/shm/coco
mkdir -p $O logs $D/train1000
log(){ echo "[$(date '+%F %T')] $*"; }
run(){ local out=$1; shift; if [ -f "$out" ]; then log "건너뜀 $out"; else log "시작 $out"; "$@" || { log "실패 $out"; return 1; }; log "끝 $out"; fi; }
log "패키지(별도 폴더, 공용 환경 아님)"
[ -d /workspace/pylib_coco/lpips ] || $PY -m pip install -q --no-deps --target /workspace/pylib_coco lpips==0.1.4 scikit-image==0.25.2 imageio tifffile lazy_loader >> logs/rev43d_pip.log 2>&1 || { log "패키지 실패"; exit 1; }
$PY -c "import lpips, skimage; print('lpips', lpips.__file__, 'skimage', skimage.__version__)" || exit 1
log "COCO train 앞 1,000장"
if [ "$(ls $D/train1000 | grep -c jpg)" != 1000 ]; then
  (cd $D/train1000 && curl -sSL --retry 5 'https://s3.amazonaws.com/images.cocodataset.org?list-type=2&prefix=train2017/&max-keys=1000' \
    | python3 -c "import sys,re; print('\n'.join(re.findall(r'<Key>(train2017/[0-9]+\.jpg)</Key>', sys.stdin.read())))" > keys.txt \
    && [ $(wc -l < keys.txt) = 1000 ] && while read k; do [ -s $(basename $k) ] || curl -sSL --retry 5 -o $(basename $k) https://s3.amazonaws.com/images.cocodataset.org/$k || exit 1; done < keys.txt \
    && rm keys.txt && [ $(ls *.jpg | wc -l) = 1000 ]) || { log "train 내려받기 실패"; exit 1; }
fi
log "COCO val2017"
if [ ! -d $D/val2017 ] || [ "$(ls $D/val2017 | wc -l)" != 5000 ]; then
  (cd $D && curl -sSL --retry 5 -C - -o val2017.zip https://s3.amazonaws.com/images.cocodataset.org/zips/val2017.zip && unzip -tq val2017.zip && unzip -q -o val2017.zip && rm -f val2017.zip && [ $(ls val2017 | wc -l) = 5000 ]) || { log "val 내려받기 실패"; exit 1; }
fi
$PY scripts/sens_coco.py plans --plan $O/sdxl_enc_resid_plan_coco.json --c_list 0.0625,0.03125,0.015625 --out_dir $O || exit 1
. scripts/chains/rev43_lib.sh
log "SDXL 사슬 끝 기다림(결과 파일 기준)"
until complete43 rev43b; do sleep 60; done
for c in 0.03125 0.0625 0.015625; do
  run $O/margin_coco_c$c.json bash -c "$PY scripts/cmp_sdxl_coco.py --coco $D/val2017 --no_tf32 --lpips_input both --enc_plan $O/enc_plan_c$c.json --dec_c $c --rows resid_full_fp16 --out $O/margin_coco_c$c.json >> logs/rev43d_margin_coco.log 2>&1"
done
run $O/sens_coco.json bash -c "$PY scripts/sens_coco.py pool --images $D/train1000 --out $O/sens_coco.json >> logs/rev43d_sens_coco.log 2>&1"
log "사슬 끝"
