#!/bin/bash
# 개정 44 — 새 A100 인스턴스 환경(원고 4장의 버전: torch 2.11.0, diffusers 0.41.0). 공용 환경이 아니라 /workspace/venv44에만 설치. 2026-11-30
set -eu
cd /workspace
[ -d venv44 ] || python3 -m venv venv44
. venv44/bin/activate
pip install -q --upgrade pip
pip install -q "torch==2.11.0" "torchvision" --index-url https://download.pytorch.org/whl/cu128
pip install -q "diffusers==0.41.0" transformers accelerate sentencepiece protobuf safetensors huggingface_hub pillow numpy
python - <<'PY'
import torch, diffusers, transformers
print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(0))
print("diffusers", diffusers.__version__, "transformers", transformers.__version__)
PY
echo "다음: huggingface-cli login (FLUX.1-schnell 게이트) 뒤 bash scripts/chains/rev44.sh"
