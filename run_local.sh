#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  if command -v python3.13 >/dev/null 2>&1; then
    python3.13 -m venv .venv
  elif command -v python3 >/dev/null 2>&1; then
    python3 -m venv .venv
  else
    echo 'Cần Python 3.10–3.13 để tạo môi trường.' >&2
    exit 1
  fi
fi
if ! .venv/bin/python -c 'import torch, torchvision, gradio, omegaconf, timm, einops, accelerate, huggingface_hub, numpy, PIL, requests' >/dev/null 2>&1; then
  .venv/bin/python -m pip install -r requirements.txt
fi
export PYTORCH_ENABLE_MPS_FALLBACK=1
exec .venv/bin/python app.py
