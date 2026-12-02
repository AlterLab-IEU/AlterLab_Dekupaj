#!/usr/bin/env bash
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8 PYTORCH_ENABLE_MPS_FALLBACK=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # install.sh fetched every model
( sleep 3; command -v open >/dev/null && open http://127.0.0.1:8790 || xdg-open http://127.0.0.1:8790 ) &
exec .venv/bin/python server.py
