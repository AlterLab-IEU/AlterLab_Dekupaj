#!/usr/bin/env bash
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8 PYTORCH_ENABLE_MPS_FALLBACK=1
[[ "$(uname)" == "Darwin" ]] && : "${DEKUPAJ_GPU_GB:=12}" && export DEKUPAJ_GPU_GB
( sleep 3; command -v open >/dev/null && open http://127.0.0.1:8790 || xdg-open http://127.0.0.1:8790 ) &
exec .venv/bin/python server.py
