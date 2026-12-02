#!/usr/bin/env bash
# DEKUPAJ install - macOS (Apple Silicon, MPS) or Linux (CUDA / CPU).   ./install.sh
# Needs: git, ffmpeg, uv. About 9 GB of models on first run. Apple Silicon: 16 GB unified memory minimum, 32 GB comfortable.
set -euo pipefail
cd "$(dirname "$0")"
for t in git ffmpeg uv; do command -v $t >/dev/null || { echo "$t not found (macOS: brew install $t)"; exit 1; }; done
uv venv --python 3.12 .venv
PY=.venv/bin/python
if [[ "$(uname)" == "Darwin" ]]; then
  if (( $(sw_vers -productVersion | cut -d. -f1) >= 14 )); then        # 2.15: much faster Metal, needs macOS 14
    uv pip install --python $PY torch==2.15.0 torchaudio==2.11.1 torchvision==0.29.2
    if (( $(sw_vers -productVersion | cut -d. -f1) >= 15 )); then        # Apple GPU: the BS-RoFormers run on MLX
      uv pip install --python $PY mlx==0.32.5
    fi
  else
    uv pip install --python $PY torch==2.11.0 torchaudio==2.11.0 torchvision==0.26.0
  fi
  export PYTORCH_ENABLE_MPS_FALLBACK=1                                   # GPU from macOS 15; the GPU cap follows macOS's own limit
elif command -v nvidia-smi >/dev/null; then
  uv pip install --python $PY torch==2.11.0 torchaudio==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
else
  uv pip install --python $PY torch==2.11.0 torchaudio==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
fi
uv pip install --python $PY -r requirements.txt
$PY -X utf8 tools/fetch_models.py
bash tools/setup_midi.sh
$PY -c "from dekupaj.audio_io import DEV; from dekupaj.gpu import GB; print('DEKUPAJ ready on', DEV, '| GPU cap', GB, 'GB')"
echo "Start: ./run.sh  ->  http://127.0.0.1:8790"
