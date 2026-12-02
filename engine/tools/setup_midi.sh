#!/usr/bin/env bash
# One-time: Python 3.11 env for Basic Pitch MIDI (it does not install on 3.12+).   bash tools/setup_midi.sh
set -euo pipefail
cd "$(dirname "$0")/.."
uv venv --python 3.11 .venv-midi
uv pip install --python .venv-midi/bin/python "basic-pitch[onnx]>=0.4"
.venv-midi/bin/python -c "import basic_pitch, pretty_midi; print('MIDI ready')"
