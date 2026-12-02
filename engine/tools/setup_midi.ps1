# One-time: the Python 3.11 environment for Basic Pitch MIDI (it does not install on 3.12+).   pwsh tools\setup_midi.ps1
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
uv venv --python 3.11 .venv-midi
uv pip install --python .venv-midi\Scripts\python.exe "basic-pitch[onnx]>=0.4"
& .venv-midi\Scripts\python.exe -c "import basic_pitch, pretty_midi; print('MIDI ready')"
