# DEKUPAJ install - Windows + NVIDIA.   pwsh install.ps1  [-Cpu]
# Needs: git, ffmpeg on PATH, uv (https://docs.astral.sh/uv). About 9 GB of models on first run.
param([switch]$Cpu)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
foreach ($t in 'git', 'ffmpeg', 'uv') { if (-not (Get-Command $t -EA 0)) { throw "$t not found on PATH" } }
uv venv --python 3.12 .venv
$py = '.venv\Scripts\python.exe'
if ($Cpu) { uv pip install --python $py torch==2.11.0 torchaudio==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu }
else      { uv pip install --python $py torch==2.11.0 torchaudio==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128 }
uv pip install --python $py -r requirements.txt
& $py -X utf8 tools\fetch_models.py
pwsh tools\setup_midi.ps1
& $py -c "from dekupaj.audio_io import DEV; from dekupaj.gpu import GB; print('DEKUPAJ ready on', DEV, '| GPU cap', GB, 'GB (DEKUPAJ_GPU_GB to change)')"
Write-Host "Start: run.cmd  ->  http://127.0.0.1:8790"
