# DEKUPAJ — sound splitter

**DK/01 · by [AlterLab](https://alterlab-ieu.github.io/dekupaj/), Izmir University of Economics, Faculty of Communication**

DEKUPAJ un-mixes a film or a song on your own machine. A film comes apart into music, dialogue and effects,
then into speakers with their lines and named sounds. A song comes apart into vocals, drums, bass, guitars, keys and every other part,
with lyrics, sections, chords and sung pitch. Then you play it on a bench: mute, solo, move a sound to another row, isolate by typing,
loop a section, play pads cut from the song, and export stems, M&E, a timeline for your editor, MIDI or subtitles.

→ **Website and downloads: https://alterlab-ieu.github.io/dekupaj/**

## Download

| | |
|---|---|
| Windows 10/11, x64 | [DEKUPAJ-Setup-win-x64.exe](https://github.com/AlterLab-IEU/dekupaj/releases/latest/download/DEKUPAJ-Setup-win-x64.exe) |
| macOS 13+, Apple Silicon | [DEKUPAJ-mac-arm64.dmg](https://github.com/AlterLab-IEU/dekupaj/releases/latest/download/DEKUPAJ-mac-arm64.dmg) |

The installers are small. On first launch DEKUPAJ installs its own Python and PyTorch and downloads its models
(about 14 GB of models; 28 GB free during setup, about 20 GB once installed) into one folder you choose. Nothing you open leaves your machine.

- **Windows:** an NVIDIA GPU is strongly recommended (8 GB VRAM or more; tested on an RTX 5090). Without one DEKUPAJ runs on the CPU, slowly.
  The installer is not code-signed: if SmartScreen appears, choose *More info → Run anyway*.
- **macOS:** Apple Silicon, 16 GB memory minimum, 32 GB comfortable. Separation runs on the Apple GPU from macOS 15,
  through Apple's MLX (on macOS 13 and 14 on the processor, slower). On an M3 Max (36 GB) a 7-minute song, every step
  from vocals to lyrics and key, takes about 12 minutes; a quick split (stems only) about 7. The app is not notarised: the first time, right-click the app →
  *Open* (macOS 15: *System Settings → Privacy & Security → Open Anyway*). If macOS says the app is damaged, run
  `xattr -dr com.apple.quarantine /Applications/DEKUPAJ.app`.

## Measured

| Test | DEKUPAJ | Reference |
|---|---|---|
| DnR v3, 22 film tracks, music/dialogue/effects SI-SDR | **11.46 dB** | — |
| Dialogue only, same tracks | **15.00 dB** | — |
| MUSDB18 test, 12 songs, vocals/drums/bass/other SDR | **10.33 dB** | htdemucs_ft 7.87 |
| VoxConverse, 12 files, diarization error | **4.9 %**, speaker count exact on 8 of 12 | — |
| JamendoLyrics, 10 songs, word error rate | **0.19** | Whisper on the mix 0.74 |
| SALAMI, 12 songs, section boundaries F@3 s | **0.42** | librosa agglomerative 0.22 |
| vocadito, sung pitch in a band mix, RPA | **0.976** | pYIN on the mix 0.29 |

Scripts for these are in `engine/bench/`. All numbers are from one RTX 5090 machine.

## Run from source

```bash
cd engine
./install.sh          # macOS / Linux   (Windows: pwsh install.ps1)
./run.sh              # → http://127.0.0.1:8790   (Windows: run.cmd)
```
Needs `uv` and `ffmpeg` on PATH. The desktop app (`desktop/`, Electron) does the same steps by itself.

## Full macOS installer (no downloads)

`DEKUPAJ-full-mac-arm64.dmg` (about 14 GB) carries everything first-run setup would otherwise download: Python, every
library as a wheel, ffmpeg, the models and the Hugging Face cache. Setup installs from it without the network in under a
minute. When the data folder is on the same disk as the app, the models are APFS clones of the app's copy and take no
extra space (about 1 GB in all for the Python environments). Anything missing from the pack is still downloaded. The
bundled libraries need macOS 14 or later; on macOS 13 setup installs them online and still takes the models from the DMG.

Build it on an Apple Silicon Mac with a finished DEKUPAJ install, which the pack is taken from:
```bash
cd desktop
uv venv --seed --python 3.12 /tmp/dkpip                 # any Python with pip
/tmp/dkpip/bin/python scripts/make_offline_pack.py      # -> resources/offline (~15 GB), proven by an offline install
npm ci --include=dev && npm run dist:full               # -> dist/DEKUPAJ-full-mac-arm64.dmg
```
It is larger than a GitHub release allows (2 GB per file), and it redistributes the model weights and static ffmpeg
builds: check MODELS.md before sharing it.

## Layout

- `engine/` — the Python engine (FastAPI server, separation pipeline) and the bench web UI
- `desktop/` — the desktop app: first-run setup, engine launcher, installers (electron-builder)
- `docs/` — the website
- `MODELS.md` — every model DEKUPAJ downloads and its licence

## Licence

DEKUPAJ's own code: [PolyForm Noncommercial 1.0.0](LICENSE) — free for non-commercial use, including study, research,
teaching and personal projects. The models are not part of this repository; each keeps its own licence (see [MODELS.md](MODELS.md)),
and several are non-commercial or research-only.

Required Notice: Copyright © 2026 AlterLab, Izmir University of Economics (https://github.com/AlterLab-IEU/dekupaj)
