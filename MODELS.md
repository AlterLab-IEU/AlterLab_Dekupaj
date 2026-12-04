# Models DEKUPAJ downloads, and their licences

The standard installers do not ship model weights. On first run DEKUPAJ downloads each one from its publisher (Hugging
Face, Zenodo, GitHub), into your own data folder. The full macOS installer (see README) carries the same files, unchanged,
taken from an install made that way. Every model is fetched at a fixed version: a Hugging Face repository at one commit,
any other file at one size and SHA-256 (`engine/tools/pins.py`), and a file that does not match is refused. Downloads
resume if setup is interrupted. One file, the MVSep mega 53 stems checkpoint, is
fetched first from a byte-identical copy on Hugging Face's CDN, because the publisher's GitHub release is very slow for
many users; it is accepted only if its SHA-256 matches the hash recorded for the publisher's file, and otherwise comes
from the publisher. Each model keeps its own licence. **Use DEKUPAJ for non-commercial work only**: several models
below are non-commercial, research-only, or have no stated licence.

| Model | Used for | Source | Licence |
|---|---|---|---|
| Bandit v2 (multi, DnR v3) | film: music / dialogue / effects | zenodo.org/records/12701995 | CC BY-SA 4.0 |
| DBS-TIGER-DnR | film: fallback stems | huggingface.co/JusperLee/DBS-TIGER-DnR | Apache-2.0 |
| TIGER-speech | film: overlapping speech | huggingface.co/JusperLee/TIGER-speech | Apache-2.0 |
| BS-RoFormer vocals revive v3e (unwa) | vocals | via bs-roformer-infer | not stated — research use |
| BS-RoFormer MVSep mega 53 stems | instruments | ZFTurbo (GitHub), SHA-256-checked HF copy | not stated — research use |
| BS-RoFormer SW (jarredou) | song: instrument families | via bs-roformer-infer | not stated — research use |
| BS-RoFormer karaoke (becruily) | song: lead / backing | via bs-roformer-infer | not stated — research use |
| BS-RoFormer dereverb (anvuew) | vocal reverb row | via bs-roformer-infer | not stated — research use |
| DrumSep (Eddycrack864) | drums: kick, snare, toms, cymbals | huggingface.co/Eddycrack864/Drumsep | MIT |
| Demucs htdemucs_6s | instruments fallback | github.com/facebookresearch/demucs | MIT |
| Whisper large-v3-turbo | lyrics and dialogue lines | huggingface.co/openai/whisper-large-v3-turbo | MIT |
| wav2vec2-base-960h | word timing (English) | huggingface.co/facebook/wav2vec2-base-960h | Apache-2.0 |
| pyannote segmentation 3.0 (sherpa-onnx) | who speaks when | github.com/k2-fsa/sherpa-onnx | MIT |
| NeMo TitaNet large (sherpa-onnx) | speaker voices | github.com/k2-fsa/sherpa-onnx | CC BY 4.0 |
| WavLM base plus SV | speaker check | huggingface.co/microsoft/wavlm-base-plus-sv | see model card |
| wav2vec2 age-gender (audeering) | voice types | huggingface.co/audeering/wav2vec2-large-robust-24-ft-age-gender | **CC BY-NC-SA 4.0 (non-commercial)** |
| AST AudioSet | sound names | huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593 | BSD-3-Clause |
| CED base | sound names | huggingface.co/mispeech/ced-base | Apache-2.0 |
| AudioSet label names (one file from ConvNeXt-Tiny-AT) | read by CED when it loads | huggingface.co/topel/ConvNeXt-Tiny-AT | MIT |
| CLAP htsat unfused (LAION) | sound names, song/film vote | huggingface.co/laion/clap-htsat-unfused | Apache-2.0 |
| AudioSep | type-to-isolate | huggingface.co/spaces/Audio-AGI/AudioSep | MIT |
| RoBERTa base (FacebookAI) | text encoder inside AudioSep | huggingface.co/FacebookAI/roberta-base | MIT |
| DeepFilterNet 3 | dialogue noise row | github.com/Rikorose/DeepFilterNet | MIT / Apache-2.0 |
| torchcrepe | sung pitch, vocal MIDI | pypi torchcrepe | MIT |
| Basic Pitch (Spotify) | MIDI | pypi basic-pitch | Apache-2.0 |

Also used: Signalsmith Stretch (MIT) for practice speed and key, the UCS v8.2.1 sound category list (free to use),
static ffmpeg builds (GPL) fetched by `static-ffmpeg`, `uv` (MIT / Apache-2.0) to install Python, and on macOS 15+
Apple's MLX (MIT), which runs the BS-RoFormer checkpoints above with their own weights (no extra download of models).
