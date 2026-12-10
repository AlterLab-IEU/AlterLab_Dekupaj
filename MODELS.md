# Models DEKUPAJ downloads, and their licences

DEKUPAJ is built on open models made by other people. This page lists every one, what it does in DEKUPAJ, where it comes
from and its licence.

**How they are installed.** The standard installers contain no model weights. On first run, set-up downloads each model
from its publisher (Hugging Face, Zenodo or GitHub) into the data folder you choose. Every download is pinned: a Hugging
Face repository at one commit, any other file at one size and SHA-256 (`engine/tools/pins.py`), and a file that does not
match is refused. Interrupted downloads resume. The full macOS installer (see the README) carries the same files,
unchanged.

**Licences.** Each model keeps its own licence, as its publisher states it on the page the file comes from (checked on
2026-12-10). Some are non-commercial or share-alike, so **use DEKUPAJ for non-commercial work only**, and credit the
models you rely on when you publish results. When an update stops using a model, set-up removes it from your data
folder; the release notes list each change.

| Model | Used for | Source | Licence |
|---|---|---|---|
| Bandit v2 (multi, DnR v3) | film: music / dialogue / effects | zenodo.org/records/12701995 | CC BY-SA 4.0 |
| DBS-TIGER-DnR | film: fallback stems | huggingface.co/JusperLee/DBS-TIGER-DnR | Apache-2.0 |
| TIGER-speech | film: overlapping speech | huggingface.co/JusperLee/TIGER-speech | Apache-2.0 |
| BS-RoFormer vocals ft1 (anvuew) | song: vocals; film: singing left in the music | huggingface.co/anvuew/BS-RoFormer | GPL-3.0 |
| BS-RoFormer karaoke (anvuew) | song: lead / backing | huggingface.co/anvuew/karaoke_bs_roformer | GPL-3.0 |
| Gaborformer 6-stem v1.1.0 (Sevag Hanssian) | song: drums, bass, guitars, piano, other; film: the same rows in the music | weights huggingface.co/sevagh/gaborformer, code github.com/sevagh/gaborformer | weights **non-commercial use only** (its weights/LICENSE); code MIT |
| BS-RoFormer de-reverb (anvuew) | song: vocal reverb row; film: room off the dialogue | huggingface.co/anvuew/dereverb_bs_roformer | GPL-3.0 |
| DrumSep (Eddycrack864) | drums: kick, snare, toms, cymbals | huggingface.co/Eddycrack864/Drumsep | MIT |
| Whisper large-v3-turbo | lyrics and dialogue lines | huggingface.co/openai/whisper-large-v3-turbo | MIT |
| wav2vec2-base-960h | word timing (English) | huggingface.co/facebook/wav2vec2-base-960h | Apache-2.0 |
| pyannote segmentation 3.0 (sherpa-onnx) | who speaks when | github.com/k2-fsa/sherpa-onnx | MIT |
| NeMo TitaNet large (sherpa-onnx) | speaker voices | github.com/k2-fsa/sherpa-onnx | CC BY 4.0 |
| WavLM base plus SV | speaker check | huggingface.co/microsoft/wavlm-base-plus-sv | CC BY-SA 3.0 (the licence its card links to) |
| wav2vec2 age-gender (audeering) | voice types | huggingface.co/audeering/wav2vec2-large-robust-24-ft-age-gender | **CC BY-NC-SA 4.0 (non-commercial)** |
| AST AudioSet | sound names | huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593 | BSD-3-Clause |
| CED base | sound names | huggingface.co/mispeech/ced-base | Apache-2.0 |
| AudioSet label names (one file from ConvNeXt-Tiny-AT) | read by CED when it loads | huggingface.co/topel/ConvNeXt-Tiny-AT | MIT |
| CLAP htsat unfused (LAION) | sound names, song/film vote | huggingface.co/laion/clap-htsat-unfused | Apache-2.0 |
| AudioSep | type-to-isolate; its checkpoint also carries the CLAP model it listens with | huggingface.co/spaces/Audio-AGI/AudioSep | MIT |
| RoBERTa base (FacebookAI), tokenizer and configuration only | the text you type into AudioSep | huggingface.co/FacebookAI/roberta-base | MIT |
| DeepFilterNet 3 | dialogue noise row | github.com/Rikorose/DeepFilterNet | MIT / Apache-2.0 |
| torchcrepe | sung pitch, vocal MIDI | pypi torchcrepe | MIT |
| Basic Pitch (Spotify) | MIDI | pypi basic-pitch | Apache-2.0 |

Also used: the Demucs library (MIT), which runs DrumSep; Signalsmith Stretch (MIT) for practice speed and key; the UCS v8.2.1 sound category list (free to use);
static ffmpeg builds (GPL) fetched by `static-ffmpeg`; `uv` (MIT / Apache-2.0) to install Python; and on macOS,
Apple's MLX (MIT), which runs the BS-RoFormer checkpoints above with their own weights (no extra download of models).
The standard installers carry none of these weights: set-up downloads the GPL-3.0 ones from anvuew's own pages.
