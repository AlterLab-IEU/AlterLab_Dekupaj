# Models DEKUPAJ downloads, and their licences

The standard installers do not ship model weights. On first run DEKUPAJ downloads each one from its publisher (Hugging
Face, Zenodo, GitHub), into your own data folder. The full macOS installer (see README) carries the same files, unchanged,
taken from an install made that way. Every model is fetched at a fixed version: a Hugging Face repository at one commit,
any other file at one size and SHA-256 (`engine/tools/pins.py`), and a file that does not match is refused. Downloads
resume if setup is interrupted. Each model keeps its own licence. **Use DEKUPAJ for non-commercial work only**: some
models below are non-commercial or share-alike. Since 3.4 every model states a licence; the four separation models of
3.3 that stated none (Revive v3e, BS-RoFormer SW, MVSep mega 53 stems, becruily's karaoke model) are no longer
downloaded, and set-up removes them from an updated install. In 3.5 Gaborformer replaces 3.4's Mini-BS-RoFormer V2.5
for drums, bass and the rest, and brings back the guitar and piano rows; set-up removes V2.5 from an updated install.
Licences are as each publisher states them on the page the file comes from, checked on 2026-12-10.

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
static ffmpeg builds (GPL) fetched by `static-ffmpeg`; `uv` (MIT / Apache-2.0) to install Python; and on macOS 15+
Apple's MLX (MIT), which runs the BS-RoFormer checkpoints above with their own weights (no extra download of models).
The standard installers carry none of these weights: set-up downloads the GPL-3.0 ones from anvuew's own pages.
