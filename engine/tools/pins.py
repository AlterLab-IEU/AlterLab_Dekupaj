"""What set-up downloads, pinned: each Hugging Face repository at one commit, each plain file at one size and SHA-256.

A name on a model hub can be given new files at any time (two of these repositories changed in 2026); a commit and a
checksum cannot. Set-up fetches exactly what this release was tested with, and a file that does not match is refused.
To take a newer version of anything: put its commit or checksum here, run set-up on a clean machine, test, release.
"""
from pathlib import Path

# repository -> commit. Loaded at run time by name (transformers / huggingface_hub), offline.
HF = {
    "openai/whisper-large-v3-turbo": "41f01f3fe87f28c78e2fbf8b568835947dd65ed9",
    "laion/clap-htsat-unfused": "8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a",
    "MIT/ast-finetuned-audioset-10-10-0.4593": "f826b80d28226b62986cc218e5cec390b1096902",
    "mispeech/ced-base": "db3e14a8db4c21b56b165261c39649741a900e7f",  # runs the code in the repository (trust_remote_code)
    "microsoft/wavlm-base-plus-sv": "feb593a6c23c1cc3d9510425c29b0a14d2b07b1e",
    "JusperLee/TIGER-speech": "f0340340b2d9bbf72074edf8c076dcab59a10ba2",
    "JusperLee/DBS-TIGER-DnR": "22da7d4cd3ea63f9365181008bff1c0d2ab6fb2b",
    "audeering/wav2vec2-large-robust-24-ft-age-gender": "bad2737f529168bc3d3fcd97edfaba9583c7d36d",
    "facebook/wav2vec2-base-960h": "22aad52d435eb6dbaf354bdad9b0da84ce7d6156",
}
# Up to 3.4 the families model; 3.5 uses Gaborformer (below). tidy() removes it from an updated install.
OLD_HF = ["HiDolen/Mini-BS-RoFormer-V2.5-46.2M"]
# Weights in one format only. transformers reads model.safetensors when a repository has it, so the pytorch_model.bin
# beside it was downloaded for nothing (1.9 GB: AST, wav2vec2, the age/gender model). At these commits two repositories
# have no safetensors file; they keep their .bin.
BIN_ONLY = {"laion/clap-htsat-unfused", "microsoft/wavlm-base-plus-sv"}


def weights(rid: str) -> str:
    return "*.bin" if rid in BIN_ONLY else "*.safetensors"


# AudioSep's text encoder: its tokenizer and its configuration. AudioSep's code asks for it by this old name (the
# repository is now FacebookAI/roberta-base). Its weights are not fetched: AudioSep's checkpoint carries the trained ones.
ROBERTA = ("roberta-base", "e2da8e2f811d1448a5b465c236feacd80ffbac7b",
           ["config.json", "vocab.json", "merges.txt", "tokenizer.json", "tokenizer_config.json"])
# CED's own code (configuration_ced.py in mispeech/ced-base) reads its 527 AudioSet label names from this other
# repository while the model loads. One 15 KB file; the weights beside it are not used and not fetched.
CED_LABELS = ("topel/ConvNeXt-Tiny-AT", "e3eaf4c49769f034942da9062d0fee436657560b", "class_labels_indices.csv")
DRUMSEP = ("Eddycrack864/Drumsep", "62c4a14a277a0342fa651dff8ce9f00216d6be35", "modelo_final.th")
# Gaborformer 6-stem (Sevag Hanssian): drums, bass, guitar, piano, other. Its weights are released for non-commercial
# use (weights/LICENSE in github.com/sevagh/gaborformer). One file, at the commit its own package pins for v1.1.0, with
# the size and SHA-256 that package checks. Its code comes from GitHub at a commit (tools/fetch_models.py REPOS).
GABORFORMER = ("https://huggingface.co/sevagh/gaborformer/resolve/615b26c7c63d60cc6fb3c1b5341d1a2665b1ba38/gaborformer-6s-fp16.safetensors",
               695865040, "da03aaf3f9b96aa3638edc80efc6a5ab6835ef73404e34e153cfac99f9c99715")
AUDIOSEP = ("Audio-AGI/AudioSep", "0807a713283035d8b0d0628f1b8e3d6580459f7b")  # a Space: its code is imported
# Left out of the Space download: CLAP's training checkpoint, 2.2 GB, two thirds of it optimizer state. AudioSep's own
# checkpoint holds the same 505 CLAP tensors bit for bit, and the engine fills CLAP from there (dekupaj/prompt.py).
AUDIOSEP_SKIP = "checkpoint/music_speech_audioset_epoch_15_esc_89.98.pt"

# plain files: url -> (bytes, sha256). A release asset or a record can be replaced under the same address.
FILES = {
    "https://zenodo.org/records/12701995/files/checkpoint-multi.ckpt?download=1":
        (446680129, "abcfccf65446752a057f4a302c941479a54b7560ebf8d7bca039d2ea98e64cfc"),
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/nemo_en_titanet_large.onnx":
        (101405493, "d51abcf31717ef28162f26acb9d44dd4127c3d44c9b8624f699f3425daca8e77"),
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2":
        (6958444, "24615ee884c897d9d2ba09bb4d30da6bb1b15e685065962db5b02e76e4996488"),
}
# DeepFilterNet's command-line build, one per platform: this one is a program that set-up makes executable and runs.
DEEPFILTER = "https://github.com/Rikorose/DeepFilterNet/releases/download/v0.5.6/deep-filter-0.5.6-"
DEEPFILTER_BUILDS = {  # (system, machine) -> (asset, bytes, sha256)
    ("Windows", "amd64"): ("x86_64-pc-windows-msvc.exe", 26912256, "75e11fa16445f560cb6b021521ddb89e89270d13b83089705d98776f58fd7915"),
    ("Darwin", "arm64"): ("aarch64-apple-darwin", 27877081, "4601e7f4e4c03e59a4c5b5000216ef3add3e808799cfccd95e14e83ea4611081"),
    ("Darwin", "x86_64"): ("x86_64-apple-darwin", 29933512, "d3be84003acb7c23e738ad7f70a158ec779a8d233a82e7fa3e717d112eb5b50f"),
    ("Linux", "x86_64"): ("x86_64-unknown-linux-musl", 36417296, "70775e251eee44c0f2451a1e833326cf8bcbbe304d3e7cd12851e6fce72ef7da"),
    ("Linux", "aarch64"): ("aarch64-unknown-linux-gnu", 39238496, "14e02a1c0028f3ca0bdf83b62b3336e56ba0556894ef295a95e8573f06557166"),
}


def point_main_at(rid: str, sha: str, cache: Path | str | None = None) -> Path:
    """The engine loads these models by name and offline, which reads refs/main in the Hugging Face cache. A download
    at a commit does not write that file, so write it: the name then means the pinned commit and nothing else."""
    if cache is None:
        from huggingface_hub import constants

        cache = constants.HF_HUB_CACHE
    ref = Path(cache) / ("models--" + rid.replace("/", "--")) / "refs" / "main"
    ref.parent.mkdir(parents=True, exist_ok=True)
    ref.write_text(sha, encoding="utf-8")
    return ref
