<div align="center">

<p>
<img src=".github/readme/banner.svg" width="100%" alt="DEKUPAJ, DK/01, film and music un-mixer by AlterLab. It runs on your own computer. A plate with a play key, a timecode display and three rows from a real split: music, dialogue, effects.">
</p>

<p>
<a href="https://github.com/AlterLab-IEU/AlterLab_Dekupaj/releases/latest"><img src="https://img.shields.io/github/v/release/AlterLab-IEU/AlterLab_Dekupaj?style=for-the-badge&label=release&labelColor=0A0A0A&color=FF5A1F" alt="Latest release"></a>
<a href="#download-and-install"><img src="https://img.shields.io/badge/windows-x64-5B9BFF?style=for-the-badge&labelColor=0A0A0A" alt="Windows x64"></a>
<a href="#download-and-install"><img src="https://img.shields.io/badge/macOS-apple%20silicon-5B9BFF?style=for-the-badge&labelColor=0A0A0A" alt="macOS, Apple Silicon"></a>
<a href="#licence"><img src="https://img.shields.io/badge/licence-PolyForm%20Noncommercial-3FE08F?style=for-the-badge&labelColor=0A0A0A" alt="Licence: PolyForm Noncommercial 1.0.0"></a>
<br>
<a href="https://github.com/AlterLab-IEU/AlterLab_Dekupaj/actions/workflows/check.yml"><img src="https://img.shields.io/github/actions/workflow/status/AlterLab-IEU/AlterLab_Dekupaj/check.yml?branch=main&style=for-the-badge&label=tests&labelColor=0A0A0A&color=3FE08F" alt="Tests"></a>
<a href="#what-comes-apart"><img src="https://img.shields.io/badge/runs-on%20your%20machine-FFB020?style=for-the-badge&labelColor=0A0A0A" alt="Runs on your machine"></a>
<a href="MODELS.md"><img src="https://img.shields.io/badge/models-listed%20with%20licences-B07CFF?style=for-the-badge&labelColor=0A0A0A" alt="Every model listed with its licence"></a>
<a href="https://github.com/AlterLab-IEU/AlterLab_Dekupaj/stargazers"><img src="https://img.shields.io/github/stars/AlterLab-IEU/AlterLab_Dekupaj?style=for-the-badge&labelColor=0A0A0A&color=CCCCC8" alt="Stars"></a>
</p>

<h3>Take a film or a song apart</h3>

<p><em>DEKUPAJ un-mixes finished sound on your own computer. A film becomes music, dialogue and effects,<br>with every speaker and every line. A song becomes vocals, drums, bass, guitars, keys and the rest.<br>Then you play the parts like a mixing desk.</em></p>

<p>
<a href="#download-and-install"><b>Download »</b></a> ·
<a href="https://alterlab-ieu.github.io/AlterLab_Dekupaj/">Website and demo</a> ·
<a href="#what-comes-apart">What comes apart</a> ·
<a href="#measured">Measured</a> ·
<a href="MODELS.md">Models and licences</a> ·
<a href="https://github.com/AlterLab-IEU/AlterLab_Dekupaj/issues">Report a problem</a>
</p>

<p>
<a href="https://github.com/AlterLab-IEU/AlterLab_Dekupaj/releases/latest/download/DEKUPAJ-Setup-win-x64.exe"><img src=".github/readme/key-windows.svg" height="58" alt="Download for Windows, x64, .exe"></a>
&nbsp;&nbsp;
<a href="https://github.com/AlterLab-IEU/AlterLab_Dekupaj/releases/latest/download/DEKUPAJ-mac-arm64.dmg"><img src=".github/readme/key-macos.svg" height="58" alt="Download for macOS, Apple Silicon, .dmg"></a>
</p>

<br>

<img src="docs/shots/bench_song.jpg" width="100%" alt="The DEKUPAJ bench with a song open: transport and timecode, the isolate, practice, pads, scenes and song modules, the lyrics on the left and the vocal rows below.">

<sub>The bench with a song open. “Take It Apart” was written for DEKUPAJ and generated with Suno.</sub>

<hr>

<table><tr><td>
<b>Built by</b> <a href="https://github.com/AlterLab-IEU"><b>AlterLab Creative Technologies Laboratory</b></a>, Izmir University of Economics (IEU), Faculty of Communication
<br><br>
<em>Made for students, editors and musicians who want to hear how a mix was built. Free for study, research, teaching and personal projects.</em>
</td></tr></table>

</div>

<br>

<div align="center">
<table>
<tr>
<td align="center" valign="top" width="25%">
<img src=".github/readme/tab-film.svg" width="170" alt="Film">
<br><br>
Music, dialogue and effects, then every speaker, every line and every named sound.
</td>
<td align="center" valign="top" width="25%">
<img src=".github/readme/tab-song.svg" width="170" alt="Song">
<br><br>
Vocals, drums, bass, guitars, keys and the rest, with the lyrics, chords and sections.
</td>
<td align="center" valign="top" width="25%">
<img src=".github/readme/tab-bench.svg" width="170" alt="Bench">
<br><br>
Mute, solo, isolate a sound by typing its name, loop a bar, play the pads.
</td>
<td align="center" valign="top" width="25%">
<img src=".github/readme/tab-local.svg" width="170" alt="Local">
<br><br>
No account and no upload. Your GPU, your folder, your files.
</td>
</tr>
</table>
</div>

<br>

## Contents

- [What comes apart](#what-comes-apart)
- [Who it is for](#who-it-is-for)
- [Download and install](#download-and-install)
- [Your files and privacy](#your-files-and-privacy)
- [Updating and uninstalling](#updating-and-uninstalling)
- [On the bench](#on-the-bench)
- [How it works](#how-it-works)
- [Measured](#measured)
- [Known limitations](#known-limitations)
- [Getting help](#getting-help)
- [Run from source](#run-from-source)
- [For developers](#for-developers)
- [Sister projects](#sister-projects)
- [Licence](#licence)

<br>

## What comes apart

DEKUPAJ (デクパージュ, from *découpage*: cutting a film into its shots) takes one finished soundtrack and gives you its parts back as rows on a bench.

**A film** becomes three groups, and each group opens further:

| Group | What you get |
|---|---|
| Music | Drums, bass, guitars, piano and the rest of the score on rows of their own, the singing apart, and every cue listed with its times |
| Dialogue | Every speaker separated, every line written out and timed, two voices talking at once pulled apart, room reverb and background noise on rows of their own |
| Effects | Each sound found and named from the UCS list: car pass, door, footsteps |

**A song** becomes its instruments, plus a map of the song:

| Group | What you get |
|---|---|
| Vocals | Lead, backing and the lead's reverb, with the lyrics timed word by word |
| Drums | Kick, snare, toms and cymbals |
| Bass | On its own row |
| Guitars | On their own row, when a guitar plays |
| Keys | The piano on its own row, when one plays |
| Other | Everything else in the arrangement on one row (synths, strings, horns), named by what it sounds like |
| The map | Tempo, key, chords, bars, sections and the sung pitch |

Everything runs on your machine. There is no account and nothing you open is uploaded. With every row at its original level, the rows add up to the file you dropped in.

<img src="docs/shots/bench_film.jpg" width="100%" alt="The DEKUPAJ bench with a film clip open: the picture and the speakers' lines on the left, the music, dialogue and effects rows on the right.">

<sub>The bench with a film clip open. Tears of Steel, CC BY 3.0, Blender Foundation, mango.blender.org.</sub>

<br>

## Who it is for

- **Students and teachers** of film sound and music production, who want to hear how a finished mix was built, part by part.
- **Editors and sound designers** who need dialogue, music and effects stems, or an M&E, from a clip that only exists as a mix.
- **Musicians** who want to practise along with a recording, slow it down, change its key or loop a difficult bar.
- **Researchers** who need separated stems, transcripts and timings from audio they are allowed to work with.

DEKUPAJ is free for non-commercial use. Use it on material you have the right to work with.

<br>

## Download and install

| Installer | You need |
|---|---|
| **Windows 10 and 11, x64**<br>[DEKUPAJ-Setup-win-x64.exe](https://github.com/AlterLab-IEU/AlterLab_Dekupaj/releases/latest/download/DEKUPAJ-Setup-win-x64.exe) | 16 GB RAM. An NVIDIA GPU with 8 GB or more is recommended; without one it runs on the processor, slowly |
| **macOS 26 Tahoe and macOS 27, Apple Silicon**<br>[DEKUPAJ-mac-arm64.dmg](https://github.com/AlterLab-IEU/AlterLab_Dekupaj/releases/latest/download/DEKUPAJ-mac-arm64.dmg) | 16 GB memory minimum, 32 GB comfortable. Separation runs on the Apple GPU |

1. **Download the installer.** It is about 140 MB and carries the app, not the models.
2. **Let it set itself up.** On first launch DEKUPAJ installs its own Python and PyTorch and downloads its models into one folder you choose: about 8 GB of models, with 24 GB free while it works and about 15 GB in use afterwards. Our set-ups took between 25 minutes and an hour and a half, depending mostly on the connection. If a download stops, press *try again*: set-up carries on from where it stopped.
3. **Drop a file on it.** Any film, mix or song. On an RTX 5090 a 75-second film clip takes one to two minutes and a five-minute song about three. On an M3 Max with 36 GB, version 3.3 took about 12 minutes for a seven-minute song; 3.5 has not been timed on a Mac yet.

> [!NOTE]
> The installers are not code-signed or notarised.
> **Windows:** if SmartScreen appears, choose *More info*, then *Run anyway*.
> **macOS:** the first time, open the app and close the warning, then go to *System Settings, Privacy & Security* and press *Open Anyway* under Security. If macOS says the app is damaged, run `xattr -dr com.apple.quarantine /Applications/DEKUPAJ.app`.

Set-up downloads each model from its publisher at a fixed version and checks every file against a checksum, so what you install is what was tested. The list, with every licence, is in [MODELS.md](MODELS.md).

<br>

## Your files and privacy

- There is no account and no telemetry, and nothing you open is uploaded.
- The network is used during set-up, to download Python, the libraries and the models from their publishers. After set-up the engine works offline.
- Everything DEKUPAJ keeps lives in the data folder you choose during set-up: the models, and one folder per project with a copy of the file you dropped in and its rows.
- The engine listens only on your own computer (`127.0.0.1`) and answers only the DEKUPAJ window and local tools.

<br>

## Updating and uninstalling

- **Update:** install the new version over the old one. Set-up runs again, downloads only what is new, removes models the new version no longer uses and keeps your projects. Projects from earlier versions open as they were.
- **Uninstall on Windows:** *Settings, Apps*, then uninstall DEKUPAJ. **On macOS:** move DEKUPAJ from *Applications* to the Bin.
- Uninstalling leaves the data folder in place so your projects survive. Delete that folder to remove the models and projects as well.

<br>

## On the bench

The numbers are the ones engraved on the modules in the app.

| | Module | What it does |
|---|---|---|
| `01` | Isolate | Type “car horn” or “applause”, or mark an example, and that sound becomes a row of its own |
| `02` | View | A row's spectrogram, where you can lift a box of frequencies into another row, or the sung pitch on a note grid |
| `03` | Practice | Chords, bars and beats from the stems. Loop between two points, slow down to 50 % without changing the key, or move the key six semitones either way |
| `04` | Pads | Sixteen pads cut from the song itself: one-shots and bar-exact loops, played from the keyboard or used to replace a drum |
| `05` | Scenes | Four memories of the whole desk: a cappella, instrumental, karaoke, drums and bass, or your own |
| `06` | Song | Intro, verse, chorus and breakdown as keys. One press jumps there, two presses loop it |

**Every row** has mute, solo, level, pan and bleed, a channel strip (EQ, gate, compressor, de-esser, limiter), search by word or by sound, and Shift-drag to move a sound from one row to another, with ten steps of undo.

**Export** gives you stems as timecoded Broadcast WAV, M&E and dialogue, group stems, clips, AAF, FCP XML and OTIO timelines, 5.1 and 7.1, subtitles and LRC lyrics, MIDI, sample pads and cue sheets, at EBU R128, ATSC or streaming loudness.

<br>

## How it works

DEKUPAJ first listens to the file and decides whether it is a film or a song, then runs a chain of open models, each doing one job. Every model, its source and its licence is listed in [MODELS.md](MODELS.md).

| Step | Film | Song |
|---|---|---|
| First split | Bandit v2 separates music, dialogue and effects | A BS-RoFormer model lifts the vocals off the instrumental |
| Instruments | Gaborformer splits the music into drums, bass, guitars, piano and the rest | Gaborformer splits the instrumental the same way; DrumSep splits the kit |
| Voices | Speaker detection finds who speaks when; TIGER pulls overlapping voices apart; de-reverb and noise removal take the room and the noise off | A karaoke model separates lead and backing vocals; de-reverb puts the lead's reverb on its own row |
| Words | Whisper writes each line; a second model times every word | Whisper writes the lyrics; every word is timed |
| Naming and the map | AST, CED and CLAP vote on a name for each sound from the UCS list | Tempo, key, chords, bars and sections are measured from the separated stems; torchcrepe follows the sung pitch |

Whatever a model leaves over goes to the OTHER row, so the rows always add back up to the original.

<br>

## Measured

Public test sets. Where another method ran on the same clips with the same metric, it is listed. Higher is better unless marked ↓.

| Test | DEKUPAJ | Reference |
|---|---|---|
| Film into music, dialogue and effects. DnR v3, 22 tracks, SI-SDR | **11.46 dB** | |
| Dialogue only, the same 22 tracks, SI-SDR | **15.00 dB** | |
| Song stems. MUSDB18 validation, 14 songs, SDR over vocals, drums, bass, other | **12.80 dB** | htdemucs_ft 9.29 dB |
| Song stems. MUSDB18 test, first 12 songs, the same metric | **10.74 dB** | htdemucs_ft 7.86 dB |
| Who speaks when. VoxConverse, 12 files, DER ↓ | **4.9 %** | speaker count exact on 8 of 12 |
| Effects named right. ESC-50, 200 clips | **69 %** | |
| Lyrics. JamendoLyrics, 10 songs, WER ↓ | **0.19** | Whisper on the mix 0.74 |
| Type to isolate. ESC-50 two-sound mixes, SI-SDR | **6.12 dB** | the mixture −0.07 dB |
| Section boundaries. SALAMI, 12 songs, F at 3 s | **0.42** | librosa agglomerative 0.22 |
| Sung pitch inside a band mix. vocadito, 40 excerpts, RPA | **0.976** | pYIN on the mix 0.29 |
| Sung notes to MIDI. vocadito, note F | **0.63** | Basic Pitch 0.49 to 0.50 |
| All rows at unity against the original, null test ↓ | **−144 dB** | |

All numbers are from one RTX 5090 machine. The scripts for the song, lyrics, isolate, section and pitch rows are in
`engine/bench/`. The drums, bass, guitar and piano model was trained with MUSDB18-HQ with its test songs held out, so of
the two song rows the test row is the fairer one.

<br>

## Known limitations

- **Separation is never perfect.** Some sound bleeds between rows, most where two instruments share a register; a
  synthesised bass, for example, can land partly in OTHER. The bleed control and Shift-drag help you move it.
- **Strings, horns, synths and organ** are not yet split into rows of their own. They stay together in OTHER.
- **Lyrics and dialogue lines** come from speech recognition and contain mistakes. Word timing is most accurate in English.
- **Sound names** come from a fixed list and are right about seven times in ten on a public test set; uncertain ones
  are marked.
- **A GPU makes the difference.** On Windows without an NVIDIA card, and on any processor, one song can take hours.
- **The installers are not code-signed or notarised**, so Windows and macOS ask you to confirm the first launch.

<br>

## Getting help

[Open an issue](https://github.com/AlterLab-IEU/AlterLab_Dekupaj/issues) and include the DEKUPAJ version, your
operating system, your GPU, and the files `setup.log` and `server.log` from the `logs` folder inside your DEKUPAJ data
folder. Please do not attach audio or video you are not allowed to share.

<br>

## Run from source

```bash
cd engine
./install.sh          # macOS and Linux   (Windows: pwsh install.ps1)
./run.sh              # opens http://127.0.0.1:8790   (Windows: run.cmd)
```

Needs `uv` and `ffmpeg` on PATH. The desktop app in `desktop/` (Electron) does the same steps by itself:

```bash
cd desktop
npm install --include=dev
npm run fetch-uv
npm start
```

<br>

## For developers

| Folder | What is in it |
|---|---|
| `engine/` | The Python engine (FastAPI server, separation pipeline) and the bench web UI |
| `engine/tests/` | Tests that need no GPU, no models and no network: `pytest engine/tests` (what they need is in `engine/tests/requirements.txt`) |
| `desktop/` | The desktop app: first-run set-up, engine launcher, installers (electron-builder) |
| `docs/` | The website |
| `MODELS.md` | Every model DEKUPAJ downloads, where from, and its licence |

<details>
<summary><b>Building the full macOS installer, which needs no downloads</b></summary>
<br>

`DEKUPAJ-full-mac-arm64.dmg` carries everything first-run set-up would otherwise download: Python, every
library as a wheel, ffmpeg, the models and the Hugging Face cache. Set-up installs from it without the network in under a
minute. When the data folder is on the same disk as the app, the models are APFS clones of the app's copy and take no
extra space (about 1 GB in all for the Python environments). Anything missing from the pack is still downloaded.

Build it on an Apple Silicon Mac with a finished DEKUPAJ install, which the pack is taken from:

```bash
cd desktop
uv venv --seed --python 3.12 /tmp/dkpip                 # any Python with pip
/tmp/dkpip/bin/python scripts/make_offline_pack.py      # -> resources/offline (~15 GB), proven by an offline install
npm ci --include=dev && npm run dist:full               # -> dist/DEKUPAJ-full-mac-arm64.dmg
```

It is larger than a GitHub release allows (2 GB per file), and it redistributes the model weights and static ffmpeg
builds: check [MODELS.md](MODELS.md) before sharing it.

</details>

<br>

## Sister projects

More from the lab, all open on GitHub:

| Project | What it is |
|---|---|
| [AlterLab Academic Skills](https://github.com/AlterLab-IEU/AlterLab-Academic-Skills) | Claude Agent Skills for faculty and researchers |
| [AlterLab GameForge](https://github.com/AlterLab-IEU/AlterLab_GameForge) | An indie game studio inside Claude Code |
| [AlterLab FC Skills](https://github.com/AlterLab-IEU/AlterLab-FC-Skills) | Claude skills for communication students |

<br>

## Licence

DEKUPAJ's own code is under [PolyForm Noncommercial 1.0.0](LICENSE): free for non-commercial use, including study, research,
teaching and personal projects. The models are not part of this repository. Each keeps its own licence (see [MODELS.md](MODELS.md)),
and some are non-commercial or share-alike.

Required Notice: Copyright © 2026 AlterLab, Izmir University of Economics (https://github.com/AlterLab-IEU/AlterLab_Dekupaj)
