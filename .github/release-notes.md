DEKUPAJ 3.3.5 - about 4.5 GB less to download, and every licence as its publisher states it.

**Windows 10/11 x64**  `DEKUPAJ-Setup-win-x64.exe` · **macOS 13+, Apple Silicon**  `DEKUPAJ-mac-arm64.dmg`

A smaller set-up:

- **About 10 GB of models to download instead of 14**, and about 17 GB on disk once installed instead of 21.
  - Three of the speech and sound models came in two file formats and set-up fetched both. It now fetches the one the
    engine reads (1.9 GB less).
  - Type to isolate no longer needs CLAP's 2.2 GB training checkpoint or RoBERTa's weights (0.5 GB): AudioSep's own
    checkpoint already holds the same CLAP model, bit for bit. Isolate returns exactly what it returned before.
  - An install updated from 3.3.3 or 3.3.4 has those files removed during set-up.
- **`MODELS.md` gives each licence as its publisher states it.** The vocal de-reverb model is GPL-3.0. Four of the
  separation models state no licence, and one of them, the instrument-family model, comes from a re-upload. The vocals
  model now downloads from its publisher's own page (the same file, checked by SHA-256).
- The dialogue-gated loudness target is called `drama` in export names.

In 3.3.4, DEKUPAJ was installed on an empty folder and used from start to finish. That found things an update never
shows, and they were fixed:

- **Pitch view and sung-note MIDI** answered an error on a fresh install: the library they use was not installed.
- **Two voices talking at once** were not pulled apart in a film: the model that does it could not load one of its
  libraries.
- **Type to isolate** failed on a fresh install: its text encoder was not downloaded and one of its libraries was not
  installed.
- **Sound effects keep all three of their listeners offline.** One of the three models reads its label list from a
  second repository; set-up now fetches it, so effects are named as well without a network as with one.
- **Set-up waits two minutes for a stalled download** before giving up, and *try again* carries on from where it stopped.
- **Every download is pinned.** Each Hugging Face repository is fetched at one commit and every other file is checked
  against a size and a SHA-256; a file that does not match is refused. `MODELS.md` lists them all.

Film:

- **Timecode at 23.976 and 29.97** is counted at the real frame rate, with drop-frame when the source has it. A 23.976
  film starting at 01:00:00:00 was stamped 3.6 seconds early, so its Broadcast WAVs and timeline landed 86 frames early.
- **The split of a film and its transcription show their progress** and can be cancelled between batches.
- A typed sound name is filed under the category its words name (`DOOR SLAM` went to AIRCRAFT), and merging two rows
  of a film keeps its undo step.

Bench:

- The transcript follows the playing line inside the part of the panel you can see, and the page no longer moves.
- Row controls fit at the window's smallest width, and the library list updates in place: an open menu stays open and
  an upload keeps its row until it is done.
- The Japanese module labels stand upright. Keys pressed inside a dialog no longer move the playhead behind it.
- Chords in flat minor keys are spelled with flats. Two rows with the same name no longer export every clip twice.
  Export names keep the dots of the project name.

Engine:

- **Local only.** The engine answers the bench, the desktop app, the CLI, the watch folder and the MCP server on this
  machine, and refuses requests that other web pages send to it.
- On Windows a progress write can no longer stop a split, and one unreadable project no longer hides the library.
- Edge cases: the tempo of a very short clip, the key of something unpitched, MIDI track names outside Latin-1, a
  failed file in the watch folder being queued again on every pass.

From 3.3.3, which was not released on its own:

- On macOS 15 and later the five separation models (vocals; drums, bass, guitar, piano, other; 53 instruments; lead and
  backing; vocal de-reverb) run on Apple's MLX instead of PyTorch: the same network with the same weights. On an M3 Max
  a 7-minute song takes 12.0 minutes for a full split (22.9 with PyTorch 2.15) and 6.6 minutes for a quick split
  (10.8). In half precision its stems stay closer to a full-precision run than PyTorch's half precision did, and the
  53-instrument model peaks at about 4 GB of GPU memory instead of 12. `DEKUPAJ_BACKEND=torch` switches back.
- PyTorch 2.15 on macOS 14 and later (2.11 on macOS 13) for the rest of the pipeline. On an M3 Max its Metal kernels
  run 1.5-2x faster than 2.11 with about a third of the memory.
- The 53-instrument model builds its masks a few instruments at a time, so it now fits a Mac's share of memory at the
  chunk size it was trained on (the same result, bit for bit).
- Separation and lyrics run in half precision on the Apple GPU, as they already did on NVIDIA.
- The memory cap on a Mac follows what macOS lets the GPU use (65 %), not a fixed part of the RAM.
- On the Apple GPU a song runs through each model in one pass instead of 60-second pieces (no padded piece borders to
  compute). After the first minute this can change a stem compared with 3.3.2: the model's output depends on where
  its windows fall. NVIDIA keeps the pieces for now (`DEKUPAJ_PIECES=0` / `1` forces either).
- The Apple GPU is used from macOS 15; on macOS 13 and 14 DEKUPAJ runs on the processor (torch's Metal code fails there).
- New **quick** key next to *auto · film · song*: a song is split into stems only (one vocal row, no vocal de-reverb, no
  lyrics), in a little over half the time; every stem it makes is the same as in a full split. Remembered between sessions;
  `cli.py --quick` and the MCP tool's `quick=True` do the same.
- Long passes show their progress (*Lifting the vocals · 12/81*), and *cancel* stops a job within seconds instead of at
  the next step. A cancelled job is shown as cancelled, not failed.
- After setup the engine works offline and its log no longer fills with progress bars.
- The same file now gives the same drum rows every time (the drum splitter used a random time shift on each run).

Updating from 3.3.x: install over it. Setup runs again, adds what is missing (less than 1 GB on Windows; on a Mac from
3.3.2 it also swaps PyTorch, about 300 MB, and adds MLX on macOS 15+, about 250 MB installed), removes the files the
engine never reads, and keeps your models and projects.

The installers are small: on first launch DEKUPAJ installs its own Python and PyTorch and downloads about 10 GB of models
(26 GB free during setup, about 17 GB once installed) into a folder you choose. Free for non-commercial use; see
`MODELS.md` for each model's licence.

- Windows: NVIDIA GPU recommended. Not code-signed: SmartScreen → *More info* → *Run anyway*.
- macOS: not notarised. First launch: right-click → *Open* (macOS 15: System Settings → Privacy & Security → Open Anyway).
  If macOS says the app is damaged: `xattr -dr com.apple.quarantine /Applications/DEKUPAJ.app`.

Checksums: `SHA256SUMS.txt`.
