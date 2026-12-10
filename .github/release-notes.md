DEKUPAJ 3.5.1 - guitars and keys come apart again, the drums and bass are cleaner, and the Mac app is made for macOS 26 and 27.

**Windows 10/11 x64**  `DEKUPAJ-Setup-win-x64.exe` · **macOS 26 Tahoe and macOS 27, Apple Silicon**  `DEKUPAJ-mac-arm64.dmg`

3.5.1 is for the current macOS:

- **The Mac app needs macOS 26 Tahoe or macOS 27.** It runs its separation on the Apple GPU there. On older versions
  DEKUPAJ fell back to the processor, where 3.5's new model takes hours for one song, so macOS now declines to open the
  app on them.
- The DMG is built on macOS 26 and the same build is checked on macOS 27 for every release: set-up, the new model, the
  engine. GitHub's Mac machines have no usable GPU, so that check runs on the processor; speed on the Apple GPU is
  measured on our own Macs.
- First launch on a Mac: open the app and close the warning, then *System Settings, Privacy & Security, Open Anyway*.

3.5 changes the model that splits a song's instrumental, and a film's music, into drums, bass and the rest:

- **Gaborformer 6-stem** by Sevag Hanssian (weights for non-commercial use, code MIT) instead of Mini-BS-RoFormer V2.5.
  A song gets its **GUITARS** and **KEYS** rows back, each when one plays; a film's music gets guitars and piano rows too.
- **Better splits.** On MUSDB18's 14 validation songs: 12.80 dB SDR over vocals, drums, bass and other, against 12.26
  for 3.4.0, 12.28 for 3.3's models and 9.29 for Demucs htdemucs_ft; better than 3.3 on 11 of the 14 songs. On the
  first 12 test songs, which Gaborformer's author held out of its training: 10.74 dB against 10.34 for 3.3's models,
  better on 9 of 12. Most of the gain is in the drums and the bass.
- **Still not back:** the named instruments inside the families (strings, horns, synths, organ). They stay in OTHER.
  The synthesised bass in the first minute of our own test song still lands mostly in OTHER (more of it reaches BASS
  than in 3.4).
- **About 0.6 GB more to download** (the new model is 696 MB, V2.5 was 92 MB): still about 8 GB of models, about
  15 GB on disk once installed (14.8 GB measured on Windows, 19.7 GB at the peak). Set-up asks for 24 GB free and
  stops below 23.
- **Speed.** Splitting a song into vocals, drums, bass and the rest took 34 s per MUSDB18 song on an RTX 5090, against
  26 s in 3.4. Without a GPU the new model is slow: it took 78 s for ten seconds of music on our processor.
- **On a Mac** the new model runs on PyTorch on the Apple GPU. The Mac timings on the website are from 3.3.
- **Lyrics** no longer carry lines like "Thank you." or "Bye." that the speech model invents over a held note or a
  guitar solo. A line with more in it ("I want to thank you...") is kept.
- **Updating** fetches Gaborformer and removes V2.5. Projects made with 3.3 and 3.4 open as they were.

In 3.4.0, every model it downloads states its licence. Four of the separation models in 3.3 stated none, and 3.4
replaced them with models whose publishers state one:

- **Vocals:** anvuew's BS-RoFormer (GPL-3.0) instead of Revive v3e. It is the better vocal model: on MUSDB18 it beat
  Revive v3e on 11 of 12 test songs, by 0.9 dB on average. Singing left in a film's music uses it too.
- **Lead and backing vocals:** anvuew's karaoke model (GPL-3.0) instead of becruily's.
- **Drums, bass and the rest:** Mini-BS-RoFormer V2.5 by HiDolen (CC BY-NC 4.0) instead of BS-RoFormer SW. A film's
  music now gets the same rows: drums, bass, other.
- **A song now comes apart into vocals, drums, bass and other.** The guitars and keys rows, and the named instruments
  inside the families (strings, horns, synths and so on), came from the models without a licence and are not in 3.4.
  The drum kit stays: kick, snare, cymbals and toms, from DrumSep (MIT).
- **Measured** on MUSDB18's 14 validation songs (V2.5 was trained on the test songs): 12.26 dB SDR over vocals, drums,
  bass and other, against 9.29 dB for Demucs htdemucs_ft, ahead on all 14. Against 3.3's models on the same songs a
  typical song comes out about 0.5 dB lower, mostly in the drums, with better vocals. It can miss a synthesised bass:
  in our own test song, 25 seconds of it land in other. Lyrics (word error rate 0.19) and sung pitch (RPA 0.976,
  note F 0.63) measure as they did in 3.3.
- **About 2.3 GB less to download** (about 8 GB of models), about 15 GB on disk once installed.
- **Updating** removes the four old models (2.8 GB) along with the files 3.3.5 already removed. Projects made with
  3.3 open as they were.
- On a Mac the drums, bass and other model runs on PyTorch (the Apple GPU), not on MLX. The other separation models
  still run on MLX on macOS 15 and later.
- `MODELS.md` lists every model with its licence; WavLM's is now given (CC BY-SA 3.0).
- **MIDI export works again.** It answered an error: setuptools 82 dropped a module that Basic Pitch's resampler
  imports, and on Windows the TensorFlow under Basic Pitch cannot import next to numpy 2. Set-up now pins both in the
  MIDI environment, and updating repairs an existing install. Checked on Windows; the setuptools pin covers a Mac too.

In 3.3.5, a smaller set-up:

- **About 10 GB of models to download instead of 14**, and about 17 GB on disk once installed instead of 21.
  - Three of the speech and sound models came in two file formats and set-up fetched both. It now fetches the one the
    engine reads (1.9 GB less).
  - Type to isolate no longer needs CLAP's 2.2 GB training checkpoint or RoBERTa's weights (0.5 GB): AudioSep's own
    checkpoint already holds the same CLAP model, bit for bit. Isolate returns exactly what it returned before.
  - An install updated from 3.3.3 or 3.3.4 has those files removed during set-up.
- **`MODELS.md` gives each licence as its publisher states it.**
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

Updating from 3.4.x or 3.3.x: install over it. Setup runs again, downloads what is new, removes the models 3.5 no
longer uses and the files the engine never reads, and keeps your projects.

The installers are small: on first launch DEKUPAJ installs its own Python and PyTorch and downloads about 8 GB of models
(24 GB free during setup, about 15 GB once installed) into a folder you choose. Free for non-commercial use; see
`MODELS.md` for each model's licence.

- Windows: NVIDIA GPU recommended. Not code-signed: SmartScreen → *More info* → *Run anyway*.
- macOS 26 or 27: not notarised. First launch: open the app, close the warning, then System Settings → Privacy & Security
  → Open Anyway. If macOS says the app is damaged: `xattr -dr com.apple.quarantine /Applications/DEKUPAJ.app`.

Checksums: `SHA256SUMS.txt`.
