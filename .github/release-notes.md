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
- **Not yet split:** strings, horns, synths and organ stay together in OTHER. A synthesised bass can still land partly
  in OTHER, though more of it reaches BASS than in 3.4.
- **About 0.6 GB more to download** (the new model is 696 MB, V2.5 was 92 MB): still about 8 GB of models, about
  15 GB on disk once installed (14.8 GB measured on Windows, 19.7 GB at the peak). Set-up asks for 24 GB free and
  stops below 23.
- **Speed.** Splitting a song into vocals, drums, bass and the rest took 34 s per MUSDB18 song on an RTX 5090, against
  26 s in 3.4. Without a GPU the new model is slow: it took 78 s for ten seconds of music on our processor.
- **On a Mac** the new model runs on PyTorch on the Apple GPU. The Mac timings on the website are from 3.3.
- **Lyrics** no longer carry lines like "Thank you." or "Bye." that the speech model invents over a held note or a
  guitar solo. A line with more in it ("I want to thank you...") is kept.

**Updating:** install over your current version. Set-up runs again, downloads Gaborformer, removes V2.5 and anything
else 3.5 no longer uses, and keeps your projects. Projects made with 3.3 and 3.4 open as they were.

The installers are small: on first launch DEKUPAJ installs its own Python and PyTorch and downloads about 8 GB of models
(24 GB free during setup, about 15 GB once installed) into a folder you choose. Free for non-commercial use; see
`MODELS.md` for each model's licence.

- Windows: NVIDIA GPU recommended. Not code-signed: SmartScreen → *More info* → *Run anyway*.
- macOS 26 or 27: not notarised. First launch: open the app, close the warning, then System Settings → Privacy & Security
  → Open Anyway. If macOS says the app is damaged: `xattr -dr com.apple.quarantine /Applications/DEKUPAJ.app`.

Checksums: `SHA256SUMS.txt`.
