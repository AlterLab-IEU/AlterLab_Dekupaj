DEKUPAJ 3.3.2 - first-run setup fixes.

**Windows 10/11 x64**  `DEKUPAJ-Setup-win-x64.exe` · **macOS 13+, Apple Silicon**  `DEKUPAJ-mac-arm64.dmg`

- Model downloads are faster and resumable: large files over four connections, six downloads at a time, picked up where they stopped if setup is interrupted. Every model checkpoint is checked by size and SHA-256.
- The MVSep mega 53-stems checkpoint comes first from a byte-identical Hugging Face copy (accepted only if its SHA-256 matches the publisher's file), then from the publisher's GitHub release.
- A model file cut short by an earlier interrupted setup is detected and downloaded again.
- The setup screen shows the combined speed, the slowest file and the time left; the log no longer fills with progress bars.

Updating from 3.3.0 / 3.3.1: install over it; setup runs again, keeps your models and fetches only what is missing.

The installers are small: on first launch DEKUPAJ installs its own Python and PyTorch and downloads about 14 GB of models
(28 GB free during setup, about 20 GB once installed) into a folder you choose. Free for non-commercial use; see `MODELS.md` for each model's licence.

- Windows: NVIDIA GPU recommended. Not code-signed: SmartScreen → *More info* → *Run anyway*.
- macOS: not notarised. First launch: right-click → *Open* (macOS 15: System Settings → Privacy & Security → Open Anyway).
  If macOS says the app is damaged: `xattr -dr com.apple.quarantine /Applications/DEKUPAJ.app`. Mac separation speed is not measured yet.

Checksums: `SHA256SUMS.txt`.
