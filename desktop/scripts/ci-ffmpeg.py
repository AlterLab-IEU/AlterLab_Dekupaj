"""CI: put the ffmpeg and ffprobe that set-up installs (static-ffmpeg, as in desktop/src/setup-core.js) in a folder
and on the PATH of the steps that follow, so the tests run with the build users get.
python desktop/scripts/ci-ffmpeg.py <folder>"""
import os
import re
import shutil
import sys
from pathlib import Path

import static_ffmpeg.run

out = Path(sys.argv[1]).resolve()
out.mkdir(parents=True, exist_ok=True)
for src in static_ffmpeg.run.get_or_fetch_platform_executables_else_raise():
    dst = out / re.sub(r"(ffmpeg|ffprobe).*?(\.exe)?$", r"\1\2", Path(src).name)
    shutil.copyfile(src, dst)
    dst.chmod(0o755)
    print(dst)
if os.environ.get("GITHUB_PATH"):
    with open(os.environ["GITHUB_PATH"], "a", encoding="utf-8") as f:
        f.write(f"{out}\n")
