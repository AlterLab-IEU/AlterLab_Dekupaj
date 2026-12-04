"""Resumable, multi-connection downloader for fetch_models.py.
A file arrives as <name>.part.<i> pieces next to the target; a broken or killed setup picks up where it stopped.
Prints '@@ pct <name> <pct> <MB/s> <eta s> <done MB> <total MB>' about once a second for the setup screen,
and a plain line every 10 % for the log."""
import hashlib
import ssl
import sys
import threading
import time
import urllib.error  # noqa: F401
import urllib.request
from pathlib import Path

CTX = ssl.create_default_context()  # system store (and SSL_CERT_FILE), so campus/corporate proxies keep working
try:  # plus certifi, for Pythons that ship without a usable store
    import certifi
    CTX.load_verify_locations(cafile=certifi.where())
except Exception:  # noqa: BLE001
    pass
UA = {"User-Agent": "DEKUPAJ-setup/1 (+https://github.com/AlterLab-IEU/AlterLab_Dekupaj)"}
OUT = threading.Lock()
MB = 2 ** 20


def say(*a):
    with OUT:
        print(*a, flush=True)


def _open(url, rng=None, method="GET"):
    h = dict(UA)
    if rng:
        h["Range"] = rng
    return urllib.request.urlopen(urllib.request.Request(url, headers=h, method=method), timeout=30, context=CTX)


def _probe(url):
    """(final_url, size or None, ranges ok)"""
    try:
        with _open(url, "bytes=0-0") as r:
            cr = r.headers.get("Content-Range", "")
            if r.status == 206 and "/" in cr and cr.rsplit("/", 1)[1].isdigit():
                return r.geturl(), int(cr.rsplit("/", 1)[1]), True
            n = r.headers.get("Content-Length")
            return r.geturl(), int(n) if n and n.isdigit() else None, False
    except Exception:  # noqa: BLE001
        return url, None, False


def fetch(url, where: Path, sha256=None, conns=4, label=None, split_mb=96, size=None):
    """url may be a list: sources are tried in order. Pieces carry over between sources only when the size matches
    and the sha256 is known, since the checksum is what proves the bytes are the same."""
    where = Path(where)
    urls = [url] if isinstance(url, str) else list(url)
    if where.exists():
        # older setups wrote straight to the final name, so a quit mid-download left a short file that looked done
        want = size if size else _probe(urls[0])[1]
        if not want or where.stat().st_size == want:
            return where
        say(f"!! {label or where.name}: {where.stat().st_size} bytes, expected {want}; downloading again")
        where.unlink()
    for k, u in enumerate(urls):
        try:
            return _fetch(u, where, sha256, conns, label, split_mb, keep=bool(sha256))
        except Exception as e:  # noqa: BLE001
            if k == len(urls) - 1:
                raise
            say(f"!! {label or where.name}: {e}; trying the next source")


def _fetch(url, where, sha256, conns, label, split_mb, keep):
    where.parent.mkdir(parents=True, exist_ok=True)
    name = label or where.name
    say("@@ get", name)
    final, total, ranges = _probe(url)
    n = conns if (ranges and total and total > split_mb * MB) else 1
    if not ranges or not keep:  # cannot resume without ranges, or cannot prove old pieces match
        for p in where.parent.glob(where.name + ".part.*"):
            p.unlink()
    step = (total // n) if total else 0
    segs = [(i * step, (total - 1) if i == n - 1 else (i + 1) * step - 1) if total else (0, None) for i in range(n)]
    parts = [where.with_name(f"{where.name}.part.{i}") for i in range(n)]
    done = [p.stat().st_size if p.exists() else 0 for p in parts]
    errors, t0, base = [], time.time(), sum(done)

    def worker(i):
        a, b = segs[i]
        for attempt in range(8):
            have = parts[i].stat().st_size if parts[i].exists() else 0
            if b is not None and a + have > b:
                return
            try:
                rng = f"bytes={a + have}-{b}" if (ranges and (have or n > 1)) else None
                with _open(final, rng) as r, open(parts[i], "ab") as f:
                    if have and r.status != 206:  # server ignored the range: start this piece again
                        f.truncate(0)
                        done[i] = 0
                    while True:
                        c = r.read(MB)
                        if not c:
                            break
                        f.write(c)
                        done[i] += len(c)
                if b is None or done[i] >= b - a + 1:
                    return
            except Exception as e:  # noqa: BLE001
                code = getattr(e, "code", None)
                if attempt == 7 or (code and 400 <= code < 500 and code not in (408, 429)):
                    errors.append(e)
                    return
                time.sleep(min(30, 2 ** attempt))

    th = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(n)]
    for t in th:
        t.start()
    last_dec = -1
    while any(t.is_alive() for t in th):
        time.sleep(1)
        got = sum(done)
        rate = (got - base) / max(0.5, time.time() - t0)
        if total:
            pct = min(100, got * 100 // total)
            eta = int((total - got) / rate) if rate > 1 else -1
            say(f"@@ pct {name} {pct} {rate / MB:.1f} {eta} {got // MB} {total // MB}")
            if pct // 10 != last_dec:
                last_dec = pct // 10
                say(f"   {name} {pct}%  {got // MB}/{total // MB} MB  {rate / MB:.1f} MB/s")
        else:
            say(f"@@ pct {name} -1 {rate / MB:.1f} -1 {got // MB} 0")
    for t in th:
        t.join()
    if errors:
        raise RuntimeError(f"{name}: {errors[0]}")
    tmp = where.with_name(where.name + ".tmp")
    with open(tmp, "wb") as out:
        for p in parts:
            with open(p, "rb") as f:
                while c := f.read(8 * MB):
                    out.write(c)
    if total and tmp.stat().st_size != total:
        tmp.unlink()
        raise RuntimeError(f"{name}: size {tmp.stat().st_size if tmp.exists() else 0} != {total}")
    if sha256:
        h = hashlib.sha256()
        with open(tmp, "rb") as f:
            while c := f.read(8 * MB):
                h.update(c)
        if h.hexdigest() != sha256:
            tmp.unlink()
            for p in parts:
                p.unlink()
            raise RuntimeError(f"{name}: checksum mismatch, pieces removed")
    tmp.replace(where)
    for p in parts:
        p.unlink()
    say(f"@@ pct {name} 100 0 0 {total // MB if total else 0} {total // MB if total else 0}")
    return where


if __name__ == "__main__":
    fetch(sys.argv[1], Path(sys.argv[2]), split_mb=int(sys.argv[3]) if len(sys.argv) > 3 else 96)
