"""Resumable, multi-connection AirfRANS download. Rerun it after an interruption to continue.

    python scripts/download_airfrans.py --root data

Fetches the same file as `airfrans.dataset.download(..., OpenFOAM=False)`, which uses one
connection and has to restart from zero if it drops. Extraction checks every file's CRC.
"""
from __future__ import annotations

import argparse
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

URL = "https://data.isir.upmc.fr/extrality/NeurIPS_2022/Dataset.zip"
CHUNK = 16 * 1024 * 1024


def fetch(i: int, start: int, end: int, parts: Path, retries: int = 10) -> int:
    """Download bytes start..end (inclusive) to a part file, skipping finished parts."""
    out, want = parts / f"{i:05d}", end - start + 1
    if out.exists() and out.stat().st_size == want:
        return want
    for attempt in range(retries):
        try:
            req = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=60) as r:
                if r.status != 206:
                    raise OSError(f"expected HTTP 206, got {r.status}")
                data = r.read()
            if len(data) != want:
                raise OSError(f"short read: {len(data)} of {want} bytes")
            tmp = out.with_suffix(".tmp")
            tmp.write_bytes(data)
            tmp.replace(out)
            return want
        except OSError as e:
            if attempt == retries - 1:
                raise
            print(f"part {i}: {e}; retrying", flush=True)
            time.sleep(min(2**attempt, 60))
    raise AssertionError("unreachable")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--connections", type=int, default=8)
    args = ap.parse_args()
    root = Path(args.root)
    parts, archive = root / "Dataset.parts", root / "Dataset.zip"
    parts.mkdir(parents=True, exist_ok=True)

    with urllib.request.urlopen(urllib.request.Request(URL, method="HEAD"), timeout=60) as r:
        size = int(r.headers["Content-Length"])
    if not (archive.exists() and archive.stat().st_size == size):
        ranges = [(s, min(s + CHUNK, size) - 1) for s in range(0, size, CHUNK)]
        done, t0, last = 0, time.time(), 0.0
        with ThreadPoolExecutor(args.connections) as ex:
            futures = [ex.submit(fetch, i, s, e, parts) for i, (s, e) in enumerate(ranges)]
            for f in as_completed(futures):
                done += f.result()
                if time.time() - last > 20:
                    last = time.time()
                    print(f"{done/1e9:.2f}/{size/1e9:.2f} GB  {done/1e6/(last-t0):.1f} MB/s", flush=True)
        with open(archive, "wb") as out:
            for i in range(len(ranges)):
                out.write((parts / f"{i:05d}").read_bytes())
        if archive.stat().st_size != size:
            raise SystemExit("assembled archive has the wrong size")
        for i in range(len(ranges)):
            (parts / f"{i:05d}").unlink()
    print("extracting", flush=True)
    with zipfile.ZipFile(archive) as z:
        z.extractall(root)
    print("done", flush=True)


if __name__ == "__main__":
    main()
