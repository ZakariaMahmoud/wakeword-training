"""Downloads what is needed once, into a cache shared by all your wake words.

Nothing here is part of this repository. Both sources come from the openWakeWord project and are licensed
CC BY-NC-SA 4.0 (non-commercial), which also matters for the models you train with them: see the README.
"""
import hashlib
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

CACHE = Path(os.getenv("WAKEWORD_CACHE", Path.home() / ".cache" / "wakeword-training"))
SPEECH = "https://media.githubusercontent.com/media/dscripka/openWakeWord/v0.4.0/openwakeword/resources/models/"
SPEECH_FILES = {
    "melspectrogram.onnx": "ba2b0e0f8b7b875369a2c89cb13360ff53bac436f2895cced9f479fa65eb176f",
    "embedding_model.onnx": "ba754db3cd768a524c655ea90655ee5e6055a43b8dfd29366a11e93716ae9e51",
}
FEATURES = ("https://huggingface.co/datasets/davidscripka/openwakeword_features/resolve/"
            "985bf1b47e7f19c07741af82bfe32d5a9dc56096/")
OTHER = "openwakeword_features_ACAV100M_2000_hrs_16bit.npy"
OTHER_HEADER, OTHER_WINDOWS, WINDOW_BYTES = 128, 5_625_000, 16 * 96 * 2
VALIDATION = "validation_set_features.npy"
VALIDATION_SHA = "a56a8a0f8e0efb91900acc6de4c0cdf4c564842e8475a7d49b36c039e17a690f"
VALIDATION_BYTES = 184_836_608
PARTS, PART_WINDOWS = 6, 160_000  # 6 slices spread over the 17 GB file: 3 GB, about 340 hours of sound
PART_BYTES = PART_WINDOWS * WINDOW_BYTES


def _fetch(url, path, start=0, size=None, sha256=None):
    """Downloads a file, or `size` bytes of it from `start`. An interrupted download continues where it stopped."""
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    for attempt in range(5):
        have = part.stat().st_size if part.exists() else 0
        if size is not None and have >= size:
            break
        request = urllib.request.Request(url, headers={"User-Agent": "wakeword-training"})
        if have or size is not None:
            last = "" if size is None else start + size - 1
            request.add_header("Range", f"bytes={start + have}-{last}")
        try:
            with urllib.request.urlopen(request, timeout=60) as answer:
                if "Range" in request.headers and answer.status != 206:
                    if size is not None:
                        raise RuntimeError(f"{url}: the server does not support partial downloads")
                    have = 0  # it sent the whole file again
                with open(part, "ab" if have else "wb") as f:
                    while chunk := answer.read(1 << 20):
                        f.write(chunk)
            if size is None or part.stat().st_size >= size:
                break
        except OSError:
            if attempt == 4:
                raise
    if size is not None and part.stat().st_size != size:
        part.unlink()
        raise RuntimeError(f"{path.name}: wrong size, please try again")
    if sha256:
        with open(part, "rb") as f:
            found = hashlib.file_digest(f, "sha256").hexdigest()
        if found != sha256:
            part.unlink()
            raise RuntimeError(f"{path.name}: the file is not the expected one")
    part.replace(path)
    return path


def speech_models():
    """The two small networks that turn sound into speech features (2.4 MB)."""
    return [_fetch(SPEECH + name, CACHE / name, sha256=sha) for name, sha in SPEECH_FILES.items()]


def download():
    """Everything needed for training and testing (3.2 GB)."""
    speech_models()
    print(f"Downloading 3.1 GB of speech features to {CACHE} (once for all your wake words)...", flush=True)
    every = (OTHER_WINDOWS // PARTS) * WINDOW_BYTES
    with ThreadPoolExecutor(PARTS + 1) as pool:
        jobs = [pool.submit(_fetch, FEATURES + OTHER, CACHE / f"other-{i}.f2", OTHER_HEADER + i * every, PART_BYTES)
                for i in range(PARTS)]
        jobs.append(pool.submit(_fetch, FEATURES + VALIDATION, CACHE / VALIDATION, 0, VALIDATION_BYTES, VALIDATION_SHA))
        for done, job in enumerate(jobs, 1):
            job.result()
            print(f"  {done}/{len(jobs)}", flush=True)


def other_sound():
    """Features of hundreds of hours of other people, music and noise: never the wake word."""
    paths = [CACHE / f"other-{i}.f2" for i in range(PARTS)]
    if not all(p.exists() for p in paths):
        raise SystemExit("Training data is missing. Run this first: wakeword-training download")
    return [np.memmap(p, dtype="<f2", mode="r").reshape(-1, 16, 96) for p in paths]


def validation():
    """Features of 10.7 hours of conversations and music, only used to count false wake-ups."""
    path = CACHE / VALIDATION
    if not path.exists():
        raise SystemExit("Test data is missing. Run this first: wakeword-training download")
    return np.load(path, mmap_mode="r")
