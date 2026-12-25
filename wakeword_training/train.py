"""Trains the small network, and measures it honestly: every recording is tested with a model that never heard it."""
import json
import multiprocessing as mp
import os
import tempfile
import time
from pathlib import Path

import numpy as np

from . import data, examples
from .audio import FRAMES, LOOK, RATE, SIZE, STEP, read_wav
from .detector import Detector, network
from .record import recordings, speech_seconds

FOLDS, STEPS, HIDDEN, INPUT = 5, 2600, 64, FRAMES * SIZE
THRESHOLDS = (0.5, 0.7, 0.8, 0.9, 0.95, 0.98)
YES, TALK, HARD_TALK, OTHER, HARD_OTHER = 512, 640, 384, 1536, 512  # examples of each kind in one training step


def _forward(m, x):
    """Raw scores of examples that are not normalised yet."""
    h = np.maximum((x - m["mean"]) / m["std"] @ m["w1"] + m["b1"], 0)
    return (np.maximum(h @ m["w2"] + m["b2"], 0) @ m["w3"] + m["b3"])[:, 0]


def fit(yes, talk, other, seed=0, steps=STEPS, progress=lambda done: None):
    """yes / talk: float32 examples with / without the word. other: arrays of (n, 16, SIZE) features of other sound."""
    rng = np.random.default_rng(seed)

    def sample(n):  # 8 blocks in a row: much faster to read from disk than single examples
        source, block = other[int(rng.integers(len(other)))], n // 8
        out = []
        for _ in range(8):
            i, cut = int(rng.integers(0, len(source) - block + 1)), int(rng.integers(0, source.shape[1] - FRAMES + 1))
            out.append(source[i:i + block, cut:cut + FRAMES].reshape(-1, INPUT))
        return np.concatenate(out).astype(np.float32)

    def pick(x, n, among=None):
        i = rng.integers(0, len(x) if among is None else len(among), n)
        return x[i if among is None else among[i]]

    first = np.concatenate([sample(8000), pick(yes, 4000)])
    m = {"mean": first.mean(0), "std": first.std(0) + 1e-3}
    for k, (a, b) in enumerate(((INPUT, HIDDEN), (HIDDEN, 32), (32, 1)), 1):
        m[f"w{k}"] = (rng.normal(size=(a, b)) * np.sqrt(2 / a)).astype(np.float32)
        m[f"b{k}"] = np.zeros(b, np.float32)
    names = [k for k in m if k[0] in "wb"]
    moment, variance = ({k: np.zeros_like(m[k]) for k in names} for _ in range(2))
    hard, kept = np.zeros((8000, INPUT), np.float32), 0   # the other sounds he confuses most
    hard_talk = np.arange(len(talk))                      # the ordinary talk he confuses most
    noise = rng.normal(size=(1 << 22) + 4000 * INPUT).astype(np.float32) * 0.15  # reused from random places: fast
    weight = np.ones((YES + TALK + HARD_TALK + OTHER + HARD_OTHER, 1), np.float32)
    weight[:YES] = 2

    for t in range(1, steps + 1):
        fresh = sample(OTHER)
        if t > 200 and t % 2:
            if kept > len(hard) - 48:
                hard[:4000] = hard[np.argsort(-_forward(m, hard[:kept]))[:4000]]
                kept = 4000
            hard[kept:kept + 48] = fresh[np.argsort(-_forward(m, fresh))[:48]]
            kept += 48
        parts = [pick(yes, YES), pick(talk, TALK), pick(talk, HARD_TALK, hard_talk), fresh]
        if kept > HARD_OTHER:
            parts.append(hard[rng.integers(0, kept, HARD_OTHER)])
        x = np.concatenate(parts)
        start = int(rng.integers(1 << 22))
        x = (x - m["mean"]) / m["std"] + noise[start:start + x.size].reshape(x.shape)
        y = np.zeros((len(x), 1), np.float32)
        y[:YES] = 1

        h1 = np.maximum(x @ m["w1"] + m["b1"], 0)
        drop = (rng.random(h1.shape, np.float32) > 0.3) / np.float32(0.7)
        h1 *= drop
        h2 = np.maximum(h1 @ m["w2"] + m["b2"], 0)
        p = 1 / (1 + np.exp(-np.clip(h2 @ m["w3"] + m["b3"], -40, 40)))
        d3 = (p - y) * weight[:len(x)] / len(x)
        d2 = d3 @ m["w3"].T * (h2 > 0)
        d1 = d2 @ m["w2"].T * drop * (h1 > 0)
        gradient = {"w3": h2.T @ d3, "b3": d3.sum(0), "w2": h1.T @ d2, "b2": d2.sum(0), "w1": x.T @ d1, "b1": d1.sum(0)}
        rate = 1.5e-3 * min(1, t / 100) * 0.5 * (1 + np.cos(np.pi * t / steps)) + 1e-5
        for k in names:  # AdamW
            moment[k] = 0.9 * moment[k] + 0.1 * gradient[k]
            variance[k] = 0.999 * variance[k] + 0.001 * gradient[k] ** 2
            step = moment[k] / (1 - 0.9 ** t) / (np.sqrt(variance[k] / (1 - 0.999 ** t)) + 1e-8)
            m[k] = (m[k] - rate * (step + (0.01 * m[k] if k[0] == "w" else 0))).astype(np.float32)

        if t % 200 == 0:
            scores = np.concatenate([_forward(m, talk[i:i + 8000]) for i in range(0, len(talk), 8000)])
            hard_talk = np.argsort(-scores)[:max(400, len(talk) // 25)]
            progress(t / steps)
    return {k: np.asarray(v, np.float32) for k, v in m.items()}


# ---------------------------------------------------------------- measuring
def wake_ups(scores, threshold, pause=25):
    """Separate wake-ups: high scores less than 2 seconds apart count once."""
    high = np.where(np.asarray(scores) > threshold)[0]
    return 0 if not len(high) else 1 + int((np.diff(high) > pause).sum())


def _live_scores(detector, path):
    """Plays a recording through the live detector, as a microphone would."""
    detector.reset()
    return detector.scores(np.concatenate([np.zeros(RATE, np.int16), read_wav(path), np.zeros(RATE, np.int16)]))


def _validation_scores(m):
    v, out = data.validation(), []
    for i in range(0, len(v) - FRAMES + 1, 20000):
        part = np.asarray(v[i:i + 20000 + FRAMES - 1], np.float32)
        x = np.lib.stride_tricks.sliding_window_view(part, FRAMES, axis=0).transpose(0, 2, 1).reshape(-1, INPUT)
        out.append(network(m, x))
    return np.concatenate(out), len(v) * STEP / RATE / 3600


def _job(job):
    """One model. fold = the recordings kept away from it, or None for the final model."""
    folder, fold, yes_paths, no_paths = job
    folder = Path(folder)
    yes, talk = np.load(folder / "yes.npy", mmap_mode="r"), np.load(folder / "no.npy", mmap_mode="r")
    from_file = np.load(folder / "no_file.npy")
    if fold is None:
        seen_yes, seen_no = np.ones(len(yes), bool), np.ones(len(talk), bool)
    else:
        seen_yes, seen_no = np.arange(len(yes)) % FOLDS != fold, from_file % FOLDS != fold
    name = "final model" if fold is None else f"test model {fold + 1}"
    m = fit(yes[seen_yes].reshape(-1, INPUT).astype(np.float32), talk[seen_no].astype(np.float32), data.other_sound(),
            seed=FOLDS if fold is None else fold,
            progress=lambda done: print(f"  {name}: {done:.0%}", flush=True) if round(done * 100) % 25 < 8 else None)
    path = folder / f"{fold}.npz"
    np.savez(path, **m)
    if fold is None:
        return None
    detector = Detector(path)
    false, hours = _validation_scores(m)
    return ({i: max(_live_scores(detector, p)) for i, p in enumerate(yes_paths) if i % FOLDS == fold},
            {i: _live_scores(detector, p) for i, p in enumerate(no_paths) if i % FOLDS == fold},
            {t: wake_ups(false, t) / hours for t in THRESHOLDS})


def choose(rows):
    """The strictest threshold that hears the word almost (1%) as often as the best one."""
    best = max(r["heard"] for r in rows)
    return max(r["threshold"] for r in rows if r["heard"] >= best - 0.01 - 1e-9)


def report(yes_paths, no_paths, results):
    heard, talk, other = {}, {}, []
    for a, b, c in results:
        heard.update(a)
        talk.update(b)
        other.append(c)
    rows = []
    for t in THRESHOLDS:
        by_part = {}
        for i, p in enumerate(yes_paths):
            good, total = by_part.get(p.parent.name, (0, 0))
            by_part[p.parent.name] = (good + (heard[i] > t), total + 1)
        false = {i: wake_ups(talk[i], t) for i in talk}
        rows.append({"threshold": t, "heard": sum(v > t for v in heard.values()) / len(heard), "parts": by_part,
                     "false_in_talk": sum(n for i, n in false.items() if no_paths[i].parent.name == "talk"),
                     "false_in_similar": sum(n for i, n in false.items() if no_paths[i].parent.name == "similar"),
                     "false_per_hour_other": sorted(round(o[t], 2) for o in other)})
    threshold = choose(rows)
    return {"threshold": threshold, "rows": rows,
            "minutes_of_talk": round(sum(speech_seconds(p) for p in no_paths if p.parent.name == "talk") / 60, 1),
            "missed": [str(Path(*p.parts[-3:])) for i, p in enumerate(yes_paths) if heard[i] <= threshold],
            "false": [[str(Path(*p.parts[-3:])), round(int(np.argmax(talk[i])) * STEP / RATE - 1, 1)]
                      for i, p in enumerate(no_paths) if wake_ups(talk[i], threshold)]}


def show(r):
    parts = list(r["rows"][0]["parts"])
    lines = ["Every recording was tested with a model that never heard it.", "",
             "threshold  heard  " + "  ".join(f"{p:>11}" for p in parts) + "   false: talk  similar  other people/hour"]
    for row in r["rows"]:
        o = row["false_per_hour_other"]
        lines.append(f"{'->' if row['threshold'] == r['threshold'] else '  '} {row['threshold']:<6}  {row['heard']:4.0%}  "
                     + "  ".join("{:>11}".format("{}/{}".format(*row["parts"][p])) for p in parts)
                     + f"   {row['false_in_talk']:>11}  {row['false_in_similar']:>7}  {o[0]:.2f} to {o[-1]:.2f}")
    lines += ["", f"False wake-ups in talk are counted over {r['minutes_of_talk']} minutes of speech.",
              f"Chosen threshold: {r['threshold']} (saved in the model)."]
    if r["missed"]:
        lines += ["", "Not heard:"] + [f"  {p}" for p in r["missed"]]
    if r["false"]:
        lines += ["", "False wake-ups. Listen to these: if the wake word was really said, delete the file and train again:"]
        lines += [f"  {p}  around {s} s" for p, s in r["false"]]
    return "\n".join(lines)


def train(project, test=True, workers=None):
    yes_paths, no_paths = recordings(project)
    if len(yes_paths) < 20 or sum(p.parent.name == "talk" for p in no_paths) < 20:
        raise SystemExit("Not enough recordings: at least 20 with the word and 20 of ordinary talk. "
                         f"Run: wakeword-training record {project} --speaker YOUR_NAME")
    data.other_sound(), data.validation()  # fail now rather than in 5 minutes
    data.speech_models()  # here, once: not in every process at the same time
    os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"  # one process per model instead
    workers = workers or max(1, min(6, (os.cpu_count() or 2) - 1))
    began = time.time()
    with tempfile.TemporaryDirectory(prefix="wakeword-") as folder, mp.get_context("spawn").Pool(workers) as pool:
        print(f"1/2 Preparing examples from {len(yes_paths) + len(no_paths)} recordings...", flush=True)
        # the talk mixed behind a word comes from the same fold, so test recordings never leak into training
        yes = pool.map_async(examples.yes, [(i, p, [n for j, n in enumerate(no_paths) if j % FOLDS == i % FOLDS])
                                            for i, p in enumerate(yes_paths)], chunksize=2)
        no = pool.map_async(examples.no, [(100_000 + i, p) for i, p in enumerate(no_paths)], chunksize=2)
        yes, no = yes.get(), no.get()
        np.save(Path(folder) / "yes.npy", np.stack(yes))
        np.save(Path(folder) / "no.npy", np.concatenate(no))
        np.save(Path(folder) / "no_file.npy", np.repeat(np.arange(len(no)), [len(n) for n in no]))
        del yes, no
        folds = [None, *range(FOLDS)] if test else [None]
        print(f"2/2 Training {len(folds)} model(s) on {workers} core(s)...", flush=True)
        results = pool.map(_job, [(folder, k, yes_paths, no_paths) for k in folds], chunksize=1)
        with np.load(Path(folder) / "None.npz") as f:
            model = {k: f[k] for k in f.files}
    r = report(yes_paths, no_paths, results[1:]) if test else None
    model["threshold"] = np.float32(r["threshold"] if r else 0.9)
    out = project / f"{project.name}.npz"
    np.savez(out, **model)
    if r:
        text = show(r)
        (project / "report.txt").write_text(text + "\n")
        (project / "report.json").write_text(json.dumps(r, indent=1) + "\n")
        print("\n" + text)
    print(f"\nModel: {out} ({out.stat().st_size // 1024} KB), {time.time() - began:.0f} s", flush=True)
    return out
