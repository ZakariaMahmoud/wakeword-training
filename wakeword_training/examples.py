"""Turns a few recordings into many training examples.

The important idea: every "yes" example is one short word alone in silence. A model that only compares them with long
sentences learns "a short word said by this person" instead of the wake word. So the ordinary talk is also cut into
thousands of short words alone in silence, and used as "no" examples.
"""
import numpy as np
from scipy.signal import fftconvolve, resample_poly

from .audio import BLOCK, FRAMES, LOOK, RATE, STEP, Features, loudness, read_wav, windows, word_end

VARIANTS = 30     # variations of each "yes" recording
SHORT_WORDS = 40  # short words cut from each recording of ordinary talk
BEFORE = np.zeros(LOOK + STEP * FRAMES)
AFTER = np.zeros(8000)
_features = None


def _of(sound):
    global _features
    if _features is None:
        _features = Features()  # one per process
    return _features.of(sound)


def vary(sound, rng):
    """Another voice, distance and room."""
    out = resample_poly(sound, 100, int(rng.integers(86, 117))).astype(np.float32)  # higher and faster, or the opposite
    if rng.random() < 0.5:
        n = int(rng.uniform(0.08, 0.35) * RATE)
        echo = rng.normal(size=n) * np.exp(-6.9 * np.arange(n) / n)
        out += (rng.uniform(0.1, 0.5) * fftconvolve(out, echo / np.sqrt((echo ** 2).sum()))[:len(out)]).astype(np.float32)
    return out * 10 ** (rng.uniform(-22, 6) / 20)


def add_background(sound, talk, rng):
    """Talk or noise behind the word, 5 to 30 dB lower. Not always."""
    if rng.random() < 0.4:
        return sound
    if rng.random() < 0.5 and len(talk) > len(sound):
        start = int(rng.integers(0, len(talk) - len(sound)))
        back = talk[start:start + len(sound)].astype(np.float32)
    else:
        back = rng.normal(size=len(sound))
        if rng.random() < 0.3:
            back = np.cumsum(back)  # a low rumble
        back = back - back.mean()
    return sound + back / max(np.abs(back).max(), 1e-6) * np.abs(sound).max() * 10 ** (rng.uniform(-30, -5) / 20)


def at_word_end(sound, end, rng):
    """The 4 windows that end 0, 80, 160 and 240 ms after the word: when a live detector should react."""
    full = np.concatenate([BEFORE, sound, AFTER])
    start = len(BEFORE) + end + int(rng.integers(-500, 501)) - LOOK - STEP * (FRAMES - 1)
    start = max(0, min(start, len(full) - LOOK - STEP * (FRAMES + 2)))
    return windows(_of(full[start:start + LOOK + STEP * (FRAMES + 2)]))


def yes(job):
    seed, path, talk_paths = job
    rng, sound = np.random.default_rng(seed), read_wav(path).astype(np.float32)
    talk = np.concatenate([read_wav(p) for p in talk_paths]) if talk_paths else np.zeros(0)
    out = [at_word_end(sound, word_end(sound), rng)]
    for _ in range(VARIANTS):
        other = vary(sound, rng)
        out.append(at_word_end(add_background(other, talk, rng), word_end(other), rng))
    return np.concatenate(out).astype(np.float16)


def no(job):
    seed, path = job
    rng, sound = np.random.default_rng(seed), read_wav(path).astype(np.float32)

    def whole(x):
        return windows(_of(np.concatenate([BEFORE, x, AFTER])))
    out = [whole(sound)] + [whole(vary(sound, rng)) for _ in range(3)]
    level = loudness(sound)
    loud = np.where(level > max(600, 0.15 * level.max()))[0]
    for _ in range(SHORT_WORDS if len(loud) > 15 else 0):
        start = int(rng.choice(loud)) * BLOCK
        word = sound[start:start + int(rng.uniform(0.2, 0.75) * RATE)].copy()
        fade = min(160, len(word) // 4)
        word[:fade] *= np.linspace(0, 1, fade)
        word[len(word) - fade:] *= np.linspace(1, 0, fade)
        word = np.concatenate([np.zeros(4000), vary(word, rng), AFTER])
        if np.abs(word).max() > 50:
            out.append(at_word_end(add_background(word, sound, rng), word_end(word), rng))
    return np.concatenate(out).astype(np.float16)
