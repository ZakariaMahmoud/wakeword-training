"""Guided recording: people say the word when they hear a beep, then talk normally without saying it."""
import queue
import re
import time

import numpy as np

from .audio import RATE, loudness, read_wav, write_wav

TAKE = 2.5     # seconds recorded after each beep
HEARD = 600    # a peak under this (out of 32767) means nobody spoke

# folder, how many, seconds each, quiet room?, instructions. Folders starting with "word" contain the wake word.
PARTS = [
    ("word-near", 25, TAKE, True, 'Sit 1 m from the microphone. After each beep, say "{word}" in your normal voice.'),
    ("word-far", 25, TAKE, True, 'Move 3 m away. Say "{word}" the way you would call it from there.'),
    ("word-moving", 25, TAKE, True, 'Walk around. Say "{word}" fast, slowly, softly, loudly, and with your back turned.'),
    ("word-noise", 25, TAKE, False, 'Turn on the TV or music as usual, stay 2-3 m away, and say "{word}".'),
    ("similar", 12, 5.0, True, 'Do NOT say "{word}". Say words that sound a bit like it, a few after each beep.'),
    ("talk", 90, 10.0, True, 'Do NOT say "{word}". One beep, then talk freely for 15 minutes: on the phone, with '
                             'someone, or read aloud. This is what stops false wake-ups, so do not skip it.'),
]


def spoken(project):
    return project.name.replace("-", " ").replace("_", " ")


def tone(freq, seconds, volume=0.15):
    t = np.arange(int(RATE * seconds))
    fade = np.minimum(1, np.minimum(t, len(t) - t) / 160)
    return (32767 * volume * fade * np.sin(2 * np.pi * freq * t / RATE)).astype(np.int16)


GO, AGAIN = tone(880, 0.12), tone(330, 0.25)
DONE = np.concatenate([tone(660, 0.12), tone(880, 0.12), tone(1100, 0.2)])


class Microphone:
    """Listens all the time in the background, so the start of a word is never missed."""

    def __init__(self, device=None):
        import sounddevice
        self._chunks = queue.Queue()
        self._stream = sounddevice.InputStream(
            samplerate=RATE, channels=1, dtype="int16", blocksize=RATE // 50, device=device,
            callback=lambda data, *_: self._chunks.put(data[:, 0].copy()))
        self._stream.start()

    def read(self):
        try:
            return self._chunks.get(timeout=3)
        except queue.Empty:
            raise SystemExit("The microphone stopped sending sound.") from None

    def take(self, seconds):
        """Only what is said from now on."""
        while not self._chunks.empty():
            self._chunks.get_nowait()
        sound = []
        while len(sound) < seconds * 50:
            sound.append(self.read())
        return np.concatenate(sound)

    def close(self):
        self._stream.stop()
        self._stream.close()


def play(sound, device=None):
    import sounddevice
    sounddevice.play(sound, RATE, device=device, blocking=True)


def problem(sound, quiet_room=True, one_word=True):
    """Why this recording cannot be used, or None."""
    level = loudness(sound)
    if level.max() < HEARD:
        return "I heard nothing"
    if one_word and quiet_room and level[-7:].max() > level.max() * 0.3:
        return "too late, the word was cut"
    return None


def record(project, speaker, mic, beep, ask=input, wait=time.sleep, parts=None):
    parts = parts or PARTS
    for number, (part, count, seconds, quiet_room, text) in enumerate(parts, 1):
        folder = project / "recordings" / speaker / part
        folder.mkdir(parents=True, exist_ok=True)
        missing = [i for i in range(1, count + 1) if not (folder / f"{i:03}.wav").exists()]
        if not missing:
            continue
        print(f"\n--- {number}/{len(parts)}: {text.format(word=spoken(project))}\n"
              f"    ({len(missing)} recordings of {seconds:g} s)", flush=True)
        ask("    Press Enter, then you have 8 seconds to get in place... ")
        wait(8)
        free, bad = part == "talk", 0
        if free:
            beep(GO)
        while missing:
            if not free:
                beep(GO)
            print(f"\r    {count - len(missing):3}/{count}  SPEAK NOW", end="", flush=True)
            sound = mic.take(seconds)
            why = None if free else problem(sound, quiet_room, part.startswith("word"))
            if why is None:
                bad = 0
                write_wav(folder / f"{missing.pop(0):03}.wav", sound)
                if not free:
                    print(f"\r    {count - len(missing):3}/{count}  wait...  ", end="", flush=True)
                    wait(0.5)
                continue
            bad += 1
            print(f"\n    {why}: once more", flush=True)
            beep(AGAIN)
            wait(0.6)
            if bad == 4:
                bad = 0
                ask("    Let's take a break. Press Enter to continue... ")
                wait(5)
        beep(DONE)
    print(f"\nDone, thank you {speaker}! The recordings are in {project / 'recordings' / speaker}", flush=True)


def recordings(project):
    """(recordings with the word, recordings without it), as sorted paths."""
    every = sorted((project / "recordings").glob("*/*/*.wav"))
    known = {p[0] for p in PARTS}
    other = {f.parent.name for f in every} - known
    if other:
        print(f"Ignoring unknown folders: {', '.join(sorted(other))}")
    return ([f for f in every if f.parent.name in known and f.parent.name.startswith("word")],
            [f for f in every if f.parent.name in known and not f.parent.name.startswith("word")])


def speech_seconds(path):
    """How long somebody is heard in this recording (pauses do not count)."""
    level = loudness(read_wav(path))
    return float((level[:len(level) // 5 * 5].reshape(-1, 5).max(1) > HEARD).sum() * 0.1)


def valid_speaker(name):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise SystemExit("The speaker name can only contain letters, digits, - and _")
    return name.lower()
