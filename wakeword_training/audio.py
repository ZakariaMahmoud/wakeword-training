"""Sound in, speech features out. Training and live detection both use this file, so they always see the same numbers.

Every 80 ms, one feature vector (96 numbers) is computed from the last 0.79 s of sound with Google's speech
embedding network, as packaged by openWakeWord. The classifier looks at 10 vectors in a row (1.5 s of sound).
"""
import wave

import numpy as np

RATE = 16000
STEP = 1280      # 80 ms: one new feature vector
LOOK = 12640     # samples needed for one feature vector
FRAMES = 10      # feature vectors the classifier looks at
SIZE = 96        # numbers in one feature vector
BLOCK = 320      # 20 ms: used to measure loudness


class Features:
    """The two pretrained networks: sound -> mel spectrogram -> speech embedding."""

    def __init__(self, threads=1):
        import onnxruntime as ort

        from .data import speech_models
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = threads
        self._mel, self._embedding = (
            ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"]) for path in speech_models())

    def mel(self, sound):
        out = self._mel.run(None, {"input": np.asarray(sound, np.float32)[None]})[0]
        return out.reshape(-1, 32)[-76:] / 10 + 2

    def embed(self, mels):
        return self._embedding.run(None, {"input_1": np.asarray(mels, np.float32)[..., None]})[0].reshape(-1, SIZE)

    def of(self, sound):
        """All the feature vectors of a piece of sound (at least LOOK samples)."""
        sound = np.clip(sound, -32768, 32767).astype(np.int16)
        return self.embed(np.stack([self.mel(sound[end - LOOK:end]) for end in range(LOOK, len(sound) + 1, STEP)]))


def windows(features):
    """Every group of FRAMES vectors in a row, flattened: what the classifier takes."""
    return np.stack([features[i - FRAMES:i].ravel() for i in range(FRAMES, len(features) + 1)])


def read_wav(path):
    with wave.open(str(path)) as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (RATE, 1, 2):
            raise ValueError(f"{path}: expected 16 kHz, mono, 16-bit")
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)


def write_wav(path, sound):
    part = path.with_suffix(".part")
    with wave.open(str(part), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(np.asarray(sound, np.int16).tobytes())
    part.replace(path)


def loudness(sound):
    """Peak of every 20 ms."""
    return np.abs(sound[:len(sound) // BLOCK * BLOCK].reshape(-1, BLOCK).astype(np.float32)).max(1)


def word_end(sound):
    """The sample where the word stops: the last loud moment within 0.4 s after the loudest one."""
    level = loudness(sound)
    peak = int(level.argmax())
    loud = np.where(level[peak:peak + 20] >= 0.15 * level.max())[0]
    return (peak + int(loud[-1]) + 1) * BLOCK
