"""Live detection. Only numpy and onnxruntime: it also runs on a Raspberry Pi 3."""
import numpy as np

from .audio import FRAMES, LOOK, RATE, SIZE, STEP, Features


def network(model, x):
    """The three small layers. x: (n, FRAMES * SIZE) features; returns n scores from 0 to 1."""
    x = np.maximum((x - model["mean"]) / model["std"] @ model["w1"] + model["b1"], 0)
    x = np.maximum(x @ model["w2"] + model["b2"], 0)
    return 1 / (1 + np.exp(-np.clip((x @ model["w3"] + model["b3"])[:, 0], -40, 40)))


class Detector:
    """
    detector = Detector("nova/nova.npz")
    while True:
        if detector.feed(microphone_samples):   # 16 kHz, mono, 16-bit, any length
            print("wake up!")
    """

    def __init__(self, model, threshold=None, pause=2.0):
        """threshold: 0 to 1, higher = stricter (default: the one saved in the model).
        pause: seconds without a second wake-up after one."""
        with np.load(model, allow_pickle=False) as f:
            self.model = {k: f[k] for k in f.files}
        self.threshold = float(self.model.get("threshold", 0.9)) if threshold is None else threshold
        self.pause = int(pause * RATE / STEP)
        self.score = 0.0  # the latest score
        self._features = Features()
        silence = self._features.of(np.zeros(LOOK))
        self._silence = np.repeat(silence, FRAMES, 0)
        self.reset()

    def reset(self):
        """Forgets the sound heard so far."""
        self._waiting = np.zeros(0, np.int16)
        self._sound = np.zeros(LOOK, np.int16)
        self._seen = self._silence.copy()
        self._quiet = 0

    def scores(self, samples):
        """Adds sound and returns one score for every 80 ms completed."""
        self._waiting = np.concatenate([self._waiting, np.frombuffer(samples, np.int16) if isinstance(
            samples, (bytes, bytearray, memoryview)) else np.asarray(samples, np.int16)])
        out = []
        while len(self._waiting) >= STEP:
            self._sound = np.concatenate([self._sound, self._waiting[:STEP]])[-LOOK:]
            self._waiting = self._waiting[STEP:]
            new = self._features.embed(self._features.mel(self._sound)[None])
            self._seen = np.concatenate([self._seen, new])[-FRAMES:]
            out.append(float(network(self.model, self._seen.reshape(1, FRAMES * SIZE))[0]))
        if out:
            self.score = out[-1]
        return out

    def feed(self, samples):
        """Adds sound; True when the wake word was just said."""
        woke = False
        for score in self.scores(samples):
            if self._quiet:
                self._quiet -= 1
            elif score > self.threshold:
                woke, self._quiet = True, self.pause
        return woke
