"""Offline tests, with made-up sound: no microphone, no download. Run: python -m unittest"""
import contextlib
import functools
import hashlib
import http.server
import io
import json
import re
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from wakeword_training import audio, cli, data, detector, examples, record, train


class FakeFeatures:
    """Stands for the two pretrained networks: 96 frequency bands of the last 0.79 s."""

    def mel(self, sound):
        return np.log1p(np.abs(np.fft.rfft(np.asarray(sound, np.float64)[-1024:])))[:96].astype(np.float32)

    def embed(self, mels):
        return np.asarray(mels, np.float32).reshape(-1, 96)

    of = audio.Features.of


def word(freq, start=0.6, seconds=0.3, total=2.5, level=8000):
    t = np.arange(int(total * audio.RATE)) / audio.RATE
    on = (t >= start) & (t < start + seconds)
    return (level * np.sin(2 * np.pi * freq * t) * on).astype(np.int16)


def silent(f):
    @functools.wraps(f)
    def run(*args):
        with contextlib.redirect_stdout(io.StringIO()):
            return f(*args)
    return run


class AudioTest(unittest.TestCase):
    def test_wav_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            audio.write_wav(Path(d) / "a.wav", word(440))
            self.assertTrue((audio.read_wav(Path(d) / "a.wav") == word(440)).all())
            self.assertEqual([p.name for p in Path(d).iterdir()], ["a.wav"])

    def test_word_end(self):
        self.assertAlmostEqual(audio.word_end(word(440)) / audio.RATE, 0.9, delta=0.03)


class DetectorTest(unittest.TestCase):
    def setUp(self):
        self.enter = patch("wakeword_training.detector.Features", FakeFeatures)
        self.enter.start()
        self.addCleanup(self.enter.stop)
        rng = np.random.default_rng(0)
        self.model = {"mean": np.zeros(960), "std": np.ones(960), "w1": rng.normal(size=(960, 8)) / 30, "b1": np.zeros(8),
                      "w2": rng.normal(size=(8, 4)), "b2": np.zeros(4), "w3": rng.normal(size=(4, 1)), "b3": np.zeros(1)}

    def load(self, **more):
        with tempfile.TemporaryDirectory() as d:
            np.savez(d + "/m.npz", **{**self.model, **more})
            return detector.Detector(d + "/m.npz")

    def test_same_scores_whatever_the_size_of_the_pieces(self):
        sound = word(700)
        whole = self.load().scores(sound)
        self.assertEqual(len(whole), len(sound) // audio.STEP)
        for size in (100, 1024, 5000):
            d = self.load()
            pieces = [s for i in range(0, len(sound), size) for s in d.scores(sound[i:i + size].tobytes())]
            np.testing.assert_allclose(pieces, whole)

    def test_live_features_are_those_of_training(self):
        sound, d = word(700), self.load()
        d.scores(sound)
        n = len(sound) // audio.STEP * audio.STEP
        again = FakeFeatures().of(np.concatenate([np.zeros(audio.LOOK), sound[:n]]))
        np.testing.assert_allclose(d._seen, again[-audio.FRAMES:], rtol=1e-6)

    def test_one_wake_up_per_word_and_reset(self):
        d = self.load(b3=np.full(1, 50.0), threshold=np.float32(0.5))
        self.assertEqual(d.threshold, 0.5)
        woke = [d.feed(np.zeros(audio.STEP, np.int16)) for _ in range(30)]
        self.assertEqual([i for i, w in enumerate(woke) if w], [0, 26])
        d.scores(word(300))
        d.reset()
        np.testing.assert_allclose(d._seen, d._silence)


class RecordTest(unittest.TestCase):
    def test_problems(self):
        self.assertIsNone(record.problem(word(440)))
        self.assertIn("nothing", record.problem(word(440, level=100)))
        self.assertIn("cut", record.problem(word(440, start=2.2)))
        self.assertIsNone(record.problem(word(440, start=0, seconds=2.5), quiet_room=False))

    @silent
    def test_retries_then_continues_where_it_stopped(self):
        parts = [("word-near", 3, 2.5, True, "say {word}"), ("talk", 4, 10.0, True, "talk")]
        beeps, takes = [], iter([word(440), word(440, level=0), word(440)])

        def take(seconds):
            try:
                return next(takes)
            except StopIteration:
                raise KeyboardInterrupt from None
        quick = {"ask": lambda text: None, "wait": lambda s: None, "parts": parts}
        with tempfile.TemporaryDirectory() as d:
            project = Path(d) / "hey-nova"
            with self.assertRaises(KeyboardInterrupt):
                record.record(project, "ana", types.SimpleNamespace(take=take), beeps.append, **quick)
            folder = project / "recordings" / "ana" / "word-near"
            self.assertEqual(sorted(p.name for p in folder.iterdir()), ["001.wav", "002.wav"])
            beeps.clear()
            silence = types.SimpleNamespace(take=lambda s: word(440) if s < 5 else word(440, level=0))
            record.record(project, "ana", silence, beeps.append, **quick)
            yes, no = record.recordings(project)
            self.assertEqual((len(yes), len(no)), (3, 4))
        # one word was missing; then one beep for all the talk, where pauses are fine
        self.assertEqual([len(b) for b in beeps], [len(b) for b in (record.GO, record.DONE, record.GO, record.DONE)])

    def test_names(self):
        self.assertEqual(record.spoken(Path("x/hey-nova")), "hey nova")
        with self.assertRaises(SystemExit):
            record.valid_speaker("../x")
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            cli.main(["train", ".."])


class TrainTest(unittest.TestCase):
    def test_learns_a_word_and_not_the_other_sounds(self):
        examples._features = FakeFeatures()
        self.addCleanup(setattr, examples, "_features", None)
        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as d, patch.object(examples, "VARIANTS", 6):
            for i in range(6):
                audio.write_wav(Path(d) / f"yes{i}.wav", word(800 + 5 * i))
                audio.write_wav(Path(d) / f"no{i}.wav", word(1900 + 90 * i, seconds=1.0))
            yes = np.concatenate([examples.yes((i, Path(d) / f"yes{i}.wav", [Path(d) / "no0.wav"])) for i in range(5)])
            no = np.concatenate([examples.no((i, Path(d) / f"no{i}.wav")) for i in range(5)])
            self.assertEqual(yes.shape, (5 * 7 * 4, 960))
            other = [rng.normal(3, 2, size=(3000, 16, 96)).astype(np.float16)]
            m = train.fit(yes.astype(np.float32), no.astype(np.float32), other, steps=150)
            np.savez(d + "/m.npz", **m)
            with patch("wakeword_training.detector.Features", FakeFeatures):
                live = detector.Detector(d + "/m.npz")
                self.assertGreater(max(train._live_scores(live, Path(d) / "yes5.wav")), 0.8)
                self.assertLess(max(train._live_scores(live, Path(d) / "no5.wav")), 0.5)

    def test_counting_and_threshold(self):
        self.assertEqual(train.wake_ups([0, .95, .96, 0] + [0] * 40 + [.99], 0.9), 2)
        rows = [{"threshold": t, "heard": h} for t, h in ((.5, .97), (.9, .96), (.98, .90))]
        self.assertEqual(train.choose(rows), .9)

    def test_report(self):
        yes = [Path(f"p/recordings/ana/word-near/{i}.wav") for i in range(4)]
        with tempfile.TemporaryDirectory() as d:
            talk = Path(d) / "recordings" / "ana" / "talk"
            talk.mkdir(parents=True)
            no = [talk / "1.wav", talk / "2.wav"]
            for p in no:
                audio.write_wav(p, word(440, start=0, seconds=6, total=6))
            r = train.report(yes, no, [({0: .99, 1: .99, 2: .99, 3: .1}, {0: [0] * 20 + [.99], 1: [0]}, {t: .2 for t in train.THRESHOLDS})])
        self.assertEqual(r["missed"], ["ana/word-near/3.wav"])
        self.assertEqual(r["false"], [["ana/talk/1.wav", 0.6]])
        self.assertEqual(r["minutes_of_talk"], 0.2)
        self.assertIn("75%", train.show(json.loads(json.dumps(r))))


class DownloadTest(unittest.TestCase):
    def test_slices_resume_and_checksum(self):
        content = np.random.default_rng(0).bytes(300_000)

        class Server(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                first, last = 0, len(content) - 1
                if wanted := self.headers.get("Range"):
                    a, b = re.fullmatch(r"bytes=(\d+)-(\d*)", wanted).groups()
                    first, last = int(a), int(b or last)
                self.send_response(206 if wanted else 200)
                self.end_headers()
                self.wfile.write(content[first:last + 1])

            def log_message(self, *args):
                pass
        server = http.server.HTTPServer(("127.0.0.1", 0), Server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_port}/x"
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "a.part").write_bytes(content[1000:3000])  # an interrupted download
            self.assertEqual(data._fetch(url, d / "a", 1000, 50_000).read_bytes(), content[1000:51_000])
            good = hashlib.sha256(content).hexdigest()
            self.assertEqual(data._fetch(url, d / "b", sha256=good).read_bytes(), content)
            with self.assertRaises(RuntimeError):
                data._fetch(url, d / "c", sha256="0" * 64)
            self.assertEqual(sorted(p.name for p in d.iterdir()), ["a", "b"])


if __name__ == "__main__":
    unittest.main()
