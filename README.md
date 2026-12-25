# Wake Word Training

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25633296.svg)](https://doi.org/10.5281/zenodo.25633296)

Train a wake word ("Hey Siri", but yours) on **the real voices of the people who will use it**, with **the microphone
they will use**, on an ordinary computer. No GPU, no cloud: the recordings never leave your machine.

```bash
wakeword-training record hey-nova --speaker ana    # about 30 minutes, guided by beeps
wakeword-training download                         # 3.2 GB, once for all your wake words
wakeword-training train hey-nova                   # trains, and tells you how good it really is
wakeword-training listen hey-nova                  # try it live
```

## Why

Ready-made wake words are mostly trained on English or on synthetic voices. With another accent they can fail almost
completely. This project started with a home voice assistant in Morocco that did not react to its owner. Recording the
owner for half an hour fixed it.

It is a good fit when a few known people use the device (a home assistant, a robot, a tool in a workshop) and their
accent or language is badly served. It is **not** meant for a product used by thousands of strangers: for that, look at
[openWakeWord](https://github.com/dscripka/openWakeWord) or
[livekit-wakeword](https://github.com/livekit/livekit-wakeword), which train on many synthetic voices.

## Results so far

One real case: the word "Alex" said by **one person** with a Moroccan accent, one USB speakerphone, 100 recordings of the
word and 8 minutes of other speech. Every recording was tested with a model that never heard it, through the live
detector, at the chosen threshold (0.9):

| | Result |
|---|---|
| Heard, 1 m away | 25 of 25 |
| Heard, 3 m away | 24 of 25 |
| Heard, moving around | 24 of 25 |
| Heard, with the TV on | 22 of 25 |
| False wake-ups in 8 minutes of the same person's ordinary talk | 2 |
| False wake-ups on words that sound like it | 2 |
| False wake-ups with other people and music (10.7 hours, five models) | 0.2 to 0.5 per hour |
| Training time (Ryzen 5 3600, no GPU), measurement included | 8 minutes |

For comparison, openWakeWord's ready-made "alexa" model, the closest one available, reacted to 12 of the same 100
recordings at its usual threshold of 0.5. It was made for another word, so this only shows that it could not be used instead.

Eleven recordings that should not contain the wake word were left out because it, or a longer name that starts with it,
was or may have been said in them. Two of these were found by a first test, which listed them as false wake-ups; the
speaker confirmed having said the word, and everything was trained and measured again without them. The false wake-ups in the table were
listened to as well: they are real mistakes of the model.

This is a single speaker: please open an issue with your own `report.txt`, good or bad.

## Install

Python 3.11 or newer, about 4 GB of free disk space, 8 GB of memory (use `--workers 2` with less).

```bash
pip install "wakeword-training[train] @ git+https://github.com/ZakariaMahmoud/wakeword-training"
```

On Linux, the microphone also needs PortAudio: `sudo apt install libportaudio2`.

## How to use it

### 1. Record

```bash
wakeword-training devices                                      # find your microphone
wakeword-training record hey-nova --speaker ana --mic "USB"
```

Name the folder after your wake word, with `-` instead of spaces. Use the microphone of the final device: its noise
reduction changes the sound. Say the word after each beep; a low beep means "once more". `Ctrl+C` stops, and the same
command continues later. Repeat with another `--speaker` for each person who will use it.

| Step | What you do | Recordings |
|---|---|---|
| `word-near` | The word, 1 m away | 25 |
| `word-far` | The word, 3 m away | 25 |
| `word-moving` | The word: fast, slow, soft, loud, back turned | 25 |
| `word-noise` | The word with the TV on | 25 |
| `similar` | Words that sound a bit like it, **not** the word | 12 |
| `talk` | 15 minutes of ordinary talk **without** the word | 90 |

The `talk` step is the boring one and the most important one: without it, the model learns *the voice* instead of
*the word*, and wakes up whenever that person speaks. If the wake word slipped out, delete that file and record again.

You can also bring your own recordings: 16 kHz, mono, 16-bit WAV files in
`hey-nova/recordings/<speaker>/<step>/`.

### 2. Train

```bash
wakeword-training train hey-nova
```

This trains six models: five to measure, each one tested on the fifth of the recordings it never heard, and the final
one on everything. You get `hey-nova.npz` (about 260 KB) and `report.txt` with:

- how often the word was heard, for each recording step and threshold;
- how often it woke up by mistake: during your own talk, on similar words, and per hour of other people and music;
- the list of missed words and false wake-ups, so you can listen to them.

### 3. Use it

```python
from wakeword_training import Detector

detector = Detector("hey-nova/hey-nova.npz")
while True:
    samples = microphone.read()      # 16 kHz, mono, 16-bit, pieces of any length
    if detector.feed(samples):
        print("Yes?")
```

Live detection only needs `numpy` and `onnxruntime` (install without `[train]`). It takes about 45 ms of one core for
each 80 ms of sound on a Raspberry Pi 3, so read the microphone in its own thread there, or sound will be lost.

## How it works

1. [openWakeWord](https://github.com/dscripka/openWakeWord)'s copy of Google's speech embedding network turns the last
   0.79 s of sound into 96 numbers, every 80 ms.
2. Each recording of the word becomes 31 examples: other pitch and speed, distance, echo, background.
3. The ordinary talk is used as it is, **and cut into thousands of short words alone in silence**. All the "yes" examples
   are short words alone in silence, so without this step the model learns exactly that.
4. About 340 hours of other people, music and noise complete the "no" examples. The ones it confuses most come back
   more often.
5. A small network (three layers, plain numpy) looks at 1.5 s and gives a score from 0 to 1.
6. Training and live detection compute the features with the same code. This matters: with the usual streaming
   shortcut, words said over a TV got a high score in training and were missed live.

## Good to know

- **The test is honest but narrow.** Test recordings are never used for training, but they come from the same people,
  room and day. The threshold is also chosen on them. Expect somewhat worse results in daily life, and test for a day.
- **"Other people per hour"** is measured on 10.7 hours of mostly English conversations and music. Your home may differ.
- **Strangers** may not be recognised. Record everybody who will use it.
- **Longer words are easier.** "Hey Nova" will do better than "Nova". Names that start with your word ("Alexandra" for
  "Alex") will wake it up.
- **Not a security feature**: it does not check who is speaking.
- **Voices are personal data.** Ask people before you record them. `.gitignore` keeps recordings, features and models
  out of git; think twice before you publish a model trained on somebody's voice.

## Licence

The code is under the [Apache 2.0](LICENSE) licence.

The files it downloads are **not** part of this repository, and are licensed
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) by the openWakeWord project: the
[two speech networks](https://github.com/dscripka/openWakeWord#license) and the
[training features](https://huggingface.co/datasets/davidscripka/openwakeword_features). They are for
**non-commercial** use, so treat the models you train with them the same way.

## Thanks

To David Scripka for openWakeWord and its published features, and to the authors of the
[speech embedding](https://arxiv.org/abs/2002.01322) network and of the [ACAV100M](https://acav100m.github.io/),
[DiPCo](https://www.amazon.science/publications/dipco-dinner-party-corpus),
[Santa Barbara Corpus](https://www.linguistics.ucsb.edu/research/santa-barbara-corpus) and
[MUSDB](https://sigsep.github.io/datasets/musdb.html) datasets.

## Cite

DOI: [10.5281/zenodo.25633296](https://doi.org/10.5281/zenodo.25633296) (always the latest version). See also [CITATION.cff](CITATION.cff), or the
"Cite this repository" button on GitHub.

## Development

```bash
pip install -e ".[train]"
python -m unittest
```
