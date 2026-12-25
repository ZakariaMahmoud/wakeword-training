"""Command line: record, download, train, listen."""
import argparse
import re
from pathlib import Path

from . import __version__


def _project(text):
    path = Path(text)
    if not re.fullmatch(r"[^\W_][\w-]*", path.name):
        raise argparse.ArgumentTypeError("use your wake word as the folder name, with - instead of spaces: hey-nova")
    return path


def _device(text):
    return int(text) if text and text.isdigit() else text


def main(argv=None):
    parser = argparse.ArgumentParser(prog="wakeword-training", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name, text):
        p = commands.add_parser(name, help=text, description=text)
        if name not in ("download", "devices"):
            p.add_argument("project", type=_project, help="folder named after your wake word, for example: hey-nova")
        return p
    p = command("record", "Record one person, guided by beeps (about 30 minutes; stop and continue whenever you want).")
    p.add_argument("--speaker", required=True, help="a short name for this person")
    p.add_argument("--mic", type=_device, help="microphone (number or part of its name; see: wakeword-training devices)")
    p.add_argument("--speakers", type=_device, help="where the beeps are played")
    command("devices", "List microphones and speakers.")
    command("download", "Download the training data (3.2 GB, once for all your wake words).")
    p = command("train", "Train the model and measure it on recordings it never heard.")
    p.add_argument("--no-test", action="store_true", help="only train the final model (faster, but you will not know how good it is)")
    p.add_argument("--workers", type=int, help="processes at the same time (use fewer if memory is short)")
    p = command("listen", "Try the model live with your microphone.")
    p.add_argument("--mic", type=_device)
    p.add_argument("--threshold", type=float)
    args = parser.parse_args(argv)

    if args.command == "devices":
        import sounddevice
        print(sounddevice.query_devices())
    elif args.command == "download":
        from .data import download
        download()
    elif args.command == "train":
        from .train import train
        train(args.project, test=not args.no_test, workers=args.workers)
    elif args.command == "record":
        from .record import Microphone, play, record, valid_speaker
        speaker, mic = valid_speaker(args.speaker), Microphone(args.mic)
        try:
            record(args.project, speaker, mic, lambda sound: play(sound, args.speakers))
        except KeyboardInterrupt:
            print("\nStopped. The same command continues where you stopped.")
        finally:
            mic.close()
    elif args.command == "listen":
        from .detector import Detector
        from .record import Microphone, spoken
        detector, mic = Detector(args.project / f"{args.project.name}.npz", args.threshold), Microphone(args.mic)
        print(f'Say "{spoken(args.project)}" (threshold {detector.threshold:.2f}, Ctrl+C to stop)')
        best = 0.0
        try:
            while True:
                woke = detector.feed(mic.read())
                best = max(best * 0.98, detector.score)
                print(f"\r{'#' * int(best * 40):40} {best:.2f}", end="", flush=True)
                if woke:
                    print("\r" + "Wake up!".ljust(46))
        except KeyboardInterrupt:
            print()
        finally:
            mic.close()
