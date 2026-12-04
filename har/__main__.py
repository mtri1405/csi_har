"""Record labeled sessions, train a model or predict live."""

import argparse
import json
import math
from pathlib import Path
import sys

from .receiver import stream


def duration_seconds(value):
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("duration must be finite and positive")
    return seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("record")
    capture.add_argument("--label", required=True)
    capture.add_argument("--output", type=Path, required=True)
    capture.add_argument("--seconds", type=duration_seconds)
    train = commands.add_parser("train")
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("sessions", type=Path, nargs="+")
    predict = commands.add_parser("predict")
    predict.add_argument("--model", type=Path, required=True)
    for command in (capture, predict):
        command.add_argument("--bind", default="0.0.0.0")
        command.add_argument("--port", type=int, choices=range(1024, 65536), default=5005,
                             metavar="1024-65535")
    args = parser.parse_args()

    try:
        if args.command == "record":
            from .sessions import record

            label = args.label.strip()
            if not label:
                raise ValueError("label must contain text")
            args.output.parent.mkdir(parents=True, exist_ok=True)
            print("Waiting for synchronized CSI on UDP port", args.port, file=sys.stderr)
            with_stream = stream(args.bind, args.port)
            try:
                count = record(args.output, label, with_stream, args.seconds)
            finally:
                with_stream.close()
            print(json.dumps({"session": str(args.output), "frames": count}))
            return 0 if count else 1

        if args.command == "train":
            from .training import train as fit

            print(json.dumps(fit(args.sessions, args.output), indent=2))
            return 0

        import joblib

        from .pipeline import SCHEMA, windows

        bundle = joblib.load(args.model)
        if not isinstance(bundle, dict) or bundle.get("schema") != SCHEMA or "model" not in bundle:
            raise ValueError("model schema is incompatible with this pipeline")
        model = bundle["model"]
        print("Waiting for complete synchronized windows", file=sys.stderr)
        events = stream(args.bind, args.port)
        try:
            for start, features in windows(events):
                probabilities = model.predict_proba(features[None, :])[0]
                index = int(probabilities.argmax())
                print(json.dumps({"window_start_us": start, "label": str(model.classes_[index]),
                                  "confidence": float(probabilities[index])}), flush=True)
        finally:
            events.close()
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
