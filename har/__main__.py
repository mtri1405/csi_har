"""Record labeled sessions, train a model or predict live."""

import argparse
import json
import math
from pathlib import Path
import sys

from .labels import GROUPS, TARGETS, validate_labels
from .serial_link import stream


def duration_seconds(value):
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise argparse.ArgumentTypeError("duration must be finite and positive")
    return seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("record")
    capture.add_argument("--label", choices=GROUPS, required=True)
    capture.add_argument("--location", default="")
    capture.add_argument("--output", type=Path, required=True)
    capture.add_argument("--seconds", type=duration_seconds)
    train = commands.add_parser("train")
    train.add_argument("--target", choices=TARGETS, default="group")
    train.add_argument("--features", choices=("per-subcarrier", "phase1", "ruview"),
                       default="per-subcarrier")
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("sessions", type=Path, nargs="+")
    predict = commands.add_parser("predict")
    predict.add_argument("--model", type=Path, required=True)
    predict.add_argument("--no-calibration", action="store_true", help="skip live calibration")
    web = commands.add_parser("web", help="open the local HAR dashboard")
    web.add_argument("--port", type=int, choices=range(1024, 65536), default=8000,
                     metavar="1024-65535", help="HTTP port (default: 8000)")
    web.add_argument("--lan", action="store_true", help="allow access over the local IPv4 network")
    web.add_argument("--open-browser", action="store_true", help="open the dashboard at startup")
    for command in (capture, predict):
        command.add_argument("--rx1", required=True, help="serial port of RX1")
        command.add_argument("--rx2", required=True, help="serial port of RX2")
    args = parser.parse_args()

    try:
        if args.command == "web":
            from .web import serve

            serve(args.port, lan=args.lan, open_browser=args.open_browser)
            return 0

        if args.command == "record":
            from .sessions import record

            validate_labels(args.label, args.location)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            print("Waiting for CSI on", args.rx1, "and", args.rx2, file=sys.stderr)
            with_stream = stream([args.rx1, args.rx2])
            try:
                count = record(args.output, args.label, with_stream, args.seconds, location=args.location)
            finally:
                with_stream.close()
            if not count:
                args.output.unlink()
            print(json.dumps({"session": str(args.output), "frames": count}))
            return 0 if count else 1

        if args.command == "train":
            from .training import train as fit

            print(json.dumps(fit(args.sessions, args.output, target=args.target,
                                 phase1=args.features == "phase1",
                                 ruview=args.features == "ruview"), indent=2))
            return 0

        from .prediction import CALIBRATION_SECONDS, live_predictions, load_bundle

        bundle = load_bundle(args.model, serial=True)
        calibrate = not args.no_calibration and "phase1_baseline" not in bundle
        if calibrate:
            print(f"Keep the area empty for {CALIBRATION_SECONDS} seconds while calibrating.", file=sys.stderr)

        def calibration_status(remaining):
            if calibrate and remaining == 0:
                print("Calibration complete. Waiting for a prediction window.", file=sys.stderr)

        events = stream([args.rx1, args.rx2])
        try:
            for prediction in live_predictions(bundle, events, calibration_status=calibration_status,
                                               calibrate=calibrate):
                print(json.dumps(prediction), flush=True)
        finally:
            events.close()
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
