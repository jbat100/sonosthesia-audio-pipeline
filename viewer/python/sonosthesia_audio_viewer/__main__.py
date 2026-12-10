"""Command line: sonosthesia-audio-view [audio] [xas]."""
from __future__ import annotations

import argparse
import sys

from . import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sonosthesia-audio-view",
        description="Show an XAS file against its audio, and play the audio with a playhead "
                    "over everything drawn.",
        epilog="Give the audio (its .xas is looked for beside it), the .xas file (the audio "
               "named in it is looked for beside it), or one of each.")
    parser.add_argument("paths", nargs="*", help="an audio file, an XAS file, or both")
    parser.add_argument("--device", help="output device: a number or part of a name, as listed "
                                         "by --list-devices")
    parser.add_argument("--list-devices", action="store_true", help="list the output devices")
    parser.add_argument("--no-watch", action="store_true",
                        help="do not reload when the XAS file is rewritten")
    parser.add_argument("--version", action="version", version=__version__)
    return parser


def list_devices() -> int:
    import sounddevice as sd
    apis = sd.query_hostapis()
    for index, info in enumerate(sd.query_devices()):
        if info["max_output_channels"] >= 2:
            print(f"{index:>3}  {info['name']}  ({apis[info['hostapi']]['name']}, "
                  f"{info['default_samplerate']:.0f} Hz)")
    return 0


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.list_devices:
        return list_devices()
    from . import pairing
    try:
        pairing.classify(args.paths)        # refuse a bad command line before a window opens
    except pairing.PairingError as exc:
        print(exc, file=sys.stderr)
        return 2

    from PySide6 import QtCore, QtWidgets

    from .ui import theme
    from .ui.window import MainWindow

    app = QtWidgets.QApplication(sys.argv[:1])
    app.setOrganizationName("Sonosthesia")
    app.setApplicationName("Audio Viewer")
    theme.apply(app)
    device = args.device
    if device is not None and device.isdigit():
        device = int(device)
    window = MainWindow(QtCore.QSettings(), device=device, watch=not args.no_watch)
    window.show()
    if args.paths:
        window.open_paths(args.paths)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
