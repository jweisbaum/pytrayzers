"""Convert rays and their ionosphere samples between .trz and JSON. Omit rasters."""
import argparse
import json
from pathlib import Path

from ._trz import _publish, read_trz, write_trz
from ._trz_schema import _parse


def main():
    parser = argparse.ArgumentParser(prog="python -m pytrazers.trz", description=__doc__)
    parser.add_argument("operation", choices=("import", "export"))
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path, nargs="?",
                        help="default: replace the extension with .json or .trz")
    args = parser.parse_args()
    try:
        if args.operation == "import":
            result = read_trz(args.source, lazy=True)

            def write(file):
                encoder = json.JSONEncoder(ensure_ascii=False, indent=2, default=list)
                for chunk in encoder.iterencode(result):
                    file.write(chunk.encode("utf-8"))
                file.write(b"\n")

            path = _publish(args.destination or args.source.with_suffix(".json"), write)
        else:
            result = _parse(args.source.read_text(encoding="utf-8"))
            path = write_trz(args.destination or args.source.with_suffix(".trz"), result)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(path)


if __name__ == "__main__":
    main()
