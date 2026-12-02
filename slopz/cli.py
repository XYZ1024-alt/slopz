from __future__ import annotations

import argparse
import sys

from slopz.engine import SlopzEngine


def _ensure_utf8_stdio() -> None:
    for stream_name in ("stdin", "stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8")
            except (OSError, ValueError) as exc:
                sys.stderr.write(
                    f"[slopz] warning: could not reconfigure {stream_name} to UTF-8: {exc}\n"
                )


def main() -> None:
    _ensure_utf8_stdio()
    parser = argparse.ArgumentParser(
        prog="slopz",
        description="slopz: GPT defensive hedging slop compressor (-1/-9) & human decompressor (-d)",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "-1",
        "--light",
        action="store_true",
        help="Level 1: light GPT cautious hedging tone",
    )
    group.add_argument(
        "-9",
        "--max",
        action="store_true",
        help="Level 9: max GPT defensive overanalysis slop (default)",
    )
    group.add_argument(
        "-d",
        "--decompress",
        action="store_true",
        help="Decompress GPT/AI slop back to plain human Chinese",
    )
    parser.add_argument(
        "-m", "--model", default=None, help="Path to slopz-0.6b GGUF file"
    )
    parser.add_argument(
        "text", nargs="*", help="Input text (reads from stdin if omitted)"
    )

    args = parser.parse_args()
    raw_text = " ".join(args.text) if args.text else sys.stdin.read()
    if not raw_text or not raw_text.strip():
        parser.error("No input text provided.")

    level = "d" if args.decompress else ("1" if args.light else "9")
    engine = SlopzEngine(model_path=args.model)
    print(engine.transform(raw_text, level=level))


if __name__ == "__main__":
    main()
