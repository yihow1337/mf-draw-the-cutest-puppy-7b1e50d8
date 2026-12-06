#!/usr/bin/env python3
"""Write the entry image to $MAKEFUN_OUTPUT_DIR/entry.png (default /output).

The picture itself is drawn procedurally by tools/render.py (Pillow + numpy),
and the rendered PNG lives in this repo so every run emits identical bytes
using only the Python standard library.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(HERE, "entry.png")


def main() -> int:
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    os.makedirs(out_dir, exist_ok=True)
    with open(SOURCE, "rb") as fh:
        data = fh.read()
    with open(os.path.join(out_dir, "entry.png"), "wb") as fh:
        fh.write(data)
    return 0


if __name__ == "__main__":
    sys.exit(main())
