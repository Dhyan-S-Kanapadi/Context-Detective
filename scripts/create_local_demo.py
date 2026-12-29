"""Create an unmistakably synthetic red-square reference in a new directory.

Stdlib only; does not fetch anything, read private files or overwrite an
existing directory. The manifest describes a demonstration, not world facts.
"""
import argparse
from pathlib import Path
import shutil
import struct
import zlib


def png_chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def create_demo(destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    # Three-channel, 64 x 64 PNG with each scanline's explicit filter byte.
    raw = (b"\x00" + b"\xff\x00\x00" * 64) * 64
    png = b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", struct.pack(">IIBBBBB", 64, 64, 8, 2, 0, 0, 0))
    png += png_chunk(b"IDAT", zlib.compress(raw)) + png_chunk(b"IEND", b"")
    (destination / "image.png").write_bytes(png)
    (destination / "article.txt").write_text(
        "This synthetic test-only example contains a red square. It is not a news event.\n",
        encoding="utf-8")
    shutil.copyfile(Path(__file__).resolve().parents[1] / "examples" / "manifest.synthetic.json",
                    destination / "manifest.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    try:
        create_demo(args.directory)
    except OSError:
        parser.exit(1, "Could not create a new demo directory; existing files were not replaced.\n")
    print("Synthetic local demo created.")


if __name__ == "__main__":
    main()
