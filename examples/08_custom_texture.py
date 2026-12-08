"""Press a star into the lab's four-sided white-light sensor."""

from argparse import ArgumentParser
from pathlib import Path

from gentac.workflows import experiment

if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--texture",
        type=Path,
        help="Replace the built-in texture with your own sRGB image",
    )
    args = parser.parse_args()
    experiment("slide", shape="star", sensor="lab_white", texture=args.texture)
