"""Generate a seeded sRGB speckle PNG for render_tactile.py --texture."""

import argparse
from pathlib import Path

from gentac.io.recording import destination
from gentac.rendering.imager import speckle_texture


def main() -> None:
    """Save the synthetic texture and generation parameters in one PNG."""
    from PIL.PngImagePlugin import PngInfo

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="PNG file path")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", type=int, default=800)
    parser.add_argument(
        "--sigma-px", type=float, default=7.0, help="Main spot sigma in texture pixels"
    )
    parser.add_argument("--contrast", type=float, default=1.0)
    parser.add_argument("--overwrite", action="store_true")
    args = vars(parser.parse_args())
    path = args.pop("out") or destination("speckle") / "texture.png"
    overwrite = args.pop("overwrite")
    if path.suffix.lower() != ".png":
        parser.error("--out must end in .png")
    try:
        image = speckle_texture(**args)
        info = PngInfo()
        for key, value in args.items():
            info.add_text(key, str(value))
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb" if overwrite else "xb") as file:
            image.save(file, format="PNG", pnginfo=info)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(path)


if __name__ == "__main__":
    main()
