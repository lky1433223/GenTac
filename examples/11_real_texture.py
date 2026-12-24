"""Compare the OpenNeoData clip_chips left pad with a lab_white sphere replay."""

import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

from gentac.io.recording import ROOT, destination
from gentac.rendering.export import render


def main() -> None:
    """Transfer a resting image patch and compare two illustrative contacts."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("sphere", type=Path, help="lab_white sphere press archive")
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    out = args.out or destination("real-pad")
    out.mkdir(parents=True, exist_ok=False)
    with ZipFile(args.archive) as z:
        folder = "OpenNeoData-OXT/arx5_single/task_0003_clip_chips.zarr/data/left_tactile_data_gripper"
        real = [
            Image.open(BytesIO(z.read(f"{folder}/{t}.0.0.0.0")))
            .convert("RGB")
            .crop((185, 20, 505, 340))
            for t in (0, 240)
        ]
    # Approximate shading removal in image space. No contact pixels used for fitting.
    a = np.asarray(real[0], float)
    low = gaussian_filter(a, (24, 24, 0))
    texture = out / "texture.png"
    Image.fromarray(
        np.clip(np.rint(a * a.mean((0, 1)) / np.maximum(low, 1)), 0, 255).astype(
            "uint8"
        )
    ).save(texture)
    render(
        source=args.sphere,
        renderer="raster",
        device="cpu",
        texture=texture,
        optics=ROOT / "configs/optics/speckle.json",
        output=out / "sim",
        fps=10,
        overwrite=False,
        name=None,
        spp=None,
    )
    with np.load(args.sphere / "physics/state.npz") as state:
        i = int(np.flatnonzero(state["action_name"] == "hold")[0])
    with np.load(out / "sim/tactile.npz") as data:
        sim = [
            Image.fromarray(frame).crop((16, 16, 384, 384)).resize((320, 320))
            for frame in data["tactile_rgb"][[0, i]]
        ]
    canvas = Image.new("RGB", (984, 732), "#12202c")
    draw = ImageDraw.Draw(canvas)
    for y, pair, label in [
        (0, real, "Real  /  chip grip  #240"),
        (366, sim, "Sim  /  sphere press"),
    ]:
        delta = np.abs(np.asarray(pair[1], float) - np.asarray(pair[0]))
        diff = Image.fromarray(np.minimum(255, delta * 4).astype("uint8"))
        for j, (im, title) in enumerate(
            zip(
                [*pair, diff],
                [
                    "Real  /  rest  #0" if not y else "Sim  /  rest",
                    label,
                    "Absolute RGB change  x4",
                ],
            )
        ):
            draw.text(
                (8 + 328 * j, y + 9),
                title,
                font=ImageFont.load_default(size=17),
                fill="white",
            )
            canvas.paste(im, (4 + 328 * j, y + 38))
    canvas.save(out / "comparison.png")
    print(out / "comparison.png")


if __name__ == "__main__":
    main()
