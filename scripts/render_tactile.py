"""Re-render a saved bench, grasp or individual finger recording without stepping Genesis."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from gentac.indentation import rerender
from gentac.presets import RENDERERS, camera_for


def main() -> None:
    """Read a run directory and save an independent copy with new optical readings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--optics", type=Path)
    parser.add_argument(
        "--video",
        action="store_true",
        help="Export synchronized scene and tactile cameras",
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--renderer",
        choices=RENDERERS,
        help="Sensor raster (default), pathtrace, legacy preset or analytic lighting",
    )
    parser.add_argument("--spp", type=int, help="Path samples per pixel")
    parser.add_argument(
        "--texture", type=Path, help="Material image mapped to the resting gel surface"
    )
    args = parser.parse_args()
    run_id = datetime.now(UTC).strftime("render-%Y%m%dT%H%M%S%fZ")
    output = args.out or Path(__file__).resolve().parents[1] / "output" / run_id
    try:
        report = json.loads((args.source / "run.json").read_text(encoding="utf-8"))
        camera = camera_for(
            report.get("sensor", "gelsight_mini"),
            args.renderer,
            args.optics,
            args.spp,
            texture=args.texture,
        )
        rerender(args.source, output, camera, overwrite=args.overwrite)
        if args.video:
            from gentac.visualization import plot_combined_video

            plot_combined_video(output, overwrite=args.overwrite)
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))
    print(output.resolve())


if __name__ == "__main__":
    main()
