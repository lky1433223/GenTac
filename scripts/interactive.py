"""Operate a live XYZ indentation stage with synchronous tactile feedback."""

import argparse
from datetime import UTC, datetime
from pathlib import Path

from gentac.backends import BACKENDS
from gentac.sensors.presets import SENSORS
from gentac.sim.stage_rig import SHAPES
from gentac.viz.interactive import Session, run_interactive


def main() -> None:
    """Start the interactive bench or a finite XYZ demonstration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensor", choices=SENSORS, default="gelsight_mini")
    parser.add_argument("--backend", choices=BACKENDS, default="fem")
    parser.add_argument("--shape", choices=SHAPES, default="sphere")
    parser.add_argument("--radius-mm", type=float, default=3.0)
    parser.add_argument("--refine-levels", type=int)
    parser.add_argument(
        "--width",
        type=int,
        default=0,
        help="Internal image width, 0 for sensor resolution (default)",
    )
    parser.add_argument("--renderer", choices=("raster", "pathtrace"), default="raster")
    parser.add_argument("--spp", type=int)
    parser.add_argument("--texture", type=Path)
    parser.add_argument("--optics", type=Path)
    parser.add_argument("--steps-per-frame", type=int, default=2)
    parser.add_argument("--increment-mm", type=float, default=0.05)
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Press, move along X and Y, withdraw and exit",
    )
    parser.add_argument(
        "--headless", action="store_true", help="Run the demo without a live window"
    )
    parser.add_argument(
        "--record", action="store_true", help="Save observed frames on reset and exit"
    )
    parser.add_argument(
        "--video", action="store_true", help="Record and export a synchronized video"
    )
    parser.add_argument(
        "--out", type=Path, help="Recording directory (implies --record)"
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    out = args.out
    if not out and (args.video or args.record):
        out = (
            Path(__file__).resolve().parents[1]
            / "output"
            / datetime.now(UTC).strftime("live-%Y%m%dT%H%M%S%fZ")
        )
    options = {
        "sensor": args.sensor,
        "backend": args.backend,
        "shape": args.shape,
        "radius_m": args.radius_mm / 1000,
        "renderer": args.renderer,
        "texture": args.texture,
        "optics": args.optics,
        "spp": args.spp,
        "width_px": args.width or None,
        "refine_levels": args.refine_levels,
    }
    try:
        run_interactive(
            Session(
                options,
                steps_per_frame=args.steps_per_frame,
                increment_m=args.increment_mm / 1000,
                output=out,
                video=args.video,
                overwrite=args.overwrite,
                demo=args.demo,
                headless=args.headless,
            )
        )
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
