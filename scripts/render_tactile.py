"""Re-render a saved bench, grasp or individual finger recording without stepping Genesis."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from gentac.indentation import rerender
from gentac.presets import get_sensor
from gentac.tactile_camera import CameraSpec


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
    args = parser.parse_args()
    run_id = datetime.now(UTC).strftime("render-%Y%m%dT%H%M%S%fZ")
    output = args.out or Path(__file__).resolve().parents[1] / "output" / run_id
    try:
        report = json.loads((args.source / "run.json").read_text(encoding="utf-8"))
        camera = get_sensor(report.get("sensor", "gelsight_mini")).camera
        if args.optics:
            camera = CameraSpec.from_json(args.optics, base=camera)
        rerender(args.source, output, camera, overwrite=args.overwrite)
        if args.video:
            from gentac.visualization import plot_combined_video

            plot_combined_video(output, overwrite=args.overwrite)
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))
    print(output.resolve())


if __name__ == "__main__":
    main()
