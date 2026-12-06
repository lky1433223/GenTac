"""Re-render a saved fixed-bench run without stepping Genesis."""

import argparse
from datetime import UTC, datetime
from pathlib import Path

from gentac.indentation import rerender
from gentac.tactile_camera import CameraSpec


def main() -> None:
    """Read a run directory and save an independent copy with new optical readings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--optics", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    run_id = datetime.now(UTC).strftime("render-%Y%m%dT%H%M%S%fZ")
    output = args.out or Path(__file__).resolve().parents[1] / "output" / run_id
    try:
        camera = CameraSpec.from_json(args.optics) if args.optics else CameraSpec()
        rerender(args.source, output, camera, overwrite=args.overwrite)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    print(output.resolve())


if __name__ == "__main__":
    main()
