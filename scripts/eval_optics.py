"""Check optical response on real sphere contacts in Taxim dataPack format."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from gentac.optical_comparison import compare_spheres
from gentac.photometry import PROFILES


def main() -> None:
    """Write contact-region error metrics and a side-by-side preview."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--sensor", choices=PROFILES, required=True)
    parser.add_argument("--radius-mm", type=float, required=True)
    parser.add_argument("--pitch-mm", type=float, required=True)
    parser.add_argument("--order", choices=("rgb", "bgr"), required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--renderer", choices=("raster", "pathtrace", "legacy"), default="raster"
    )
    parser.add_argument("--spp", type=int)
    args = parser.parse_args()
    output = args.out or Path(__file__).resolve().parents[1] / "output" / datetime.now(
        UTC
    ).strftime("optical-check-%Y%m%dT%H%M%S%fZ")
    try:
        report, preview = compare_spheres(
            args.source,
            args.sensor,
            renderer=args.renderer,
            spp=args.spp,
            radius_mm=args.radius_mm,
            pitch_mm=args.pitch_mm,
            bgr=args.order == "bgr",
        )
        output.mkdir(parents=True, exist_ok=args.overwrite)
        (output / "metrics.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        preview.save(output / "comparison.png")
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))
    print(output.resolve(), report["mean"])


if __name__ == "__main__":
    main()
