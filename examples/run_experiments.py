"""Run a repeatable bench or grasp comparison with independent Genesis processes."""

import argparse
import json
import math
import subprocess
import sys
from datetime import UTC, datetime
from itertools import product
from pathlib import Path

from gentac.bench import SHAPES
from gentac.indentation import BACKENDS
from gentac.indenters import PRIMITIVES, UNIVTAC
from gentac.presets import NO_LEGACY, RENDERERS, SENSORS

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Run the requested cases and write one summary referencing every recording."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("press", "slide", "grasp"))
    parser.add_argument("--backend", choices=(*BACKENDS, "all"), default="all")
    parser.add_argument("--sensor", choices=(*SENSORS, "all"), default="gelsight_mini")
    parser.add_argument("--shape", choices=(*SHAPES, "all", "univtac"))
    parser.add_argument("--video", action="store_true")
    parser.add_argument(
        "--review",
        action="store_true",
        help="Record paired bench scenes and export one comparison video",
    )
    parser.add_argument(
        "--radius-mm",
        type=float,
        help="Nominal size from the tool datum to its lowest point",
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
    grasp = args.experiment == "grasp"
    if grasp and args.shape:
        parser.error("The grasp experiment uses a free block; --shape is for the bench")
    if grasp and (args.review or args.radius_mm is not None):
        parser.error("--review and --radius-mm require a bench experiment")
    if args.review and args.backend != "all":
        parser.error("--review pairs both backends, use --backend all")
    study = args.shape == "univtac"
    backends = BACKENDS if args.backend == "all" else (args.backend,)
    sensors = SENSORS if args.sensor == "all" else (args.sensor,)
    if args.renderer == "legacy":
        if args.sensor in NO_LEGACY:
            parser.error(f"{args.sensor} has no calibrated legacy renderer")
        for sensor in sensors:
            if sensor in NO_LEGACY:
                print(f"Skipping {sensor}: no calibrated legacy renderer")
        sensors = tuple(s for s in sensors if s not in NO_LEGACY)
    if study:
        tools = UNIVTAC
    elif args.shape == "all":
        tools = SHAPES
    elif args.shape is None:
        tools = PRIMITIVES
    else:
        tools = (args.shape,)
    run_id = datetime.now(UTC).strftime("comparison-%Y%m%dT%H%M%S%fZ")
    out = args.out or ROOT / "output" / run_id
    if out.exists() and not args.overwrite:
        parser.error(f"{out} already exists, use --overwrite to reuse it")
    out.mkdir(parents=True, exist_ok=args.overwrite)
    script = ROOT / "scripts" / ("run_grasp.py" if grasp else "run_bench.py")
    records = []
    for backend, sensor, shape in product(
        backends, sensors, ("block",) if grasp else tools
    ):
        name = f"{args.experiment}-{sensor}-{backend}-{shape}"
        dest = out / name
        options = ["--backend", backend, "--sensor", sensor, "--out", str(dest)]
        if args.texture:
            options += ["--texture", str(args.texture)]
        if args.renderer:
            options += ["--renderer", args.renderer]
        if args.spp is not None:
            options += ["--spp", str(args.spp)]
        if not grasp:
            options += [
                "--shape",
                shape,
                "--depth-mm",
                "0.5" if study and sensor not in ("gf225", "xense_photon") else "0.3",
                "--steps",
                "40" if study else "120",
                "--save-every",
                "2" if study else "5",
                "--release",
            ]
            if args.radius_mm is not None or study:
                options += [
                    "--radius-mm",
                    str(args.radius_mm if args.radius_mm is not None else 4.5),
                ]
            if args.review:
                options.append("--camera")
            if args.experiment == "slide":
                options += ["--slide-mm", "1" if study else "0.6"]
        if args.video:
            options.append("--video")
        if args.overwrite:
            options.append("--overwrite")
        print(f"Running {name}", flush=True)
        result = subprocess.run([sys.executable, str(script), *options], check=False)
        entry = {"run": name, "exit_code": result.returncode, "args": options}
        if result.returncode == 0:
            report = json.loads((dest / "run.json").read_text(encoding="utf-8"))
            if grasp:
                entry.update(
                    {
                        key: report[key]
                        for key in (
                            "grasp_succeeded",
                            "release_succeeded",
                            "minimum_hold_clearance_m",
                            "maximum_object_rise_m",
                            "final_object_rise_m",
                            "sensors",
                        )
                    }
                )
            else:
                entry.update(
                    {
                        key: report[key]
                        for key in (
                            "max_surface_down_m",
                            "max_marker_in_plane_m",
                            "max_surface_overlap_m",
                        )
                    }
                )
                entry["peak_compression_n"] = report["contact"]["peak_compression_n"]
                entry["peak_tangential_n"] = report["contact"]["peak_tangential_n"]
                entry["loaded"] = entry["peak_compression_n"] > 1e-6
                entry["unloaded"] = (
                    math.hypot(*report["surface_diagnostics"]["final_force_n"]) < 1e-6
                )
        entry["passed"] = result.returncode == 0 and (
            (entry["grasp_succeeded"] and entry["release_succeeded"])
            if grasp
            else (entry["loaded"] and entry["unloaded"])
        )
        records.append(entry)
        (out / "summary.json").write_text(
            json.dumps(records, indent=2) + "\n", encoding="utf-8"
        )
    print(out.resolve() / "summary.json")
    failed = [record["run"] for record in records if not record["passed"]]
    if failed:
        print("Failed cases:", ", ".join(failed), file=sys.stderr)
        raise SystemExit(1)
    if args.review:
        from gentac.review import render_review
        from gentac.shape_report import shape_report

        manifest = out / "manifest.json"
        entries = [
            {
                "sensor": sensor,
                "shape": shape,
                "mode": args.experiment,
                "runs": [
                    f"{args.experiment}-{sensor}-{backend}-{shape}"
                    for backend in backends
                ],
            }
            for sensor, shape in product(sensors, tools)
        ]
        manifest.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
        print(render_review(manifest, out / "video", overwrite=args.overwrite))
        shape_report(manifest, out / "video")


if __name__ == "__main__":
    main()
