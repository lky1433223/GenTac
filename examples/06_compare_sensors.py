"""Run identical sliding commands and synchronize the resulting sensor recordings."""

from _cli import Run, parser

from gentac.io.recording import destination
from gentac.sensors.presets import SENSORS

if __name__ == "__main__":
    cli = parser(__doc__)
    args = cli.parse_args()
    run = Run(args.dry_run)
    root = destination("sensors")

    runs = []
    for sensor in SENSORS:
        out = root / sensor
        runs.append(out)
        run(
            "scripts/sim_press.py",
            "--sensor",
            sensor,
            "--backend",
            "fem",
            "--shape",
            "sphere",
            "--motion",
            "slide",
            "--out",
            out,
        )
        run("scripts/render_tactile.py", out, "--renderer", "raster")
        run(
            "scripts/render_physics.py",
            out,
            "--type",
            "scene",
            "physics",
            "force",
            "wrench",
            "marker",
        )
        run("scripts/review.py", out)

    run("scripts/review.py", *runs, "--layout", "sensor", "--out", root / "sensors.mp4")
