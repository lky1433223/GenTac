"""Press a star into the lab's four-sided white-light sensor."""

from pathlib import Path

from _cli import Run, parser

from gentac.io.recording import destination

if __name__ == "__main__":
    cli = parser(__doc__)
    cli.add_argument("--texture", type=Path, help="Use your own sRGB image")
    cli.add_argument("--optics", type=Path, help="Override white-light optics")
    args = cli.parse_args()
    run = Run(args.dry_run)
    out = destination("slide")

    run(
        "scripts/sim_press.py",
        "--sensor",
        "lab_white",
        "--backend",
        "fem",
        "--shape",
        "star",
        "--motion",
        "slide",
        "--out",
        out,
    )
    texture = ["--texture", args.texture] if args.texture else []
    optics = ["--optics", args.optics] if args.optics else []
    run("scripts/render_tactile.py", out, "--renderer", "raster", *texture, *optics)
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
