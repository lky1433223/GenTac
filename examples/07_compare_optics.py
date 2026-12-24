"""Render a single physical experiment with two different optical models."""

from _cli import Run, parser

from gentac.io.recording import destination

if __name__ == "__main__":
    cli = parser(__doc__)
    args = cli.parse_args()
    run = Run(args.dry_run)
    out = destination("slide")

    run(
        "scripts/sim_press.py",
        "--sensor",
        "gelsight_mini",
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
    run("scripts/render_tactile.py", out, "--renderer", "pathtrace", "--spp", "32")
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
    run(
        "scripts/review.py",
        out,
        "--layout",
        "optics",
        "--renders",
        "raster",
        "pathtrace",
    )
