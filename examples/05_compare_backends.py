"""Run identical sliding commands and synchronize the resulting backend recordings."""

from _cli import Run, parser

from gentac.io.recording import destination

if __name__ == "__main__":
    cli = parser(__doc__)
    args = cli.parse_args()
    run = Run(args.dry_run)
    root = destination("backends")

    runs = []
    for backend in ("fem", "mpm"):
        out = root / backend
        runs.append(out)
        run(
            "scripts/sim_press.py",
            "--sensor",
            "gelsight_mini",
            "--backend",
            backend,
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

    run(
        "scripts/review.py",
        *runs,
        "--layout",
        "backend",
        "--out",
        root / "backends.mp4",
    )
