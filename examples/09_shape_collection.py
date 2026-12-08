"""Run all 14 UniVTAC-inspired probes, with separate results per shape."""

from _cli import Run, parser

from gentac.indenters import UNIVTAC
from gentac.recording import ROOT, destination

if __name__ == "__main__":
    cli = parser(__doc__)
    args = cli.parse_args()
    run = Run(args.dry_run)
    root = destination("shapes")

    for shape in UNIVTAC:
        out = root / shape
        run(
            "scripts/sim_press.py",
            "--sensor",
            "gelsight_mini",
            "--backend",
            "fem",
            "--shape",
            shape,
            "--config",
            ROOT / "configs/collection.yaml",
            "--motion",
            "press",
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
