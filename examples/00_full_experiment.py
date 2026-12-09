"""Run the complete press matrix. Edit the selections below to run a subset."""

from itertools import product
from pathlib import Path

from _cli import Run, parser

from gentac.batch import run_batch
from gentac.experiment import read_yaml, resolve
from gentac.recording import ROOT, destination

# 每项只保留想跑的值。单项元组也要保留末尾逗号，例如 ("sphere",)。
SENSORS = ("gelsight_mini", "gf225", "xense_photon", "lab_white")
BACKENDS = ("fem", "mpm")
SHAPES = (
    "sphere",
    "box",
    "cylinder",
    "cuboid",
    "circle_shell",
    "cubehole",
    "cross",
    "star",
    "pacman",
    "s",
    "line",
    "doubleslope",
    "hemisphere",
    "tetrahedron",
    "torus",
)
MOTIONS = ("press", "slide", "twist", "combined")
RASTER_DEVICE = "cpu"  # 改为 "cuda" 可使用 PyTorch GPU 光照
CONFIG = ROOT / "configs/collection.yaml"
VIDEOS = ("scene", "physics", "force", "wrench", "marker")


def _present(path: Path) -> bool:
    if not path.exists():
        return False
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f"Invalid artifact: {path}")
    return True


def experiment(
    run: Run, out: Path, case: tuple[str, ...], raster_device: str = RASTER_DEVICE
) -> bool:
    """Run missing stages only. Return False when all artifacts already exist."""
    sensor, backend, shape, motion = case
    settings = resolve(
        "press",
        sensor=sensor,
        backend=backend,
        shape=shape,
        motion=motion,
        config=CONFIG,
    )
    changed = False
    if out.exists():
        if read_yaml(out / "config.yaml") != settings:
            raise ValueError(
                f"Simulation configuration changed. Use a new output directory: {out}"
            )
        for name in (
            "run.json",
            "physics/state.npz",
            "physics/geometry.npz",
            "physics/backend.npz",
        ):
            if not _present(out / name):
                raise ValueError(f"Missing simulation artifact: {out / name}")
    else:
        run(
            "scripts/sim_press.py",
            "--sensor",
            sensor,
            "--backend",
            backend,
            "--shape",
            shape,
            "--motion",
            motion,
            "--config",
            CONFIG,
            "--out",
            out,
        )
        changed = True

    raster = out / "renders/raster"
    if not raster.exists():
        run(
            "scripts/render_tactile.py",
            out,
            "--renderer",
            "raster",
            "--device",
            raster_device,
        )
        changed = True
    else:
        for name in ("config.json", "tactile.npz", "tactile.mp4"):
            if not _present(raster / name):
                raise ValueError(f"Missing render artifact: {raster / name}")

    missing = [name for name in VIDEOS if not _present(out / "videos" / f"{name}.mp4")]
    if missing:
        run("scripts/render_physics.py", out, "--type", *missing, "--view", "volume")
        changed = True
    if not _present(out / "reviews/overview.mp4"):
        run("scripts/review.py", out, "--physics-view", "volume")
        changed = True
    return changed


def main() -> None:
    """Create a fresh batch or continue a named batch directory."""
    cli = parser(__doc__)
    paths = cli.add_mutually_exclusive_group()
    paths.add_argument("--out", type=Path, help="New batch directory")
    paths.add_argument(
        "--resume", type=Path, help="Continue an existing batch directory"
    )
    cli.add_argument(
        "--min-free-gib",
        type=int,
        default=0,
        help="Stop between cases below this much free space (GiB)",
    )
    cli.add_argument(
        "--raster-device",
        choices=("cpu", "cuda"),
        default=RASTER_DEVICE,
        help="Device for Raster lighting only",
    )
    args = cli.parse_args()
    if args.raster_device == "cuda" and not args.dry_run:
        import torch

        if not torch.cuda.is_available():
            cli.error("PyTorch CUDA is unavailable. Use --raster-device cpu.")
    if args.min_free_gib < 0:
        cli.error("--min-free-gib must be nonnegative")
    root = (args.resume or args.out or destination("full")).resolve()
    if args.resume and not root.is_dir():
        cli.error(f"Batch directory not found: {root}")
    if not args.resume and root.exists():
        cli.error(f"{root} already exists. Use --resume to continue.")
    cases = list(product(SENSORS, BACKENDS, SHAPES, MOTIONS))
    if not cases or len(set(cases)) != len(cases):
        cli.error("Selections must be nonempty and unique.")
    run = Run(args.dry_run)
    failed = run_batch(
        root,
        cases,
        lambda out, case: experiment(run, out, case, args.raster_device),
        dry_run=args.dry_run,
        min_free_gib=args.min_free_gib,
    )
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
