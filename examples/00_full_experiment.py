"""Run the complete press matrix. Edit the selections below to run a subset."""

import os
import subprocess
from collections.abc import Iterator
from itertools import product
from pathlib import Path

from _cli import parser

from gentac.io.batch import Case, Command, run_batch
from gentac.io.config import read_yaml, resolve
from gentac.io.recording import ROOT, destination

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
# 例如 {2: 2, 3: 4} 表示两张物理 GPU 分别启动 2、4 个并发任务。
GPU_WORKERS: dict[int, int] = {}  # 留空为单进程串行
CPU_THREADS_PER_WORKER = 4
SIM_DEVICE = None  # None: 多卡模式用 CUDA，串行沿用 GENTAC_DEVICE 或 CPU
RASTER_DEVICE = None  # None: 指定 GPU 时用 CUDA，否则用 CPU
CONFIG = ROOT / "configs/collection.yaml"
VIDEOS = ("scene", "physics", "force", "wrench", "marker")


def _present(path: Path) -> bool:
    if not path.exists():
        return False
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f"Invalid artifact: {path}")
    return True


def experiment(out: Path, case: Case, raster_device: str) -> Iterator[Command]:
    """List the scripts still needed for one combination in execution order."""
    sensor, backend, shape, motion = case
    settings = resolve(
        "press",
        sensor=sensor,
        backend=backend,
        shape=shape,
        motion=motion,
        config=CONFIG,
    )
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
        yield (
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

    raster = out / "renders/raster"
    if not raster.exists():
        yield (
            "scripts/render_tactile.py",
            out,
            "--renderer",
            "raster",
            "--device",
            raster_device,
        )
    else:
        for name in ("config.json", "tactile.npz", "tactile.mp4"):
            if not _present(raster / name):
                raise ValueError(f"Missing render artifact: {raster / name}")

    missing = [name for name in VIDEOS if not _present(out / "videos" / f"{name}.mp4")]
    if missing:
        yield ("scripts/render_physics.py", out, "--type", *missing, "--view", "volume")
    if not _present(out / "reviews/overview.mp4"):
        yield ("scripts/review.py", out, "--physics-view", "volume")


def main() -> None:
    """Create a fresh batch or continue a named batch directory."""
    cli = parser(__doc__)
    cli.add_argument(
        "--gpu-workers",
        nargs="+",
        metavar="GPU:COUNT",
        help="Physical nvidia-smi indices and concurrent cases, e.g. 2:2 3:4",
    )
    cli.add_argument("--cpu-threads", type=int, default=CPU_THREADS_PER_WORKER)
    cli.add_argument("--sim-device", choices=("cpu", "cuda"), default=SIM_DEVICE)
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
        help="Device for tactile Raster rendering only",
    )
    args = cli.parse_args()
    slots = GPU_WORKERS.copy()
    if args.gpu_workers:
        slots = {}
        for entry in args.gpu_workers:
            try:
                gpu, count = map(int, entry.split(":"))
            except ValueError:
                cli.error(f"Expected GPU:COUNT, got {entry!r}")
            if gpu in slots:
                cli.error(f"Duplicate GPU index {gpu}")
            slots[gpu] = count
    sim = args.sim_device or ("cuda" if slots else os.getenv("GENTAC_DEVICE", "cpu"))
    raster = args.raster_device or ("cuda" if slots else "cpu")
    if sim not in ("cpu", "cuda") or raster not in ("cpu", "cuda"):
        cli.error("Devices must be cpu or cuda")
    if slots and sim == raster == "cpu":
        cli.error("--gpu-workers requires at least one CUDA stage")
    if not slots and "cuda" in (sim, raster) and not args.dry_run:
        import torch

        if not torch.cuda.is_available():
            cli.error("PyTorch CUDA is unavailable.")
    if args.min_free_gib < 0:
        cli.error("--min-free-gib must be nonnegative")
    root = (args.resume or args.out or destination("full")).resolve()
    if args.resume and not root.is_dir():
        cli.error(f"Batch directory not found: {root}")
    if not args.resume and root.exists():
        cli.error(f"{root} already exists. Use --resume to continue.")
    cases = list(product(SENSORS, BACKENDS, SHAPES, MOTIONS))
    print(
        f"Simulation: {sim} · Raster: {raster} · GPU workers: {slots or 'serial'} · CPU threads per GPU worker: {args.cpu_threads}",
        flush=True,
    )
    try:
        failed = run_batch(
            root,
            cases,
            lambda out, case: experiment(out, case, raster),
            dry_run=args.dry_run,
            min_free_gib=args.min_free_gib,
            gpu_workers=slots,
            cpu_threads=args.cpu_threads,
            sim_device=sim,
        )
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        cli.error(str(exc))
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
