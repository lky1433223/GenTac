"""Run indentation and sliding on the fixed GenTac bench and save sensor-frame outputs."""

import argparse
from datetime import UTC, datetime
from pathlib import Path

from gentac.bench import SHAPES
from gentac.force_control import ForceControl
from gentac.indentation import (
    BACKENDS,
    DEFAULT_RADIUS_M,
    run,
)
from gentac.presets import RENDERERS, SENSORS, camera_for


def main() -> None:
    """Parse arguments and run one indentation sequence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=BACKENDS, default="fem")
    parser.add_argument("--sensor", choices=SENSORS, default="gelsight_mini")
    parser.add_argument("--shape", choices=SHAPES, default="sphere")
    parser.add_argument(
        "--video",
        action="store_true",
        help="Capture the Genesis camera and render the synchronized four-panel video",
    )
    parser.add_argument("--control", choices=("position", "force"), default="position")
    parser.add_argument("--force-n", type=float, nargs=3, metavar=("FX", "FY", "FZ"))
    parser.add_argument("--torque-nm", type=float, nargs=3, metavar=("MX", "MY", "MZ"))
    parser.add_argument(
        "--load-cycles",
        type=int,
        help="Cosine cycles during the full-load phase (dynamic only)",
    )
    parser.add_argument(
        "--gravity-m-s2",
        type=float,
        help="Downward gravity on the free tool only (default 0)",
    )
    parser.add_argument(
        "--depth-mm", type=float, help="Position mode depth (default 0.5 mm)"
    )
    parser.add_argument(
        "--slide-mm", type=float, help="Signed X travel after indentation"
    )
    parser.add_argument("--radius-mm", type=float, default=DEFAULT_RADIUS_M * 1_000)
    parser.add_argument(
        "--hydroelastic-modulus-pa",
        type=float,
        help="SAP only (FEM)",
    )
    parser.add_argument(
        "--refine-levels",
        type=int,
        help="Local subdivision passes along the tool path (FEM mesh or MPM readout, 0 disables)",
    )
    parser.add_argument("--particle-mm", type=float, help="MPM particle spacing in mm")
    parser.add_argument("--grid-mm", type=float, help="MPM background cell size in mm")
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--camera", action="store_true", help="Record synchronized Genesis RGB frames"
    )
    parser.add_argument(
        "--tactile-camera",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Export internal tactile RGB and geometry (default enabled)",
    )
    parser.add_argument("--optics", type=Path, help="Internal camera and lighting JSON")
    parser.add_argument(
        "--force-resolution",
        nargs=2,
        type=int,
        default=(32, 24),
        metavar=("WIDTH", "HEIGHT"),
    )
    parser.add_argument(
        "--reference-mm",
        nargs=3,
        type=float,
        default=(0, 0, 0),
        metavar=("X", "Y", "Z"),
    )
    parser.add_argument(
        "--offset-mm", nargs=2, type=float, default=(0, 0), metavar=("X", "Y")
    )
    parser.add_argument(
        "--release",
        action="store_true",
        help="Withdraw or ramp force commands to zero in the final 30%% of the trajectory",
    )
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
    if args.control == "force":
        if (
            args.force_n is None
            or args.depth_mm is not None
            or args.slide_mm is not None
        ):
            parser.error(
                "Force mode requires --force-n and excludes --depth-mm and --slide-mm"
            )
    elif any(
        x is not None
        for x in (args.force_n, args.torque_nm, args.gravity_m_s2, args.load_cycles)
    ):
        parser.error("Load options require --control force")
    if (
        args.texture or args.optics or args.renderer or args.spp is not None
    ) and not args.tactile_camera:
        parser.error("Optics options require the tactile camera")
    if args.backend == "mpm" and args.hydroelastic_modulus_pa is not None:
        parser.error("--hydroelastic-modulus-pa is specific to FEM + SAP")
    run_id = datetime.now(UTC).strftime("indent-%Y%m%dT%H%M%S%fZ")
    output = (
        args.out
        if args.out
        else Path(__file__).resolve().parents[1] / "output" / run_id
    )
    try:
        camera = camera_for(
            args.sensor, args.renderer, args.optics, args.spp, texture=args.texture
        )
        report = run(
            output,
            backend=args.backend,
            sensor=args.sensor,
            shape=args.shape,
            depth_m=None if args.depth_mm is None else args.depth_mm / 1000,
            slide_m=(args.slide_mm or 0.0) / 1000,
            control=ForceControl(
                tuple(args.force_n),
                tuple(args.torque_nm or (0.0, 0.0, 0.0)),
                args.gravity_m_s2 or 0.0,
                args.load_cycles or 0,
            )
            if args.control == "force"
            else None,
            steps=args.steps,
            save_every=args.save_every,
            radius_m=args.radius_mm / 1_000,
            refine_levels=args.refine_levels,
            particle_spacing_m=None
            if args.particle_mm is None
            else args.particle_mm / 1000,
            grid_spacing_m=None if args.grid_mm is None else args.grid_mm / 1000,
            hydroelastic_modulus_pa=args.hydroelastic_modulus_pa,
            overwrite=args.overwrite,
            capture_camera=args.camera or args.video,
            tactile_camera=camera if args.tactile_camera else None,
            force_resolution=tuple(args.force_resolution),
            reference_m=tuple(v / 1000 for v in args.reference_mm),
            offset_m=tuple(v / 1000 for v in args.offset_mm),
            release=args.release,
        )
        if args.video:
            from gentac.visualization import plot_combined_video

            plot_combined_video(output, overwrite=args.overwrite)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    if args.control == "force":
        stage = report["stage"]
        print(
            f"Quasi-static samples: {stage['hold_samples']}. Wrench RMSE (N, N m): {stage['rmse']}"
            if stage["hold_samples"]
            else "No quasi-static samples. Contact GT unavailable."
        )
    if report["surface_diagnostics"]["max_nonpositive_xy_faces"]:
        print(
            "Warning: the reconstructed surface folded in XY; inspect run.json and surface_xyz_m."
        )
    print(
        f"{output.resolve()}\n"
        f"Surface down: {1e3 * report['max_surface_down_m']:.3f} mm, "
        f"marker in-plane: {1e3 * report['max_marker_in_plane_m']:.3f} mm, "
        f"surface overlap: {1e3 * report['max_surface_overlap_m']:.3f} mm, "
        f"peak compression: {report['contact']['peak_compression_n']:.4f} N"
    )


if __name__ == "__main__":
    main()
