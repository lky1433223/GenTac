"""Run a Franka two-finger tactile grasp, lift, hold, and release."""

import argparse
from datetime import UTC, datetime
from pathlib import Path

from gentac.indentation import BACKENDS
from gentac.presets import RENDERERS, SENSORS, camera_for


def main() -> None:
    """Parse grasp options and save the synchronized recordings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=BACKENDS, default="fem")
    parser.add_argument("--sensor", choices=tuple(SENSORS), default="gelsight_mini")
    parser.add_argument("--steps", type=int, default=410)
    parser.add_argument(
        "--surface-grid",
        type=int,
        help="Override gel surface nodes per axis (FEM default 9)",
    )
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--lift-mm", type=float, default=45.0)
    parser.add_argument("--compression-mm", type=float)
    parser.add_argument(
        "--hydroelastic-modulus-pa",
        type=float,
        help="FEM/SAP gel contact modulus in Pa (default 35000)",
    )
    parser.add_argument(
        "--camera", action="store_true", help="Record Genesis RGB frames"
    )
    parser.add_argument(
        "--video", action="store_true", help="Render the synchronized comparison video"
    )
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
        "--tactile-camera", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--optics", type=Path)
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
    if (
        args.texture or args.optics or args.renderer or args.spp is not None
    ) and not args.tactile_camera:
        parser.error("Optics options require the tactile camera")
    if args.backend == "mpm" and args.hydroelastic_modulus_pa is not None:
        parser.error("--hydroelastic-modulus-pa is specific to FEM + SAP")
    from gentac.grasp import run

    run_id = datetime.now(UTC).strftime("grasp-%Y%m%dT%H%M%S%fZ")
    output = args.out or Path(__file__).resolve().parents[1] / "output" / run_id
    try:
        report = run(
            output,
            backend=args.backend,
            sensor=args.sensor,
            steps=args.steps,
            surface_grid=args.surface_grid,
            save_every=args.save_every,
            lift_m=args.lift_mm / 1000,
            compression_m=args.compression_mm / 1000
            if args.compression_mm is not None
            else None,
            hydroelastic_modulus_pa=args.hydroelastic_modulus_pa,
            capture_camera=args.camera or args.video,
            tactile_camera=args.tactile_camera,
            optics=camera_for(
                args.sensor, args.renderer, args.optics, args.spp, texture=args.texture
            ),
            force_resolution=tuple(args.force_resolution),
            reference_m=tuple(value / 1000 for value in args.reference_mm),
            overwrite=args.overwrite,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(
        f"{output.resolve()}\nObject maximum rise {1000 * report['maximum_object_rise_m']:.1f} mm"
    )
    if report["grasp_succeeded"] and report["release_succeeded"]:
        print("Stable two-finger lift and release observed")
    elif report["grasp_succeeded"]:
        print("Stable two-finger lift observed. Release criterion still pending")
    else:
        print("Stable two-finger lift criterion was not met")
    if args.video:
        from gentac.visualization import plot_combined_video

        print(plot_combined_video(output, overwrite=args.overwrite))
    for side, diagnostics in report["sensors"].items():
        print(f"{side} peak compression {diagnostics['peak_compression_n']:.3f} N")


if __name__ == "__main__":
    main()
