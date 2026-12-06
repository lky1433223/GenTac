"""Plot a saved GenTac fixed-bench run or videos from a dual-sensor grasp."""

import argparse
from pathlib import Path

from gentac.visualization import plot_combined_video, plot_run


def main() -> None:
    """Parse arguments and render the saved run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Directory containing state.npz")
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace existing plots or video"
    )
    parser.add_argument(
        "--frame", type=int, default=-1, help="Sample index (default: last)"
    )
    parser.add_argument(
        "--texture", type=Path, help="Image mapped onto the rest contact face"
    )
    parser.add_argument(
        "--video",
        action="store_true",
        help="Export all samples to MP4 (requires ffmpeg)",
    )
    parser.add_argument(
        "--camera-texture",
        action="store_true",
        help="Export synchronized Genesis camera and material texture MP4",
    )
    parser.add_argument(
        "--combined", action="store_true", help="Export one video with all four views"
    )
    args = parser.parse_args()
    if args.combined and (args.video or args.camera_texture or args.frame != -1):
        parser.error(
            "--combined exports all frames and cannot be combined with --frame, --video or --camera-texture"
        )
    try:
        if args.combined:
            output = plot_combined_video(
                args.run_dir, texture=args.texture, overwrite=args.overwrite
            )
        else:
            output = plot_run(
                args.run_dir,
                frame=args.frame,
                texture=args.texture,
                video=args.video,
                camera_texture=args.camera_texture,
                overwrite=args.overwrite,
            )
    except (OSError, ValueError, IndexError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))
    print(output.resolve())


if __name__ == "__main__":
    main()
