"""Versioned offline runs. Read original flat captures without changing them."""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[3]
SIDES = ("left", "right")


def destination(prefix: str) -> Path:
    """Allocate a timestamped path without creating it."""
    return ROOT / "output" / datetime.now(UTC).strftime(prefix + "-%Y%m%dT%H%M%S%fZ")


def read_json(path: Path) -> dict:
    """Read metadata for a saved run."""
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict) -> None:
    """Write human-readable metadata."""
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


@contextmanager
def staged(path: Path, overwrite: bool, marker: str) -> Iterator[Path]:
    """Publish a finished artifact, rolling back if replacement fails."""
    if path.exists():
        if not overwrite:
            raise FileExistsError(
                f"{path} exists. Choose another path or use --overwrite"
            )
        if path.is_symlink() or not path.is_dir() or not (path / marker).is_file():
            raise ValueError(f"Refusing to replace unrelated directory {path}")
        meta = read_json(path / marker)
        if (
            not isinstance(meta, dict)
            or "sensor" not in meta
            or ("backend" if marker == "run.json" else "cameras") not in meta
        ):
            raise ValueError(f"Unrecognized GenTac directory {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        work = Path(folder) / "new"
        work.mkdir()
        yield work
        old = Path(folder) / "previous"
        if path.exists():
            if not overwrite:
                raise FileExistsError(path)
            path.rename(old)
        try:
            work.rename(path)
        except BaseException:
            if old.exists():
                old.rename(path)
            raise


def package(raw: Path, folder: Path, config: dict) -> dict:
    """Partition physics, geometry and optional backend records without duplication."""
    level = config["recording"]["level"]

    def convert(source: Path, target: Path) -> dict:
        target.mkdir(parents=True, exist_ok=True)
        report = read_json(source / "run.json")
        report.update(format_version=2, recording_level=level)
        with np.load(source / "state.npz", allow_pickle=False) as d:
            groups = {"state": {}, "geometry": {}, "backend": {}}
            for key in d.files:
                if key.startswith("backend_"):
                    if level == "standard":
                        continue
                    group = "backend"
                elif key in {
                    "surface_rest_m",
                    "surface_faces",
                    "marker_rest_m",
                    "marker_id",
                    "indenter_vertices_m",
                    "indenter_faces",
                } or key.startswith(("robot_mesh", "actor_mesh_")):
                    group = "geometry"
                else:
                    group = "state"
                groups[group][key] = d[key]
            for name, arrays in groups.items():
                if arrays:
                    np.savez_compressed(target / (name + ".npz"), **arrays)
        return report

    physics = folder / "physics"
    report = convert(raw, physics)
    if report.get("scenario") == "franka_grasp":
        for side in SIDES:
            write_json(physics / side / "run.json", convert(raw / side, physics / side))
    write_json(folder / "run.json", report)
    write_json(
        physics / "scene.json",
        {
            k: report[k]
            for k in (
                "scenario",
                "sensor",
                "backend",
                "robot_asset",
                "object_size_m",
                "indenter_shape",
                "indenter_size_m",
                "housing",
                "gel",
                "plate",
            )
            if k in report
        },
    )
    (folder / "config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    return report


def _read(folder: Path, backend: bool) -> dict:
    arrays = {}
    for name in ("state", "geometry", "backend"):
        path = folder / (name + ".npz")
        if name == "backend" and not backend:
            continue
        if name == "state" or path.exists():
            with np.load(path, allow_pickle=False) as data:
                arrays.update(
                    {
                        key: data[key]
                        for key in data.files
                        if not key.startswith("tactile_") or key == "tactile_rgb"
                    }
                )
    return arrays


@dataclass
class Recording:
    """A synchronized single-probe or two-finger capture."""

    path: Path
    report: dict
    arrays: dict
    fingers: dict[str, tuple[dict, dict]]

    @classmethod
    def load(cls, path: Path, *, backend: bool = True) -> "Recording":
        """Open v2 physics folders, legacy runs and individual fingers."""
        report = read_json(path / "run.json")
        folder = path / "physics" if (path / "physics/state.npz").is_file() else path
        arrays = _read(folder, backend)
        fingers = {}
        if report.get("scenario") == "franka_grasp":
            for side in SIDES:
                data = _read(folder / side, backend)
                if not np.array_equal(
                    data["step"], arrays["step"]
                ) or not np.array_equal(data["time_s"], arrays["time_s"]):
                    raise ValueError(f"{side} timestamps do not match grasp")
                fingers[side] = (read_json(folder / side / "run.json"), data)
        return cls(path, report, arrays, fingers)

    def sensors(self) -> dict[str, tuple[dict, dict]]:
        """Return per-sensor data keyed by finger, or empty name for a press."""
        return self.fingers or {"": (self.report, self.arrays)}
