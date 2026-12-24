"""Resolve YAML presets, run physics only, and publish a replayable experiment."""

from __future__ import annotations

import math
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import yaml

from ..backends import BACKENDS
from ..sensors.presets import SENSORS
from ..stage.indenter import TOOLS
from .progress import timed
from .recording import ROOT, package, staged


def mapping(value: object, allowed: set[str], where: str) -> dict[str, Any]:
    """Reject misspelled settings instead of silently applying defaults."""
    if not isinstance(value, dict):
        raise TypeError(f"{where} must be a mapping")
    extra = value.keys() - allowed
    if extra:
        raise ValueError(f"Unknown {where} keys: {extra}")
    return value


def read_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML mapping with useful input errors."""
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise ValueError(f"{path}: {e}") from e
    if not isinstance(value, dict):
        raise TypeError(f"{path} must contain a mapping")
    return value


def _grid(value: float, label: str) -> int:
    if not math.isfinite(value) or round(value) < 1 or abs(value - round(value)) > 1e-7:
        raise ValueError(f"{label} must span a positive whole number of physics steps")
    return round(value)


def resolve(
    task: str,
    *,
    config: Path | None = None,
    motion: str | None = None,
    sensor: str | None = None,
    backend: str | None = None,
    shape: str | None = None,
) -> dict[str, Any]:
    """Merge task defaults, referenced motion, experiment file and CLI overrides."""
    grasp = task == "grasp"
    if task not in ("press", "grasp"):
        raise ValueError("Expected press or grasp")
    keys = {"object", "sequence", "simulation", "recording", "sensor", "backend"}
    if not grasp:
        keys.update(("initial", "control"))
    from ..sim.stage_rig import STEP_S

    user = mapping(read_yaml(config) if config else {}, keys | {"motion"}, "experiment")
    if "sequence" in user and "motion" in user:
        raise ValueError("Use either an inline sequence or a motion file")
    if motion is not None:
        for k in ("sequence", "initial", "control", "motion"):
            user.pop(k, None)
    preset: dict[str, Any] = {}
    if "sequence" not in user:
        ref = motion or user.pop("motion", None) or ("lift" if grasp else "press")
        p = Path(ref)
        if p.suffix:
            if config and not motion:
                p = config.parent / p
        else:
            p = ROOT / "configs" / ("grasps" if grasp else "motions") / (ref + ".yaml")
        preset = mapping(read_yaml(p), keys, "motion")
    result: dict[str, Any] = {
        "sensor": "gelsight_mini",
        "backend": "fem",
        **preset,
        **user,
    }
    if sensor:
        result["sensor"] = sensor
    if backend:
        result["backend"] = backend
    if result["sensor"] not in SENSORS or result["backend"] not in BACKENDS:
        raise ValueError("Unknown sensor or backend")

    def section(
        name: str, defaults: dict[str, Any], extra: tuple[str, ...] = ()
    ) -> dict[str, Any]:
        valid = set(defaults) | set(extra)
        settings = dict(defaults)
        for src in (preset, user):
            settings.update(mapping(src.get(name, {}), valid, name))
        result[name] = settings
        return settings

    obj = section(
        "object",
        {"shape": "box", "size_mm": [22, 31, 38], "mass_kg": 0.0090706}
        if grasp
        else {"shape": "sphere", "radius_mm": 3, "offset_mm": [0, 0]},
    )
    if shape:
        obj["shape"] = shape
    if (grasp and obj["shape"] != "box") or obj["shape"] not in TOOLS:
        raise ValueError(f"Unsupported {task} object {obj['shape']}")
    if not grasp:
        mode = result.setdefault("control", "position")
        section("initial", {"clearance_mm": 0.1 if mode == "force" else 1.0})
        if len(obj["offset_mm"]) != 2 or not all(
            math.isfinite(v) for v in obj["offset_mm"]
        ):
            raise ValueError("object.offset_mm requires two finite coordinates")
        if not math.isfinite(obj["radius_mm"]) or obj["radius_mm"] <= 0:
            raise ValueError("object.radius_mm must be positive")
    settings = section(
        "simulation",
        {
            "dt_s": STEP_S,
            "sample_hz": 50 if grasp else 100,
            "force_resolution": [32, 24],
            "reference_mm": [0, 0, 0],
            "hydroelastic_modulus_pa": None,
        },
        ("surface_grid", "refine_levels")
        if grasp
        else ("refine_levels", "particle_mm", "grid_mm"),
    )
    if section("recording", {"level": "full"})["level"] not in ("standard", "full"):
        raise ValueError("recording.level must be standard or full")
    dt = settings["dt_s"]
    hz = settings["sample_hz"]
    if not all(
        isinstance(x, (float, int)) and math.isfinite(x) and x > 0 for x in (dt, hz)
    ):
        raise ValueError("dt_s and sample_hz must be positive")
    if grasp and dt != STEP_S:
        raise ValueError(f"Franka requires dt_s={STEP_S}")
    _grid(1 / (dt * hz), "Sample period")
    if not isinstance(result.get("sequence"), list) or not result["sequence"]:
        raise ValueError("Missing action sequence")
    for action in result["sequence"]:
        if not isinstance(action, dict) or not isinstance(
            action.get("duration_s"), (float, int)
        ):
            raise TypeError("Each action requires duration_s")
        _grid(action["duration_s"] / dt, "duration_s")
    if grasp and result["sequence"][0].get("action") != "approach":
        result["sequence"] = [
            {"action": "approach", "duration_s": 0.082},
            *result["sequence"],
        ]
    return result


def simulate(
    task: str, config: dict[str, Any], output: Path, *, overwrite: bool = False
) -> dict[str, Any]:
    """Run one fixed-probe or two-finger experiment without a camera or renderer."""
    obj = config["object"]
    sim = config["simulation"]
    dt = sim["dt_s"]
    common: dict[str, Any] = {
        "sensor": config["sensor"],
        "backend": config["backend"],
        "motion": config["sequence"],
        "save_every": _grid(1 / (dt * sim["sample_hz"]), "Sample period"),
        "force_resolution": tuple(sim["force_resolution"]),
        "reference_m": tuple(x / 1000 for x in sim["reference_mm"]),
        "hydroelastic_modulus_pa": sim["hydroelastic_modulus_pa"],
        "capture_camera": False,
        "tactile_camera": False,
    }
    engine = {
        "fem": "FEM + SAP",
        "mpm": "MPM + Legacy",
        "ipc": "FEM + IPC",
    }[config["backend"]]
    label = f"{task} · {config['sensor']} · {engine} · {obj['shape']}"
    start = perf_counter()
    with (
        timed(label, output),
        staged(output, overwrite, "run.json") as folder,
        TemporaryDirectory(dir=folder) as temp,
    ):
        raw = Path(temp) / "capture"
        print("Building Genesis scene…", flush=True)
        if task == "grasp":
            from ..sim.grasp_runner import run

            run(
                raw,
                **common,
                offline=True,
                size_mm=tuple(obj["size_mm"]),
                mass_kg=obj["mass_kg"],
                surface_grid=sim.get("surface_grid"),
                refine_levels=sim.get("refine_levels"),
            )
        else:
            from ..sim.press_runner import run

            run(
                raw,
                **common,
                dt_s=dt,
                control_mode=config["control"],
                clearance_m=config["initial"]["clearance_mm"] / 1000,
                radius_m=obj["radius_mm"] / 1000,
                shape=obj["shape"],
                offset_m=tuple(v / 1000 for v in obj["offset_mm"]),
                refine_levels=sim.get("refine_levels"),
                particle_spacing_m=sim["particle_mm"] / 1000
                if sim.get("particle_mm") is not None
                else None,
                grid_spacing_m=sim["grid_mm"] / 1000
                if sim.get("grid_mm") is not None
                else None,
            )

        print("Saving physics…", flush=True)
        report = package(raw, folder, config)

        summary = f"{report['steps']} steps · {perf_counter() - start:.2f}s"
        if task == "grasp":
            summary += f" · grasp={report['grasp_succeeded']} release={report['release_succeeded']}"
            summary += f" · maximum rise {report['maximum_object_rise_m'] * 1e3:.2f} mm"
        else:
            summary += f" · peak {report['contact']['peak_compression_n']:.4f} N · max overlap {report['max_surface_overlap_m'] * 1e3:.3f} mm"
            if report["surface_diagnostics"]["max_nonpositive_xy_faces"]:
                summary += " · WARNING: projected surface folds"
            if not report["contact"]["peak_compression_n"]:
                summary += " · WARNING: no compression sampled"
            if report["stage"]["control"] == "force":
                summary += f" · quasi-static samples {report['stage']['hold_samples']}"
        print(summary)
        (folder / "simulation.log").write_text(
            label + "\n" + summary + "\n", encoding="utf-8"
        )
    return report
