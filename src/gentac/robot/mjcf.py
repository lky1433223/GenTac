"""Franka Panda MJCF patching utilities for tactile carriers and rigid pads."""

from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from numpy.typing import NDArray

from ..sensors.spec import GelSpec, HousingSpec

FRANKA_ROBOT_ASSET = "xml/franka_emika_panda/panda_no_tendon.xml"
FINGERS = ("left_finger", "right_finger")
FINGER_OFFSET = np.array([0.0, -0.001, 0.043], dtype=np.float64)
# Pad axes in the authored finger frames, with +Z pointing into the grip gap.
FINGER_ROTATION = np.array(
    [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64
)
HAND_TO_FINGER_Z = 0.0584
# Rigid preview pad matches GelSight Mini's contact face (width, length, thickness).
RIGID_PAD_SIZE_M = (0.02525, 0.02075, 0.006)


class FrankaMjcfBuilder:
    """Build patched Franka Emika Panda MJCF files for tactile and rigid fingers."""

    @staticmethod
    def asset_path() -> Path:
        """Return the path to Genesis's bundled ``panda_no_tendon.xml`` asset."""
        import genesis as gs

        return Path(gs.__file__).parent / "assets" / FRANKA_ROBOT_ASSET

    @staticmethod
    def weld_plate_inertia(
        finger: ElementTree.Element,
        center: NDArray[np.floating],
        size: tuple[float, float, float],
        density: float,
    ) -> None:
        """Combine an axis-aligned welded support plate into the finger's inertial tag."""
        # The Panda MJCF has explicit, axis-aligned inertials: geometry density alone
        # would not change the rigid link. Combine both bodies about the new COM.
        inertial = finger.find("inertial")
        if inertial is None:
            raise ValueError("Finger body is missing an <inertial> element")
        m0 = float(inertial.attrib["mass"])
        m1 = float(np.prod(size) * density)
        origin = np.fromstring(inertial.attrib["pos"], sep=" ")
        tensor = np.diag(np.fromstring(inertial.attrib.pop("diaginertia"), sep=" "))
        squared = np.square(size)
        tensor += np.diag((squared.sum() - squared) * (m1 / 12))
        delta = np.asarray(center, dtype=np.float64) - origin
        tensor += (
            m0 * m1 / (m0 + m1) * ((delta @ delta) * np.eye(3) - np.outer(delta, delta))
        )
        inertial.set("mass", str(m0 + m1))
        inertial.set("pos", " ".join(map(str, origin + delta * m1 / (m0 + m1))))
        inertial.set(
            "fullinertia",
            " ".join(map(str, tensor[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]])),
        )

    @classmethod
    def build_tactile_mjcf(
        cls,
        directory: Path,
        gel: GelSpec,
        housing: HousingSpec,
        *,
        finger_offset: NDArray[np.floating] = FINGER_OFFSET,
    ) -> tuple[Path, float]:
        """Patch Panda fingers with compact tactile carriers and optional acrylic plates."""
        asset = cls.asset_path()
        model = ElementTree.parse(asset)
        compiler = model.getroot().find("compiler")
        if compiler is None:
            raise ValueError("Franka MJCF is missing a <compiler> element")
        compiler.set("meshdir", str(asset.parent / "assets"))

        base_offset = np.asarray(finger_offset, dtype=np.float64)
        width, length, _ = housing.size_m(gel)
        thickness = min(housing.thickness_m, 0.006)
        for name in FINGERS:
            finger = model.getroot().find(f".//body[@name='{name}']")
            if finger is None:
                raise ValueError(f"Franka MJCF is missing finger body {name!r}")
            # The compact carrier is fixed in the authored finger link frame.
            center = base_offset.copy()
            center[1] += thickness / 2
            center[2] += housing.center_y_m
            ElementTree.SubElement(
                finger,
                "geom",
                type="box",
                size=f"{width / 2} {thickness / 2} {length / 2}",
                pos=" ".join(map(str, center)),
                rgba="0.24 0.29 0.38 1",
                contype="0",
                conaffinity="0",
                group="2",
                mass="0",
            )
            if housing.plate:
                # Welded geometries share the existing finger's rigid body and pose.
                x, y, t = housing.plate.size_m(gel)
                plate_center = base_offset + FINGER_ROTATION[:, 2] * (t / 2)
                cls.weld_plate_inertia(
                    finger, plate_center, (x, t, y), housing.plate.density_kg_m3
                )
                ElementTree.SubElement(
                    finger,
                    "geom",
                    name=f"{name}_acrylic_plate",
                    type="box",
                    size=f"{x / 2} {t / 2} {y / 2}",
                    pos=" ".join(map(str, plate_center)),
                    rgba="0.58 0.76 0.86 1",
                    contype="0",
                    conaffinity="0",
                    group="2",
                    density=str(housing.plate.density_kg_m3),
                )
        path = directory / "franka_tactile.xml"
        model.write(path, encoding="unicode")
        return path, thickness

    @classmethod
    def build_rigid_pad_mjcf(
        cls,
        directory: Path,
        gripper_offset: float,
        *,
        pad_size_m: tuple[float, float, float] = RIGID_PAD_SIZE_M,
    ) -> Path:
        """Mount UniVTAC-aligned rigid finger pads on the Panda MJCF."""
        asset = cls.asset_path()
        model = ElementTree.parse(asset)
        compiler = model.getroot().find("compiler")
        if compiler is None:
            raise ValueError("Franka MJCF is missing a <compiler> element")
        compiler.set("meshdir", str(asset.parent / "assets"))

        width, length, thickness = pad_size_m
        center_z = gripper_offset - HAND_TO_FINGER_Z - length / 2
        for name in FINGERS:
            finger = model.getroot().find(f".//body[@name='{name}']")
            if finger is None:
                raise ValueError(f"Franka MJCF is missing finger body {name!r}")
            for geom in list(finger.findall("geom")):
                cls_name = geom.attrib.get("class", "")
                if cls_name == "collision" or cls_name.startswith(
                    "fingertip_pad_collision_"
                ):
                    finger.remove(geom)
            ElementTree.SubElement(
                finger,
                "geom",
                name=f"{name}_pad",
                type="box",
                size=f"{width / 2} {thickness / 2} {length / 2}",
                pos=f"0 {thickness / 2} {center_z}",
                rgba="0.24 0.29 0.38 1",
            )
        path = directory / "franka_rigid.xml"
        model.write(path, encoding="unicode")
        return path
