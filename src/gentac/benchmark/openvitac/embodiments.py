"""Reserved hardware/sensor embodiment catalog for the OpenViTac benchmark suite."""

from __future__ import annotations

from dataclasses import dataclass

from ...robot import GripperEmbodiment, PandaParallelGripper, Robotiq2F85Gripper


@dataclass(frozen=True)
class OpenViTacEmbodiment:
    """Pairing of a manipulator arm, gripper embodiment, and tactile sensor model."""

    name: str
    arm: str
    gripper_cls: type[GripperEmbodiment]
    sensor: str
    description: str = ""


OPENVITAC_EMBODIMENTS: dict[str, OpenViTacEmbodiment] = {
    "franka_panda_gsmini": OpenViTacEmbodiment(
        name="franka_panda_gsmini",
        arm="franka_panda",
        gripper_cls=PandaParallelGripper,
        sensor="gelsight_mini",
        description="Franka Panda parallel gripper fitted with dual GelSight Mini pads.",
    ),
    "franka_panda_neote": OpenViTacEmbodiment(
        name="franka_panda_neote",
        arm="franka_panda",
        gripper_cls=PandaParallelGripper,
        sensor="lab_white",
        description=(
            "Franka Panda parallel gripper paired with NeoTe white-light tactile pads "
            "(mapped to the lab_white fixture preset until dedicated NeoTe specs land)."
        ),
    ),
    "franka_panda_xense": OpenViTacEmbodiment(
        name="franka_panda_xense",
        arm="franka_panda",
        gripper_cls=PandaParallelGripper,
        sensor="xense_photon",
        description="Franka Panda parallel gripper fitted with dual Xense Photon pads.",
    ),
    "franka_robotiq_xense": OpenViTacEmbodiment(
        name="franka_robotiq_xense",
        arm="franka_panda",
        gripper_cls=Robotiq2F85Gripper,
        sensor="xense_photon",
        description=(
            "Franka arm with reserved Robotiq 2F-85 gripper and dual Xense Photon pads."
        ),
    ),
}

__all__ = ["OPENVITAC_EMBODIMENTS", "OpenViTacEmbodiment"]
