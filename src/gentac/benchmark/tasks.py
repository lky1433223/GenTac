"""Seeded UniVTAC initial conditions and scoring in authored object frames."""

from dataclasses import dataclass

import numpy as np

from .planning import pose

TASKS = (
    "lift_can",
    "lift_bottle",
    "put_bottle_in_shelf",
    "grasp_classify",
    "insert_hole",
    "insert_tube",
    "insert_HDMI",
    "pull_out_key",
)


@dataclass
class Task:
    """One sampled scene. The first asset is the manipulated object."""

    name: str
    actors: dict[str, np.ndarray]
    grasp_bias: tuple[float, float, float]
    target: np.ndarray
    approach: np.ndarray | None = None
    pitch: float = 0
    turn: float = 0
    grip_m: float | None = None
    lift_m: float = 0.0
    tilt_rad: float = 0.0
    over_rotate: float = 0.0

    def fit_grasp(self, top: float, pad_length: float) -> None:
        """Fit the approach depth to the available pad and object geometry."""
        x, y, z = self.grasp_bias
        if self.name in ("lift_can", "lift_bottle"):
            z = 0.0  # Centre the pads on the horizontal cylinder axis.
        elif self.name in ("grasp_classify", "insert_hole", "insert_tube"):
            # Align the palm-side pad edge with the object top at the highest
            # sampled grasp. Preserve the original downward jitter.
            upper = 0.05 if self.name == "grasp_classify" else 0.10
            z = top - pad_length / 2 + (z - upper)
        elif self.name in ("insert_HDMI", "pull_out_key"):
            # Keep the pad on the housing or the key head, above the shaft.
            z = max(z, top - pad_length / 2)
        self.grasp_bias = (x, y, float(z))

    @property
    def grasp(self) -> np.ndarray:
        """Nominal grasp used for camera framing before the scene settles."""
        return self.grasp_at(next(iter(self.actors.values())))

    def grasp_at(self, obj: np.ndarray) -> np.ndarray:
        """Construct the contact frame from the live actor as in pre_move."""
        target = obj @ pose(self.grasp_bias)
        axes = np.eye(3)
        if self.name == "lift_can":
            # The original stacks rows, then reads columns for grasp_from/camera_up.
            x = obj[:3, 0]
            axes = np.vstack([x, np.cross(x, [0, 0, 1]), [0, 0, 1]])
        elif self.name in ("lift_bottle", "pull_out_key", "insert_HDMI"):
            axes = obj[:3, :3]
        # Pose.add_rotation and add_offset both left-multiply the pitch.
        z = -axes[:, 2] / np.linalg.norm(axes[:, 2])
        x = axes[:, 0] / np.linalg.norm(axes[:, 0])
        basis = np.column_stack((x, np.cross(z, x), z))
        # Same nearest rotation as transforms3d.mat2quat for nonorthogonal axes.
        u, _, vt = np.linalg.svd(basis)
        target[:3, :3] = pose([0, 0, 0], [0, self.pitch, 0])[:3, :3] @ u @ vt
        return target

    @property
    def friction(self) -> float | None:
        """Return explicit task overrides from the upstream task constructors."""
        return {
            "grasp_classify": 2.5,
            "insert_HDMI": 2.5,
            "pull_out_key": 2.0,
            "put_bottle_in_shelf": 1.0,
        }.get(self.name)

    @property
    def limit(self) -> int:
        """Return the upstream policy action budget."""
        return {"lift_bottle": 500, "insert_HDMI": 600}.get(self.name, 300)

    def evaluate(
        self,
        obj: np.ndarray,
        tcp: np.ndarray,
        fixture: np.ndarray,
        initial_z: float,
        *,
        hand_z: float,
        min_depth_mm: float = np.inf,
        action_count: int = 0,
        slot_initial: np.ndarray | None = None,
    ) -> tuple[bool, bool]:
        """Return success and early failure using current rigid poses."""
        rel = np.linalg.inv(self.target) @ obj
        x, y, z = rel[:3, 3]
        upright = rel[2, 2]
        slip = abs((np.linalg.inv(tcp) @ obj)[2, 3] - initial_z)

        failed = False
        if self.name == "lift_can":
            success = obj[2, 3] < 0.01 and abs(obj[2, 0]) > 0.99
            failed = min_depth_mm < 20 or (slip > 0.05 and abs(obj[2, 2]) > 0.99)
        elif self.name == "lift_bottle":
            failed = action_count > 300 and abs(rel[0, 0]) > 0.99
            success = (
                x > -0.02 and abs(y) < 0.1 and abs(z) < 0.001 and abs(rel[2, 0]) > 0.99
            )
        elif self.name == "put_bottle_in_shelf":
            failed = min_depth_mm < 20
            success = (
                abs(x) < 0.02 and abs(y) < 0.1 and abs(z) < 0.02 and upright > 0.965
            )
        elif self.name == "grasp_classify":
            success = (
                abs(x) < 0.02 and abs(y) < 0.02 and abs(z) < 0.01 and upright > 0.965
            )
        elif self.name == "insert_HDMI":
            success = (
                max(abs(x), abs(y)) < 0.005
                and z < 0.005
                and hand_z > 0.145
                and upright > 0.965
            )
        elif self.name == "pull_out_key":
            slot = self.actors["KeySlot"] if slot_initial is None else slot_initial
            alignment = fixture[:3, 0] @ slot[:3, 0]
            gap = abs(hand_z - obj[2, 3])
            success = (
                obj[2, 3] > 0.09
                and obj[2, 2] > 0.965
                and alignment > 0.99
                and gap < 0.14
            )
            failed = alignment < 0.99 or gap >= 0.14
        else:
            tolerance, depth, align = (
                (0.01, 0.04, 0.99)
                if self.name == "insert_hole"
                else (0.005, 0.03, 0.965)
            )
            success = (
                max(abs(x), abs(y)) < tolerance
                and z < -depth
                and upright > align
                and slip < depth
            )
            failed = slip > depth
        return bool(success), bool(failed)


def sample(name: str, seed: int) -> Task:
    """Sample task-specific pose, category and grasp variations."""
    rng = np.random.default_rng(seed)

    def noise(x=0.0, y=0.0, yaw=0.0, pitch=0.0):
        # Pose.create_noise samples all six components, including fixed axes.
        def draw(v):
            return rng.uniform(*v) if isinstance(v, tuple) else rng.uniform(-v, v)

        return pose([draw(x), draw(y), draw(0)], [draw(0), draw(pitch), draw(yaw)])

    if name == "lift_can":
        offset = noise(0.02, 0.05)
        d = int(rng.choice([4, 5, 6]))
        obj = pose([0.7, 0, 0.005 * d + 0.001]) @ offset
        pitch = noise(pitch=(-np.pi / 6, -np.pi / 18))
        return Task(
            name,
            {f"Can_d{d}cm": obj},
            (-0.065, 0, -0.008),
            np.eye(4),
            pitch=np.arcsin(-pitch[2, 0]),
        )
    if name == "lift_bottle":
        wall = pose([0.75, 0, 0.005])
        obj = wall @ pose([-0.08, 0, 0.03]) @ noise(0.01, 0.05, np.pi / 18)
        pitch = noise(pitch=(-np.pi / 12, 0))
        return Task(
            name,
            {"Bottle": obj, "Wall": wall},
            (-0.13, 0, -0.015),
            wall @ pose([-0.08, 0, 0]),
            pitch=np.arcsin(-pitch[2, 0]),
        )
    if name == "put_bottle_in_shelf":
        shelf = pose([0.9, 0, 0.01]) @ noise(0.05)
        obj = pose([0.5, 0, 0.01]) @ noise(y=0.03)
        grasp = (0, 0, 0.11 + 0.01 * rng.random())
        pitch = noise(pitch=np.pi / 18)
        return Task(
            name,
            {"BottleLift": obj, "Shelf": shelf},
            grasp,
            shelf @ pose([-0.2, 0, 0.21]),
            pitch=np.arcsin(-pitch[2, 0]),
            lift_m=0.15 + rng.uniform(0, 0.05),
            tilt_rad=-np.pi / 3 - 0.2 * rng.random(),
        )
    if name == "grasp_classify":
        rough = rng.choice(["rough", "plain"]) == "rough"
        obj = pose([0.35, 0, 0.01])
        pads = {
            "OrangePad": pose([0.4, -0.08, 0.01]),
            "GreenPad": pose([0.4, 0.08, 0.01]),
        }
        target = pads["OrangePad" if rough else "GreenPad"] @ pose([0, 0, 0.015])
        return Task(
            name,
            {"RoughPrism" if rough else "PlainPrism": obj, **pads},
            (0, 0, 0.04 + 0.01 * rng.random()),
            target,
            grip_m=rng.uniform(0.0065, 0.0075),
        )
    if name in ("insert_hole", "insert_tube"):
        hole = name == "insert_hole"
        yaw = rng.choice([0, np.pi]) if hole else 0
        offset = noise(0.02, 0.03) if hole else noise(0.005, 0.01)
        slot = pose([0.6, 0, 0.002]) @ offset @ pose([0, 0, 0], [0, 0, yaw])
        obj = pose([0.4, 0, 0.005])
        grasp = (0, 0, rng.uniform(0.095, 0.1))
        if hole:
            entry = pose(slot[:3, 3] + [0, 0, 0.1])
            target = entry @ pose(
                [0, 0, 0], [0, -np.pi / 6 if yaw == 0 else np.pi / 6, 0]
            )
            fixture = "TestTubeHoleSlot"
        else:
            target = slot @ pose([-0.008, 0, 0.077], [0, -np.pi / 6, 0])
            delta = noise((0.001, 0.004), (0.001, 0.004))
            delta[:2, 3] *= np.sign(rng.uniform(-1, 1, 2))
            entry = target @ delta
            fixture = "TestTubeSlot"
        return Task(
            name,
            {"TestTube": obj, fixture: slot, "TestTubeBase": pose([0.4, 0, 0.002])},
            grasp,
            target,
            entry,
        )
    if name == "insert_HDMI":
        obj = pose([0.4, 0, 0.002])
        slot = pose([0.55, 0, 0.002]) @ noise(0.005, 0.005)
        pitch = rng.uniform(-np.pi / 18, np.pi / 18)
        return Task(
            name,
            {"HDMI": obj, "HDMISlot": slot},
            (0, 0, 0.012),
            slot @ pose([0, 0, 0.005]),
            slot @ pose([0, 0, 0.0128]) @ noise(0.005, 0.005),
            pitch=pitch,
        )
    if name == "pull_out_key":
        base = pose([0.5, 0, 0.002]) @ noise(0.005, 0.005)
        yaw = rng.uniform(-np.pi / 4, np.pi / 4)
        turn = -rng.uniform(-np.pi / 2, -np.pi / 4)
        slot = base @ pose([0, 0, 0], [0, 0, yaw])
        obj = base @ pose([-0.0025, 0, 0.0785], [0, 0, yaw - turn])
        return Task(
            name,
            {"Key": obj, "KeySlot": slot},
            (0, 0, rng.uniform(-0.015, -0.01)),
            slot,
            turn=turn,
            over_rotate=rng.uniform(0.09, 0.16),
        )
    raise ValueError(f"Unknown task {name}")
