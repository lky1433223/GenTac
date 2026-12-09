"""UniVTAC pre_move and play_once sequences expressed as Genesis TCP goals."""

from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial.transform import Rotation

from ..bench import STEP_S
from .environment import Environment, transform
from .planning import pose

if TYPE_CHECKING:
    from .preview import RigidPreview

SOURCE_DT = 1 / 120
OPEN = 0.039
# Rigid preview thresholds in newtons per finger. These are independent of
# the optical depth thresholds used by the original expert.
RIGID_CLOSE_N = 3.0
RIGID_ROTATE_MIN_N = 1.5
RIGID_ROTATE_MAX_N = 2.5


class Expert:
    """Run the seeded task with the same preparation and policy boundary as UniVTAC."""

    def __init__(self, env: "Environment | RigidPreview", seed: int) -> None:
        self.env = env
        self.task = env.task
        self.seed = seed

    def _delay(self, ticks=10, phase="settle"):
        e = self.env
        for _ in range(round(ticks * SOURCE_DT / STEP_S)):
            e.step(e.command[:8], phase)

    def _move(self, target, phase, scale=1.0, delay=True):
        e = self.env
        distance = np.linalg.norm(target[:3, 3] - e.tcp[:3, 3])
        path = e.planner.path(e.command, target, max(0.12, distance / 0.16) / scale)
        for q in path:
            e.step(np.r_[q, e.command[7]], phase)
        if e.recording:
            e.capture(phase)
        if delay:
            self._delay()

    def _place(self, target, pre, dis, phase, scale=1.0, delay=True):
        # UniVTAC Atom.get_place_pose defaults to the EE-to-object direction.
        e = self.env
        hand = e.tcp @ pose([0, 0, -e.hand_offset])
        goal = target @ np.linalg.inv(e.obj) @ e.tcp
        direction = target[:3, :3] @ e.obj[:3, :3].T @ (hand[:3, 3] - e.obj[:3, 3])
        direction /= np.linalg.norm(direction)
        if pre > dis:
            self._move(pose(direction * pre) @ goal, phase + "_pre", scale, False)
        self._move(pose(direction * dis) @ goal, phase, scale, delay)

    def _grip(self, goal=0.0, adaptive=True):
        e = self.env
        direct = np.sign(goal - e.command[7])
        phase = "open" if direct > 0 else "close"
        for _ in range(1000):
            current = e.command[7]
            if abs(current - goal) < 1e-5:
                break
            delta = 0.0005
            if adaptive and direct < 0 and e.rigid_only:
                loads = e.grip_loads_n()
                if np.all(loads >= RIGID_CLOSE_N):
                    break
                if np.any(loads > 0):
                    delta = 0.00005
            elif (
                adaptive and direct < 0 and any(len(points) for points, _ in e.contacts)
            ):
                depth = e.depth_mm()
                if np.all(depth < e.grasp_depth) and all(len(p) for p, _ in e.contacts):
                    break
                delta = min(
                    0.00005, max(1e-6, np.min(abs(depth - e.grasp_depth)) / 1000)
                )
            q = current + direct * min(delta, abs(goal - current))
            for _ in range(round(SOURCE_DT / STEP_S)):
                e.step(np.r_[e.command[:7], q], phase)
        if e.recording:
            e.capture(phase)
        self._delay()

    def _fixture_target(self):
        e = self.env
        task = self.task
        if len(e.actors) == 1:
            return
        index = 2 if "PlainPrism" in task.actors else 1
        initial = list(task.actors.values())[index]
        frame = transform(e.actors[index])
        if task.name == "pull_out_key":
            e.slot_initial = frame
            task.target = e.obj.copy()
            task.target[:3, :3] = frame[:3, :3] @ pose([0, 0, 0], [0, 0, 0.1])[:3, :3]
            return
        if task.name == "insert_hole":
            # Only the sign of the target inclination depends on the slot yaw.
            shift = pose(frame[:3, 3] - initial[:3, 3])
        else:
            shift = frame @ np.linalg.inv(initial)
        task.target = shift @ task.target
        if task.approach is not None:
            task.approach = shift @ task.approach

    def prepare(self) -> None:
        """Perform pre_move and capture the policy handoff."""
        e = self.env
        task = self.task
        self._delay()
        if task.name in ("grasp_classify", "insert_HDMI"):
            self._grip(OPEN / 2)
        obj0 = next(iter(task.actors.values()))
        self._move(e.obj @ np.linalg.inv(obj0) @ task.grasp, "approach")
        if task.name not in ("lift_bottle", "lift_can"):
            self._grip(task.grip_m or 0.0, adaptive=task.grip_m is None)
        if task.name == "grasp_classify":
            self._move(pose([0, 0, 0.05]) @ e.tcp, "lift")
        if task.name == "insert_HDMI":
            self._move(pose([0, 0, 0.02]) @ e.tcp, "lift")
        self._fixture_target()
        e.initial_z = (np.linalg.inv(e.tcp) @ e.obj)[2, 3]
        if task.name == "insert_HDMI":
            self._place(task.approach, 0.02, 0.01, "transfer")
        elif task.name in ("insert_hole", "insert_tube"):
            self._move(pose([0, 0, 0.15]) @ e.tcp, "lift")
            pre, dis = (0.05, 0.01) if task.name == "insert_hole" else (0.1, 0.05)
            self._place(task.approach, pre, dis, "transfer")
            self._place(task.approach, dis, 0.002, "approach")
            if task.name == "insert_hole":
                e.initial_z = (np.linalg.inv(e.tcp) @ e.obj)[2, 3]
        e.steps = 0
        e.recording = True
        e.capture("ready")

    def _gravity_rotate(self, axis):
        e = self.env
        if e.rigid_only:
            # Negating load makes stronger contact lower the feedback signal,
            # matching how increasing compression lowers the optical depth.
            low, high = -RIGID_ROTATE_MAX_N, -RIGID_ROTATE_MIN_N
        else:
            low, high = e.depth_profile[2:]
        last = np.arccos(np.clip(axis @ e.obj[2, :3], -1, 1))
        for _ in range(200):
            theta = np.arccos(np.clip(axis @ e.obj[2, :3], -1, 1))
            if theta < 0.05 or theta > last:
                break
            signal = -e.grip_loads_n().max() if e.rigid_only else e.depth_mm().min()
            q = e.command[7]
            if abs(theta - last) < 0.05:
                if signal < high:
                    q += 0.0001
            elif signal > low:
                q -= 0.0001
            last = theta
            for _ in range(round(5 * SOURCE_DT / STEP_S)):
                e.step(np.r_[e.command[:7], np.clip(q, 0, OPEN)], "gravity_rotate")
        self._grip()

    def _upright(self):
        e = self.env
        bottle = self.task.name == "lift_bottle"
        self._grip()
        angle = np.deg2rad(75 if bottle else 70) / 4
        for _ in range(4):
            obj, tcp = e.obj, e.tcp
            goal = obj @ pose([0, 0, 0], [0, angle, 0]) @ np.linalg.inv(obj) @ tcp
            goal[:3, :3] = tcp[:3, :3]
            self._move(goal, "pivot", 0.5, False)
        if bottle:
            rel = np.linalg.inv(self.task.target) @ e.obj
            if not (rel[0, 3] > -0.01 and abs(rel[2, 0]) > 0.85):
                self._move(e.tcp @ pose([0, 0, 0], [0, np.pi / 6, 0]), "correct", 0.5)
                self._move(
                    pose([self.task.target[0, 3] - e.obj[0, 3] + 0.02, 0, 0]) @ e.tcp,
                    "wall",
                    0.5,
                )
        elif abs(e.obj[2, 0]) <= 0.95:
            self._gravity_rotate(np.array([-1, 0, 0]))
        self._grip(OPEN / 2 if bottle else OPEN)

    def _probe(self):
        e = self.env
        for _ in range(2):
            before = e.obj
            self._move(e.tcp @ pose([0, 0, 0.01]), "probe", 0.5, False)
            if np.linalg.norm(e.obj[:3, 3] - before[:3, 3]) < 0.01:
                break

    def _insert(self):
        e = self.env
        target = self.task.target
        if self.task.name == "insert_HDMI":
            self._place(target @ pose([0, 0, 0.0078]), 0.01, 0.002, "align", 0.5)
            for advance in (0.005, 0.002):
                self._move(e.tcp @ pose([0, 0, advance]), "insert", 0.5)
            return
        if self.task.name == "insert_hole":
            self._move(pose([0, 0, -0.03]) @ e.tcp, "probe", 0.2)
            rel = np.linalg.inv(target) @ e.obj
            pitch = Rotation.from_matrix(rel[:3, :3]).as_euler("xyz")[1]
            d = (np.linalg.inv(e.obj) @ e.tcp)[2, 3]
            self._move(
                pose([-d * np.sin(pitch), 0, d * (np.cos(pitch) - 1)]) @ e.tcp,
                "align",
                0.5,
            )
        else:
            self._probe()
            rel = np.linalg.inv(target) @ e.obj
            if not (
                np.max(abs(rel[:2, 3])) < 0.005
                and rel[2, 3] < -0.02
                and rel[2, 2] > 0.99
            ):
                self._place(target, rel[2, 3], rel[2, 3], "realign", 0.5, False)
                self._probe()
        self._move(pose(-0.04 * e.obj[:3, 2]) @ e.tcp, "insert", 0.2)

    def _rotate_hand(self, rpy, phase, scale=1.0, delay=True):
        # Pose.add_rotation("local") left-multiplies orientation at fixed EE origin.
        hand = self.env.tcp @ pose([0, 0, -self.env.hand_offset])
        hand[:3, :3] = pose([0, 0, 0], rpy)[:3, :3] @ hand[:3, :3]
        self._move(hand @ pose([0, 0, self.env.hand_offset]), phase, scale, delay)

    def run(self) -> bool:
        """Execute the upstream play_once sequence and score its final pose."""
        e = self.env
        task = self.task
        if task.name in ("lift_bottle", "lift_can"):
            self._upright()
        elif task.name == "grasp_classify":
            self._place(task.target, 0.04, 0, "classify", 0.5)
        elif task.name == "put_bottle_in_shelf":
            self._move(pose([0, 0, task.lift_m]) @ e.tcp, "lift")
            self._rotate_hand([0, task.tilt_rad, 0], "tilt")
            self._gravity_rotate(np.array([0, 0, 1]))
            self._place(task.target, 0.01, 0.005, "place", 0.3)
            self._grip(OPEN / 2)
        elif task.name == "pull_out_key":
            self._rotate_hand(
                [0, 0, task.turn + task.over_rotate], "rotate", 0.5, False
            )
            self._rotate_hand([0, 0, 0.05 - task.over_rotate], "backoff", 1.0, False)
            self._move(e.tcp @ pose([0, 0, -0.03]), "extract", 0.2)
        else:
            self._insert()
        self._delay(30 if task.name in ("lift_can", "lift_bottle") else 20)
        e.capture("end")
        success, failed = e.evaluate()
        return success and not failed
