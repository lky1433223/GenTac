"""UniVTAC pre_move and play_once sequences expressed as Genesis TCP goals."""

import numpy as np
from scipy.spatial.transform import Rotation

from ..bench import STEP_S
from .environment import Environment, transform
from .planning import SOURCE_DT, pose

APPROACH_M = {
    "lift_can": 0.1,
    "lift_bottle": 0.5,
    "put_bottle_in_shelf": 0.0,
    "grasp_classify": 0.04,
    "insert_hole": 0.0,
    "insert_tube": 0.0,
    "insert_HDMI": 0.1,
    "pull_out_key": 0.08,
}
HOLD_Z = (1, 1, 1, 1, 1, 0)
HOLD_POSITION = (0, 0, 0, 1, 1, 1)
OPEN = 0.039


def _align(source, target):
    # UniVTAC get_align_matrix leaves parallel and antiparallel axes alone.
    source = source / np.linalg.norm(source)
    target = target / np.linalg.norm(target)
    axis = np.cross(source, target)
    norm = np.linalg.norm(axis)
    if norm < 1e-6:
        return np.eye(3)
    angle = np.arccos(np.clip(source @ target, -1, 1))
    return Rotation.from_rotvec(axis * (angle / norm)).as_matrix()


def _place_rotation(obj, target):
    # get_place_pose first aligns Z, then the projected X axis in the target plane.
    z = target[:3, 2]
    rotate = _align(obj[:3, 2], z)
    x = rotate @ obj[:3, 0]
    return _align(x - (x @ z) * z, target[:3, 0]) @ rotate


class Expert:
    """Run the seeded task with the same preparation and policy boundary as UniVTAC."""

    def __init__(self, env: Environment, seed: int) -> None:
        self.env = env
        self.task = env.task
        self.seed = seed
        self.ticks = 0

    def _advance(self, ticks, phase, action=None, velocity=None):
        # Round the cumulative 120 Hz clock, not each tick independently.
        e = self.env
        previous = round(self.ticks * SOURCE_DT / STEP_S)
        self.ticks += ticks
        if action is not None:
            e.set_expert_target(action, velocity, phase)
        for _ in range(round(self.ticks * SOURCE_DT / STEP_S) - previous):
            e.advance(phase)

    def _delay(self, ticks=10, phase="settle"):
        self._advance(ticks, phase)

    def _move(self, target, phase, scale=1.0, delay=True, *, pre_dis=None, hold=None):
        e = self.env
        path, velocities = e.planner.path(
            e.qpos, e.tcp, target, scale=scale, pre_dis=pre_dis, hold=hold
        )
        for q, velocity in zip(path, velocities, strict=True):
            self._advance(1, phase, np.r_[q, e.command[7]], np.r_[velocity, 0.0])
        if e.recording:
            e.capture(phase)
        if delay:
            self._delay()

    def _place(self, target, pre, dis, phase, scale=1.0, delay=True, *, hold=None):
        # Atom.place_actor issues one action. Only dis shifts the final pose.
        e = self.env
        obj, tcp = e.obj, e.tcp
        hand = tcp @ pose([0, 0, -e.hand_offset])
        rotate = _place_rotation(obj, target)
        goal = pose(target[:3, 3] + rotate @ (tcp[:3, 3] - obj[:3, 3]))
        goal[:3, :3] = rotate @ tcp[:3, :3]
        direction = rotate @ (hand[:3, 3] - obj[:3, 3])
        direction /= np.linalg.norm(direction)
        self._move(
            pose(direction * dis) @ goal,
            phase,
            scale,
            delay,
            pre_dis=pre - dis,
            hold=hold,
        )

    def _finger_target(self, q, phase, velocity=0.0, ticks=1):
        e = self.env
        self._advance(
            ticks, phase, np.r_[e.command[:7], q], np.r_[np.zeros(7), velocity]
        )

    def _grip(self, goal=0.0, *, opening=False):
        e = self.env
        phase = "open" if opening else "close"
        start = e.qpos[7]
        if self.task.name == "grasp_classify":
            # Robot.plan_gripper uses an inclusive linspace, even for half-open.
            count = int(np.ceil(abs(goal - start) / 0.0005))
            for q in np.linspace(start, goal, count):
                self._finger_target(
                    q, phase, np.clip((q - start) / SOURCE_DT, -0.0001, 0.0001)
                )
        else:
            last = start
            increasing = start < goal
            for _ in range(1000):
                current = e.qpos[7]
                delta = 0.0005
                if not opening and not increasing:
                    delta = e.feedback.close_step_m()
                    if delta is None:
                        break
                if np.allclose(current, goal, atol=1e-5):
                    break
                q = (
                    goal
                    if abs(current - goal) < delta
                    else current + (delta if increasing else -delta)
                )
                last = current
                self._finger_target(q, phase, (q - current) / SOURCE_DT)
            # adaptive_set_gripper yields the previous measured position once more.
            self._finger_target(last, phase)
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
            task.target[:3, :3] = pose([0, 0, 0], [0, 0, 0.1])[:3, :3] @ frame[:3, :3]
            return
        if task.name == "insert_tube":
            noise = np.linalg.inv(task.target) @ task.approach
            task.target = frame @ pose([-0.008, 0, 0.077])
            task.target[:3, :3] = (
                pose([0, 0, 0], [0, -np.pi / 6, 0])[:3, :3] @ frame[:3, :3]
            )
            task.approach = task.target @ noise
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
        # BaseTask.reset after _reset_actors, then each task's pre_move.
        self._delay(20, "reset")
        self._delay(5, "reset")
        self._delay()
        if task.name == "lift_can":
            self._grip(OPEN, opening=True)
        elif task.name in ("grasp_classify", "insert_HDMI"):
            self._grip(OPEN / 2, opening=True)
        e.grasp_world = task.grasp_at(e.obj)
        self._move(e.grasp_world, "approach", pre_dis=APPROACH_M[task.name])
        if task.name == "put_bottle_in_shelf":
            self._fixture_target()
        if task.name not in ("lift_bottle", "lift_can"):
            self._grip(task.grip_m or 0.0)
        if task.name == "grasp_classify":
            self._move(pose([0, 0, 0.05]) @ e.tcp, "lift")
        if task.name == "insert_HDMI":
            self._move(pose([0, 0, 0.02]) @ e.tcp, "lift")
        if task.name != "put_bottle_in_shelf":
            self._fixture_target()
        e.initial_z = (np.linalg.inv(e.tcp) @ e.obj)[2, 3]
        if task.name == "insert_HDMI":
            self._place(task.approach, 0.02, 0.01, "transfer")
        elif task.name in ("insert_hole", "insert_tube"):
            self._move(pose([0, 0, 0.15]) @ e.tcp, "lift", hold=HOLD_Z)
            pre, dis = (0.05, 0.01) if task.name == "insert_hole" else (0.1, 0.05)
            self._place(task.approach, pre, dis, "transfer")
            self._place(task.approach, dis, 0.002, "approach", hold=HOLD_Z)
            if task.name == "insert_hole":
                e.initial_z = (np.linalg.inv(e.tcp) @ e.obj)[2, 3]
        e.steps = 0
        e.recording = True
        e.capture("ready")

    def _gravity_rotate(self, axis):
        e = self.env
        last = np.arccos(np.clip(axis @ e.obj[2, :3], -1, 1))
        for _ in range(200):
            theta = np.arccos(np.clip(axis @ e.obj[2, :3], -1, 1))
            if theta < 0.05 or theta > last:
                break
            loosen, tighten = e.feedback.rotation_limits()
            q = e.qpos[7]
            if abs(theta - last) < 0.05:
                if loosen:
                    q += 0.0001
            elif tighten:
                q -= 0.0001
            last = theta
            self._finger_target(q, "gravity_rotate", ticks=5)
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
        self._grip(OPEN / 2 if bottle else OPEN, opening=True)

    def _probe(self):
        e = self.env
        for _ in range(2):
            before = e.obj
            self._move(e.tcp @ pose([0, 0, 0.01]), "probe", delay=False)
            if np.linalg.norm(e.obj[:3, 3] - before[:3, 3]) < 0.01:
                break

    def _insert(self):
        e = self.env
        target = self.task.target
        if self.task.name == "insert_HDMI":
            self._place(target @ pose([0, 0, 0.0078]), 0.01, 0.002, "align", 0.5)
            for advance in (0.005, 0.002):
                self._move(e.tcp @ pose([0, 0, advance]), "insert", 0.5, hold=HOLD_Z)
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
        self._move(
            pose(-0.04 * e.obj[:3, 2]) @ e.tcp,
            "insert",
            0.5 if self.task.name == "insert_hole" else 0.2,
        )

    def _rotate_hand(self, rpy, phase, scale=1.0, delay=True, *, hold):
        # Pose.add_rotation("local") left-multiplies orientation at fixed EE origin.
        hand = self.env.tcp @ pose([0, 0, -self.env.hand_offset])
        hand[:3, :3] = pose([0, 0, 0], rpy)[:3, :3] @ hand[:3, :3]
        self._move(
            hand @ pose([0, 0, self.env.hand_offset]), phase, scale, delay, hold=hold
        )

    def run(self) -> bool:
        """Execute the upstream play_once sequence and score its final pose."""
        e = self.env
        task = self.task
        if task.name in ("lift_bottle", "lift_can"):
            self._upright()
        elif task.name == "grasp_classify":
            self._place(task.target, 0.04, 0, "classify", 0.5)
        elif task.name == "put_bottle_in_shelf":
            self._move(
                pose([0, 0, task.lift_m]) @ e.tcp, "lift", hold=(1, 1, 1, 0, 1, 0)
            )
            self._rotate_hand([0, task.tilt_rad, 0], "tilt", hold=(0, 0, 0, 0, 1, 0))
            self._gravity_rotate(np.array([0, 0, 1]))
            self._place(task.target, 0.01, 0.005, "place", 0.3)
            self._grip(OPEN / 2, opening=True)
        elif task.name == "pull_out_key":
            self._rotate_hand(
                [0, 0, task.turn + task.over_rotate],
                "rotate",
                0.5,
                False,
                hold=HOLD_POSITION,
            )
            self._rotate_hand(
                [0, 0, 0.05 - task.over_rotate],
                "backoff",
                1.0,
                False,
                hold=HOLD_POSITION,
            )
            self._move(e.tcp @ pose([0, 0, -0.03]), "extract", 0.2)
        else:
            self._insert()
        # Only HDMI records the final settling interval in _play_once.
        if task.name != "insert_HDMI":
            e.capture("end")
            e.recording = False
        self._delay(30 if task.name in ("lift_can", "lift_bottle") else 20)
        if e.recording:
            e.capture("end")
        success, failed = e.evaluate()
        return success and not failed
