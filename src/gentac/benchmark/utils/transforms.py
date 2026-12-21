"""Pose and geometry helpers kept compatible with UniVTac's bench API."""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.spatial.transform import Rotation


class Pose:
    """Position and scalar-first quaternion used by UniVTac bench tasks."""

    def __init__(self, p=(0, 0, 0), q=(1, 0, 0, 0)):
        self.p = np.asarray(p, dtype=float).copy()
        self.q = _normalise(q)

    @classmethod
    def from_matrix(cls, mat: np.ndarray) -> Pose:
        return cls(mat[:3, 3], _quat_from_matrix(mat[:3, :3]))

    @classmethod
    def from_list(cls, values) -> Pose:
        values = np.asarray(values, dtype=float).reshape(-1)
        if len(values) not in (3, 7):
            raise ValueError("Pose list must have length 3 or 7")
        return cls(values[:3], values[3:7] if len(values) == 7 else (1, 0, 0, 0))

    @property
    def R(self) -> np.ndarray:
        return _matrix(self.q)

    @property
    def euler(self) -> np.ndarray:
        return Rotation.from_matrix(self.R).as_euler("xyz")

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, Pose)
            and np.allclose(self.p, other.p)
            and np.allclose(self.q, other.q)
        )

    def __getitem__(self, key):
        return np.r_[self.p, self.q][key]

    def __setitem__(self, key, value):
        data = np.r_[self.p, self.q]
        data[key] = value
        self.p, self.q = data[:3], _normalise(data[3:])

    def __str__(self):
        return f"Pose(p={self.p}, q={self.q})"

    def __add__(self, other):
        other = other if isinstance(other, Pose) else Pose.from_list(other)
        return Pose(self.p + other.p, _quat_multiply(self.q, other.q))

    def tolist(self):
        return self.p.tolist() + self.q.tolist()

    def totensor(self, dtype=None, device="cpu"):
        import torch

        return torch.tensor(self.tolist(), dtype=dtype or torch.float32, device=device)

    def to_transformation_matrix(self) -> np.ndarray:
        mat = np.eye(4)
        mat[:3, :3], mat[:3, 3] = self.R, self.p
        return mat

    def clone(self) -> Pose:
        return Pose(self.p, self.q)

    @staticmethod
    def create_noise(vec=(0, 0, 0), euler=(0, 0, 0), rng=None) -> Pose:
        rng = rng or np.random

        def sample(values):
            return [
                rng.uniform(*v)
                if isinstance(v, (list, tuple, np.ndarray))
                else rng.uniform(-v, v)
                for v in values
            ]

        return Pose(sample(vec), _quat_from_euler(sample(euler)))

    def add_bias(
        self, vec, coord: Literal["world", "local"] | Pose = "local", clone=True
    ):
        offset = np.asarray(vec, dtype=float).reshape(3)
        if isinstance(coord, Pose):
            offset = coord.R @ offset
        elif coord == "local":
            offset = self.R @ offset
        result = self if not clone else self.clone()
        result.p += offset
        return result

    def add_rotation(
        self, euler, coord: Literal["world", "local"] | Pose = "local", clone=True
    ):
        delta = _quat_from_euler(euler)
        if isinstance(coord, Pose):
            rebased = self.rebase(to_coord=coord)
            rotated = Pose(
                _matrix(delta) @ rebased.p, _quat_multiply(delta, rebased.q)
            ).rebase(from_coord=coord)
        elif coord == "local":
            rotated = Pose(self.p, _quat_multiply(delta, self.q))
        else:
            rotated = Pose(_matrix(delta) @ self.p, _quat_multiply(delta, self.q))
        if clone:
            return rotated
        self.p, self.q = rotated.p, rotated.q
        return self

    def add_offset(
        self, other: Pose, coord: Literal["world", "local"] = "local", clone=True
    ):
        shift = self.R @ other.p if coord == "local" else other.p
        result = self if not clone else self.clone()
        result.p = result.p + shift
        result.q = _quat_multiply(other.q, result.q)
        return result

    def inv(self) -> Pose:
        return Pose.from_matrix(np.linalg.inv(self.to_transformation_matrix()))

    def rebase(
        self,
        to_coord: Literal["world"] | Pose = "world",
        from_coord: Literal["world"] | Pose = "world",
        clone=True,
    ):
        world = (
            from_coord.to_transformation_matrix() @ self.to_transformation_matrix()
            if isinstance(from_coord, Pose)
            else self.to_transformation_matrix()
        )
        target = (
            np.linalg.inv(to_coord.to_transformation_matrix()) @ world
            if isinstance(to_coord, Pose)
            else world
        )
        if clone:
            return Pose.from_matrix(target)
        self.p, self.q = target[:3, 3].copy(), _quat_from_matrix(target[:3, :3])
        return self


def _normalise(q):
    q = np.asarray(q, dtype=float).reshape(4)
    n = np.linalg.norm(q)
    return q / n if n > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0])


def _matrix(q):
    q = _normalise(q)
    return Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()


def _quat_from_matrix(mat):
    xyzw = Rotation.from_matrix(mat).as_quat()
    return xyzw[[3, 0, 1, 2]]


def _quat_from_euler(euler):
    xyzw = Rotation.from_euler("xyz", euler).as_quat()
    return xyzw[[3, 0, 1, 2]]


def _quat_multiply(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return _normalise(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ]
    )


def get_align_matrix(v1, v2):
    a, b = np.asarray(v1, float), np.asarray(v2, float)
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    cross = np.cross(a, b)
    if np.linalg.norm(cross) < 1e-6:
        # Upstream leaves parallel and antiparallel axes unchanged.
        return np.eye(3)
    return Rotation.from_rotvec(
        cross / np.linalg.norm(cross) * np.arccos(np.clip(a @ b, -1, 1))
    ).as_matrix()


def get_product_vector(v1, v2):
    v1, v2 = np.asarray(v1, float), np.asarray(v2, float)
    return np.cross(v1, v2)


def get_place_pose(
    actor_pose,
    target_pose,
    constrain="free",
    align_axis=None,
    actor_axis=(1, 0, 0),
    actor_axis_type="actor",
):
    source, target = (
        actor_pose.to_transformation_matrix(),
        target_pose.to_transformation_matrix(),
    )
    source[:3, 3] = target[:3, 3]
    align = get_align_matrix(source[:3, 2], target[:3, 2])
    source[:3, :3] = align @ source[:3, :3]
    if constrain == "align":
        axes = (
            target[:3, :3][:, 0:1]
            if align_axis is None
            else np.asarray(align_axis, float).reshape(-1, 3).T
        )
        axes = axes / np.linalg.norm(axes, axis=0)
        axis = (
            source[:3, :3] @ np.asarray(actor_axis).reshape(3)
            if actor_axis_type == "actor"
            else np.asarray(actor_axis)
        )
        desired = axes[:, np.argmax(axis.reshape(3) @ axes)]
        a = axis - target[:3, 2] * (target[:3, 2] @ axis)
        b = desired - target[:3, 2] * (target[:3, 2] @ desired)
        source[:3, :3] = get_align_matrix(a, b) @ source[:3, :3]
    return Pose.from_matrix(source)


def construct_grasp_pose(p, grasp_from, camera_up) -> Pose:
    """Construct UniVTAC's grasp frame with camera up along local X."""
    z = -np.asarray(grasp_from) / np.linalg.norm(grasp_from)
    x = np.asarray(camera_up) / np.linalg.norm(camera_up)
    return Pose(p, _quat_from_matrix(np.stack([x, np.cross(z, x), z], axis=1)))
