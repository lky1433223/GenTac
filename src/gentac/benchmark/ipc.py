"""IPC contact and moving gel attachments for the UniVTAC benchmark."""

from functools import partial

import genesis as gs
import numpy as np
from genesis.engine.couplers import IPCCoupler
from genesis.engine.entities.rigid_entity.rigid_entity import compute_forward_kinematics

from .. import grasp

CONTACT_DISTANCE_M = 0.0002
BOND_STRENGTH = 100.0
CONTACT_SOURCE = "libuipc normal and friction energy gradients on deformed vertices"


def benchmark_backend(sensor: str, contact: str) -> str:
    """Resolve the contact selector to its saved backend identifier."""
    if contact == "ipc":
        return "genesis-rigid-ipc" if sensor == "rigid" else "genesis-fem-ipc"
    if contact != "default":
        raise ValueError("Choose default or ipc contact")
    return "genesis-rigid" if sensor == "rigid" else "genesis-fem-sap"


def require_ipc(device: str) -> None:
    """Validate IPC's optional runtime before opening a scene or output."""
    import torch

    if device != "cuda":
        raise ValueError("UniVTAC IPC requires --device cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("UniVTAC IPC requires a visible NVIDIA CUDA device")
    try:
        from uipc.core import ContactSystemFeature  # noqa: F401
    except ImportError as error:
        raise RuntimeError(
            "UniVTAC IPC requires pyuipc with ContactSystemFeature; install pyuipc."
        ) from error


def _animate_bond(link, offset, indices, local, info):
    import uipc

    vertices = info.geo_slots()[0].geometry().vertices()
    position, rotation = grasp._sensor_pose(link, offset)
    targets = uipc.view(vertices.find(uipc.builtin.aim_position)).reshape(-1, 3)
    targets[indices] = local @ rotation.T + position


class BenchmarkIPC(IPCCoupler):
    """Add moving basal constraints and read IPC's vertex contact gradients."""

    def __init__(self, scene: gs.Scene, robot, home: np.ndarray, primary) -> None:
        super().__init__(scene.sim, scene.sim.coupler.options)
        self.robot = robot
        self.home = home
        self.primary = primary
        self.bonds = {}
        self.pad_slots = []
        self.contacts = []
        self.primary_pad_forces = np.zeros((2, 3))
        self.ready = False

    def attach_gel(self, gel, link, offset, pose) -> None:
        """Register one gel and its initial bond frame before scene build."""
        self.bonds[gel] = (link, offset, pose)

    def _add_rigid_geoms_to_ipc(self, links_pos, links_quat):
        # IPC normally seeds its ABD poses at Genesis's neutral configuration.
        # Seed the coupled fingers at the open benchmark HOME configuration.
        if not self.bonds:
            entities = self.rigid_solver.entities
            qpos = np.concatenate(
                [
                    self.home if entity is self.robot else entity.init_qpos
                    for entity in entities
                ]
            )
            links_pos, links_quat, *_ = compute_forward_kinematics(
                entities, n_envs=1, qpos=qpos[None]
            )
        super()._add_rigid_geoms_to_ipc(links_pos, links_quat)
        if not self.bonds:
            self.pad_slots = [
                self._abd_slots_by_link[self.robot.get_link(name)][0]
                for name in grasp._FINGERS
            ]

    def _add_fem_entities_to_ipc(self):
        import uipc
        from uipc.backend import SceneVisitor
        from uipc.constitution import SoftPositionConstraint

        super()._add_fem_entities_to_ipc()
        constraint = SoftPositionConstraint()
        self._ipc_constitution_tabular.insert(constraint)
        slots = {slot.id(): slot for slot in SceneVisitor(self._ipc_scene).geometries()}
        for index, gel in enumerate(self.fem_solver.entities):
            link, offset, (position, rotation) = self.bonds[gel]
            (obj,) = self._ipc_objects.find(f"fem_{index}_0")
            slot = slots[int(obj.geometries().ids()[0])]
            mesh = slot.geometry()
            local = (mesh.positions().view().reshape(-1, 3) - position) @ rotation
            indices = np.flatnonzero(np.isclose(local[:, 2], 0, atol=1e-8))
            if not len(indices):
                raise RuntimeError("The IPC gel has no vertices on its bonded face")
            constraint.apply_to(mesh, BOND_STRENGTH)
            attributes = mesh.vertices()
            uipc.view(attributes.find(uipc.builtin.is_constrained)).reshape(-1)[
                indices
            ] = 1
            self._ipc_animator.insert(
                obj, partial(_animate_bond, link, offset, indices, local[indices])
            )
            self.pad_slots.append(slot)

    def _finalize_ipc(self):
        import uipc
        from uipc.core import ContactSystemFeature

        super()._finalize_ipc()
        self.contact_feature = self._ipc_world.features().find(ContactSystemFeature)
        if not self._ipc_world.is_valid() or self.contact_feature is None:
            raise RuntimeError(
                "IPC world failed initialization or has no contact gradient feature"
            )
        self.contact_types = self.contact_feature.contact_primitive_types()
        if not self.bonds:
            mesh = self._abd_slots_by_link[self.primary.base_link][0].geometry()
            self.primary_vertex_start = int(
                mesh.meta().find(uipc.builtin.global_vertex_offset).view().item()
            )
            self.primary_vertex_end = self.primary_vertex_start + len(
                mesh.positions().view()
            )

    def couple(self, f: int) -> None:
        """Wait for the benchmark home pose before advancing the IPC world."""
        # Scene.build() takes a compilation step with Genesis joints at neutral.
        # The IPC pads and gel attachments are already positioned at HOME.
        if self.ready:
            super().couple(f)

    def reset(self, envs_idx=None) -> None:
        """Recover frame zero and clear the previous episode's loads."""
        super().reset(envs_idx)
        self.contacts.clear()
        self.primary_pad_forces.fill(0.0)

    def _apply_abd_coupling_forces(self):
        self.contacts = self._sample_contacts()
        if self.bonds:
            return
        # IPC-only actors already receive their contact forces in the IPC solve.
        # Transfer only the resolved pad loads to the Genesis articulation.
        for name, (points, forces) in zip(grasp._FINGERS, self.contacts, strict=True):
            if len(points):
                link = self.robot.get_link(name)
                arm = points - grasp._numpy(link.get_pos())
                self.robot.apply_links_external_wrench(
                    force=forces.sum(axis=0)[None],
                    torque=np.cross(arm, forces).sum(axis=0)[None],
                    links_idx_local=[link.idx_local],
                )

    def _sample_contacts(self) -> list[tuple[np.ndarray, np.ndarray]]:
        import uipc

        if not self._ipc_world.is_valid():
            raise RuntimeError("IPC contact solve failed")
        self.primary_pad_forces.fill(0.0)
        pads = []
        for slot in self.pad_slots:
            mesh = slot.geometry()
            offset = int(
                mesh.meta().find(uipc.builtin.global_vertex_offset).view().item()
            )
            (world,) = uipc.geometry.apply_transform(mesh)
            positions = world.positions().view().reshape(-1, 3).copy()
            pads.append((offset, positions, np.zeros_like(positions)))
        gradient = uipc.geometry.Geometry()
        for contact_type in self.contact_types:
            self.contact_feature.contact_gradient(contact_type, gradient)
            attributes = gradient.instances()
            indices = attributes.find("i").view().reshape(-1)
            values = attributes.find("grad").view().reshape(-1, 3)
            # Simplex exporters preserve each primitive's contiguous vertex rows.
            # Only object-pad pairs contribute to the expert's rigid grip feedback.
            primary_pair = None
            if not self.bonds and not contact_type.startswith("PH"):
                arity = {"PT": 4, "EE": 4, "PE": 3, "PP": 2}[contact_type[:2]]
                primary_vertex = (indices >= self.primary_vertex_start) & (
                    indices < self.primary_vertex_end
                )
                primary_pair = np.repeat(
                    primary_vertex.reshape(-1, arity).any(1), arity
                )
            for side, (offset, positions, forces) in enumerate(pads):
                selected = (indices >= offset) & (indices < offset + len(positions))
                np.add.at(forces, indices[selected] - offset, values[selected])
                if primary_pair is not None:
                    self.primary_pad_forces[side] -= (
                        values[selected & primary_pair].sum(axis=0)
                        / self.sim.substep_dt**2
                    )
        result = []
        for _, positions, gradients in pads:
            active = np.any(gradients != 0, axis=1)
            result.append(
                (positions[active], gradients[active] / -(self.sim.substep_dt**2))
            )
        return result
