"""Contact backend abstraction and built-in FEM+SAP, MPM+Legacy, and FEM+IPC backends."""

from . import base as _base
from .base import (
    BackendRegistry,
    BoundDiscretization,
    ContactBackend,
    GelEntityHandle,
    Pose3D,
    RigidRole,
    WorkspaceBounds,
    create_backend,
    quat_wxyz_to_matrix,
    register_backend,
)
from .fem_ipc import BOND_STRENGTH as IPC_BOND_STRENGTH
from .fem_ipc import CONTACT_DISTANCE_M as IPC_CONTACT_DISTANCE_M
from .fem_ipc import CONTACT_SOURCE as IPC_CONTACT_SOURCE
from .fem_ipc import (
    IPC_EPS_VELOCITY,
    IPC_PAD_ROTATION_STRENGTH,
    IPC_PAD_TRANSLATION_STRENGTH,
    FemIpcBackend,
    FemIpcConfig,
    GenTacIPCCoupler,
    benchmark_backend,
    require_ipc,
)
from .fem_sap import FemSapBackend, FemSapConfig
from .mpm_legacy import BOND_STIFFNESS_N_M as MPM_BOND_STIFFNESS_N_M
from .mpm_legacy import (
    ContactRecorder,
    MaterialSurface,
    MpmLegacyBackend,
    MpmLegacyConfig,
    bind_gel,
    install_contact_recorder,
    mpm_options,
    mpm_substeps,
)

BACKENDS: tuple[str, ...] = _base.BACKENDS

__all__ = [
    "BACKENDS",
    "IPC_BOND_STRENGTH",
    "IPC_CONTACT_DISTANCE_M",
    "IPC_CONTACT_SOURCE",
    "IPC_EPS_VELOCITY",
    "IPC_PAD_ROTATION_STRENGTH",
    "IPC_PAD_TRANSLATION_STRENGTH",
    "MPM_BOND_STIFFNESS_N_M",
    "BackendRegistry",
    "BoundDiscretization",
    "ContactBackend",
    "ContactRecorder",
    "FemIpcBackend",
    "FemIpcConfig",
    "FemSapBackend",
    "FemSapConfig",
    "GelEntityHandle",
    "GenTacIPCCoupler",
    "MaterialSurface",
    "MpmLegacyBackend",
    "MpmLegacyConfig",
    "Pose3D",
    "RigidRole",
    "WorkspaceBounds",
    "benchmark_backend",
    "bind_gel",
    "create_backend",
    "install_contact_recorder",
    "mpm_options",
    "mpm_substeps",
    "quat_wxyz_to_matrix",
    "register_backend",
    "require_ipc",
]
