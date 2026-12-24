"""Extract gel surfaces and bind material points to their rest geometry."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


def contact_face_mask(rest: NDArray, faces: NDArray) -> NDArray:
    """Select outward upper faces, excluding the base and vertical side walls."""
    triangles = rest[faces]
    normals = np.cross(
        triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    )
    return normals[:, 2] > 1e-5 * np.linalg.norm(normals, axis=1)


def bind_markers(
    rest: NDArray[np.floating],
    tets: NDArray[np.integer],
    marker_xyz: NDArray[np.floating],
) -> tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.float64]]:
    """Return outward surface triangles and the support and weights of each top marker.

    All indices refer to `rest` and marker rows retain the input order. Evaluate
    the same weights on deformed vertices to follow the material points.
    """
    rest = np.asarray(rest, dtype=np.float64)
    tets = np.asarray(tets)
    marker_xyz = np.asarray(marker_xyz, dtype=np.float64)
    if rest.ndim != 2 or rest.shape[1] != 3 or not np.isfinite(rest).all():
        raise ValueError("Rest vertices must be a finite (N, 3) array")
    if (
        tets.ndim != 2
        or tets.shape[1] != 4
        or not tets.size
        or tets.dtype.kind not in "iu"
        or np.any((tets < 0) | (tets >= len(rest)))
    ):
        raise ValueError("Tetrahedra must be a nonempty (M, 4) array of vertex indices")
    # Faces are ordered by the index of the opposite vertex in each tetrahedron.
    faces = tets[:, [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]]].reshape(-1, 3)
    _, first, counts = np.unique(
        np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True
    )
    if np.any(counts > 2):
        raise ValueError("Tetrahedral faces must have at most two incident tetrahedra")
    boundary = first[counts == 1]
    surface = faces[boundary].astype(np.intp)
    triangles = rest[surface]
    first_edge = triangles[:, 1] - triangles[:, 0]
    second_edge = triangles[:, 2] - triangles[:, 0]
    normals = np.cross(first_edge, second_edge)
    opposite = rest[tets.ravel()[boundary]] - triangles[:, 0]
    orientation = np.einsum("ij,ij->i", normals, opposite)
    if np.any(orientation == 0):
        raise ValueError("Degenerate tetrahedron incident to gel surface")
    inward = orientation > 0
    surface[inward] = surface[inward][:, [0, 2, 1]]

    return surface, *bind_surface_markers(rest, surface, marker_xyz)


def bind_surface_markers(
    rest: NDArray, faces: NDArray, marker_xyz: NDArray
) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
    """Bind local material points to outward triangles on a rest height field."""
    rest = np.asarray(rest, dtype=np.float64)
    surface = np.asarray(faces)
    marker_xyz = np.asarray(marker_xyz, dtype=np.float64)
    if rest.ndim != 2 or rest.shape[1] != 3 or not np.isfinite(rest).all():
        raise ValueError("Rest vertices must be a finite (N, 3) array")
    if (
        surface.ndim != 2
        or surface.shape[1] != 3
        or surface.dtype.kind not in "iu"
        or np.any((surface < 0) | (surface >= len(rest)))
    ):
        raise ValueError("Surface must contain valid triangles")
    if (
        marker_xyz.ndim != 2
        or marker_xyz.shape[1] != 3
        or not np.isfinite(marker_xyz).all()
    ):
        raise ValueError("Marker positions must be a finite (K, 3) array")

    marker_faces = np.empty((len(marker_xyz), 3), dtype=np.intp)
    weights = np.empty((len(marker_xyz), 3), dtype=np.float64)
    if not len(marker_xyz):
        return marker_faces, weights

    top_faces = surface[contact_face_mask(rest, surface)]
    if not len(top_faces):
        raise ValueError("Gel mesh has no upper contact surface for marker binding")
    plane_tol = np.ptp(rest, axis=0).max() * 1e-6

    # Scan top triangles once per marker at initialization. Use a
    # spatial index if dense marker layouts make this scan expensive.
    xy = rest[top_faces, :2]
    edges = (xy[:, 1:] - xy[:, :1]).transpose(0, 2, 1)
    inverse = np.linalg.inv(edges)
    for index, point in enumerate(marker_xyz):
        vw = np.einsum("fij,fj->fi", inverse, point[:2] - xy[:, 0])
        barycentric = np.column_stack((1 - vw.sum(axis=1), vw))
        candidates = np.flatnonzero(np.all(barycentric >= -1e-8, axis=1))
        if not len(candidates):
            raise ValueError(f"Marker {index} is outside the gel's rest top surface")
        face = candidates[0]
        z = barycentric[face] @ rest[top_faces[face], 2]
        if abs(z - point[2]) > plane_tol:
            raise ValueError(f"Marker {index} must lie on the rest contact surface")
        marker_faces[index] = top_faces[face]
        weights[index] = barycentric[face]

    return marker_faces, weights


@dataclass(frozen=True)
class MarkerBinding:
    """Barycentric binding of nominal surface markers to a rest gel mesh."""

    faces: NDArray[np.intp]
    weights: NDArray[np.float64]
    rest_xyz: NDArray[np.float64]

    @classmethod
    def from_surface(
        cls,
        rest: NDArray[np.floating],
        faces: NDArray[np.integer],
        marker_xyz: NDArray[np.floating],
    ) -> MarkerBinding:
        """Bind markers to outward triangles of a rest surface mesh."""
        rest_arr = np.asarray(rest, dtype=np.float64)
        marker_faces, weights = bind_surface_markers(rest_arr, faces, marker_xyz)
        rest_bound = np.einsum("kvi,kv->ki", rest_arr[marker_faces], weights)
        return cls(faces=marker_faces, weights=weights, rest_xyz=rest_bound)

    @classmethod
    def from_tets(
        cls,
        rest: NDArray[np.floating],
        tets: NDArray[np.integer],
        marker_xyz: NDArray[np.floating],
    ) -> tuple[NDArray[np.intp], MarkerBinding]:
        """Extract outward surface faces from tetrahedra and bind markers to them."""
        rest_arr = np.asarray(rest, dtype=np.float64)
        surface, marker_faces, weights = bind_markers(rest_arr, tets, marker_xyz)
        rest_bound = np.einsum("kvi,kv->ki", rest_arr[marker_faces], weights)
        return surface, cls(faces=marker_faces, weights=weights, rest_xyz=rest_bound)

    @property
    def count(self) -> int:
        """Return the number of bound markers."""
        return len(self.faces)

    @property
    def ids(self) -> NDArray[np.intp]:
        """Return stable 0-based marker identifiers."""
        return np.arange(len(self.faces), dtype=np.intp)

    def sample(
        self, positions: NDArray[np.floating]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Evaluate marker 3D positions and displacements for one frame or a trajectory.

        Accepts vertex coordinates of shape ``(N, 3)`` or ``(F, N, 3)`` and
        returns ``(marker_xyz_m, marker_disp_m)`` with shapes ``(K, 3)`` or
        ``(F, K, 3)``.
        """
        pts = np.asarray(positions, dtype=np.float64)
        if pts.ndim == 2:
            xyz = np.einsum("kvi,kv->ki", pts[self.faces], self.weights)
        elif pts.ndim == 3:
            xyz = np.einsum("fkvi,kv->fki", pts[:, self.faces], self.weights)
        else:
            raise ValueError("Vertex positions must have shape (N, 3) or (F, N, 3)")
        return xyz, xyz - self.rest_xyz
