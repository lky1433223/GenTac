"""Procedural gel and tapered housing mesh generators."""

from __future__ import annotations

import numpy as np
import trimesh
from numpy.typing import NDArray

from .spec import ContactPatch, GelSpec


def _split_surface(mesh: trimesh.Trimesh, selected: NDArray) -> trimesh.Trimesh:
    # Index each midpoint once. Neighbors split only the edges they share
    # with the refined patch, so the shell stays closed for tetrahedralization.
    edges = mesh.edges_unique_inverse.reshape(-1, 3)
    split = np.unique(edges[selected])
    mids = np.full(len(mesh.edges_unique), -1, dtype=int)
    mids[split] = len(mesh.vertices) + np.arange(len(split))
    vertices = np.vstack(
        (mesh.vertices, mesh.vertices[mesh.edges_unique[split]].mean(1))
    )
    midpoint = mids[edges]
    count = (midpoint >= 0).sum(axis=1)
    faces = [mesh.faces[count == 0]]
    for n in (1, 2, 3):
        mask = count == n
        if not mask.any():
            continue
        m = midpoint[mask]
        # Rotate the winding so AB is split for one cut, AB and BC for two.
        start = m.argmax(1) if n == 1 else (m.argmin(1) + 1) % 3
        order = (start[:, None] + np.arange(3)) % 3
        a, b, c = np.take_along_axis(mesh.faces[mask], order, axis=1).T
        ab, bc, ca = np.take_along_axis(m, order, axis=1).T
        if n == 1:
            parts = [(a, ab, c), (ab, b, c)]
        elif n == 2:
            parts = [(a, ab, c), (ab, bc, c), (ab, b, bc)]
        else:
            parts = [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]
        faces.extend(np.column_stack(part) for part in parts)
    return trimesh.Trimesh(vertices, np.vstack(faces), process=False)


def make_gel_mesh(spec: GelSpec, patch: ContactPatch | None = None) -> trimesh.Trimesh:
    """Create a closed gel volume with refined contact and bonded faces for tetrahedralization."""
    width, length, _ = spec.size_m
    n = spec.surface_grid
    if n < 2 or not np.isfinite(spec.size_m).all() or min(spec.size_m) <= 0:
        raise ValueError(
            "Gel dimensions must be finite and positive, and surface_grid at least two"
        )
    x, y = np.meshgrid(
        np.linspace(-width / 2, width / 2, n), np.linspace(-length / 2, length / 2, n)
    )
    z = np.zeros(n * n)
    bottom = np.arange(n * n).reshape(n, n)
    top = bottom + n * n
    vertices = np.column_stack(
        (
            np.tile(x.ravel(), 2),
            np.tile(y.ravel(), 2),
            np.r_[z, spec.height_at(y.ravel())],
        )
    )

    a, b = bottom[:-1, :-1].ravel(), bottom[:-1, 1:].ravel()
    c, d = bottom[1:, :-1].ravel(), bottom[1:, 1:].ravel()
    floor = np.concatenate((np.column_stack((a, d, b)), np.column_stack((a, c, d))))
    ceiling = floor[:, ::-1] + n * n
    walls = []
    for edge, upper in (
        (bottom[0], top[0]),
        (bottom[:, -1], top[:, -1]),
        (bottom[-1, ::-1], top[-1, ::-1]),
        (bottom[::-1, 0], top[::-1, 0]),
    ):
        walls.extend(
            (
                np.column_stack((edge[:-1], edge[1:], upper[1:])),
                np.column_stack((edge[:-1], upper[1:], upper[:-1])),
            )
        )

    mesh = trimesh.Trimesh(
        vertices=vertices, faces=np.concatenate((floor, ceiling, *walls)), process=False
    )
    return patch.refine(mesh) if patch else mesh


def make_tapered_housing(
    size_m: tuple[float, float, float],
    profile: tuple[tuple[float, float, float], ...] = (),
) -> trimesh.Trimesh:
    """Build a chamfered sensor envelope with a wider heel and sloping underside."""
    width, length, depth = size_m
    sections = []
    for along, span, thickness in profile or (
        (0, 1, 1),
        (0.26, 1, 1),
        (0.38, 0.85, 0.95),
        (0.88, 0.85, 0.62),
        (1, 0.77, 0.54),
    ):
        x, y, z = width * span / 2, (along - 0.5) * length, depth / 2
        bottom = z - depth * thickness
        bevel = min(0.045 * width, 0.4 * depth * thickness, 0.4 * width * span)
        sections.extend(
            (a, y, b)
            for a, b in (
                (-x + bevel, z),
                (x - bevel, z),
                (x, z - bevel),
                (x, bottom + bevel),
                (x - bevel, bottom),
                (-x + bevel, bottom),
                (-x, bottom + bevel),
                (-x, z - bevel),
            )
        )
    faces = []
    for start in range(0, len(sections) - 8, 8):
        for k in range(8):
            a, b = start + k, start + (k + 1) % 8
            faces.extend(((a, b, b + 8), (a, b + 8, a + 8)))
    end = len(sections) - 8
    for k in range(1, 7):
        faces.extend(((0, k + 1, k), (end, end + k, end + k + 1)))
    mesh = trimesh.Trimesh(vertices=sections, faces=faces, process=False)
    if mesh.volume < 0:
        mesh.invert()
    return mesh
