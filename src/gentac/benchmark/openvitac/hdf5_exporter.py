"""Episode exporter protocol and reserved OpenViTac HDF5 exporter stub."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class EpisodeExporter(Protocol):
    """Protocol for exporting benchmark episodes into external dataset formats."""

    def export(
        self,
        output_path: Path,
        episode: Mapping[str, Any],
        metadata: Mapping[str, Any],
    ) -> Path:
        """Write one recorded episode to ``output_path`` and return the created file."""
        ...


class OpenViTacHdf5Exporter:
    """Reserved HDF5 exporter matching the OpenViTac dataset layout."""

    def __init__(self, *, compression: str = "gzip", compression_opts: int = 4) -> None:
        self.compression = compression
        self.compression_opts = compression_opts

    def export(
        self,
        output_path: Path,
        episode: Mapping[str, Any],
        metadata: Mapping[str, Any],
    ) -> Path:
        """Raise ``NotImplementedError`` until the OpenViTac HDF5 schema is integrated."""
        del output_path, episode, metadata
        raise NotImplementedError(
            "OpenViTacHdf5Exporter is reserved for OpenViTac dataset export "
            "and is not yet implemented."
        )


__all__ = ["EpisodeExporter", "OpenViTacHdf5Exporter"]
