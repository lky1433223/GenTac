"""Common progress and timing for simulation and postprocessing."""

import sys
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

from tqdm import tqdm


def progress[T](
    iterable: Iterable[T],
    *,
    total: int,
    desc: str,
    phase: Callable[[T], str] | None = None,
) -> Iterator[T]:
    """Show completed work, elapsed time and estimated remaining time."""
    with tqdm(
        total=total,
        desc=desc,
        dynamic_ncols=True,
        mininterval=0.5 if sys.stderr.isatty() else 10,
    ) as bar:
        previous = None
        for item in iterable:
            if phase is not None and (current := phase(item)) != previous:
                bar.set_description_str(f"{desc} · {current}")
                previous = current
            yield item
            bar.update()


@contextmanager
def timed(label: str, output: Path) -> Iterator[None]:
    """Print completion only after all output has been committed."""
    t = perf_counter()
    print(f"{label} → {output.resolve()}", flush=True)
    yield
    print(f"Completed in {perf_counter() - t:.1f}s  {output.resolve()}", flush=True)
