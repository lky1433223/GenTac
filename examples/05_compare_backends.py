"""Run identical sliding commands and synchronize the resulting backend recordings."""

from gentac.dashboard import review
from gentac.recording import destination
from gentac.workflows import experiment

if __name__ == "__main__":
    root = destination("backends")
    runs = [
        experiment("slide", backend=name, output=root / name) for name in ("fem", "mpm")
    ]
    review(runs, layout="backend", output=root / "backends.mp4")
