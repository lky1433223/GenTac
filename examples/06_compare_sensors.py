"""Run identical sliding commands and synchronize the resulting sensor recordings."""

from gentac.dashboard import review
from gentac.presets import SENSORS
from gentac.recording import destination
from gentac.workflows import experiment

if __name__ == "__main__":
    root = destination("sensors")
    runs = [experiment("slide", sensor=name, output=root / name) for name in SENSORS]
    review(runs, layout="sensor", output=root / "sensors.mp4")
