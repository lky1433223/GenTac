"""Run all 14 UniVTAC-inspired probes, with separate results per shape."""

from gentac.indenters import UNIVTAC
from gentac.recording import ROOT, destination
from gentac.workflows import experiment

if __name__ == "__main__":
    root = destination("shapes")
    for shape in UNIVTAC:
        experiment(
            "press",
            shape=shape,
            output=root / shape,
            config=ROOT / "configs/collection.yaml",
        )
