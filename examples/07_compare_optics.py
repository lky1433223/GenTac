"""Render a single physical experiment with two different optical models."""

from gentac.dashboard import review
from gentac.optical_export import render
from gentac.workflows import experiment

if __name__ == "__main__":
    root = experiment("slide")
    render(root, renderer="pathtrace", spp=32)
    review([root], layout="optics", renders=["raster", "pathtrace"])
