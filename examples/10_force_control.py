"""Run the force preset from physics through video review."""

from gentac.workflows import experiment

if __name__ == "__main__":
    experiment("force", shape="cylinder")
