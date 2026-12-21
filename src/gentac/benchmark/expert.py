"""Compatibility entry point for existing GenTac callers."""

from .environment import Environment


class Expert:
    """Delegate preparation and demonstration to the environment's task."""

    def __init__(self, env: Environment, seed: int):
        if seed != env.task.seed:
            raise ValueError("Expert and scene must use the same seed")
        self.env = env

    def prepare(self) -> None:
        """Run the task's reset and pre_move."""
        self.env.task.reset()

    def run(self) -> bool:
        """Execute the task's original demonstration."""
        return self.env.task.play_once()
