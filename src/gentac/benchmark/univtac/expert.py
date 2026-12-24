"""UniVTAC expert entry point delegating to a bound task."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..core.env import Environment


class Expert:
    """Delegate preparation and demonstration to the environment's task."""

    def __init__(self, env: Environment, seed: int) -> None:
        if seed != env.task.seed:
            raise ValueError("Expert and scene must use the same seed")
        self.env = env

    def prepare(self) -> None:
        """Run the task's reset and pre_move."""
        self.env.task.reset()

    def run(self) -> bool:
        """Execute the task's original demonstration."""
        return self.env.task.play_once()
