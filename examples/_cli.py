"""Display and execute the same commands a user can run in a terminal."""

import shlex
import subprocess
import sys
from argparse import ArgumentParser
from pathlib import Path

from gentac.io.recording import ROOT


def parser(description: str | None) -> ArgumentParser:
    """Provide the preview option shared by the examples."""
    cli = ArgumentParser(description=description)
    cli.add_argument("--dry-run", action="store_true", help="Print commands only")
    return cli


class Run:
    """Launch repository scripts with the current Python environment."""

    def __init__(self, dry_run: bool) -> None:
        self.dry_run = dry_run

    def __call__(self, script: str, *args: str | Path) -> None:
        command = [sys.executable, str(ROOT / script), *map(str, args)]
        print(shlex.join(command), flush=True)
        if not self.dry_run:
            subprocess.run(command, check=True)
