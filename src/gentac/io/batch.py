"""Schedule independent press workflows with one owner for logs and results."""

from __future__ import annotations

import csv
import os
import shlex
import shutil
import signal
import subprocess
import sys
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from time import monotonic, sleep
from typing import Any

from .recording import ROOT, read_json

Case = tuple[str, str, str, str]
Command = tuple[str | Path, ...]
Plan = Callable[[Path, Case], Iterable[Command]]
_KEYS = ("sensor", "backend", "shape", "motion")
_FIELDS = (
    *_KEYS,
    "status",
    "elapsed_s",
    "max_surface_down_m",
    "peak_compression_n",
    "max_surface_overlap_m",
    "error",
)


def _load(path: Path) -> dict[Case, dict[str, Any]]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != _FIELDS:
            raise ValueError(f"Unexpected summary format: {path}")
        return {
            (row["sensor"], row["backend"], row["shape"], row["motion"]): row
            for row in reader
        }


def _save(path: Path, rows: dict[Case, dict[str, Any]]) -> None:
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=_FIELDS)
        writer.writeheader()
        writer.writerows(rows.values())
    tmp.replace(path)


def _record(
    rows: dict[Case, dict[str, Any]],
    root: Path,
    case: Case,
    duration: float,
    error: str = "",
) -> str:
    row: dict[str, Any] = dict(zip(_KEYS, case, strict=True))
    if not error:
        try:
            report = read_json(root.joinpath(*case, "run.json"))
            row.update(
                max_surface_down_m=report["max_surface_down_m"],
                peak_compression_n=report["contact"]["peak_compression_n"],
                max_surface_overlap_m=report["max_surface_overlap_m"],
            )
        except (OSError, KeyError, TypeError, ValueError) as exc:
            error = str(exc)
    previous = float(rows.get(case, {}).get("elapsed_s") or 0)
    row.update(
        status="failed" if error else "ok",
        error=error,
        elapsed_s=round(previous + duration, 3),
    )
    rows[case] = row
    return error


def _gpu_ids(indices: dict[int, int]) -> dict[int, str]:
    """Resolve physical nvidia-smi indices without bypassing a scheduler's mask."""
    import torch

    if not torch.cuda.is_available():
        raise ValueError("PyTorch CUDA is unavailable")
    result = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True
    )
    inventory = {int(i): uuid.strip() for i, uuid in csv.reader(result.splitlines())}
    visible = {
        str(torch.cuda.get_device_properties(i).uuid).removeprefix("GPU-").lower()
        for i in range(torch.cuda.device_count())
    }
    for index in indices:
        if (
            index not in inventory
            or inventory[index].removeprefix("GPU-").lower() not in visible
        ):
            raise ValueError(f"GPU {index} is absent or masked by CUDA_VISIBLE_DEVICES")
    return inventory


@dataclass
class _Worker:
    label: str
    env: dict[str, str]
    case: Case | None = None
    commands: deque[Command] = field(default_factory=deque)
    process: subprocess.Popen[bytes] | None = None
    started: float = 0.0
    stage: str = ""

    def log(self, root: Path, message: str) -> None:
        assert self.case is not None
        line = f"[{self.label}] {'/'.join(self.case)} · {message}"
        print(line, flush=True)
        with (root / "logs" / f"{self.label}.log").open(
            "a", encoding="utf-8"
        ) as stream:
            print(line, file=stream)

    def launch(self, root: Path) -> None:
        assert self.case is not None
        command = self.commands.popleft()
        argv = _argv(command)
        self.stage = Path(command[0]).stem
        logfile = root / "logs" / ("-".join(self.case) + ".log")
        self.log(root, f"{self.stage} → {logfile.name}")
        with logfile.open("a", encoding="utf-8") as stream:
            print(f"[{self.label}] {shlex.join(argv)}", file=stream, flush=True)
            self.process = subprocess.Popen(
                argv,
                env=self.env,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )


def _argv(command: Command) -> list[str]:
    return [sys.executable, str(ROOT / command[0]), *map(str, command[1:])]


def _stop(workers: list[_Worker]) -> None:
    # Each stage owns a process group including any ffmpeg child.
    active = [w.process for w in workers if w.process and w.process.poll() is None]
    for child in active:
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    for child in active:
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()


def _schedule(
    root: Path,
    jobs: deque[tuple[Case, deque[Command]]],
    workers: list[_Worker],
    rows: dict[Case, dict[str, Any]],
    total: int,
    failed: int,
    skipped: int,
    min_free_gib: int,
) -> int:
    summary = root / "summary.csv"
    completed = 0
    stopped = False
    start = last = monotonic()
    while jobs or any(w.process for w in workers):
        update = False
        for w in workers:
            if w.process and w.process.poll() is None:
                continue
            if w.process is None:
                if not jobs or stopped:
                    continue
                if min_free_gib and shutil.disk_usage(root).free < min_free_gib * 2**30:
                    print(
                        f"Less than {min_free_gib} GiB free. Draining active cases.",
                        flush=True,
                    )
                    stopped = True
                    jobs.clear()
                    break
                w.case, w.commands = jobs.popleft()
                w.started = monotonic()
                error = ""
            else:
                assert w.case is not None
                code = w.process.returncode
                error = (
                    f"{w.stage} exited {code} (see logs/{'-'.join(w.case)}.log)"
                    if code
                    else ""
                )
                w.process = None
            if not error and w.commands:
                try:
                    w.launch(root)
                    update = True
                    continue
                except OSError as exc:
                    error = str(exc)
            assert w.case is not None
            error = _record(rows, root, w.case, monotonic() - w.started, error)
            _save(summary, rows)
            failed += bool(error)
            completed += not error
            w.log(root, f"FAILED: {error}" if error else "completed")
            w.case = None
            update = True
        now = monotonic()
        if update or now - last >= 60:
            last = now
            running = [w for w in workers if w.process]
            eta = (
                str(
                    timedelta(
                        seconds=round(
                            (now - start) * (len(jobs) + len(running)) / completed
                        )
                    )
                )
                if completed and not stopped
                else "estimating"
            )
            print(
                f"[{completed + failed + skipped}/{total}] done={completed} skipped={skipped} failed={failed} running={len(running)} ETA={eta}",
                flush=True,
            )
            for w in running:
                assert w.case is not None
                print(f"  {w.label}  {'/'.join(w.case)}  {w.stage}", flush=True)
        if any(w.process for w in workers):
            sleep(0.25)
    if stopped:
        raise SystemExit(f"Low disk space. Resume with --resume {root}")
    return failed


def _run(
    root: Path,
    cases: list[Case],
    plan: Plan,
    workers: list[_Worker],
    dry_run: bool,
    min_free_gib: int,
) -> int:
    rows = {} if dry_run else _load(root / "summary.csv")
    jobs: deque[tuple[Case, deque[Command]]] = deque()
    failed = skipped = 0
    for case in cases:
        out = root.joinpath(*case)
        try:
            commands = deque(plan(out, case))
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            failed += 1
            print(f"Failed: {out}: {exc}", flush=True)
            if not dry_run:
                _record(rows, root, case, 0, str(exc))
            continue
        if not commands:
            if not dry_run and (error := _record(rows, root, case, 0)):
                print(f"Failed: {out}: {error}", flush=True)
                failed += 1
            else:
                skipped += 1
        else:
            jobs.append((case, commands))
    print(
        f"Batch: {root} · {len(cases)} cases · {len(jobs)} pending · {skipped} skipped · {failed} invalid · {len(workers)} workers",
        flush=True,
    )
    if dry_run:
        for i, (case, commands) in enumerate(jobs):
            print(
                f"[{i + 1}/{len(jobs)}] {workers[i % len(workers)].label} (preview) {'/'.join(case)}"
            )
            for command in commands:
                print(shlex.join(_argv(command)))
        return failed
    _save(root / "summary.csv", rows)
    return _schedule(
        root, jobs, workers, rows, len(cases), failed, skipped, min_free_gib
    )


def run_batch(
    root: Path,
    cases: list[Case],
    plan: Plan,
    *,
    dry_run: bool = False,
    min_free_gib: int = 0,
    gpu_workers: dict[int, int] | None = None,
    cpu_threads: int = 4,
    sim_device: str = "cpu",
) -> int:
    """Dispatch each case once, using fresh subprocesses and a single CSV writer."""
    slots = gpu_workers or {}
    if sim_device not in ("cpu", "cuda") or min_free_gib < 0:
        raise ValueError("Invalid simulation device or free space threshold")
    if (
        type(cpu_threads) is not int
        or cpu_threads < 1
        or any(
            type(i) is not int or i < 0 or type(n) is not int or n < 1
            for i, n in slots.items()
        )
    ):
        raise ValueError(
            "Use nonnegative GPU indices and positive worker/thread counts"
        )
    if (
        not cases
        or len(set(cases)) != len(cases)
        or any(
            len(case) != 4
            or any(
                not part or part in (".", "..") or Path(part).name != part
                for part in case
            )
            or not root.joinpath(*case).resolve().is_relative_to(root.resolve())
            for case in cases
        )
    ):
        raise ValueError("Cases must have unique, safe output paths")
    devices = _gpu_ids(slots) if slots and not dry_run else {}
    workers: list[_Worker] = []
    worker_slots: dict[int | None, int] = dict(slots) if slots else {None: 1}
    for gpu, count in worker_slots.items():
        env = dict(os.environ, GENTAC_DEVICE=sim_device, PYTHONUNBUFFERED="1")
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = devices.get(gpu, str(gpu))
            for key in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            ):
                env[key] = str(cpu_threads)
        for slot in range(min(count, len(cases))):
            workers.append(
                _Worker(f"gpu{gpu}-w{slot + 1}" if gpu is not None else "serial", env)
            )
    if dry_run:
        return _run(root, cases, plan, workers, True, min_free_gib)
    import fcntl

    root.mkdir(parents=True, exist_ok=True)
    with (root / ".batch.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another scheduler is running in {root}") from exc
        (root / "logs").mkdir(exist_ok=True)
        old_handler = signal.signal(signal.SIGTERM, signal.default_int_handler)
        try:
            return _run(root, cases, plan, workers, False, min_free_gib)
        finally:
            signal.signal(signal.SIGTERM, old_handler)
            _stop(workers)
