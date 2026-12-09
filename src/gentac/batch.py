"""Track a sequential press batch and persist results after every case."""

import csv
import shutil
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from subprocess import CalledProcessError
from time import perf_counter

from .recording import read_json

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


def _save(path: Path, rows: dict) -> None:
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=_FIELDS)
        writer.writeheader()
        writer.writerows(rows.values())
    tmp.replace(path)


def run_batch(
    root: Path,
    cases: list[tuple[str, ...]],
    execute: Callable[[Path, tuple[str, ...]], bool],
    *,
    dry_run: bool = False,
    min_free_gib: int = 0,
) -> int:
    """Run selected cases, preserving other rows on resume. Return failure count."""
    summary = root / "summary.csv"
    rows = {}
    if not dry_run:
        root.mkdir(parents=True, exist_ok=True)
        if summary.exists():
            with summary.open(encoding="utf-8", newline="") as stream:
                reader = csv.DictReader(stream)
                if tuple(reader.fieldnames or ()) != _FIELDS:
                    raise ValueError(f"Unexpected summary format: {summary}")
                rows = {tuple(row[k] for k in _KEYS): row for row in reader}
    total = len(cases)
    print(f"Batch: {root}  ·  {total} cases", flush=True)
    failed = skipped = completed = 0
    # Exclude previous successes from the initial ETA on a resumed batch.
    pending = {case for case in cases if rows.get(case, {}).get("status") != "ok"}
    durations = [
        float(rows[c]["elapsed_s"])
        for c in cases
        if c not in pending and rows[c].get("elapsed_s")
    ]
    elapsed = sum(durations)
    samples = len(durations)
    for index, case in enumerate(cases, 1):
        out = root.joinpath(*case)
        if not out.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"Invalid case path: {out}")
        remaining = len(pending)
        pending.discard(case)
        eta = (
            str(timedelta(seconds=round(elapsed / samples * remaining)))
            if samples
            else "estimating"
        )
        print(f"[{index}/{total}] {' / '.join(case)}  ·  ETA {eta}", flush=True)
        if (
            not dry_run
            and min_free_gib
            and shutil.disk_usage(root).free < min_free_gib * 2**30
        ):
            raise SystemExit(
                f"Less than {min_free_gib} GiB free. Stopping before {out}. Resume with --resume {root}"
            )
        start = perf_counter()
        changed = False
        row = dict(zip(_KEYS, case, strict=True))
        try:
            changed = execute(out, case)
            if dry_run:
                continue
            report = read_json(out / "run.json")
            row.update(
                status="ok",
                max_surface_down_m=report["max_surface_down_m"],
                peak_compression_n=report["contact"]["peak_compression_n"],
                max_surface_overlap_m=report["max_surface_overlap_m"],
            )
            if changed:
                completed += 1
                elapsed += perf_counter() - start
                samples += 1
            else:
                skipped += 1
                print("Already complete, skipped.", flush=True)
        except (
            CalledProcessError,
            OSError,
            ValueError,
            KeyError,
            TypeError,
            RuntimeError,
        ) as exc:
            failed += 1
            row.update(status="failed", error=str(exc))
            print(f"Failed: {exc}", flush=True)
        if not dry_run:
            previous = rows.get(case, {}).get("elapsed_s") or 0
            row["elapsed_s"] = (
                round(float(previous) + perf_counter() - start, 3)
                if row["status"] == "failed" or changed
                else previous
            )
            rows[case] = row
            _save(summary, rows)
    if dry_run:
        print(
            f"Preview: {total} cases · {failed} invalid · no files written", flush=True
        )
        return failed
    print(
        f"{total} cases · {completed} completed · {skipped} skipped · {failed} failed",
        flush=True,
    )
    return failed
