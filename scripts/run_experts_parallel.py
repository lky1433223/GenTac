"""Run selected UniVTAC or OpenViTac expert tasks concurrently and summarize scores."""

from __future__ import annotations

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

from gentac.benchmark import ALL_TASKS, OPENVITAC_TASKS, SUITES, TASKS
from gentac.io.recording import destination, read_json, write_json
from gentac.sensors.presets import SENSORS


def _run_task(root: Path, task: str, options: dict[str, object]) -> dict:
    output = root / task
    log_path = root / f"{task}.log"
    command = [
        sys.executable,
        "scripts/run_expert.py",
        task,
        "--sensor",
        str(options["sensor"]),
        "--planner",
        str(options["planner"]),
        "--contact",
        str(options["contact"]),
        "--device",
        str(options["device"]),
        "--seed",
        str(options["seed"]),
    ]
    if options["video"]:
        command.extend(["--out", str(output)])
    else:
        command.extend(
            [
                "--episodes",
                str(options["episodes"]),
                "--max-attempts",
                str(options["max_attempts"]),
                "--save-every",
                str(options["save_every"]),
                "--out",
                str(output),
                "--record",
            ]
        )
    if not options["video"] and options["cameras"]:
        command.append("--cameras")
    if not options["video"] and options["keep_failed"]:
        command.append("--keep-failed")
    if options["overwrite"]:
        command.append("--overwrite")

    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.run(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )

    run_file = output / "run.json"
    report = read_json(run_file) if run_file.is_file() else None
    return {
        "task": task,
        "exit_code": process.returncode,
        "successful": report["successful"] if report else 0,
        "requested": report["requested"] if report else options["episodes"],
        "attempts": report["attempts"] if report else [],
        "output": str(output),
        "log": str(log_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite",
        choices=(*SUITES, "all"),
        default="univtac",
        help="Suite to run when --tasks is omitted (default: univtac).",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=ALL_TASKS,
        default=None,
        help="Tasks to launch. Defaults to all tasks in --suite.",
    )
    parser.add_argument("--jobs", type=int, default=2, help="Maximum parallel tasks.")
    parser.add_argument("--sensor", choices=("rigid", *SENSORS), default="rigid")
    parser.add_argument("--planner", choices=("genesis", "curobo"), default="genesis")
    parser.add_argument("--contact", choices=("default", "ipc"), default="default")
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        help="Defaults to CUDA for IPC, CPU otherwise.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--max-attempts", type=int)
    parser.add_argument("--save-every", type=int, default=8)
    parser.add_argument("--cameras", action="store_true")
    parser.add_argument("--keep-failed", action="store_true")
    parser.add_argument(
        "--video", action="store_true", help="Save a preview.mp4 for each task."
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.tasks is None:
        if args.suite == "univtac":
            args.tasks = list(TASKS)
        elif args.suite == "openvitac":
            args.tasks = list(OPENVITAC_TASKS)
        else:
            args.tasks = list(ALL_TASKS)
    if args.device is None:
        args.device = "cuda" if args.contact == "ipc" else "cpu"
    if args.contact == "ipc":
        from gentac.backends import require_ipc

        try:
            require_ipc(args.device)
        except (RuntimeError, ValueError) as error:
            parser.error(str(error))

    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.episodes < 1 or args.seed < 0 or args.save_every < 1:
        parser.error("seed must be nonnegative, and episodes/save-every positive")
    if args.video and (args.episodes != 1 or args.max_attempts is not None):
        parser.error(
            "--episodes and --max-attempts are recording options, not video options"
        )
    max_attempts = (
        args.max_attempts if args.max_attempts is not None else max(10, args.episodes)
    )
    if max_attempts < args.episodes:
        parser.error("--max-attempts must be at least --episodes")

    root = args.out or destination("experts-parallel")
    root = root.resolve()
    if root.exists() and not args.overwrite:
        parser.error(f"{root} exists. Choose another path or use --overwrite")
    root.mkdir(parents=True, exist_ok=True)
    options = {
        "sensor": args.sensor,
        "planner": args.planner,
        "contact": args.contact,
        "device": args.device,
        "seed": args.seed,
        "episodes": args.episodes,
        "max_attempts": max_attempts,
        "save_every": args.save_every,
        "cameras": args.cameras,
        "keep_failed": args.keep_failed,
        "video": args.video,
        "overwrite": args.overwrite,
    }

    results = []
    with ThreadPoolExecutor(max_workers=min(args.jobs, len(args.tasks))) as pool:
        for task in args.tasks:
            print(f"Queued {task}", flush=True)
        futures = {
            pool.submit(_run_task, root, task, options): task for task in args.tasks
        }
        for task in args.tasks:
            print(f"Started {task} · log {root / f'{task}.log'}", flush=True)
        for future in as_completed(futures):
            results.append(future.result())
            result = results[-1]
            print(
                f"{result['task']}: {result['successful']}/{result['requested']} "
                f"successful, exit={result['exit_code']}",
                flush=True,
            )

    results.sort(key=lambda result: ALL_TASKS.index(result["task"]))
    summary = {
        "created_at": datetime.now(UTC).isoformat(),
        "suite": args.suite,
        "options": options,
        "results": results,
    }
    write_json(root / "summary.json", summary)
    lines = [
        f"# Parallel benchmark expert runs ({args.suite})",
        "",
        f"Sensor: {args.sensor} · planner: {args.planner} · device: {args.device} · contact: {args.contact}",
        f"Seed starts at {args.seed} · requested successes per task: {args.episodes}",
        "",
        "| Task | Successful | Exit | Output | Log |",
        "| --- | ---: | ---: | --- | --- |",
    ]
    for result in results:
        lines.append(
            f"| {result['task']} | {result['successful']}/{result['requested']} "
            f"| {result['exit_code']} | [{result['task']}]({result['task']}/) "
            f"| [{result['task']}.log]({result['task']}.log) |"
        )
    (root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Summary: {root / 'summary.md'}")


if __name__ == "__main__":
    main()
