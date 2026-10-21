#!/usr/bin/env python3
"""Run the two paired-lead experiments in sequence, with resumable checkpoints."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ("lead-ii-i-training", "lead-ii-vi-training")


def verify_artifacts(output: Path, config: dict) -> None:
    """Require all configured epochs and their saved weights before advancing."""
    epochs = int(config["training"]["epochs"])
    required = [output / name for name in (
        "COMPLETE", "last.pt", "run.json", "history.json",
        "validation_tradeoffs.csv", "best_by_tpr.json",
    )]
    required.extend(output / "checkpoints" / f"epoch_{epoch:03d}.pt" for epoch in range(1, epochs + 1))
    missing = [str(path) for path in required if not path.is_file() or path.stat().st_size == 0]
    if missing:
        raise RuntimeError("Run did not save all required artifacts:\n" + "\n".join(missing))
    history = json.loads((output / "history.json").read_text())
    if [record["epoch"] for record in history] != list(range(1, epochs + 1)):
        raise RuntimeError(f"History does not contain exactly epochs 1–{epochs}: {output}")
    spec = json.loads((output / "run.json").read_text())
    if spec.get("leads") != config["leads"] or spec.get("training") != config["training"] or spec.get("labels") != config["labels"]:
        raise RuntimeError(f"Completed run metadata differs from its configuration: {output}")


def stop_child(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    # The child owns a separate process group; never signal another training job.
    os.killpg(process.pid, signal.SIGINT)
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=15)


def run_training(command: list[str], directory: Path, log_path: Path) -> None:
    with log_path.open("a", buffering=1) as log:
        process = subprocess.Popen(
            command, cwd=directory, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, start_new_session=True,
        )
        try:
            assert process.stdout is not None
            for line in process.stdout:
                log.write(line)
                print(line, end="", flush=True)
            return_code = process.wait()
            if return_code:
                raise RuntimeError(f"Training failed with exit code {return_code}. See {log_path}")
        finally:
            stop_child(process)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--python", type=Path, default=ROOT / ".venv/bin/python")
    parser.add_argument("--dry-run", action="store_true", help="Show the queue without starting training")
    args = parser.parse_args()
    interpreter = args.python.absolute()
    if not interpreter.is_file():
        raise RuntimeError(f"Python interpreter does not exist: {interpreter}")
    jobs = []
    for folder in EXPERIMENTS:
        directory = ROOT / folder / "trial-1"
        config_path = directory / "config.json"
        config = json.loads(config_path.read_text())
        output = (directory / config["output_dir"]).resolve()
        command = [str(interpreter), "-u", str(directory / "train.py"), "--config", str(config_path), "--device", args.device, "--resume"]
        jobs.append((folder, directory, config, output, command))
    for folder, _, config, output, _ in jobs:
        print(f"QUEUE {folder}: leads={config['leads']} epochs={config['training']['epochs']} device={args.device} output={output}", flush=True)
    if args.dry_run:
        return 0

    # Keep concurrent launches of this queue from writing the same checkpoints.
    lock_path = jobs[0][3] / ".paired_queue.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another paired training queue is already running") from None
        for folder, directory, config, output, command in jobs:
            if (output / "COMPLETE").exists():
                verify_artifacts(output, config)
                print(f"SKIP {folder}: all epochs and checkpoints already complete", flush=True)
                continue
            output.mkdir(parents=True, exist_ok=True)
            print(f"START {folder}; log={output / 'train.log'}", flush=True)
            run_training(command, directory, output / "train.log")
            verify_artifacts(output, config)
            print(f"DONE {folder}: all epoch checkpoints verified", flush=True)
    print("BOTH EXPERIMENTS COMPLETE", flush=True)
    return 0


def interrupt_queue(_signal, _frame) -> None:
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupt_queue)
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nQueue stopped. Run the same command to resume from saved checkpoints.", file=sys.stderr)
        sys.exit(130)
    except (RuntimeError, OSError, ValueError, KeyError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
