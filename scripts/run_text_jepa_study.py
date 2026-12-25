"""Run the predeclared CPU-sized good/bad-view study with bounded process concurrency."""
import argparse
import subprocess
import sys
import time
from pathlib import Path

from sonic_bridge.util import read_json, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 23, 42])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= 4:
        parser.error("Use one to four CPU workers")
    pending = [(view, seed) for seed in args.seeds for view in ["good", "bad"]]
    running, completed = [], []
    while pending or running:
        while pending and len(running) < args.workers:
            view, seed = pending.pop(0)
            name = f"{view}-seed{seed}"
            output = Path("artifacts/text-jepa") / name
            if (output / "training.json").exists():
                report = read_json(output / "training.json")
                if report["epochs_completed"] == 60 and report["config"]["seed"] == seed:
                    completed.append(name)
                    print(f"Already complete: {name}", flush=True)
                    continue
            command = [sys.executable, "-u", "scripts/train_text_jepa.py", "--output", str(output),
                       "--views", view, "--width", "96", "--layers", "2", "--batch-size", "128",
                       "--epochs", "60", "--seed", str(seed), "--threads", "4"]
            if (output / "config.json").exists() and args.resume:
                command.append("--resume")
            log = Path("data") / f"text-jepa-{name}.log"
            stream = log.open("ab" if args.resume else "wb")
            process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
            running.append((name, process, stream))
            print(f"Started {name}; PID {process.pid}; log {log}", flush=True)
        for item in list(running):
            name, process, stream = item
            if process.poll() is not None:
                stream.close()
                running.remove(item)
                if process.returncode:
                    # Stop this launcher; sibling checkpoints remain reusable.
                    for _, other, log_stream in running:
                        other.terminate()
                        other.wait()
                        log_stream.close()
                    raise RuntimeError(f"Training failed: {name}; inspect its log and resume")
                completed.append(name)
                print(f"Finished {name}", flush=True)
                write_json(Path("artifacts/text-jepa/queue-status.json"), {"completed": completed,
                           "running": [row[0] for row in running], "pending": pending})
        if running:
            time.sleep(1)
    print("All requested training runs completed", flush=True)


if __name__ == "__main__":
    main()
