"""Run the three fixed checkpoint-correction seeds, resuming interrupted epochs."""
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sonic_bridge.util import read_json


def run(seed):
    output = Path(f"artifacts/text-adapter-v2/corrected-seed{seed}")
    if (output / "training.json").exists() and read_json(output / "training.json")["epochs_completed"] == 60:
        return f"Already complete: seed {seed}"
    command = [sys.executable, "-u", "scripts/train_text_jepa.py", "--output", str(output), "--views", "good",
               "--width", "96", "--layers", "2", "--batch-size", "128", "--epochs", "60", "--seed", str(seed),
               "--threads", "4", "--validation-every", "5", "--joint-checkpoints"]
    resume = (output / "config.json").exists()
    if resume:
        command.append("--resume")
    with Path(f"data/adapter-v2-corrected-seed{seed}.log").open("ab" if resume else "wb") as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)
    return f"Finished corrected seed {seed}"


def main():
    with ThreadPoolExecutor(max_workers=2) as pool:
        for result in pool.map(run, [7, 23, 42]):
            print(result, flush=True)


if __name__ == "__main__":
    main()
