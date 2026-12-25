"""Wait for each fixed training run and the frozen holdout features, then evaluate all arms."""
import sys
import time
from pathlib import Path

from evaluate_text_jepa import main as evaluate

from sonic_bridge.util import read_json


def main():
    root = Path("artifacts/text-jepa")
    for seed in [7, 23, 42]:
        for view in ["good", "bad", "initial"]:
            run = root / f"{'good' if view == 'initial' else view}-seed{seed}"
            output = root / f"eval-{view}-seed{seed}"
            while not (run / "training.json").is_file() or not (root / "fresh-jepa.npz").is_file():
                time.sleep(5)
            if read_json(run / "training.json")["epochs_completed"] != 60:
                raise ValueError(f"Incomplete training: {run}")
            if (output / "report.json").is_file():
                print(f"Already evaluated: {output}", flush=True)
                continue
            checkpoint = "initial.safetensors" if view == "initial" else "best.safetensors"
            sys.argv = ["evaluate_text_jepa.py", str(run), "--checkpoint", checkpoint, "--output", str(output)]
            evaluate()
            print(f"Completed evaluation: {output}", flush=True)


if __name__ == "__main__":
    main()
