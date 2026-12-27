"""After validation choices are sealed, finish frozen feature caches with at most two workers."""
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sonic_bridge.evaluation_lock import verify_choices
from sonic_bridge.util import read_json

ROOT = Path("artifacts/text-adapter-v2")


def extract(backend):
    metadata = ROOT / f"reserved-{backend}.json"
    if metadata.is_file() and (ROOT / f"reserved-{backend}.npz").is_file():
        if read_json(metadata)["manifest_sha"] != read_json(ROOT / "selection-lock.json")["manifest_sha256"]:
            raise ValueError("Feature metadata has a different reserved manifest")
        return f"Already cached: {backend}"
    command = [sys.executable, "-u", "scripts/precompute_fresh_holdout.py", "--root", str(ROOT),
               "--manifest", "reserved-manifest.jsonl", "--prefix", "reserved", "--backend", backend, "--threads", "4"]
    with Path(f"data/adapter-v2-final-{backend}.log").open("wb") as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)
    return f"Completed reserved features: {backend}"


def main():
    while not (ROOT / "selection-lock.json").is_file():
        time.sleep(5)
    verify_choices(ROOT / "selection-lock.json", ROOT / "reserved-manifest.jsonl", "docs/text-adapter-v2-protocol.md")
    with ThreadPoolExecutor(max_workers=2) as pool:
        for result in pool.map(extract, ["jepa", "clap", "finelap"]):
            print(result, flush=True)
    verify_choices(ROOT / "selection-lock.json", ROOT / "reserved-manifest.jsonl", "docs/text-adapter-v2-protocol.md")
    with Path("data/adapter-v2-evaluation.log").open("wb") as stream:
        subprocess.run([sys.executable, "-u", "scripts/evaluate_adapter_v2.py"], stdout=stream, stderr=subprocess.STDOUT, check=True)
    print("Reserved model comparison complete", flush=True)


if __name__ == "__main__":
    main()
