"""Run the fixed cached-feature adapter arms; no reserved features are loaded."""
import argparse
import time
from pathlib import Path

import numpy as np

from sonic_bridge.mpnet_adapter import AdapterConfig, train_adapter
from sonic_bridge.research_data import cached_baseline
from sonic_bridge.util import file_digest, read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--worker-count", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.worker_index < args.worker_count <= 2:
        parser.error("Use at most two isolated adapter workers")
    root = Path("artifacts/text-adapter-v2")
    base, info = cached_baseline("artifacts/clotho-pilot/manifest.jsonl", "artifacts/clotho-pilot/jepa/report.json",
                                "data/clotho/embedding-cache/jepa", Path("artifacts/text-jepa/baseline-features.npz"))
    ids = base["ids"][base["splits"] == "train"]
    lengths = [int(np.sum(base["caption_ids"] == i)) for i in ids]
    pilot = {"ids": ids, "features": base["captions"][np.isin(base["caption_ids"], ids)],
             "offsets": np.cumsum([0, *lengths]), "source_sha": info["manifest_sha"]}
    # Start the cached pilot while the extra official-training captions are embedded.
    arms = [("pilot-good-p1", pilot, True, 1.), ("full-good-p1", None, True, 1.),
            ("full-good-p01", None, True, .1), ("full-bad-p1", None, False, 1.)]
    full = None
    job_index = -1
    for name, corpus, good, preservation in arms:
        if corpus is None:
            while not (root / "mpnet-corpus.json").is_file():
                time.sleep(5)
            if full is None:
                metadata = read_json(root / "mpnet-corpus.json")
                if metadata["features_sha256"] != file_digest(root / "mpnet-corpus.npz"):
                    raise ValueError("Corpus feature checksum differs")
                with np.load(root / "mpnet-corpus.npz", allow_pickle=False) as saved:
                    full = {k: saved[k] for k in saved.files}
                full["source_sha"] = metadata["training_caption_source_sha256"]
            corpus = full
        for seed in [7, 23, 42]:
            job_index += 1
            if job_index % args.worker_count != args.worker_index:
                continue
            output = root / f"adapter-{name}-seed{seed}"
            if (output / "training.json").is_file() and read_json(output / "training.json")["steps_completed"] == 900:
                print(f"Already complete: {output}", flush=True)
                continue
            config = AdapterConfig(seed=seed, preservation_weight=preservation, threads=2)
            train_adapter(corpus, base, info, output, config, good=good, resume=(output / "resume.pt").is_file(),
                          progress=lambda s: print(s, flush=True))
            print(f"Finished {output}", flush=True)


if __name__ == "__main__":
    main()
