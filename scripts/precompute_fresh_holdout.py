"""Embed only the additional frozen holdout; reuse train/validation baseline features."""
import argparse
from pathlib import Path

import numpy as np

from sonic_bridge.encoders import make_encoder
from sonic_bridge.experiments import extract, load_manifest
from sonic_bridge.holdouts import verify_frozen_audio
from sonic_bridge.research_data import cached_baseline, caption_rows
from sonic_bridge.util import file_digest, save_npz, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["jepa", "clap", "finelap"], default="jepa")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--root", type=Path, default=Path("artifacts/text-jepa"))
    parser.add_argument("--manifest", default="fresh-manifest.jsonl")
    parser.add_argument("--prefix", default="fresh")
    args = parser.parse_args()
    root = args.root
    rows = load_manifest(root / args.manifest)
    verify_frozen_audio(rows, caption_rows(root / args.manifest), require_test_hashes=args.prefix == "reserved")
    test = [r for r in rows if r["split"] == "test"]
    config = Path("configs/jepa.json") if args.backend == "jepa" else (
        Path("configs/finelap.json") if args.backend == "finelap" else None)
    encoder = make_encoder(args.backend, config, offline=True)
    encoder.torch.set_num_threads(args.threads)
    a, y, text, tids = extract(test, encoder, Path("data/clotho/embedding-cache") / args.backend,
                              progress=lambda s: print(s, flush=True))
    arrays = {"audio": a, "targets": y, "captions": text, "caption_ids": tids,
              "ids": np.array([r["id"] for r in test]), "splits": np.array(["test"] * len(test))}
    save_npz(root / f"{args.prefix}-{args.backend}.npz", **arrays)
    write_json(root / f"{args.prefix}-{args.backend}.json", {"manifest_sha": file_digest(root / args.manifest),
               "encoder": encoder.identity, "scope": "Features only; no retrieval score computed"})
    if args.backend == "jepa" and args.prefix == "fresh":
        base, _ = cached_baseline("artifacts/clotho-pilot/manifest.jsonl", "artifacts/clotho-pilot/jepa/report.json",
                                  "data/clotho/embedding-cache/jepa", root / "baseline-features.npz")
        keep = base["splits"] != "test"
        keep_text = np.isin(base["caption_ids"], base["ids"][keep])
        merged = {key: np.concatenate([base[key][keep_text if key in {"captions", "caption_ids"} else keep], value])
                  for key, value in arrays.items()}
        save_npz(root / "fresh-features.npz", **merged)
    print("Holdout features ready", flush=True)


if __name__ == "__main__":
    main()
