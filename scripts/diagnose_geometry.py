"""Reuse baseline cached features for geometry diagnostics and controlled PCA alignment."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from sonic_bridge.experiments import extract, load_manifest
from sonic_bridge.geometry import diagnostics, select_alignment
from sonic_bridge.util import file_digest, read_json, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = read_json(args.report)
    if file_digest(args.manifest) != report["manifest_sha"]:
        raise ValueError("Manifest differs from the baseline report")
    rows = load_manifest(args.manifest)

    def missing(*args):
        raise ValueError("Baseline feature missing; complete the existing JEPA extraction first")

    encoder = SimpleNamespace(identity=report["encoder"], sample_rate=16000, encode_audio=missing, encode_text=missing)
    a, y, t, tids = extract(rows, encoder, args.cache)
    ids, splits = np.array([r["id"] for r in rows]), np.array([r["split"] for r in rows])
    result = {"manifest_sha": report["manifest_sha"], "encoder": encoder.identity, "geometry": {}}
    for split in ["train", "val"]:
        print(f"Geometry: {split}", flush=True)
        mask = splits == split
        result["geometry"][split] = diagnostics(a[mask], y[mask])
    print("Selecting alignment on validation", flush=True)
    result["alignment"], bridge = select_alignment(a, y, t, ids, tids, splits)
    args.output.mkdir(parents=True, exist_ok=True)
    bridge.save(args.output / "selected.npz")
    write_json(args.output / "report.json", result)
    print(result["alignment"]["selected"], flush=True)
    print(result["alignment"]["test"], flush=True)


if __name__ == "__main__":
    main()
