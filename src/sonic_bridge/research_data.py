"""Verified feature snapshots shared by the CPU research experiments."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .experiments import extract, load_manifest
from .util import file_digest, read_json, save_npz, write_json


def cached_baseline(manifest, report_path, cache, destination, test_only=False):
    manifest, destination = Path(manifest), Path(destination)
    report = read_json(Path(report_path))
    manifest_sha = file_digest(manifest)
    if manifest_sha != report["manifest_sha"]:
        raise ValueError("Baseline report and manifest differ")
    metadata = destination.with_suffix(".json")
    if destination.exists() and metadata.exists():
        info = read_json(metadata)
        unchanged = all(Path(r["audio"]).stat().st_size == r["size"] and
                        Path(r["audio"]).stat().st_mtime_ns == r["mtime_ns"] for r in info["rows"])
        if (info["manifest_sha"] == manifest_sha and info["encoder"] == report["encoder"] and unchanged
                and info.get("test_only", False) == test_only):
            with np.load(destination, allow_pickle=False) as saved:
                return {key: saved[key] for key in saved.files}, info
    rows = load_manifest(manifest)
    if test_only:
        # Native references never encode unused training/validation splits.
        rows = [r for r in rows if r["split"] == "test"]

    def missing(*args):
        raise ValueError("Missing baseline embedding; complete the existing JEPA extraction first")

    encoder = SimpleNamespace(identity=report["encoder"], sample_rate=16000, encode_audio=missing, encode_text=missing)
    a, y, text, tids = extract(rows, encoder, cache)
    arrays = {"audio": a, "targets": y, "captions": text, "caption_ids": tids,
              "ids": np.array([r["id"] for r in rows]), "splits": np.array([r["split"] for r in rows])}
    for row in rows:
        stat = Path(row["audio"]).stat()
        row.update(size=stat.st_size, mtime_ns=stat.st_mtime_ns)
    info = {"manifest_sha": manifest_sha, "encoder": report["encoder"], "rows": rows, "test_only": test_only,
            "feature_policy": "Existing unit-normalized frozen-encoder mean-10s-hop5-v1 caches"}
    save_npz(destination, **arrays)
    write_json(metadata, info)
    return arrays, info


def caption_rows(manifest):
    """Read captions without inference; split leakage is validated by cached_baseline first."""
    return [json.loads(line) for line in Path(manifest).read_text(encoding="utf-8").splitlines() if line.strip()]
