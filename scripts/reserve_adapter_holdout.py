"""Freeze the second fresh Clotho holdout before training or model selection."""
import csv
from pathlib import Path

from sonic_bridge.experiments import load_manifest
from sonic_bridge.holdouts import unseen_gallery
from sonic_bridge.research_data import caption_rows
from sonic_bridge.util import file_digest, read_json, write_json


def main():
    root = Path("artifacts/text-adapter-v2")
    full = Path("data/clotho/manifest.jsonl")
    prior = [Path("artifacts/clotho-pilot/manifest.jsonl"), Path("artifacts/text-jepa/fresh-manifest.jsonl")]
    rows = load_manifest(full)
    by_id = {r["id"]: r for r in rows}
    seen = [by_id[r["id"]] for path in prior for r in caption_rows(path)]
    credits = Path("data/example_library/credits.json")
    excluded = {f"freesound:{r['metadata']['sound_id']}" for r in read_json(credits)["recordings"]}
    esc = Path("data/esc50/ESC-50-33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/meta/esc50.csv")
    with esc.open(encoding="utf-8", newline="") as stream:
        excluded.update(f"freesound:{r['src_file']}" for r in csv.DictReader(stream))
    selected = unseen_gallery(rows, seen, excluded, count=200, tag="text-adapter-v2-reserved")
    import json
    manifest = root / "reserved-manifest.jsonl"
    content = "".join(json.dumps(r) + "\n" for r in [*[r for r in caption_rows(prior[0]) if r["split"] != "test"], *selected])
    if manifest.exists() and manifest.read_text(encoding="utf-8") != content:
        raise ValueError("Refusing to change a frozen holdout")
    root.mkdir(parents=True, exist_ok=True)
    manifest.write_text(content, encoding="utf-8")
    write_json(root / "reserved-provenance.json", {
        "manifest_sha256": file_digest(manifest), "full_manifest_sha256": file_digest(full),
        "previous_manifests": {str(p): file_digest(p) for p in prior},
        "examples_sha256": file_digest(credits), "esc50_metadata_sha256": file_digest(esc),
        "excluded_groups": sorted(excluded | {r["group"] for r in seen}),
        "excluded_content_hashes": sorted({r["sha"] for r in seen}),
        "selected_groups": [r["group"] for r in selected], "recordings": len(selected),
        "selection": "Deterministic source hash; exclude all prior pilot/fresh sources, all examples and all ESC-50 sources; also exclude prior content hashes",
        "scope": "Untouched by this project's prior evaluations; internal Clotho holdout. Upstream model training overlap unknown."})
    print("Frozen 200-recording holdout:", file_digest(manifest), flush=True)


if __name__ == "__main__":
    main()
