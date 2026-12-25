"""Freeze an additional source-disjoint Clotho gallery before scoring new models."""
import argparse
import json
from pathlib import Path

from sonic_bridge.util import digest, file_digest, read_json, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=Path("artifacts/clotho-pilot/manifest.jsonl"))
    parser.add_argument("--full", type=Path, default=Path("data/clotho/manifest.jsonl"))
    parser.add_argument("--examples", type=Path, default=Path("data/example_library/credits.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/text-jepa/fresh-manifest.jsonl"))
    parser.add_argument("--count", type=int, default=200)
    args = parser.parse_args()
    pilot = [json.loads(line) for line in args.pilot.read_text(encoding="utf-8").splitlines() if line.strip()]
    full = [json.loads(line) for line in args.full.read_text(encoding="utf-8").splitlines() if line.strip()]
    excluded = {row["group"] for row in pilot}
    credits = read_json(args.examples)
    excluded.update(f"freesound:{r['metadata']['sound_id']}" for r in credits["recordings"])
    unique = {}
    for row in full:
        if row["split"] == "test" and row["group"] not in excluded:
            unique.setdefault(row["group"], row)
    selected = sorted(unique.values(), key=lambda r: digest({"protocol": "fresh-clotho-v1", "group": r["group"]}))
    if len(selected) < args.count:
        raise ValueError("Insufficient unseen sources")
    rows = [r for r in pilot if r["split"] != "test"] + sorted(selected[:args.count], key=lambda r: r["id"])
    content = "".join(json.dumps(r) + "\n" for r in rows)
    if args.output.exists() and args.output.read_text(encoding="utf-8") != content:
        raise ValueError("Refusing to change an already frozen holdout")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(content, encoding="utf-8")
    write_json(args.output.with_suffix(".provenance.json"), {
        "pilot_sha256": file_digest(args.pilot), "full_sha256": file_digest(args.full),
        "manifest_sha256": file_digest(args.output), "fresh_recordings": args.count,
        "excluded_groups": sorted(excluded), "selected_groups": [r["group"] for r in selected[:args.count]],
        "selection": "Deterministic source hash; exclude all original pilot and example-library sources; no score-based selection",
        "scope": "Additional internally unseen Clotho evaluation gallery, not a new external domain"})
    print(args.output)


if __name__ == "__main__":
    main()
