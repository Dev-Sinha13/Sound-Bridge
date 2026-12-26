"""Cache the existing official training captions; no new audio inference or encoder training."""
from pathlib import Path

import numpy as np

from sonic_bridge.encoders import ROOT
from sonic_bridge.research_data import cached_baseline, caption_rows
from sonic_bridge.util import digest, file_digest, normalize, read_json, save_npz, write_json


def main():
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(4)
    root = Path("artifacts/text-adapter-v2")
    rows = [r for r in caption_rows("data/clotho/manifest.jsonl") if r["split"] == "train"]
    forbidden = {r["group"] for r in caption_rows(root / "reserved-manifest.jsonl") if r["split"] != "train"}
    if forbidden & {r["group"] for r in rows}:
        raise ValueError("Caption corpus overlaps validation or reserved sources")
    source_sha = digest([{k: r[k] for k in ["id", "group", "captions"]} for r in rows])
    destination = root / "mpnet-corpus.npz"
    if destination.exists() and destination.with_suffix(".json").exists():
        prior = read_json(destination.with_suffix(".json"))
        if prior["training_caption_source_sha256"] == source_sha and prior["features_sha256"] == file_digest(destination):
            print("Verified complete training-caption cache", flush=True)
            return
        raise ValueError("Existing corpus cache differs")
    base, info = cached_baseline("artifacts/clotho-pilot/manifest.jsonl", "artifacts/clotho-pilot/jepa/report.json",
        "data/clotho/embedding-cache/jepa", Path("artifacts/text-jepa/baseline-features.npz"))
    train_ids = set(base["ids"][base["splits"] == "train"].tolist())
    known = {identifier: base["captions"][base["caption_ids"] == identifier] for identifier in train_ids}
    old_rows = {r["id"]: r for r in info["rows"]}
    for row in rows:
        if row["id"] in known and row["captions"] != old_rows[row["id"]]["captions"]:
            raise ValueError("Original cached captions changed")
    identity = {k: info["encoder"][k] for k in ["text_model", "text_revision", "text_pooling"]}
    hf = ROOT / ".cache/huggingface/hub"
    tokenizer = AutoTokenizer.from_pretrained(identity["text_model"], revision=identity["text_revision"], cache_dir=hf, local_files_only=True)
    model = AutoModel.from_pretrained(identity["text_model"], revision=identity["text_revision"], cache_dir=hf, local_files_only=True).eval()
    cache = Path("data/clotho/mpnet-text-cache-v2")
    cache.mkdir(parents=True, exist_ok=True)
    features = []
    for start in range(0, len(rows), 32):
        block = rows[start:start + 32]
        missing = [r for r in block if r["id"] not in known]
        if missing:
            key = digest({"encoder": identity, "captions": [{"id": r["id"], "captions": r["captions"]} for r in missing]})
            path = cache / f"{key}.npz"
            if path.exists():
                with np.load(path, allow_pickle=False) as saved:
                    text = saved["features"]
            else:
                captions = [c for r in missing for c in r["captions"]]
                batches = []
                for offset in range(0, len(captions), 32):
                    inputs = tokenizer(captions[offset:offset + 32], padding=True, truncation=True, max_length=384, return_tensors="pt")
                    with torch.inference_mode():
                        hidden = model(**inputs).last_hidden_state
                        mask = inputs["attention_mask"].unsqueeze(-1)
                        batches.append(normalize(((hidden * mask).sum(1) / mask.sum(1).clamp(min=1)).numpy()))
                text = np.concatenate(batches)
                save_npz(path, features=text)
            offset = 0
            for row in missing:
                count = len(row["captions"])
                known[row["id"]] = text[offset:offset + count]
                offset += count
        features.extend(known[r["id"]] for r in block)
        print(f"Training-caption groups cached: {min(start + 32, len(rows))}/{len(rows)}", flush=True)
    features = np.concatenate(features)
    offsets = np.cumsum([0, *[len(r["captions"]) for r in rows]])
    save_npz(destination, features=features, offsets=offsets, ids=np.array([r["id"] for r in rows]),
             groups=np.array([r["group"] for r in rows]), caption_ids=np.repeat([r["id"] for r in rows], np.diff(offsets)))
    write_json(destination.with_suffix(".json"), {"encoder": identity, "training_caption_source_sha256": source_sha,
               "features_sha256": file_digest(destination), "recordings": len(rows), "captions": len(features),
               "reused_pilot_groups": len(train_ids), "scope": "Official training captions only; frozen MPNet; no reserved feature inputs"})
    print("Training corpus complete", flush=True)


if __name__ == "__main__":
    main()
