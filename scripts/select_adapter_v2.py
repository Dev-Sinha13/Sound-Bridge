"""Select on validation and seal every model before any reserved retrieval score is calculated."""
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from sonic_bridge.encoders import adapter_identity, trained_text_identity
from sonic_bridge.evaluation_lock import seal_choices
from sonic_bridge.geometry import choose_alignment
from sonic_bridge.mpnet_adapter import adapt_features, load_adapter
from sonic_bridge.research_data import cached_baseline
from sonic_bridge.text_jepa import embed_representations, load_text_jepa, tokenize_groups
from sonic_bridge.util import file_digest, read_json, save_npz, write_json
from sonic_bridge.validation import caption_targets

ROOT = Path("artifacts/text-adapter-v2")
ARMS = ["full-good-p1", "full-good-p01", "full-bad-p1", "pilot-good-p1"]


def ready(path, field, expected):
    while not path.is_file():
        time.sleep(5)
    if read_json(path)[field] != expected:
        raise ValueError(f"Incomplete training: {path}")


def select_corrected(run, arrays, info):
    choices = read_json(run / "best-representations.json")
    model, tokenizer = load_text_jepa(run)
    train_rows = [r for r in info["rows"] if r["split"] == "train"]
    val_rows = [r for r in info["rows"] if r["split"] == "val"]
    groups = {"train": tokenize_groups(train_rows, tokenizer), "val": tokenize_groups(val_rows, tokenizer)}
    train, val = arrays["splits"] == "train", arrays["splits"] == "val"
    tids = arrays["caption_ids"][np.isin(arrays["caption_ids"], arrays["ids"][val])]
    grouped = defaultdict(list)
    for name, candidate in choices.items():
        grouped[file_digest(run / candidate["checkpoint"])].append(name)
    candidates = []
    for names in grouped.values():
        model.load_state_dict(load_file(str(run / choices[names[0]]["checkpoint"])))
        features = {split: embed_representations(model, group, tokenizer, names) for split, group in groups.items()}
        for name in names:
            train_text, val_text = features["train"][name], features["val"][name]
            selection, bridge = choose_alignment(arrays["audio"][train], caption_targets(train_text, [len(g) for g in groups["train"]]),
                                                  arrays["audio"][val], val_text, arrays["ids"][val], tids)
            candidates.append({"representation": name, "checkpoint": choices[name]["checkpoint"], "epoch": choices[name]["epoch"],
                               **selection, "bridge": bridge, "train_text": train_text, "val_text": val_text})
    def original_order(candidate):
        if candidate["representation"] == "projector":
            return model.config.layers + 1, 0
        layer, pool = candidate["representation"].split("_")
        return (model.config.layers if int(layer) == -1 else int(layer)), int(pool == "mean")
    candidates.sort(key=original_order)
    chosen = max(candidates, key=lambda c: c["selected"]["validation"]["text_to_audio"]["recall@1"])
    layer, pooling = (-1, "projector") if chosen["representation"] == "projector" else chosen["representation"].split("_")
    encoder = trained_text_identity(info["encoder"], run, int(layer), pooling, chosen["checkpoint"])
    return chosen, encoder, {"layer": int(layer), "pooling": pooling}, candidates


def save_selection(name, family, run, chosen, encoder, representation, candidates=()):
    folder = ROOT / "selections" / name
    folder.mkdir(parents=True, exist_ok=True)
    chosen["bridge"].save(folder / "selected.npz")
    write_json(folder / "selected.json", {"encoder": encoder, "selection": "Training fit; validation-only checkpoint/representation/map selection"})
    save_npz(folder / "selection-text.npz", train=chosen["train_text"], val=chosen["val_text"])
    record = {"name": name, "family": family, "seed": read_json(run / ("adapter_config.json" if family == "adapter" else "config.json"))["config"]["seed"],
              "run": str(run.resolve()), "checkpoint": chosen.get("checkpoint", "best.safetensors"),
              "representation": representation, "encoder": encoder, "selected": chosen["selected"],
              "validation": chosen["selected"]["validation"], "alignment": str((folder / "selected.npz").resolve()),
              "selection_folder": str(folder.resolve()),
              "candidates": [{k: v for k, v in c.items() if k not in {"bridge", "train_text", "val_text"}} for c in candidates]}
    config_name = "adapter_config.json" if family == "adapter" else "config.json"
    record["assets"] = [str((run / record["checkpoint"]).resolve()), str((run / config_name).resolve()),
                        record["alignment"], str((folder / "selected.json").resolve())]
    write_json(folder / "selection.json", record)
    return record


def main():
    torch.set_num_threads(2)
    if (ROOT / "selection-lock.json").exists():
        print("Selection already sealed; no reselection", flush=True)
        return
    arrays, info = cached_baseline("artifacts/clotho-pilot/manifest.jsonl", "artifacts/clotho-pilot/jepa/report.json",
                                  "data/clotho/embedding-cache/jepa", Path("artifacts/text-jepa/baseline-features.npz"))
    train, val = arrays["splits"] == "train", arrays["splits"] == "val"
    train_text = arrays["captions"][np.isin(arrays["caption_ids"], arrays["ids"][train])]
    val_text = arrays["captions"][np.isin(arrays["caption_ids"], arrays["ids"][val])]
    tids = arrays["caption_ids"][np.isin(arrays["caption_ids"], arrays["ids"][val])]
    lengths = [int(np.sum(arrays["caption_ids"] == i)) for i in arrays["ids"][train]]
    records = []
    for seed in [7, 23, 42]:
        run = ROOT / f"corrected-seed{seed}"
        ready(run / "training.json", "epochs_completed", 60)
        chosen, encoder, representation, candidates = select_corrected(run, arrays, info)
        records.append(save_selection(f"corrected-seed{seed}", "corrected", run, chosen, encoder, representation, candidates))
        old_run = Path(f"artifacts/text-jepa/good-seed{seed}")
        old_best = read_json(old_run / "best.json")
        if file_digest(old_run / "best.safetensors") != file_digest(run / f"epoch-{old_best['epoch']:03d}.safetensors"):
            raise ValueError("Corrected run changed the original optimization trajectory")
        old = read_json(Path(f"artifacts/text-jepa/eval-good-seed{seed}/report.json"))
        old_alignment = Path(f"artifacts/text-jepa/eval-good-seed{seed}/selected.npz").resolve()
        records.append({"name": f"old-text-seed{seed}", "family": "old_text", "seed": seed, "run": old["run"],
                        "checkpoint": old["checkpoint"], "representation": old["selected_representation"], "encoder": old["encoder"],
                        "alignment": str(old_alignment), "validation": old["selected"]["validation"],
                        "assets": [str(old_alignment), str((old_run / old["checkpoint"]).resolve()), str((old_run / "config.json").resolve())]})
        print(f"Selected and audited corrected seed {seed}", flush=True)
    for arm in ARMS:
        for seed in [7, 23, 42]:
            run = ROOT / f"adapter-{arm}-seed{seed}"
            ready(run / "training.json", "steps_completed", 900)
            model = load_adapter(run)
            adapted_train, adapted_val = adapt_features(model, train_text), adapt_features(model, val_text)
            selection, bridge = choose_alignment(arrays["audio"][train], caption_targets(adapted_train, lengths),
                                                  arrays["audio"][val], adapted_val, arrays["ids"][val], tids)
            chosen = {**selection, "bridge": bridge, "train_text": adapted_train, "val_text": adapted_val}
            record = save_selection(f"adapter-{arm}-seed{seed}", "adapter", run, chosen, adapter_identity(info["encoder"], run),
                                    {"layer": -1, "pooling": "masked-mean-384+residual"})
            record["arm"] = arm
            records.append(record)
            print(f"Selected {record['name']}", flush=True)
    baseline = read_json(Path("artifacts/text-jepa/baseline-geometry/report.json"))
    path = Path("artifacts/text-jepa/baseline-geometry/selected.npz").resolve()
    records.append({"name": "mpnet", "family": "mpnet", "encoder": info["encoder"], "alignment": str(path),
                    "validation": baseline["alignment"]["selected"]["validation"], "assets": [str(path)]})
    for backend in ["clap", "finelap"]:
        report_path = Path(f"artifacts/clotho-pilot/{backend}/report.json")
        report = read_json(report_path)
        records.append({"name": backend, "family": "native", "backend": backend, "encoder": report["encoder"],
                        "assets": [str(report_path.resolve())]})
    candidates = ["full-good-p1", "full-good-p01"]
    means = {arm: float(np.mean([r["validation"]["text_to_audio"]["recall@1"] for r in records if r.get("arm") == arm]))
             for arm in candidates}
    primary = max(candidates, key=means.get)
    sealed = seal_choices(ROOT / "selection-lock.json", ROOT / "reserved-manifest.jsonl", "docs/text-adapter-v2-protocol.md", records, primary)
    public = {k: sealed[k] for k in ["manifest_sha256", "protocol_sha256", "primary_adapter_arm", "sealed_at_utc", "selection"]}
    public["selection_lock_sha256"] = file_digest(ROOT / "selection-lock.json")
    public["models"] = [{**{k: r[k] for k in ["name", "family", "seed", "arm", "representation", "encoder", "validation"] if k in r},
                         "assets": [{"file": Path(p).name, "sha256": file_digest(Path(p))} for p in r.get("assets", [])]}
                        for r in records]
    write_json(Path("docs/text-adapter-v2-sealed-choices.json"), public)
    print("Sealed validation choices", means, "primary:", primary, flush=True)


if __name__ == "__main__":
    main()
