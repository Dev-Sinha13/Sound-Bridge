"""Select a trained text JEPA's representation/map on validation, then compare held-out retrieval."""
import argparse
from pathlib import Path

import numpy as np
import torch

from sonic_bridge.alignment import Alignment
from sonic_bridge.encoders import trained_text_identity
from sonic_bridge.experiments import load_manifest, retrieval
from sonic_bridge.geometry import choose_alignment, diagnostics, spectrum
from sonic_bridge.research_data import cached_baseline
from sonic_bridge.text_jepa import embed_captions, load_text_jepa, targets_from_captions, tokenize_groups
from sonic_bridge.util import file_digest, normalize, read_json, save_npz, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--checkpoint", choices=["best.safetensors", "initial.safetensors"], default="best.safetensors")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fresh", type=Path, default=Path("artifacts/text-jepa/fresh-jepa.npz"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    root = Path("artifacts/text-jepa")
    arrays, info = cached_baseline("artifacts/clotho-pilot/manifest.jsonl", "artifacts/clotho-pilot/jepa/report.json",
                                   "data/clotho/embedding-cache/jepa", root / "baseline-features.npz")
    model, tokenizer = load_text_jepa(args.run, args.checkpoint)
    rows = info["rows"]
    train = arrays["splits"] == "train"
    val = arrays["splits"] == "val"
    test = arrays["splits"] == "test"
    train_rows, val_rows = [r for r in rows if r["split"] == "train"], [r for r in rows if r["split"] == "val"]
    train_groups, val_groups = tokenize_groups(train_rows, tokenizer), tokenize_groups(val_rows, tokenizer)
    val_ids = np.repeat([r["id"] for r in val_rows], [len(r["captions"]) for r in val_rows])
    selections = []
    representations = [(layer, pooling) for layer in range(model.config.layers + 1) for pooling in ["cls", "mean"]
                       if layer or pooling != "cls"] + [(-1, "projector")]
    for layer, pooling in representations:
        print(f"Validation selection: layer={layer}, pooling={pooling}", flush=True)
        train_text = embed_captions(model, train_groups, tokenizer, layer, pooling)
        val_text = embed_captions(model, val_groups, tokenizer, layer, pooling)
        target = targets_from_captions(train_text, train_groups)
        selection, bridge = choose_alignment(arrays["audio"][train], target, arrays["audio"][val], val_text,
                                               arrays["ids"][val], val_ids)
        selections.append({"layer": layer, "pooling": pooling, **selection,
                           "bridge": bridge, "train_raw": train_text, "val_raw": val_text, "targets": target})
    chosen = max(selections, key=lambda r: r["selected"]["validation"]["text_to_audio"]["recall@1"])
    # This is the first point at which the evaluator reads any test caption.
    test_rows = [r for r in rows if r["split"] == "test"]
    test_groups = tokenize_groups(test_rows, tokenizer)
    test_text = embed_captions(model, test_groups, tokenizer, chosen["layer"], chosen["pooling"])
    test_ids = np.repeat([r["id"] for r in test_rows], [len(r["captions"]) for r in test_rows])
    bridge = chosen["bridge"]
    metrics = retrieval(bridge.transform(arrays["audio"][test]), bridge.text_transform(test_text),
                        arrays["ids"][test], test_ids, bootstrap=1000)
    rng = np.random.default_rng(7)
    shuffled = Alignment.fit(arrays["audio"][train], chosen["targets"][rng.permutation(train.sum())], "ridge", 1.)
    u, _, vt = np.linalg.svd(rng.normal(size=(arrays["audio"].shape[1], chosen["targets"].shape[1])), full_matrices=False)
    random = Alignment("random", (u @ vt).astype(np.float32), normalize(arrays["audio"][train]).mean(0),
                       chosen["targets"].mean(0))
    controls = {name: retrieval(control.transform(arrays["audio"][test]), control.text_transform(test_text),
                               arrays["ids"][test], test_ids)
                for name, control in [("shuffled_pairs", shuffled), ("random_map", random)]}
    report = {"run": str(args.run.resolve()), "checkpoint": args.checkpoint,
              "weights_sha256": file_digest(args.run / args.checkpoint), "manifest_sha": info["manifest_sha"],
              "view_type": ("initial" if args.checkpoint == "initial.safetensors" else
                            "good" if read_json(args.run / "config.json")["good_views"] else "bad"),
              "representations": [{k: v for k, v in s.items() if k not in {"bridge", "train_raw", "val_raw", "targets"}}
                                  for s in selections],
              "selected_representation": {"layer": chosen["layer"], "pooling": chosen["pooling"]},
              "selected": chosen["selected"], "test": metrics, "controls": controls,
              "geometry_validation": diagnostics(arrays["audio"][val], targets_from_captions(chosen["val_raw"], val_groups)),
              "selection": ("Random initial checkpoint fixed before training; layer, pooling and train-fitted map chosen on validation"
                            if args.checkpoint == "initial.safetensors" else
                            "Train-only fitting; checkpoint, layer, pooling and map chosen on validation; test scored afterward"),
              "scope": "CPU-sized text-only LeJEPA adaptation with frozen Audio-JEPA; not a full paper reproduction"}
    # Raw per-caption spectra preserve radial information lost by cosine normalization.
    report["raw_caption_geometry_validation"] = spectrum(chosen["val_raw"])
    # Fresh membership was frozen before training; reuse every validation-selected choice.
    if args.fresh.is_file():
        provenance = read_json(args.fresh.with_suffix(".json"))
        if provenance["encoder"] != info["encoder"] or provenance["manifest_sha"] != file_digest(root / "fresh-manifest.jsonl"):
            raise ValueError("Fresh features have different encoder or manifest provenance")
        fresh = dict(np.load(args.fresh, allow_pickle=False))
        fresh_rows = [r for r in load_manifest(root / "fresh-manifest.jsonl") if r["split"] == "test"]
        if not np.array_equal(fresh["ids"], [r["id"] for r in fresh_rows]):
            raise ValueError("Fresh feature rows differ from frozen membership")
        fresh_groups = tokenize_groups(fresh_rows, tokenizer)
        fresh_text = embed_captions(model, fresh_groups, tokenizer, chosen["layer"], chosen["pooling"])
        report["fresh_test"] = retrieval(bridge.transform(fresh["audio"]), bridge.text_transform(fresh_text),
                                          fresh["ids"], fresh["caption_ids"], bootstrap=1000)
        report["fresh_controls"] = {name: retrieval(control.transform(fresh["audio"]), control.text_transform(fresh_text),
                                   fresh["ids"], fresh["caption_ids"])
                                    for name, control in [("shuffled_pairs", shuffled), ("random_map", random)]}
        report["fresh_manifest_sha"] = file_digest(root / "fresh-manifest.jsonl")
        args.output.mkdir(parents=True, exist_ok=True)
        save_npz(args.output / "fresh-text.npz", text=fresh_text)
    args.output.mkdir(parents=True, exist_ok=True)
    bridge.save(args.output / "selected.npz")
    encoder = trained_text_identity(info["encoder"], args.run, chosen["layer"], chosen["pooling"], args.checkpoint)
    report.update(schema=2, encoder=encoder, synthetic=False, selected_artifact="selected.npz",
                  text_jepa_source=str(args.run.resolve()), text_jepa_checkpoint=args.checkpoint,
                  splits={"train": int(train.sum()), "val": int(val.sum()), "test": int(test.sum())},
                  results=[{"method": chosen["selected"]["method"], "budget": int(train.sum()),
                            "seed": model.config.seed, "validation": chosen["selected"]["validation"],
                            "test": metrics, "artifact": "selected.npz"}])
    write_json(args.output / "selected.json", {"encoder": encoder, "selection": report["selection"]})
    write_json(args.output / "report.json", report)
    save_npz(args.output / "selected-text.npz", train=chosen["train_raw"], val=chosen["val_raw"], test=test_text)
    print(report["selected_representation"], report["selected"], metrics, flush=True)


if __name__ == "__main__":
    main()
