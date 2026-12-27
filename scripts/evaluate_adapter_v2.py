"""Score sealed models on the reserved gallery once; never select using those scores."""
from pathlib import Path

import numpy as np
import torch

from sonic_bridge.alignment import Alignment
from sonic_bridge.bundles import export_alignment, publish_experiment
from sonic_bridge.evaluation_lock import verify_choices
from sonic_bridge.experiments import load_manifest, retrieval
from sonic_bridge.holdouts import verify_frozen_audio
from sonic_bridge.mpnet_adapter import adapt_features, load_adapter
from sonic_bridge.research_data import caption_rows
from sonic_bridge.study import paired_difference, recording_success
from sonic_bridge.text_jepa import embed_captions, load_text_jepa, tokenize_groups
from sonic_bridge.util import file_digest, read_json, save_npz, write_json

ROOT = Path("artifacts/text-adapter-v2")
PROTOCOL = Path("docs/text-adapter-v2-protocol.md")


def main():
    lock = verify_choices(ROOT / "selection-lock.json", ROOT / "reserved-manifest.jsonl", PROTOCOL)
    lock_sha = file_digest(ROOT / "selection-lock.json")
    torch.set_num_threads(2)
    manifest_rows = load_manifest(ROOT / "reserved-manifest.jsonl")
    verify_frozen_audio(manifest_rows, caption_rows(ROOT / "reserved-manifest.jsonl"), require_test_hashes=True)
    rows = [r for r in manifest_rows if r["split"] == "test"]
    ids = np.array([r["id"] for r in rows])
    tids = np.repeat(ids, [len(r["captions"]) for r in rows])
    features, feature_shas = {}, {}
    for backend in ["jepa", "clap", "finelap"]:
        path = ROOT / f"reserved-{backend}.npz"
        metadata = read_json(path.with_suffix(".json"))
        expected = next(r["encoder"] for r in lock["models"] if r["name"] == ("mpnet" if backend == "jepa" else backend))
        if metadata["encoder"] != expected or metadata["manifest_sha"] != lock["manifest_sha256"]:
            raise ValueError("Reserved feature provenance differs from sealed encoders/manifest")
        with np.load(path, allow_pickle=False) as saved:
            features[backend] = {k: saved[k] for k in saved.files}
        if not np.array_equal(features[backend]["ids"], ids) or not np.array_equal(features[backend]["caption_ids"], tids):
            raise ValueError("Reserved gallery membership/order differs")
        feature_shas[backend] = file_digest(path)
    completed = ROOT / "comparison.json"
    if completed.exists():
        prior = read_json(completed)
        if prior["selection_lock_sha256"] != lock_sha or prior["feature_shas"] != feature_shas:
            raise ValueError("Completed evaluation has different locked choices or features")
        print("Verified existing completed reserved evaluation; no rescoring", flush=True)
        return
    records, successes = [], {}
    for choice in lock["models"]:
        name, family = choice["name"], choice["family"]
        out = ROOT / "evaluations" / name
        if (out / "report.json").is_file():
            report = read_json(out / "report.json")
            if report["selection_lock_sha256"] != lock_sha or report["feature_shas"] != feature_shas:
                raise ValueError("Partial evaluation has different provenance")
            with np.load(out / "successes.npz", allow_pickle=False) as saved:
                success = saved["success"]
        else:
            arrays = features[choice["backend"]] if family == "native" else features["jepa"]
            if family in {"corrected", "old_text"}:
                model, tokenizer = load_text_jepa(choice["run"], choice["checkpoint"])
                text = embed_captions(model, tokenize_groups(rows, tokenizer), tokenizer,
                                      choice["representation"]["layer"], choice["representation"]["pooling"])
                del model
            elif family == "adapter":
                model = load_adapter(choice["run"], choice["checkpoint"])
                text = adapt_features(model, arrays["captions"])
                del model
            else:
                text = arrays["captions"]
            if family == "native":
                audio = arrays["audio"]
            else:
                bridge = Alignment.load(choice["alignment"])
                audio, text = bridge.transform(arrays["audio"]), bridge.text_transform(text)
            metrics = retrieval(audio, text, ids, tids, bootstrap=1000)
            success = recording_success(audio, text, ids, tids)
            report = {"name": name, "family": family, "seed": choice.get("seed"), "arm": choice.get("arm"),
                      "encoder": choice["encoder"], "test": metrics, "selection_lock_sha256": lock_sha,
                      "feature_shas": feature_shas, "validation": choice.get("validation"),
                      "scope": "Reserved Clotho gallery, fixed before training; model/map choices sealed before scoring. Upstream overlap unknown."}
            out.mkdir(parents=True, exist_ok=True)
            save_npz(out / "successes.npz", success=success, ids=ids)
            write_json(out / "report.json", report)
        records.append(report)
        successes[name] = success
        print(f"Scored {name}: {report['test']['text_to_audio']['recall@1']:.4f}", flush=True)
    stack = lambda prefix: np.stack([successes[f"{prefix}-seed{s}"] for s in [7, 23, 42]])
    primary = lock["primary_adapter_arm"]
    primary_scores = stack(f"adapter-{primary}")
    comparisons = {
        "primary_adapter_minus_mpnet": paired_difference(primary_scores, np.broadcast_to(successes["mpnet"], primary_scores.shape)),
        "corrected_minus_old_text": paired_difference(stack("corrected"), stack("old-text")),
        "full_good_minus_same_caption": paired_difference(stack("adapter-full-good-p1"), stack("adapter-full-bad-p1")),
        "full_minus_pilot": paired_difference(stack("adapter-full-good-p1"), stack("adapter-pilot-good-p1")),
        "strong_minus_weak_preservation": paired_difference(stack("adapter-full-good-p1"), stack("adapter-full-good-p01"))}
    exported = {}
    for family in ["adapter", "corrected"]:
        choices = [r for r in lock["models"] if r["family"] == family and (family != "adapter" or r.get("arm") == primary)]
        chosen = max(choices, key=lambda r: r["validation"]["text_to_audio"]["recall@1"])
        folder = Path(chosen["selection_folder"])
        metrics = next(r["test"] for r in records if r["name"] == chosen["name"])
        report = {"schema": 2, "encoder": chosen["encoder"], "selected_artifact": "selected.npz", "synthetic": False,
                  "manifest_sha": lock["manifest_sha256"], "selection_lock_sha256": lock_sha,
                  "results": [{"method": chosen["selected"]["method"], "budget": 1000, "seed": chosen["seed"],
                               "validation": chosen["validation"], "test": metrics, "artifact": "selected.npz"}],
                  "scope": "Validation-selected model, scored once on newly reserved gallery"}
        if family == "adapter":
            report["text_adapter_source"] = chosen["run"]
        else:
            report.update(text_jepa_source=chosen["run"], text_jepa_checkpoint=chosen["checkpoint"])
        write_json(folder / "report.json", report)
        exported[family] = export_alignment(folder, ROOT / f"selected-{family}-bundle")
        publish_experiment(folder, Path("data"), f"text-v2-{family}")
    summary = {"selection_lock_sha256": lock_sha, "manifest_sha256": lock["manifest_sha256"], "feature_shas": feature_shas,
               "primary_adapter_arm": primary, "records": records, "comparisons": comparisons, "exports": exported,
               "recordings": len(ids), "captions": len(tids),
               "scope": "Single reserved internal gallery; paired recording intervals conditional on observed seeds; descriptive, no multiple-comparison correction"}
    write_json(completed, summary)
    print("Reserved evaluation complete", comparisons, flush=True)


if __name__ == "__main__":
    main()
