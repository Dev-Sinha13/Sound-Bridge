"""Aggregate the fixed three-seed study without selecting any model using test scores."""
import argparse
import itertools
from pathlib import Path

import numpy as np

from sonic_bridge.alignment import Alignment
from sonic_bridge.bundles import export_alignment
from sonic_bridge.experiments import retrieval
from sonic_bridge.research_data import cached_baseline
from sonic_bridge.study import paired_difference, recording_success
from sonic_bridge.util import file_digest, normalize, read_json, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts/text-jepa"))
    args = parser.parse_args()
    root = args.root
    base, _ = cached_baseline("artifacts/clotho-pilot/manifest.jsonl", "artifacts/clotho-pilot/jepa/report.json",
                              "data/clotho/embedding-cache/jepa", root / "baseline-features.npz")
    fresh = dict(np.load(root / "fresh-jepa.npz", allow_pickle=False))
    mask = base["splits"] == "test"
    text_mask = np.isin(base["caption_ids"], base["ids"][mask])
    old = {k: v[text_mask if k in {"captions", "caption_ids"} else mask] for k, v in base.items()}
    scores, records = {"original": {}, "fresh": {}}, []
    for seed in [7, 23, 42]:
        if file_digest(root / f"good-seed{seed}/initial.safetensors") != file_digest(root / f"bad-seed{seed}/initial.safetensors"):
            raise ValueError("Good/bad arms do not share matched initial weights")
    baseline_bridge = Alignment.load(root / "baseline-geometry/selected.npz")
    for gallery, arrays in [("original", old), ("fresh", fresh)]:
        a, text = baseline_bridge.transform(arrays["audio"]), baseline_bridge.text_transform(arrays["captions"])
        scores[gallery]["MPNet"] = recording_success(a, text, arrays["ids"], arrays["caption_ids"])
        records.append({"name": "Audio-JEPA + MPNet", "gallery": gallery,
                        "metrics": retrieval(a, text, arrays["ids"], arrays["caption_ids"], bootstrap=1000)})
    for view in ["good", "bad", "initial"]:
        for seed in [7, 23, 42]:
            folder = root / f"eval-{view}-seed{seed}"
            report = read_json(folder / "report.json")
            report["view_type"] = view
            if view == "initial":
                report["selection"] = "Random initial checkpoint fixed before training; layer, pooling and train-fitted map chosen on validation"
            bridge = Alignment.load(folder / "selected.npz")
            if report["fresh_manifest_sha"] != file_digest(root / "fresh-manifest.jsonl"):
                raise ValueError("Evaluation used a different fresh manifest")
            for gallery, arrays in [("original", old), ("fresh", fresh)]:
                with np.load(folder / ("selected-text.npz" if gallery == "original" else "fresh-text.npz")) as textfile:
                    text = textfile["test" if gallery == "original" else "text"]
                scores[gallery][f"{view}-{seed}"] = recording_success(bridge.transform(arrays["audio"]),
                    bridge.text_transform(text), arrays["ids"], arrays["caption_ids"])
            # Earlier completed reports may predate the optional fresh-control addition.
            # Reuse stored features and fixed controls; no fitting or selection on test data.
            if "fresh_controls" not in report:
                with np.load(folder / "selected-text.npz") as saved:
                    train_text = saved["train"]
                groups = [r for r in read_json(root / "baseline-features.json")["rows"] if r["split"] == "train"]
                lengths = [len(r["captions"]) for r in groups]
                ends = np.cumsum([0, *lengths])
                targets = np.stack([normalize(normalize(train_text[a:b]).mean(0)) for a, b in itertools.pairwise(ends)])
                train_audio = base["audio"][base["splits"] == "train"]
                rng = np.random.default_rng(7)
                shuffled = Alignment.fit(train_audio, targets[rng.permutation(len(targets))], "ridge", 1.)
                u, _, vt = np.linalg.svd(rng.normal(size=(train_audio.shape[1], targets.shape[1])), full_matrices=False)
                random = Alignment("random", (u @ vt).astype(np.float32), normalize(train_audio).mean(0), targets.mean(0))
                report["fresh_controls"] = {name: retrieval(control.transform(fresh["audio"]), control.text_transform(text),
                    fresh["ids"], fresh["caption_ids"]) for name, control in [("shuffled_pairs", shuffled), ("random_map", random)]}
            write_json(folder / "report.json", report)
            records.append({"name": view, "seed": seed, "selected": report["selected_representation"],
                            "map": report["selected"], "metrics": report["test"], "fresh_metrics": report["fresh_test"],
                            "training": read_json(root / f"{'good' if view == 'initial' else view}-seed{seed}/training.json")})
    # Native references retain the exact same galleries as each corresponding comparison.
    for backend in ["clap", "finelap"]:
        native_report = read_json(Path(f"artifacts/clotho-pilot/{backend}/report.json"))
        arrays, _ = cached_baseline("artifacts/clotho-pilot/manifest.jsonl", f"artifacts/clotho-pilot/{backend}/report.json",
                    f"data/clotho/embedding-cache/{backend}", root / f"{backend}-features.npz", test_only=True)
        mask = arrays["splits"] == "test"
        text_mask = np.isin(arrays["caption_ids"], arrays["ids"][mask])
        subsets = [("original", {k: v[text_mask if k in {"captions", "caption_ids"} else mask]
                                  for k, v in arrays.items()})]
        if (root / f"fresh-{backend}.npz").exists():
            provenance = read_json(root / f"fresh-{backend}.json")
            if (provenance["encoder"] != native_report["encoder"]
                    or provenance["manifest_sha"] != file_digest(root / "fresh-manifest.jsonl")):
                raise ValueError("Fresh native reference has different provenance")
            subsets.append(("fresh", dict(np.load(root / f"fresh-{backend}.npz", allow_pickle=False))))
        for gallery, arrays in subsets:
            if not np.array_equal(arrays["ids"], (old if gallery == "original" else fresh)["ids"]):
                raise ValueError("Native reference has a different gallery order or membership")
            scores[gallery][backend] = recording_success(arrays["audio"], arrays["captions"], arrays["ids"], arrays["caption_ids"])
            expected = next(r for r in native_report["results"] if r["method"] == "native")["test"]["text_to_audio"]["recall@1"]
            if gallery == "original" and not np.isclose(scores[gallery][backend].mean(), expected):
                raise ValueError("Recomputed native scores disagree with the original report")
            records.append({"name": backend, "gallery": gallery, "metrics": retrieval(arrays["audio"], arrays["captions"],
                            arrays["ids"], arrays["caption_ids"], bootstrap=1000)})
    comparisons = {}
    for gallery, values in scores.items():
        stack = lambda name, values=values: np.stack([values[f"{name}-{seed}"] for seed in [7, 23, 42]])
        comparisons[gallery] = {"good_minus_bad": paired_difference(stack("good"), stack("bad")),
                               "good_minus_initial": paired_difference(stack("good"), stack("initial")),
                               "good_minus_mpnet": paired_difference(stack("good"), np.broadcast_to(values["MPNet"], stack("good").shape)),
                               "recall1": {k: float(v.mean()) for k, v in values.items()}}
    # Choose only among good-view seeds, using validation only, for an optional search bundle.
    choices = [(read_json(root / f"eval-good-seed{s}/report.json"), root / f"eval-good-seed{s}") for s in [7, 23, 42]]
    selected_report, selected_folder = max(choices, key=lambda item: item[0]["selected"]["validation"]["text_to_audio"]["recall@1"])
    bundle = export_alignment(selected_folder, root / "selected-good-bundle")
    summary = {"records": records, "comparisons": comparisons, "good_view_bundle": bundle,
               "selected_good_run": str(selected_folder), "selected_good_validation": selected_report["selected"]["validation"],
               "scope": "Three CPU pilot seeds; original test exploratory, fresh same-dataset holdout. "
                        "Paired intervals descriptive, no multiple-comparison correction; upstream pretraining overlap unknown."}
    write_json(root / "comparison.json", summary)
    print(comparisons, flush=True)


if __name__ == "__main__":
    main()
